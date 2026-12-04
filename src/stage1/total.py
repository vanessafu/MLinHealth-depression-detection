"""Stage 1 直接预测总分（stage1.target=total）。

每个 session 一条提示词（证据 + PHQ-8 八道题的列表 + "Total score:"），取最后一个位置的隐藏状态，
接一个线性回归头：ŷ = 24 · sigmoid(w·h + b)。LoRA 和回归头一起训练，损失在 /24 尺度上算 MSE（或 Huber）。
Qwen 的分词把多位数拆成单个数字，所以不能像逐题那样直接读 "0".."24" 的 token 概率，用回归头最简单。

动机：逐题打分要求每道题都有证据；访谈里没谈到的题（睡眠、食欲……）只能猜 0。直接预测总分时，
模型可以根据整体印象（情绪、用词、经历）给分，不受 "这道题没提到" 的限制。
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from ..config import Cfg, set_seed
from .dataset import Stage1Sessions
from .model import ItemScorer


class TotalHead(torch.nn.Module):
    def __init__(self, hidden: int, init_mean: float):
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden, elementwise_affine=False)   # 隐藏状态尺度很大，先标准化
        self.lin = torch.nn.Linear(hidden, 1)
        torch.nn.init.zeros_(self.lin.weight)
        p = min(max(init_mean / 24, 1e-3), 1 - 1e-3)
        torch.nn.init.constant_(self.lin.bias, math.log(p / (1 - p)))   # 初始预测 = train 均值

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return 24 * torch.sigmoid(self.lin(self.norm(h.float())).squeeze(-1))


@torch.no_grad()
def predict_totals(scorer: ItemScorer, head: TotalHead, ds: Stage1Sessions, batch: int) -> np.ndarray:
    scorer.model.eval()
    head.eval()
    out = []
    for i in range(0, len(ds), batch):
        prompts = [ds.get(j)["total_prompt"] for j in range(i, min(i + batch, len(ds)))]
        out.append(head(scorer.last_hidden(prompts)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train_total(cfg: Cfg, scorer: ItemScorer, train_ds: Stage1Sessions, val_ds: Stage1Sessions | None,
                out_dir: Path) -> dict:
    tc, totc = cfg.stage1.train, cfg.stage1.get("total", {})
    y_tr = np.array([train_ds.labels.loc[s, "phq_total"] for s in train_ds.sids], dtype=float)
    hidden = scorer._parts()[1].weight.shape[1]
    head = TotalHead(hidden, float(y_tr.mean())).to(scorer.device)
    lora = [p for p in scorer.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": tc.lr},
                             {"params": head.parameters(), "lr": float(totc.get("head_lr", 1e-4))}],
                            weight_decay=tc.weight_decay)
    n_epochs = tc.get("fixed_epochs") or tc.max_epochs
    bs = int(tc.sessions_per_step)
    total_steps = math.ceil(len(train_ds) / bs) * n_epochs
    warm = max(1, int(tc.warmup_ratio * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total_steps - s) / max(1, total_steps - warm)))
    huber = totc.get("loss", "mse") == "huber"
    best = {"mae": float("inf"), "epoch": -1, "state": None}
    history, bad, order = [], 0, list(range(len(train_ds)))
    for epoch in range(n_epochs):
        scorer.model.train()
        head.train()
        random.shuffle(order)
        losses = []
        for s0 in range(0, len(order), bs):
            idx = order[s0: s0 + bs]
            opt.zero_grad(set_to_none=True)
            for m0 in range(0, len(idx), tc.micro_batch_sessions):
                batch = [train_ds.get(i) for i in idx[m0: m0 + tc.micro_batch_sessions]]
                yhat = head(scorer.last_hidden([b["total_prompt"] for b in batch]))
                y = torch.tensor([b["y_total"] for b in batch], device=yhat.device, dtype=torch.float32)
                d = (yhat - y) / 24
                loss = (torch.nn.functional.huber_loss(yhat / 24, y / 24, delta=0.1) if huber else (d ** 2)).mean()
                (loss * len(batch) / len(idx)).backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(lora + list(head.parameters()), tc.max_grad_norm)
            opt.step()
            sched.step()
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if val_ds is not None:
            yv = np.array([val_ds.labels.loc[s, "phq_total"] for s in val_ds.sids])
            rec["val_mae"] = float(np.abs(predict_totals(scorer, head, val_ds, tc.eval_batch_sessions) - yv).mean())
            if rec["val_mae"] < best["mae"]:
                best.update(mae=rec["val_mae"], epoch=epoch,
                            state=(scorer.lora_state(), {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}))
                bad = 0
            else:
                bad += 1
        history.append(rec)
        print(json.dumps(rec))
        if val_ds is not None and not tc.get("fixed_epochs") and bad >= tc.patience:
            break
    if best["state"] is not None:
        scorer.load_lora_state(best["state"][0])
        head.load_state_dict(best["state"][1])
    out_dir.mkdir(parents=True, exist_ok=True)
    scorer.model.save_pretrained(out_dir / "adapter")
    torch.save(head.state_dict(), out_dir / "adapter" / "total_head.pt")
    summary = {"best_epoch": best["epoch"], "best_val_mae": best["mae"], "history": history}
    json.dump(summary, open(out_dir / "history.json", "w"), indent=1)
    return {"summary": summary, "head": head}


def run_fold_total(cfg: Cfg, f: int, train_sids, val_sids, eval_sids: dict, retrieval, labels,
                   stage1_dir: Path, device: str) -> None:
    set_seed(cfg.experiment.seed + f)
    scorer = ItemScorer(cfg, device, with_lora=True)
    tr = Stage1Sessions(cfg, train_sids, retrieval, labels, train=True, seed=cfg.experiment.seed + f)
    va = Stage1Sessions(cfg, val_sids, retrieval, labels, train=False) if len(val_sids) else None
    fdir = stage1_dir / f"fold{f}"
    head = train_total(cfg, scorer, tr, va, fdir)["head"]
    bs = cfg.stage1.train.eval_batch_sessions
    res = {}
    if va is not None:
        res["val"] = (val_sids, predict_totals(scorer, head, va, bs))
    for split, sids in eval_sids.items():
        res[split] = (sids, predict_totals(scorer, head, Stage1Sessions(cfg, sids, retrieval, None), bs))
    np.savez(fdir / "probs.npz", **{f"{k}_sids": np.array(v[0]) for k, v in res.items()},
             **{f"{k}_total": v[1] for k, v in res.items()})
    del scorer
    torch.cuda.empty_cache()


def load_head(path: Path, hidden: int, device: str) -> TotalHead:
    head = TotalHead(hidden, 6.6)
    head.load_state_dict(torch.load(path, map_location="cpu"))
    return head.to(device)
