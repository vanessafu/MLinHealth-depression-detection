"""整场访谈 + GTE-ModernBERT 注意力 LoRA（KD-Total 学生）。

  编码器   整场访谈一条序列 -> CLS 向量（768 维）；LoRA 只挂在注意力的 attn.Wqkv / attn.Wo（全部层）
  预测头   independent：768 -> 8×4 logits（和 R4 相同），期望条目分之和 = 总分
  损失     真实标签（soft 不给时）：R4 的 stage1_loss（逆平方根频数类别权重 × [CE + mu·SE] + lambda_sum·(总分误差)²/8）
           输出蒸馏（给了 soft [N, 8, 4] 时，不用 PHQ 标签）：soft_loss，parts =
             both   8 个条目上 KL(p_教师 ‖ p_学生) 的平均 + lambda_sum·(学生期望总分 − 教师期望总分)²/8
             total  只有总分项（KD-Total）
           教师 = 冻结 Qwen3-4B 整场零样本的 8×4 分布，只在训练访谈上用
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")     # ModernBERT 默认 torch.compile；NixOS 节点上 inductor 会报错

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from ..stage1.losses import class_weights, stage1_loss  # noqa: E402
from .fit import N_CLASSES, N_ITEMS  # noqa: E402

LORA_TARGETS = ["attn.Wqkv", "attn.Wo"]


class PHQHead(nn.Module):
    """768 -> 8×4 logits；偏置用训练部分各条目的类别频率初始化。"""

    def __init__(self, d: int):
        super().__init__()
        self.out = nn.Linear(d, N_ITEMS * N_CLASSES)

    def init_from_labels(self, y_items: np.ndarray) -> None:
        with torch.no_grad():
            for k in range(N_ITEMS):
                y = y_items[:, k][~np.isnan(y_items[:, k])].astype(int)
                p = np.bincount(y, minlength=N_CLASSES) + 1.0
                self.out.bias[k * N_CLASSES:(k + 1) * N_CLASSES] = torch.tensor(np.log(p / p.sum()))

    def forward(self, h: torch.Tensor) -> dict:
        logits = self.out(h.float()).view(-1, N_ITEMS, N_CLASSES)
        p = logits.softmax(-1)
        return {"logits": logits, "total": (p * torch.arange(N_CLASSES, device=h.device)).sum(-1).sum(-1)}


def soft_loss(out: dict, p_t: torch.Tensor, lambda_sum: float, parts: str = "both") -> torch.Tensor:
    """p_t [B, 8, 4]：教师条目分布。parts：both（KL + 总分项）/ total（只有总分项）。"""
    assert parts in ("both", "total"), parts
    cls = torch.arange(N_CLASSES, device=p_t.device, dtype=torch.float32)
    loss = lambda_sum * (out["total"].float() - (p_t * cls).sum(-1).sum(-1)) ** 2 / N_ITEMS
    if parts == "both":
        logp = out["logits"].float().log_softmax(-1)
        loss = loss + (p_t * (p_t.clamp_min(1e-8).log() - logp)).sum(-1).mean(-1)
    return loss.mean()


# ---------------------------------------------------------------- encoder
def load_encoder(name_or_model, lora: dict, grad_ckpt: bool, device: str):
    """返回 (encoder, LoRA 参数列表)。name_or_model 可以是模型名，也可以是现成的模块（测试用）。"""
    from peft import LoraConfig, get_peft_model

    if isinstance(name_or_model, str):
        from transformers import AutoConfig, AutoModel

        conf = AutoConfig.from_pretrained(name_or_model)
        if hasattr(conf, "reference_compile"):           # transformers 4.x 才有这个开关
            conf.reference_compile = False
        enc = AutoModel.from_pretrained(name_or_model, config=conf, attn_implementation="sdpa")
    else:
        enc = name_or_model
    for p in enc.parameters():
        p.requires_grad_(False)
    enc = get_peft_model(enc, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                         target_modules=LORA_TARGETS, bias="none"))
    names = [n for n, p in enc.named_parameters() if p.requires_grad]
    bad = [n for n in names if "lora_" not in n or ".attn." not in n]
    assert names and not bad, f"LoRA 挂到了注意力以外的地方: {bad[:5]}"
    params = [p for p in enc.parameters() if p.requires_grad]
    if grad_ckpt:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return enc.to(device), params


def cls_vector(enc, ids: torch.Tensor, device: str) -> torch.Tensor:
    """ids: [L] -> [1, d]。cuda 上用 bf16 自动混合精度。"""
    x = ids.unsqueeze(0).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        out = enc(input_ids=x, attention_mask=torch.ones_like(x))
    return out.last_hidden_state[:, 0].float()


# ---------------------------------------------------------------- training
def schedule(total_steps: int, warmup_ratio: float):
    warm = max(1, int(round(warmup_ratio * total_steps)))
    return lambda s: (s + 1) / warm if s < warm else max(0.0, (total_steps - s) / max(1, total_steps - warm))


def fit(forward, groups: list[dict], tr: np.ndarray, y_items: np.ndarray, y_total: np.ndarray, hp: dict,
        seed: int, device: str, log: list, tag: dict, soft: torch.Tensor | None = None) -> None:
    """训练循环：每步 hp["eff_batch"] 个受访者，一次前向一个（梯度累积）。soft 给了时用 soft_loss（hp["kd_parts"]）。"""
    rng = np.random.default_rng(seed)
    w = class_weights(y_items[tr], hp.get("class_weight", "inv_sqrt_freq"), hp.get("class_weight_smoothing", 1.0))
    w = w.to(device)
    yi = torch.tensor(np.nan_to_num(y_items), dtype=torch.float32)
    yt = torch.tensor(y_total, dtype=torch.float32)
    eff = hp["eff_batch"]
    steps_per_epoch = math.ceil(len(tr) / eff)
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(steps_per_epoch * hp["epochs"], hp["warmup_ratio"]))
    params = [p for g in groups for p in g["params"]]
    for ep in range(hp["epochs"]):
        losses = []
        perm = rng.permutation(tr)
        for s in range(steps_per_epoch):
            batch = perm[s * eff:(s + 1) * eff]
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for i in batch:
                b = np.array([i])
                out = forward(b)
                if soft is None:
                    loss, _ = stage1_loss(out["logits"], yi[b].to(device).long(), yt[b].to(device), w, hp["mu"],
                                          hp["lambda_sum"])
                else:
                    loss = soft_loss(out, soft[b].to(device), hp["lambda_sum"], hp.get("kd_parts", "both"))
                (loss / len(batch)).backward()
                tot += float(loss) / len(batch)
            torch.nn.utils.clip_grad_norm_(params, hp["max_grad_norm"])
            opt.step()
            sched.step()
            losses.append(tot)
        log.append({**tag, "epoch": ep + 1, "loss": float(np.mean(losses)), "steps": (ep + 1) * steps_per_epoch})


@torch.no_grad()
def predict(forward, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tot, probs = [], []
    for i in idx:
        out = forward(np.array([i]))
        tot.append(out["total"].float().cpu().numpy())
        probs.append(out["logits"].float().softmax(-1).cpu().numpy())
    return np.concatenate(tot), np.concatenate(probs)


def run_lora(model_name, ids: list[torch.Tensor], tr: np.ndarray, ev: np.ndarray, y_items, y_total, hp: dict,
             seed: int, device: str, log: list, tag: dict, soft: torch.Tensor | None = None) -> dict:
    """注意力 LoRA + 预测头，端到端训练；返回评估部分和训练部分（拟合，判断欠拟合用）的预测。"""
    torch.manual_seed(seed)
    enc, lora_params = load_encoder(model_name, hp["lora"], hp["grad_ckpt"], device)
    head = PHQHead(enc.config.hidden_size)
    head.init_from_labels(y_items[tr])
    head = head.to(device)

    def fwd(b):
        return head(torch.cat([cls_vector(enc, ids[i], device) for i in b]))

    enc.train()
    head.train()
    groups = [{"params": lora_params, "lr": hp["lr_lora"], "weight_decay": hp["weight_decay"]},
              {"params": list(head.parameters()), "lr": hp["lr_head"], "weight_decay": hp["weight_decay"]}]
    fit(fwd, groups, tr, y_items, y_total, hp, seed, device, log, tag, soft)
    enc.eval()
    head.eval()
    t_ev, p_ev = predict(fwd, ev)
    t_tr, p_tr = predict(fwd, tr)
    out = {"ev_total": t_ev, "ev_probs": p_ev, "fit_total": t_tr, "fit_probs": p_tr,
           "n_lora_params": sum(p.numel() for p in lora_params)}
    enc = None                                   # 释放显存
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out
