"""gpt-oss-20b 零样本老师：给 train+dev 219 人每道题一个 0-3 的分布，用于蒸馏（stage1.loss.distill_*）。

提示词与学生的 ALLQA_v2 相同（全部问答对 + 判分原则 + 逐题评分标准，结尾 "Score:"）。
不看标签 -> 学生的 OOF 评估没有泄露。

  --mode direct  ：跳过推理（直接进入 final 通道），读 "0".."3" 的下一个 token 概率；一次前向，几分钟到十几分钟
  --mode reason  ：先用 reasoning_effort=low 生成 analysis（最多 --max-think 个 token），再在 final 通道读分布

输出 logs/cv/teacher/gptoss_allqa_v2[_reason].npz：sids [N], probs [N,8,4]；日志里打印老师单独的 CCC / r。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
sys.path.insert(0, str(ROOT))
import cv_bench as C  # noqa: E402

MODEL = os.environ.get("GPTOSS", "/hnvme/workspace/b279bb39-mmr/models/gpt-oss-20b")
FINAL = "<|channel|>final<|message|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["direct", "reason"], default="direct")
    ap.add_argument("--max-think", type=int, default=384)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--work", default=os.environ.get("TMPDIR", "/tmp"))
    a = ap.parse_args()

    from src.evaluation.metrics import ccc
    from src.stage1.dataset import Stage1Sessions

    cfg = C.make_cfg(Path(a.work) / "teacher", "ALLQA_v2_base")
    lab, folds = C.pool_and_folds(cfg)
    pool = folds.sid.tolist()[: a.limit] if a.limit else folds.sid.tolist()
    ret = C.prepare_inputs(cfg, pool)
    ds = Stage1Sessions(cfg, pool, ret, lab, train=False)
    prompts = [ds.get(i)["prompts"] for i in range(len(ds))]          # [N][8]
    torch.cuda.empty_cache()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype="auto", device_map="cuda",
                                                 attn_implementation="eager").eval()
    digit_ids = [tok.encode(str(d), add_special_tokens=False) for d in range(4)]
    assert all(len(t) == 1 for t in digit_ids), digit_ids
    digit_ids = [t[0] for t in digit_ids]
    C.log(f"gpt-oss-20b loaded; digits {digit_ids}; {len(pool)} sessions x 8 items; mode {a.mode}")

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, reasoning_effort="low")

    @torch.no_grad()
    def digit_probs(texts):
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = model(**enc, logits_to_keep=1).logits[:, -1, :]
        return out[:, digit_ids].float().softmax(-1).cpu().numpy()

    @torch.no_grad()
    def think_then_score(texts):
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=a.max_think, do_sample=False,
                             eos_token_id=[tok.convert_tokens_to_ids("<|end|>"), tok.eos_token_id])
        new = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        finals = []
        for t, n in zip(texts, new):
            analysis = n.split("<|end|>")[0].split("<|return|>")[0]
            if FINAL in analysis:                                     # 模型已经直接进了 final：截到 final 之前
                analysis = analysis.split(FINAL)[0]
            finals.append(t + "<|channel|>analysis<|message|>" + analysis.replace("<|channel|>analysis<|message|>", "")
                          + "<|end|><|start|>assistant" + FINAL)
        return digit_probs(finals)

    flat = [chat(p) for ps in prompts for p in ps]
    probs, t0 = [], time.time()
    for i in range(0, len(flat), a.batch):
        chunk = flat[i: i + a.batch]
        probs.append(digit_probs([c + FINAL for c in chunk]) if a.mode == "direct" else think_then_score(chunk))
        if (i // a.batch) % 50 == 0:
            C.log(f"{i + len(chunk)}/{len(flat)} prompts, {(time.time() - t0) / 60:.1f} min")
    P = np.concatenate(probs).reshape(len(pool), 8, 4)

    y = lab.set_index("sid").loc[pool, "phq_total"].to_numpy(float)
    yh = (P * np.arange(4)).sum(-1).sum(-1)
    C.log(f"teacher alone: CCC {ccc(y, yh):.3f}  r {np.corrcoef(y, yh)[0, 1]:.3f}  MAE {np.abs(y - yh).mean():.2f}"
          f"  pred mean {yh.mean():.2f} sd {yh.std():.2f} (y {y.mean():.2f} / {y.std():.2f})")
    out = ROOT / "logs/cv/teacher" / f"gptoss_allqa_v2{'' if a.mode == 'direct' else '_reason'}{'_lim' if a.limit else ''}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, sids=np.array(pool), probs=P.astype(np.float32), mode=a.mode)
    C.log("->", out, f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
