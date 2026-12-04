"""Stage 1 训练时的额外监督（推理时都不需要）。

1. PCL-C 辅助回归（stage1.loss.aux_pcl > 0）
   train + dev 有 17 道 PCL-C 题（0-5）和 PTSD 严重程度；与 PHQ-8 总分相关 0.85。
   取 8 条逐题提示词最后一个位置的隐藏状态求平均 -> LayerNorm -> Linear -> 18 个标准化目标，MSE。
   梯度流回 LoRA，相当于多任务学习：每个 session 多 18 个监督信号。test 没有 PCL-C 也不影响，推理时不用这个头。

2. 逐题蒸馏（stage1.loss.distill_alpha > 0）
   老师（如 gpt-oss-20b 零样本）给每个 session 每道题一个 0-3 的分布；损失加 alpha * KL(老师 || 学生)。
   老师只看提示词、不看标签，所以对学生的 OOF 评估没有泄露。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
PCL_FILE = ROOT / "data/labels/detailed_lables.csv"


def load_pcl(sids) -> np.ndarray:
    d = pd.read_csv(PCL_FILE).set_index("Participant")
    cols = [c for c in d.columns if c.startswith("PCL-C_")] + ["PTSD_severity"]
    return d.loc[list(sids), cols].to_numpy(np.float32)            # [N, 18]


class PclHead(torch.nn.Module):
    def __init__(self, hidden: int, n_out: int = 18):
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden, elementwise_affine=False)
        self.lin = torch.nn.Linear(hidden, n_out)
        torch.nn.init.zeros_(self.lin.weight)
        torch.nn.init.zeros_(self.lin.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:            # h: [B, H]（8 题隐藏状态的平均）
        return self.lin(self.norm(h.float()))


class PclAux:
    """标准化目标（用训练集的均值 / 标准差）+ 回归头。"""

    def __init__(self, train_sids, hidden: int, device):
        y = load_pcl(train_sids)
        self.mu, self.sd = y.mean(0), y.std(0) + 1e-6
        self.y = {int(s): (r - self.mu) / self.sd for s, r in zip(train_sids, y)}
        self.head = PclHead(hidden, y.shape[1]).to(device)

    def loss(self, h_items: torch.Tensor, sids) -> torch.Tensor:  # h_items: [B, 8, H]
        pred = self.head(h_items.mean(1))
        tgt = torch.tensor(np.stack([self.y[int(s)] for s in sids]), device=pred.device)
        return ((pred - tgt) ** 2).mean()


class Distill:
    def __init__(self, path: str, temperature: float = 1.0):
        z = np.load(path)
        p = z["probs"].astype(np.float64)                          # [N, 8, 4]
        if temperature != 1.0:
            p = p ** (1.0 / temperature)
        p = p / p.sum(-1, keepdims=True)
        self.p = {int(s): q.astype(np.float32) for s, q in zip(z["sids"], p)}

    def loss(self, z: torch.Tensor, sids) -> torch.Tensor:          # z: [B, 8, 4] 学生 logits
        t = torch.tensor(np.stack([self.p[int(s)] for s in sids]), device=z.device)
        logq = torch.log_softmax(z, -1)
        return (t * (torch.log(t.clamp_min(1e-8)) - logq)).sum(-1).mean()
