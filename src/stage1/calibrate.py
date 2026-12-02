"""Stage 1 总分的事后校准：模型排序大致对、但预测挤在中间（试跑里预测 sd ~2.4，真实 ~4.8），
用训练集 OOF 拟合一个线性映射把尺度拉开。

  linear  最小二乘 y = a * yhat + b（折中：CCC 提一点，MAE 基本不变）
  scale   匹配均值和标准差：a = sd(y) / sd(yhat)（直接对准 CCC，MAE / RMSE 会变差）

不偷看标签：训练集每个 session 的校准参数只用其他折的 OOF 拟合（cross-fit）；
dev / test 用全部训练集 OOF 拟合。结果截断到 [0, 24]。
"""
from __future__ import annotations

import numpy as np

METHODS = ("linear", "scale")
PHQ_MAX = 24.0


def fit(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if method == "linear":
        a, b = np.polyfit(x, y, 1)
    elif method == "scale":
        a = y.std() / max(x.std(), 1e-6)
        b = y.mean() - a * x.mean()
    else:
        raise ValueError(f"unknown calibration method {method}")
    return float(a), float(b)


def apply(x: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    return np.clip(ab[0] * np.asarray(x, float) + ab[1], 0.0, PHQ_MAX)


def calibrate_totals(train_x: np.ndarray, train_y: np.ndarray, train_fold: np.ndarray,
                     other_x: dict[str, np.ndarray], method: str) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """返回 (训练集 cross-fit 校准值, {split: 校准值}, 参数)。"""
    out = np.zeros(len(train_x))
    per_fold = {}
    for f in np.unique(train_fold):
        m = train_fold == f
        ab = fit(train_x[~m], train_y[~m], method)
        out[m] = apply(train_x[m], ab)
        per_fold[int(f)] = ab
    ab_all = fit(train_x, train_y, method)
    return out, {s: apply(x, ab_all) for s, x in other_x.items()}, {"all": ab_all, "per_fold": per_fold}
