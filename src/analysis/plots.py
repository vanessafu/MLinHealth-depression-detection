"""统一风格的 matplotlib 图。

配色：分类色按固定顺序（train 蓝 / dev 橙 / 合并 青绿，最多 3 组同时出现）；
相关矩阵用 蓝-灰-红 发散色（中点 0 为灰）；单变量大小用单色蓝渐变。
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import BIN_EDGES, BIN_LABELS
from .stats import bland_altman, by_bin, ccc, pearson

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SPLIT_COLOR = {"train": SERIES[0], "dev": SERIES[1], "pool": SERIES[2], "test": SERIES[3]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f59a9a", "#c42f30"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "font.size": 9.5, "lines.linewidth": 2,
        "axes.prop_cycle": plt.cycler(color=SERIES),
    })


def save(fig, name: str):
    from .data import OUT

    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / f"{name}.png")


# ---------------------------------------------------------------- 分布
def hist_by_group(ax, data: dict[str, np.ndarray], bins=np.arange(-0.5, 25.5, 1), density=True, title=""):
    for i, (name, x) in enumerate(data.items()):
        ax.hist(x, bins=bins, density=density, histtype="step", lw=2, color=SPLIT_COLOR.get(name, SERIES[i]),
                label=f"{name} (n={len(x)})")
    ax.set_title(title)
    ax.legend()


def ecdf(ax, data: dict[str, np.ndarray], title="", xlabel="PHQ-8 total"):
    for i, (name, x) in enumerate(data.items()):
        xs = np.sort(x)
        ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=SPLIT_COLOR.get(name, SERIES[i]),
                label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("cumulative proportion")
    ax.set_title(title)
    ax.legend()


def severity_vlines(ax, edges=BIN_EDGES[1:-1]):
    for e in edges:
        ax.axvline(e - 0.5, color=TEXT2, lw=0.8, ls=":")


def corr_heatmap(ax, C, labels, title="", vmin=-1, vmax=1, fmt="{:.2f}"):
    C = np.asarray(C, float)
    im = ax.imshow(C, cmap=DIVERGING, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            ax.text(j, i, fmt.format(C[i, j]), ha="center", va="center", fontsize=7.5,
                    color="white" if abs(C[i, j]) > 0.65 * max(abs(vmin), abs(vmax)) else TEXT)
    ax.set_title(title)
    return im


# ---------------------------------------------------------------- 预测诊断
def _jitter(x, rng, w=0.15):
    return np.asarray(x, float) + rng.uniform(-w, w, len(x))


def scatter_true_pred(ax, y, p, title="", color=SERIES[0], lim=(-1, 25), annotate=True):
    rng = np.random.default_rng(0)
    ax.scatter(_jitter(y, rng), p, s=14, alpha=0.6, color=color, edgecolor="white", lw=0.4)
    ax.plot(lim, lim, color=TEXT2, lw=1, ls="--", label="y = x")
    b = np.polyfit(y, p, 1)
    xs = np.array(lim)
    ax.plot(xs, np.polyval(b, xs), color=SERIES[1], lw=1.5, label=f"OLS slope {b[0]:.2f}")
    # 每个真实分数的平均预测（看非线性）
    d = pd.DataFrame({"y": y, "p": p}).groupby("y").p.mean()
    ax.plot(d.index, d.values, color=TEXT, lw=1, marker="o", ms=3, label="mean pred per score")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("true PHQ-8")
    ax.set_ylabel("predicted")
    if annotate:
        ax.text(0.02, 0.98, f"r={pearson(y, p):.3f}  CCC={ccc(y, p):.3f}\nMAE={np.abs(p - y).mean():.2f}  "
                f"RMSE={np.sqrt(((p - y) ** 2).mean()):.2f}", transform=ax.transAxes, va="top", fontsize=8)
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=7)


def residual_vs_true(ax, y, p, title="", color=SERIES[0]):
    rng = np.random.default_rng(0)
    e = np.asarray(p) - np.asarray(y)
    ax.scatter(_jitter(y, rng), e, s=14, alpha=0.6, color=color, edgecolor="white", lw=0.4)
    ax.axhline(0, color=TEXT2, lw=1, ls="--")
    d = pd.DataFrame({"y": y, "e": e}).groupby("y").e.mean()
    ax.plot(d.index, d.values, color=TEXT, lw=1, marker="o", ms=3, label="mean residual per score")
    b = np.polyfit(y, e, 1)
    ax.plot([0, 24], np.polyval(b, [0, 24]), color=SERIES[1], lw=1.5, label=f"slope {b[0]:.2f}")
    severity_vlines(ax)
    ax.set_xlabel("true PHQ-8")
    ax.set_ylabel("residual (pred − true)")
    ax.set_title(title)
    ax.legend(fontsize=7)


def bland_altman_plot(ax, y, p, title="", color=SERIES[0]):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ba = bland_altman(y, p)
    m, d = (p + y) / 2, p - y
    ax.scatter(m, d, s=14, alpha=0.6, color=color, edgecolor="white", lw=0.4)
    for v, lab, ls in ((ba["bias"], f"bias {ba['bias']:+.2f}", "-"),
                       (ba["loa_low"], f"−1.96 SD {ba['loa_low']:.1f}", "--"),
                       (ba["loa_high"], f"+1.96 SD {ba['loa_high']:.1f}", "--")):
        ax.axhline(v, color=TEXT2, lw=1, ls=ls)
        ax.text(m.max(), v, " " + lab, va="bottom", ha="right", fontsize=7,
                color=TEXT2)
    xs = np.linspace(m.min(), m.max(), 2)
    ax.plot(xs, ba["prop_bias_slope"] * xs + (d.mean() - ba["prop_bias_slope"] * m.mean()), color=SERIES[1],
            lw=1.5, label=f"proportional bias slope {ba['prop_bias_slope']:.2f} (p={ba['prop_bias_p']:.1g})")
    ax.set_xlabel("mean of true and predicted")
    ax.set_ylabel("pred − true")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower left")


def bin_mae_bars(ax, y, p, title="", color=SERIES[0]):
    t = by_bin(y, p)
    x = np.arange(len(t))
    ax.bar(x, t.MAE, color=color, width=0.65)
    ax.bar(x, t.mean_error, color="none", edgecolor=TEXT, width=0.35, lw=1, label="mean error (signed)")
    ax.axhline(0, color=TEXT2, lw=0.8)
    for i, r in t.iterrows():
        ax.text(i, max(r.MAE, 0) + 0.15, f"{r.MAE:.2f}\nn={r.n}", ha="center", va="bottom", fontsize=7, color=TEXT)
    lo = min(0, np.nanmin(t.mean_error)) - 0.5
    ax.set_ylim(lo, np.nanmax(t.MAE) * 1.25 + 0.5)          # 给柱顶的数字留空间
    ax.set_xticks(x, BIN_LABELS)
    ax.set_xlabel("true PHQ-8 range")
    ax.set_ylabel("MAE (bar) / mean error (outline)")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="upper left")


def four_panel(y, p, name: str):
    """True vs Pred / Residual vs True / Bland–Altman / 分段 MAE。"""
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    scatter_true_pred(ax[0], y, p, f"{name}: true vs predicted")
    residual_vs_true(ax[1], y, p, "residual vs true")
    bland_altman_plot(ax[2], y, p, "Bland–Altman")
    bin_mae_bars(ax[3], y, p, "MAE per PHQ-8 range")
    fig.tight_layout()
    return fig
