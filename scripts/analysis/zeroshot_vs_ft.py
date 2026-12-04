"""零样本（不微调）vs LoRA 微调（5 折 OOF，2 seeds 平均），219 人，同一批人逐人配对。

输入：logs/cv/zeroshot_<TAG>_preds.npz（cv_bench.py zeroshot --tag ...）+ logs/cv/runs/<key>_f*_s*.npz
输出：打印 markdown 表格（原始指标 / 交叉拟合线性校准后的指标 / 配对 bootstrap 的提升）

  python scripts/analysis/zeroshot_vs_ft.py > /tmp/table.md
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/evaluation"), str(ROOT)]
import cv_bench as C  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.evaluation.metrics import ccc  # noqa: E402

KEYS = ["ALLQA_v1_base", "ALLQA_v2_base", "OFF_v1_base", "OFF_v2_base", "R_v1_base", "R_v2_base"]
NB = 2000


def met(y, p):
    return {"r": np.corrcoef(y, p)[0, 1], "ccc": ccc(y, p), "rmse": np.sqrt(((y - p) ** 2).mean()),
            "mae": np.abs(y - p).mean()}


def linear_crossfit(y, p, fold):
    """每折用其余 4 折拟合 y ~ a + b*p（最小二乘），用来去掉零样本的系统性高估，公平比较。"""
    out = np.zeros_like(p)
    for f in np.unique(fold):
        m = fold == f
        b, a = np.polyfit(p[~m], y[~m], 1)
        out[m] = a + b * p[m]
    return np.clip(out, 0, 24)


def main():
    cfg = C.make_cfg(Path("/tmp/cv_cfg"), "OFF_v1_base")
    lab, folds = C.pool_and_folds(cfg)
    L = lab.set_index("sid")
    zs = {}
    for f in (ROOT / "logs/cv").glob("zeroshot_*_preds.npz"):
        d = np.load(f)
        for k in d.files:
            if k != "sids" and "__" not in k:
                zs[k] = dict(zip(d["sids"].tolist(), d[k]))
    rng = np.random.default_rng(0)
    rows = []
    for key in KEYS:
        P = C.load_key(key, [0, 1])
        if P is None or key not in zs:
            print(f"<!-- skip {key}: ft {P is not None}, zs {key in zs} -->")
            continue
        o = np.argsort(P["sids"])
        sids, ft, fold = P["sids"][o], P["yhat"][o], P["fold"][o]
        z = np.array([zs[key][s] for s in sids])
        y = L.loc[sids, "phq_total"].to_numpy(float)
        yb = (y >= 10).astype(int)
        zc, fc = linear_crossfit(y, z, fold), linear_crossfit(y, ft, fold)              # 最小二乘：RMSE / MAE 最优
        zv, fv = C.cross_fit_calib(y, z, fold), C.cross_fit_calib(y, ft, fold)          # 方差匹配：CCC 最优（≈ r）
        B = [rng.integers(0, len(y), len(y)) for _ in range(NB)]

        def ci(fn):
            d = np.array([fn(i) for i in B])
            return d.mean(), *np.percentile(d, [2.5, 97.5])

        rows.append({
            "key": key, "n": len(y),
            "zs": met(y, z), "ft": met(y, ft), "zsc": met(y, zc), "ftc": met(y, fc), "zsv": met(y, zv), "ftv": met(y, fv),
            "zs_mean": z.mean(), "ft_mean": ft.mean(), "y_mean": y.mean(),
            "zs_auc": roc_auc_score(yb, z), "ft_auc": roc_auc_score(yb, ft),
            "d_r": ci(lambda i: np.corrcoef(y[i], ft[i])[0, 1] - np.corrcoef(y[i], z[i])[0, 1]),
            "d_ccc": ci(lambda i: ccc(y[i], ft[i]) - ccc(y[i], z[i])),
            "d_cccc": ci(lambda i: ccc(y[i], fv[i]) - ccc(y[i], zv[i])),
            "d_rmsec": ci(lambda i: np.sqrt(((y[i] - fc[i]) ** 2).mean()) - np.sqrt(((y[i] - zc[i]) ** 2).mean())),
            "d_mae": ci(lambda i: np.abs(y[i] - ft[i]).mean() - np.abs(y[i] - z[i]).mean()),
        })
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    f2 = lambda v: f"{v:.2f}"  # noqa: E731
    c = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"  # noqa: E731
    print("### 原始指标（不做任何校准）\n")
    print("| 设置 | 零样本 r | 微调 r | 零样本 CCC | 微调 CCC | 零样本 RMSE | 微调 RMSE | 零样本 MAE | 微调 MAE"
          " | 零样本 AUROC | 微调 AUROC | 零样本平均预测 | 微调平均预测 |")
    print("|---|" + "---|" * 12)
    for r in rows:
        print(f"| {r['key']} | {f3(r['zs']['r'])} | {f3(r['ft']['r'])} | {f3(r['zs']['ccc'])} | {f3(r['ft']['ccc'])}"
              f" | {f2(r['zs']['rmse'])} | {f2(r['ft']['rmse'])} | {f2(r['zs']['mae'])} | {f2(r['ft']['mae'])}"
              f" | {f3(r['zs_auc'])} | {f3(r['ft_auc'])} | {f2(r['zs_mean'])} | {f2(r['ft_mean'])} |")
    print(f"\n真实平均分 {rows[0]['y_mean']:.2f}（n = {rows[0]['n']}）。\n")
    print("### 交叉拟合校准后（每折用其余 4 折拟合；CCC 用方差匹配，RMSE / MAE 用最小二乘）\n")
    print("| 设置 | 零样本 CCC | 微调 CCC | 零样本 RMSE | 微调 RMSE | 零样本 MAE | 微调 MAE |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['key']} | {f3(r['zsv']['ccc'])} | {f3(r['ftv']['ccc'])} | {f2(r['zsc']['rmse'])}"
              f" | {f2(r['ftc']['rmse'])} | {f2(r['zsc']['mae'])} | {f2(r['ftc']['mae'])} |")
    print(f"\n### 微调带来的提升（微调 − 零样本，配对 bootstrap {NB} 次，95% 区间）\n")
    print("| 设置 | Δr | ΔCCC（原始） | ΔCCC（都校准后） | ΔMAE（原始） | ΔRMSE（都校准后） |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['key']} | {c(r['d_r'])} | {c(r['d_ccc'])} | {c(r['d_cccc'])} | {c(r['d_mae'])} | {c(r['d_rmsec'])} |")


if __name__ == "__main__":
    main()
