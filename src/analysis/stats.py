"""指标、bootstrap、组间比较、量表信度。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as ss

from .data import BIN_EDGES, BIN_LABELS


# ====================================================================== 回归指标
def ccc(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 2:
        return np.nan
    cov = ((y - y.mean()) * (p - p.mean())).mean()
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2 + 1e-12))


def pearson(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 3 or y.std() == 0 or p.std() == 0:
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])


def reg_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"n": len(y), "true_mean": y.mean(), "pred_mean": p.mean(), "mean_error": e.mean(),
            "true_sd": y.std(ddof=1) if len(y) > 1 else np.nan, "pred_sd": p.std(ddof=1) if len(y) > 1 else np.nan,
            "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "r": pearson(y, p), "CCC": ccc(y, p)}


def bootstrap_ci(y, p, fn=ccc, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    v = np.array([fn(y[i], p[i]) for i in idx])
    return tuple(np.nanpercentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def by_bin(y, p, edges=BIN_EDGES, labels=BIN_LABELS) -> pd.DataFrame:
    """每个真实 PHQ 区间：n, True PHQ-8 均值, Mean prediction, Mean error（预测-真实）, MAE, RMSE。"""
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = pd.cut(y, edges, right=False, labels=labels)
    rows = []
    for lab in labels:
        m = np.asarray(b == lab)
        e = p[m] - y[m]
        rows.append({"bin": lab, "n": int(m.sum()), "true_mean": y[m].mean() if m.any() else np.nan,
                     "pred_mean": p[m].mean() if m.any() else np.nan, "mean_error": e.mean() if m.any() else np.nan,
                     "MAE": np.abs(e).mean() if m.any() else np.nan,
                     "RMSE": np.sqrt((e ** 2).mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def per_score(y, p) -> pd.DataFrame:
    """每个真实总分：n, 平均预测, 平均误差, MAE。"""
    d = pd.DataFrame({"y": y, "p": p})
    d["e"] = d.p - d.y
    g = d.groupby("y")
    return pd.DataFrame({"n": g.size(), "pred_mean": g.p.mean(), "mean_error": g.e.mean(),
                         "MAE": g.e.apply(lambda e: e.abs().mean())}).reset_index()


def rmse_influence(y, p, k: int = 10) -> pd.DataFrame:
    """去掉误差最大的前 j 个人后 RMSE / MAE / CCC 的变化（少数极端样本对整体的影响）。"""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(-np.abs(p - y))
    rows = []
    for j in range(k + 1):
        keep = np.ones(len(y), bool)
        keep[order[:j]] = False
        e = p[keep] - y[keep]
        rows.append({"removed_top_j": j, "RMSE": np.sqrt((e ** 2).mean()), "MAE": np.abs(e).mean(),
                     "CCC": ccc(y[keep], p[keep]), "share_of_SSE_removed": 1 - (e ** 2).sum() / ((p - y) ** 2).sum()})
    return pd.DataFrame(rows)


def bland_altman(y, p) -> dict:
    """均值差（bias）、95% 一致性界限、以及差值对均值的回归斜率（比例偏差）。"""
    y, p = np.asarray(y, float), np.asarray(p, float)
    d, m = p - y, (p + y) / 2
    sd = d.std(ddof=1)
    slope, icpt, r, pv, _ = ss.linregress(m, d)
    return {"bias": d.mean(), "loa_low": d.mean() - 1.96 * sd, "loa_high": d.mean() + 1.96 * sd,
            "prop_bias_slope": slope, "prop_bias_p": pv}


# ====================================================================== 分布描述
def describe(x) -> dict:
    x = pd.Series(x, dtype=float).dropna()
    q1, q3 = x.quantile([0.25, 0.75])
    return {"n": len(x), "mean": x.mean(), "median": x.median(), "std": x.std(ddof=1), "min": x.min(),
            "max": x.max(), "Q1": q1, "Q3": q3, "IQR": q3 - q1,
            "skewness": ss.skew(x, bias=False), "kurtosis(excess)": ss.kurtosis(x, bias=False)}


def bin_table(y, edges=BIN_EDGES, labels=BIN_LABELS) -> pd.DataFrame:
    b = pd.cut(np.asarray(y, float), edges, right=False, labels=labels)
    c = pd.Series(b).value_counts().reindex(labels).fillna(0).astype(int)
    return pd.DataFrame({"n": c, "proportion": c / c.sum()})


def density_gap_test(y, lo: int = 8, hi: int = 11, degree: int = 3, max_score: int = 24) -> pd.DataFrame:
    """检查 [lo, hi] 附近是否存在 "断层"（类似 McCrary 密度检验的简化版）。

    在窗口之外的分数上拟合 log(期望人数) = 多项式(score)（Poisson 回归），外推到窗口内，
    用 Poisson 分布给出每个分数观测人数的双侧 p 值。观测显著低于平滑期望 = 断层 / 空洞。
    """
    from scipy.optimize import minimize

    s = np.arange(max_score + 1)
    cnt = np.bincount(np.asarray(y, int), minlength=max_score + 1)[: max_score + 1]
    out_win = (s < lo) | (s > hi)
    X = np.vander((s - s.mean()) / s.std(), degree + 1)

    def nll(b):
        eta = X[out_win] @ b
        return (np.exp(eta) - cnt[out_win] * eta).sum()

    b = minimize(nll, np.zeros(degree + 1), method="BFGS").x
    mu = np.exp(X @ b)
    p = [2 * min(ss.poisson.cdf(c, m), ss.poisson.sf(c - 1, m), 0.5) for c, m in zip(cnt, mu)]
    df = pd.DataFrame({"score": s, "observed": cnt, "expected_smooth": mu, "obs/exp": cnt / mu, "p_two_sided": p,
                       "in_window": ~out_win})
    return df


# ====================================================================== 组间比较
def smd(a, b) -> float:
    """标准化均值差（Cohen's d，合并 SD）。|SMD| > 0.1 常被视为不平衡，> 0.2 为小效应。"""
    a, b = pd.Series(a, dtype=float).dropna(), pd.Series(b, dtype=float).dropna()
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(pd.Series(a).dropna(), float), np.asarray(pd.Series(b).dropna(), float)
    gt = (a[:, None] > b[None, :]).mean()
    lt = (a[:, None] < b[None, :]).mean()
    return float(gt - lt)


def compare_continuous(df: pd.DataFrame, col: str, group: str = "split", a="train", b="dev") -> dict:
    x, y = df.loc[df[group] == a, col].dropna(), df.loc[df[group] == b, col].dropna()
    mw = ss.mannwhitneyu(x, y, alternative="two-sided") if len(x) and len(y) else None
    ks = ss.ks_2samp(x, y) if len(x) and len(y) else None
    return {"variable": col, f"{a}_n": len(x), f"{a}_mean": x.mean(), f"{a}_sd": x.std(), f"{a}_median": x.median(),
            f"{b}_n": len(y), f"{b}_mean": y.mean(), f"{b}_sd": y.std(), f"{b}_median": y.median(),
            "SMD": smd(x, y), "cliffs_delta": cliffs_delta(x, y),
            "MWU_p": mw.pvalue if mw else np.nan, "KS_D": ks.statistic if ks else np.nan,
            "KS_p": ks.pvalue if ks else np.nan}


def compare_categorical(df: pd.DataFrame, col: str, group: str = "split") -> dict:
    tab = pd.crosstab(df[col], df[group])
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return {"variable": col, "table": tab, "test": "n/a", "p": np.nan}
    exp = ss.contingency.expected_freq(tab.to_numpy())
    if tab.shape == (2, 2) and (exp < 5).any():
        p, test = ss.fisher_exact(tab.to_numpy())[1], "Fisher exact"
    else:
        chi2, p, dof, _ = ss.chi2_contingency(tab)
        test = f"chi2 (dof={dof})" + ("  [expected<5 in some cells]" if (exp < 5).any() else "")
    n = tab.to_numpy().sum()
    cv = np.sqrt(ss.chi2_contingency(tab, correction=False)[0] / (n * (min(tab.shape) - 1)))
    return {"variable": col, "table": tab, "prop": tab / tab.sum(0), "test": test, "p": p, "cramers_v": cv}


def kruskal_by(df: pd.DataFrame, col: str, group: str = "fold") -> dict:
    g = [v.dropna().to_numpy() for _, v in df.groupby(group)[col]]
    h, p = ss.kruskal(*g)
    return {"variable": col, "H": h, "p": p}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def spearman_ci(x, y, n_boot: int = 2000, seed: int = 0) -> dict:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    rho, p = ss.spearmanr(d.x, d.y)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(d), len(d))
        bs.append(ss.spearmanr(d.x.iloc[i], d.y.iloc[i])[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return {"rho": rho, "p": p, "ci_low": lo, "ci_high": hi, "n": len(d)}


def partial_spearman(x, y, covars: pd.DataFrame) -> tuple[float, float]:
    """秩变换后对协变量做线性回归取残差，再求残差的 Pearson（偏 Spearman）。"""
    cv = covars.reset_index(drop=True)
    cv.columns = [f"_c{i}" for i in range(cv.shape[1])]
    d = pd.concat([pd.Series(np.asarray(x, float), name="_x"), pd.Series(np.asarray(y, float), name="_y"), cv],
                  axis=1).dropna()
    R = d.rank()
    Z = np.column_stack([np.ones(len(R)), R[cv.columns].to_numpy()])

    def res(v):
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

    r, p = ss.pearsonr(res(R["_x"].to_numpy()), res(R["_y"].to_numpy()))
    return float(r), float(p)


def partial_corr(x, y, z) -> float:
    """x 与 y 在控制 z（一列或多列）后的偏相关（线性残差法）。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.column_stack([np.ones(len(x)), np.asarray(z, float).reshape(len(x), -1)])

    def res(v):
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

    return pearson(res(x), res(y))


# ====================================================================== 量表结构
def cronbach_alpha(X) -> float:
    X = np.asarray(X, float)
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(0, ddof=1).sum() / X.sum(1).var(ddof=1)))


def item_total(X: pd.DataFrame) -> pd.DataFrame:
    """每题与总分的相关（含自身）、校正后的题总相关（与其余 7 题之和）、删除该题后的 alpha。"""
    tot = X.sum(1)
    rows = []
    for c in X.columns:
        rest = tot - X[c]
        rows.append({"item": c, "r_item_total": pearson(X[c], tot), "r_item_rest(corrected)": pearson(X[c], rest),
                     "spearman_item_rest": ss.spearmanr(X[c], rest)[0],
                     "alpha_if_deleted": cronbach_alpha(X.drop(columns=c))})
    return pd.DataFrame(rows)


def mean_offdiag(C) -> float:
    C = np.asarray(C, float)
    return float(C[~np.eye(len(C), dtype=bool)].mean())


def first_pc_share(X) -> float:
    """相关矩阵最大特征值 / 题数：第一主成分解释的方差比例（越接近 1 越 "只有一个维度"）。"""
    ev = np.linalg.eigvalsh(np.corrcoef(np.asarray(X, float), rowvar=False))
    return float(ev[-1] / ev.sum())
