"""在缓存嵌入上训练和评估。

评估协议：
  official  官方 5 折（data/splits/folds.csv）：train 出 OOF，dev / test = 5 个折模型的平均（和 Stage 1 / R4 相同口径）
  pooled    train + dev 合并（约 219 人），按 PHQ 分箱分层、重复 R 次的 K 折。用于架构筛选和组件消融；
            所有配置共用同一套划分和种子（只取决于重复号、折号和标签）。test 不进 pooled。
            注意：在 pooled 上比较很多配置后挑最好的，那份 pooled 结果对选出的配置是乐观的；
            最终性能用 official dev / test（和以后的嵌套 CV）报告。

scale 校准（以及 posthoc 头的条目映射）只用训练部分拟合：每个外层折在训练部分内再做 inner_k 折，得到内层 OOF
总分，在它上面拟合，再用到外层验证 / dev / test 的预测上。外层验证集的标签不参与任何拟合。
（内层模型只见过 2/3 的训练部分，预测比全量模型更挤，scale 系数会略偏大；各配置同样处理，比较是公平的。）

Predictor 的 kind：tfidf（整场 TF-IDF + RidgeCV）、ridge（标准化 + RidgeCV，窄 α 网格）、
ridgew（标准化 + RidgeCV，宽 α 网格 RIDGE_WIDE）。子类可以重写 _base 换成别的基模型（如 topics.TopicTfidf）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from ..evaluation.metrics import ccc, mae, rmse, safe_auc
from ..stage1.calibrate import apply as cal_apply
from ..stage1.calibrate import fit as cal_fit

BIN_EDGES = [0, 5, 10, 15, 20, 25]
N_ITEMS, N_CLASSES = 8, 4
RIDGE_WIDE = np.logspace(-1, 7, 33)


# ---------------------------------------------------------------- linear baselines
def ridge_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 25)))
    return m.fit(x_tr, y_tr).predict(x_ev)


def tfidf_predict(t_tr: list[str], y_tr: np.ndarray, t_ev: list[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline

    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      RidgeCV(alphas=np.logspace(-2, 3, 21)))
    return m.fit(t_tr, y_tr).predict(t_ev)


def ridge_wide(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_WIDE)).fit(x_tr, y_tr).predict(x_ev)


def mean_units(obj: dict, sids) -> np.ndarray:
    """缓存嵌入 {"sids", "emb": [每个 session 一个 [U_i, D]]} -> 按 sids 顺序的单元均值 [N, D]（没有单元的 session 为 0）。"""
    pos = {int(s): i for i, s in enumerate(obj["sids"])}
    out = []
    for s in sids:
        e = np.asarray(obj["emb"][pos[int(s)]], dtype=np.float32)
        out.append(e.mean(0) if e.size else None)
    d = next(len(v) for v in out if v is not None)
    return np.stack([np.zeros(d, np.float32) if v is None else v for v in out])


def tfidf_matrices(t_tr: list[str], t_ev: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """和 tfidf_predict 同样的向量化设置（只在训练部分拟合词表），返回稠密矩阵。"""
    from sklearn.feature_extraction.text import TfidfVectorizer

    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return v.fit_transform(t_tr).toarray().astype(np.float32), v.transform(t_ev).toarray().astype(np.float32)


# ---------------------------------------------------------------- predictor
def phq_bins(y) -> np.ndarray:
    return np.digitize(np.asarray(y, float), BIN_EDGES[1:-1])


def _kfold(idx: np.ndarray, y: np.ndarray, k: int, seed: int):
    """训练部分内的折（按 PHQ 分箱分层；分不了层时退回普通 K 折）。"""
    import warnings

    bins = phq_bins(y[idx])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)          # 某些分箱人数少于折数时 sklearn 会警告
        try:
            return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(idx, bins))
        except ValueError:
            return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(idx))


class Predictor:
    """fit_predict(训练位置, 评估位置) -> dict(total, total_scale, probs)。位置是全体 session 数组的下标。
    scale 校准只在训练部分的内层 OOF（inner_k 折）上拟合。其余关键字（旧接口的 es / pool / head / hp）忽略。"""

    def __init__(self, kind: str, y_total, y_items, texts: list[str] | None = None, feats: np.ndarray | None = None,
                 seeds=(0, 1, 2), inner_k: int = 3, **_):
        self.kind, self.texts, self.feats = kind, texts, feats
        self.y_total, self.y_items = np.asarray(y_total, float), np.asarray(y_items, float)
        self.seeds, self.inner_k = list(seeds), inner_k

    def _base(self, tr: np.ndarray, ev: np.ndarray, seeds: list[int], salt: int, record: bool = False) -> dict:
        if self.kind == "tfidf":
            t = tfidf_predict([self.texts[i] for i in tr], self.y_total[tr], [self.texts[i] for i in ev])
        elif self.kind == "ridge":
            t = ridge_predict(self.feats[tr], self.y_total[tr], self.feats[ev])
        elif self.kind == "ridgew":
            t = ridge_wide(self.feats[tr], self.y_total[tr], self.feats[ev])
        else:
            raise ValueError(self.kind)
        return {"total": t, "probs": None}

    def fit_predict(self, tr: np.ndarray, ev: np.ndarray, salt: int = 0) -> dict:
        out = self._base(tr, ev, self.seeds, salt, record=True)
        inner = np.zeros(len(tr))
        for j, (a, b) in enumerate(_kfold(tr, self.y_total, self.inner_k, seed=salt)):
            inner[b] = self._base(tr[a], tr[b], self.seeds[:1], 7919 * (salt + 1) + j)["total"]
        out["total_scale"] = cal_apply(out["total"], cal_fit(inner, self.y_total[tr], "scale"))
        return out


class Stack:
    """预测层融合：y ≈ c + Σ w_j p_j（w_j ≥ 0）。权重只在训练部分的内层 OOF 预测上拟合（内层交叉拟合），
    外层评估用各基模型在整个训练部分上的预测。scale 校准拟合在内层融合预测上（权重也是在它上面拟合的，
    所以校准略偏乐观；只有 1 + 基模型数个参数，影响很小）。接口和 Predictor 相同。"""

    def __init__(self, bases: list[Predictor], y_total, inner_k: int = 3):
        self.bases, self.y_total, self.inner_k = bases, np.asarray(y_total, float), inner_k
        self.y_items = bases[0].y_items
        self.weights: list[np.ndarray] = []

    def fit_predict(self, tr: np.ndarray, ev: np.ndarray, salt: int = 0) -> dict:
        from sklearn.linear_model import LinearRegression

        p_ev = np.stack([b._base(tr, ev, b.seeds, salt, record=True)["total"] for b in self.bases], 1)
        inner = np.zeros((len(tr), len(self.bases)))
        for j, (a, b) in enumerate(_kfold(tr, self.y_total, self.inner_k, seed=salt)):
            for m, base in enumerate(self.bases):
                inner[b, m] = base._base(tr[a], tr[b], base.seeds[:1], 7919 * (salt + 1) + j)["total"]
        lr = LinearRegression(positive=True).fit(inner, self.y_total[tr])
        self.weights.append(np.r_[lr.intercept_, lr.coef_])
        total = lr.predict(p_ev)
        return {"total": total, "probs": None,
                "total_scale": cal_apply(total, cal_fit(lr.predict(inner), self.y_total[tr], "scale"))}


# ---------------------------------------------------------------- protocols
def _rows(sids, y, o: dict, sl: slice, **meta) -> pd.DataFrame:
    df = pd.DataFrame({"sid": sids, "y": y, "yhat": o["total"][sl], "yhat_scale": o["total_scale"][sl], **meta})
    if o.get("probs") is not None:
        exp = (o["probs"][sl] * np.arange(N_CLASSES)).sum(-1)
        for k in range(N_ITEMS):
            df[f"item{k + 1}_hat"] = exp[:, k]
    return df


def run_official(pred: Predictor, all_sids: np.ndarray, split: np.ndarray, fold: np.ndarray,
                 eval_splits=("dev",)) -> pd.DataFrame:
    """fold: 训练集 session 的折号（其他 split 为 -1）。返回 train OOF + 各评估 split（折模型平均）。"""
    trn = np.where(split == "train")[0]
    ev_idx = {s: np.where(split == s)[0] for s in eval_splits}
    out, acc = [], {s: [] for s in eval_splits}
    for f in sorted(set(fold[trn])):
        tr, va = trn[fold[trn] != f], trn[fold[trn] == f]
        ev = np.concatenate([va] + [ev_idx[s] for s in eval_splits])
        o = pred.fit_predict(tr, ev, salt=f)
        out.append(_rows(all_sids[va], pred.y_total[va], o, slice(0, len(va)), split="train", fold=f))
        off = len(va)
        for s in eval_splits:
            n = len(ev_idx[s])
            acc[s].append({k: (None if v is None else v[off:off + n]) for k, v in o.items()})
            off += n
    for s in eval_splits:
        avg = {k: (None if acc[s][0][k] is None else np.mean([a[k] for a in acc[s]], 0)) for k in acc[s][0]}
        idx = ev_idx[s]
        out.append(_rows(all_sids[idx], pred.y_total[idx], avg, slice(None), split=s, fold=-1))
    return pd.concat(out, ignore_index=True)


def run_pooled(pred: Predictor, pool_idx: np.ndarray, all_sids: np.ndarray, repeats: int = 5, k: int = 5
               ) -> pd.DataFrame:
    y = pred.y_total
    out = []
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=1000 + r)
        for f, (a, b) in enumerate(skf.split(pool_idx, phq_bins(y[pool_idx]))):
            tr, va = pool_idx[a], pool_idx[b]
            o = pred.fit_predict(tr, va, salt=100 * r + f)
            out.append(_rows(all_sids[va], y[va], o, slice(None), repeat=r, fold=f, n_train=len(tr)))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- metrics
def total_metrics(y, yhat, y_items: np.ndarray | None = None, item_hat: np.ndarray | None = None) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = {"ccc": ccc(y, yhat), "mae": mae(y, yhat), "rmse": rmse(y, yhat),
         "r": float(np.corrcoef(y, yhat)[0, 1]) if np.std(yhat) > 0 else float("nan"),
         "slope": float(np.polyfit(y, yhat, 1)[0]), "sd_ratio": float(np.std(yhat) / np.std(y)),
         "auroc": safe_auc((y >= 10).astype(int), yhat)[0]}
    b = phq_bins(y)
    for i, (lo, hi) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
        sel = b == i
        m[f"err_{lo}-{hi - 1}"] = float((yhat[sel] - y[sel]).mean()) if sel.any() else float("nan")
    if item_hat is not None and y_items is not None and not np.isnan(item_hat).all():
        ok = ~np.isnan(y_items)
        m["item_mae"] = float(np.abs(item_hat - y_items)[ok].mean())
        c = np.corrcoef(item_hat.T)
        m["item_pred_intercorr"] = float(np.nanmean(c[np.triu_indices(N_ITEMS, 1)]))
    return m


def _ccc_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """y [B, N]，p [B, N] -> 每行的 CCC [B]。"""
    my, mp = y.mean(1, keepdims=True), p.mean(1, keepdims=True)
    cov = ((y - my) * (p - mp)).mean(1)
    return 2 * cov / (y.var(1) + p.var(1) + (my - mp).squeeze(1) ** 2 + 1e-12)


def paired_bootstrap(y, a, b, n: int = 2000, seed: int = 0) -> dict:
    """受访者级配对 bootstrap。a、b 为 [N]（单次预测）或 [R, N]（重复 CV：每个受访者的 R 次 OOF 预测）。

    统计量 = 各次重复 CCC 的平均（不是先把重复平均成一个预测）。每次重抽受访者时保留其全部重复预测，
    所以 CI 反映的是给定这些 OOF 预测时的受访者抽样不确定性（不含重新训练带来的那部分）。
    """
    y = np.asarray(y, float)
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    rng = np.random.default_rng(seed)

    def stat(j):
        yy = np.broadcast_to(y[j], (a.shape[0], len(j)))
        return _ccc_rows(yy, a[:, j]).mean() - _ccc_rows(np.broadcast_to(y[j], (b.shape[0], len(j))), b[:, j]).mean()

    full = np.arange(len(y))
    d = np.array([stat(rng.integers(0, len(y), len(y))) for _ in range(n)])
    per_rep = _ccc_rows(np.broadcast_to(y, a.shape), a) - _ccc_rows(np.broadcast_to(y, b.shape), b) \
        if a.shape == b.shape else np.array([np.nan])
    return {"delta": float(stat(full)), "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)),
            "p_le0": float((d <= 0).mean()), "delta_repeat_sd": float(np.std(per_rep, ddof=1)) if len(per_rep) > 1
            else float("nan")}

