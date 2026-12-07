"""诊断 A1：教师上下文里和 PHQ 有关的信息有多强、有几维（只用 CPU 和已缓存的特征，不训练任何编码器）。
另外提供各脚本共用的 load_data。

  python scripts/light/ctx_task.py --config config/light/base.yaml --name ctx_task_t

A1 教师侧（冻结 Qwen3-4B，data/features/light/qwen4b-ctx；L24 事先定为主层，L18 / L30 作敏感性）
  访谈向量 = 单元向量均值：local = mean(h_local)，whole = mean(h_whole)，delta = whole − local
  T/<L>/local、T/<L>/delta、T/<L>/local+delta（拼接）、T/<L>/whole：标准化 + 岭回归
  任务方向投影 P/<L>/<dir>/{local, local+d, whole}：
    在训练部分访谈的 whole 均值上拟合任务方向 W（同一个标准化同时作用于 whole 和 local，
    所以 d = W^T(whole) − W^T(local) = W^T delta）：
      tot    岭回归 -> PHQ 总分的系数（1 维）
      items  多输出岭回归 -> 8 个条目的系数（8 维）
    训练访谈的投影特征用训练部分内的 5 折交叉拟合（每场访谈的 W 来自没见过它的折），
    评估访谈用整个训练部分拟合的 W；第二级是标准化 + 岭回归
  偏相关 ρ(y, ŷ_a | ŷ_b)（官方 219，被试 bootstrap 4000 次）：delta | local、whole | local、
    local+delta | local、P/<dir>/local+d | P/<dir>/local
  分组：采集方式（AI / WoZ）和 PHQ 分档的 MAE、CCC；分组内配对 bootstrap
产物：outputs/light/<name>/ summary.csv、preds.csv、bootstrap.csv、partial.csv、groups.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.config import base_argparser, config_from_args, exp_dir, resolve, save_config  # noqa: E402
from src.labels import ITEM_COLS, load_labels  # noqa: E402
from src.light.fit import RIDGE_WIDE, Predictor, _kfold, paired_bootstrap, ridge_wide, run_official, run_pooled  # noqa: E402
from src.splits import load_folds  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e123 import boot_official, boot_pooled, ccc, summarize_official, summarize_pooled  # noqa: E402

T_LAYERS = [6, 12, 18, 24, 30, 36]                 # qwen4b-ctx 缓存里的层
DIRS = ("tot", "items")


# ---------------------------------------------------------------- task directions
def fit_dirs(xw: np.ndarray, y_tot: np.ndarray, y_items: np.ndarray, kind: str):
    """在访谈级 whole 均值上拟合任务方向。返回 proj(x) -> [n, k]（同一个标准化，供 whole 和 local 共用）。"""
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(xw)
    z = sc.transform(xw)
    if kind == "tot":
        W = RidgeCV(alphas=RIDGE_WIDE).fit(z, y_tot).coef_[:, None]
    else:
        W = RidgeCV(alphas=RIDGE_WIDE, alpha_per_target=False).fit(z, y_items).coef_.T
    W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
    return lambda x: sc.transform(x) @ W


class DirProj(Predictor):
    """任务方向投影特征 + 岭回归。feat：local（W^T local）、local+d（[W^T local, W^T delta]）、whole（W^T whole）。"""

    def __init__(self, xl, xw, kind, feat, y_total, y_items, seeds, inner_k):
        super().__init__("dirproj", y_total, y_items, seeds=seeds, inner_k=inner_k)
        self.xl, self.xw, self.kind, self.feat = xl, xw, kind, feat

    def _feats(self, fit_idx, idx):
        p = fit_dirs(self.xw[fit_idx], self.y_total[fit_idx], self.y_items[fit_idx], self.kind)
        pl, pw = p(self.xl[idx]), p(self.xw[idx])
        return {"local": pl, "local+d": np.hstack([pl, pw - pl]), "whole": pw}[self.feat]

    def _base(self, tr, ev, seeds, salt, record=False):
        f_tr = None
        for a, b in _kfold(tr, self.y_total, 5, seed=salt + 31):          # 训练访谈：交叉拟合的方向
            fb = self._feats(tr[a], tr[b])
            if f_tr is None:
                f_tr = np.zeros((len(tr), fb.shape[1]))
            f_tr[b] = fb
        f_ev = self._feats(tr, ev)
        return {"total": ridge_wide(f_tr, self.y_total[tr], f_ev), "probs": None}


def partial(y, a, b) -> float:
    ry = y - np.polyval(np.polyfit(b, y, 1), b)
    ra = a - np.polyval(np.polyfit(b, a, 1), b)
    return float(np.corrcoef(ry, ra)[0, 1])


def partial_boot(y, a, b, n=4000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    est = partial(y, a, b)
    bs = []
    for _ in range(n):
        j = rng.integers(0, len(y), len(y))
        bs.append(partial(y[j], a[j], b[j]))
    bs = np.array(bs)
    return {"partial": est, "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
            "p_gt0": float((bs > 0).mean())}


def load_data(cfg):
    fdir = resolve(cfg.paths.features) / "light"
    lab = load_labels(cfg)
    have = {int(p.stem) for p in (fdir / "qwen4b-ctx").glob("*.pt")}
    ok = lab[lab.sid.isin(have) & lab.phq_total.notna()].reset_index(drop=True)
    folds = load_folds(cfg).set_index("sid")["fold"]
    fold = np.array([int(folds.get(s, -1)) for s in ok.sid])
    return fdir, ok, fold


# ---------------------------------------------------------------- A1
def teacher(cfg, args, out_dir):
    """A1：教师局部 / 整场 / 上下文增量表征和任务方向投影。"""
    fdir, ok, fold = load_data(cfg)
    sids, split = ok.sid.to_numpy(), ok.split.to_numpy()
    y, y_items = ok.phq_total.to_numpy(float), ok[ITEM_COLS].to_numpy(float)
    pool_idx = np.where(np.isin(split, ["train", "dev"]))[0]
    seeds, k_in = list(cfg.light.seeds), cfg.light.inner_k

    M: dict[str, list] = {}
    for s in sids:
        d = torch.load(fdir / "qwen4b-ctx" / f"{s}.pt", weights_only=False)
        for L in args.t_layers:
            li = T_LAYERS.index(L)
            M.setdefault(f"{L}/local", []).append(d["unit/local"][li].float().mean(0).numpy())
            M.setdefault(f"{L}/whole", []).append(d["unit/whole"][li].float().mean(0).numpy())
    M = {k: np.stack(v) for k, v in M.items()}
    print(f"[data] {len(ok)} 人；教师层 {args.t_layers}", flush=True)

    configs = {}
    for L in args.t_layers:
        xl, xw = M[f"{L}/local"], M[f"{L}/whole"]
        feats = {"local": xl, "delta": xw - xl, "local+delta": np.hstack([xl, xw - xl]), "whole": xw}
        for nm, x in feats.items():
            configs[f"T/L{L}/{nm}"] = Predictor("ridgew", y, y_items, feats=x, seeds=seeds, inner_k=k_in)
        if L in args.dir_layers:
            for kd in DIRS:
                for ft in ("local", "local+d", "whole"):
                    configs[f"P/L{L}/{kd}/{ft}"] = DirProj(xl, xw, kd, ft, y, y_items, seeds, k_in)

    off, pool, rows = {}, {}, []
    for name, pred in configs.items():
        t = time.time()
        d = run_official(pred, sids, split, fold, ("dev",))
        off[name] = d
        rows += summarize_official(name, d)
        td = d[d.split.isin(["train", "dev"])]
        msg = f"official 219 {ccc(td.y, td.yhat_scale):.3f} dev {ccc(d[d.split == 'dev'].y, d[d.split == 'dev'].yhat_scale):.3f}"
        if not args.skip_pooled:
            dp = run_pooled(pred, pool_idx, sids, cfg.light.repeats, cfg.splits.n_folds)
            pool[name] = dp
            rows += summarize_pooled(name, dp)
            msg += f"  pooled {np.mean([ccc(g.y, g.yhat_scale) for _, g in dp.groupby('repeat')]):.3f}"
        print(f"[{name}] {time.time() - t:.0f}s  {msg}", flush=True)

    summ = pd.DataFrame(rows)
    summ.to_csv(out_dir / "summary.csv", index=False)
    allp = [d.assign(config=c, protocol="official") for c, d in off.items()]
    allp += [d.assign(config=c, protocol="pooled") for c, d in pool.items()]
    pd.concat(allp, ignore_index=True).to_csv(out_dir / "preds.csv", index=False)

    # 配对：(待检验, 参照)
    pairs = []
    for L in args.t_layers:
        b = f"T/L{L}/local"
        pairs += [(f"T/L{L}/local+delta", b), (f"T/L{L}/whole", b), (f"T/L{L}/delta", b)]
        if L in args.dir_layers:
            for kd in DIRS:
                pairs += [(f"P/L{L}/{kd}/local+d", f"P/L{L}/{kd}/local"), (f"P/L{L}/{kd}/local+d", b)]
    bt = []
    for a, r in pairs:
        sub = {a: off[a], r: off[r]}
        bt += boot_official(sub, r, ["train", "dev"]) + boot_official(sub, r, ["dev"])
        if pool:
            bt += boot_pooled({a: pool[a], r: pool[r]}, r)
    bt = pd.DataFrame(bt)
    bt.to_csv(out_dir / "bootstrap.csv", index=False)

    # 偏相关（官方 219；pooled 取每次重复的偏相关再平均）
    def vec(d, sp=("train", "dev")):
        d = d[d.split.isin(sp)].set_index("sid").sort_index()
        return d.y.to_numpy(float), d.yhat_scale.to_numpy(float)

    pr = []
    for a, r in pairs:
        yy, pa = vec(off[a])
        _, pb = vec(off[r])
        row = {"a": a, "given": r, **partial_boot(yy, pa, pb)}
        if pool:
            vals = []
            for rep in range(cfg.light.repeats):
                ga = pool[a][pool[a].repeat == rep].set_index("sid").sort_index()
                gb = pool[r][pool[r].repeat == rep].set_index("sid").sort_index()
                vals.append(partial(ga.y.to_numpy(float), ga.yhat_scale.to_numpy(float), gb.yhat_scale.to_numpy(float)))
            row["partial_pooled"] = float(np.mean(vals))
        pr.append(row)
    pr = pd.DataFrame(pr)
    pr.to_csv(out_dir / "partial.csv", index=False)

    # 分组（官方 219）：MAE、CCC，以及组内配对 bootstrap
    mode = ok.set_index("sid")["mode"]
    bins = {"0-4": (0, 4), "5-9": (5, 9), "10-14": (10, 14), "15-24": (15, 24)}
    grp = []
    for a, r in pairs:
        da = off[a][off[a].split.isin(["train", "dev"])].set_index("sid").sort_index()
        dr = off[r][off[r].split.isin(["train", "dev"])].set_index("sid").sort_index()
        md = mode.reindex(da.index).to_numpy()
        yy = da.y.to_numpy(float)
        masks = {f"mode={m}": md == m for m in pd.unique(md)}
        masks |= {f"phq={k}": (yy >= lo) & (yy <= hi) for k, (lo, hi) in bins.items()}
        for g, k in masks.items():
            pa, pb = da.yhat_scale.to_numpy(float)[k], dr.yhat_scale.to_numpy(float)[k]
            row = {"a": a, "ref": r, "group": g, "n": int(k.sum()), "mae_a": float(np.abs(pa - yy[k]).mean()),
                   "mae_ref": float(np.abs(pb - yy[k]).mean())}
            if g.startswith("mode="):
                bb = paired_bootstrap(yy[k], pa, pb, n=4000)
                row |= {"ccc_a": ccc(yy[k], pa), "ccc_ref": ccc(yy[k], pb), "d_ccc": bb["delta"], "lo": bb["lo"],
                        "hi": bb["hi"], "p_gt0": 1 - bb["p_le0"]}
            rng = np.random.default_rng(0)
            e = np.abs(pb - yy[k]) - np.abs(pa - yy[k])                     # >0：a 的绝对误差更小
            bs = [e[rng.integers(0, len(e), len(e))].mean() for _ in range(4000)]
            row["p_mae_better"] = float((np.array(bs) > 0).mean())
            grp.append(row)
    grp = pd.DataFrame(grp)
    grp.to_csv(out_dir / "groups.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        s = summ[summ.cal == "scale"]
        print(s.pivot_table(index="config", columns=["protocol", "split"], values="ccc", sort=False).to_string())
        print(bt[["config", "ref", "protocol", "split", "delta", "lo", "hi", "p_gt0"]].to_string(index=False))
        print(pr.to_string(index=False))
        print(grp[grp.group.str.startswith("mode")].to_string(index=False))


def main():
    import warnings

    warnings.filterwarnings("ignore")
    ap = base_argparser(__doc__)
    ap.add_argument("--name", default="ctx_task_t")
    ap.add_argument("--t-layers", type=int, nargs="+", default=[24, 18, 30])
    ap.add_argument("--dir-layers", type=int, nargs="+", default=[24])
    ap.add_argument("--skip-pooled", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    out_dir = exp_dir(cfg, args.name)
    save_config(cfg, out_dir)
    teacher(cfg, args, out_dir)


if __name__ == "__main__":
    main()
