"""词法 + 冻结编码器的预测层融合（只用 CPU），以及各脚本共用的融合 / 评估工具。

  python scripts/light/e123.py --config config/light/base.yaml --name audit0 --extra mentalbert-win:qa
      # 锁定配置 tfidf+mentalbert-win-qa/stack（T + M 嵌套 Stack）和它的两个分支

配置
  tfidf/ridge               整场 TF-IDF + RidgeCV（T，基线）
  <编码器>-<单元>/ridge      缓存嵌入的单元均值 + 标准化 RidgeCV（--extra <编码器>:<单元>，如 M = mentalbert-win:qa）
  tfidf+<...>/stack         嵌套 Stack：权重只在训练部分的内层 OOF 上拟合（非负），--multi 可以放多个编码器
协议：官方 5 折（train OOF + dev）和 pooled（5 次重复 × 5 折）；受访者级配对 bootstrap，参照是 tfidf/ridge。
主要指标：train OOF + dev 合并 219 人的 scale CCC；dev 作为次要指标。
产物：outputs/light/<name>/ preds.csv、summary.csv、bootstrap.csv、stack_weights.csv

共用工具（其他脚本 import）
  ccc、load_mean、fuse_official（官方协议的 OOF 层融合）、scale_frame（原始预测 -> scale 校准后的一帧）、
  load_audit（audit0 的 T / M / 锁定配置）、load_zs_probs（冻结 Qwen3-4B 整场零样本的 8×4 分布）、
  summarize_* / boot_*（汇总和配对 bootstrap）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402
import time  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.config import base_argparser, config_from_args, exp_dir, resolve, save_config  # noqa: E402
from src.evaluation.metrics import ccc  # noqa: E402,F401
from src.labels import ITEM_COLS, load_labels  # noqa: E402
from src.light.fit import (Predictor, Stack, mean_units, paired_bootstrap, run_official, run_pooled,  # noqa: E402
                           total_metrics)
from src.splits import load_folds  # noqa: E402
from src.stage1.calibrate import calibrate_totals  # noqa: E402

REF = "tfidf/ridge"
C = ["sid", "split", "y", "yhat", "yhat_scale"]
LOCKED = "tfidf+mentalbert-win-qa/stack"
T_CFG, M_CFG = "tfidf/ridge", "mentalbert-win-qa/ridge"


def load_mean(cfg, emb, units, sids) -> np.ndarray | None:
    p = resolve(cfg.paths.features) / "light" / emb / f"{units}.pt"
    if not p.exists():
        return None
    obj = torch.load(p, weights_only=False)
    return mean_units({"sids": obj["sids"], "emb": [e.float().numpy() for e in obj["emb"]]}, sids)


def scale_frame(sids, split, y, raw, fold_of: dict) -> pd.DataFrame:
    """train 行按官方折交叉拟合 scale 校准，dev 行用全部 train 拟合（和 Stage 1 / finetune.py 相同口径）。"""
    d = pd.DataFrame({"sid": np.asarray(sids), "split": np.asarray(split), "y": np.asarray(y, float),
                      "yhat": np.asarray(raw, float)})
    tr, ev = (d.split == "train").to_numpy(), (d.split == "dev").to_numpy()
    cal_tr, cal_ev, _ = calibrate_totals(d.yhat[tr].to_numpy(), d.y[tr].to_numpy(),
                                         d.sid[tr].map(fold_of).to_numpy(), {"dev": d.yhat[ev].to_numpy()}, "scale")
    d.loc[tr, "yhat_scale"], d.loc[ev, "yhat_scale"] = cal_tr, cal_ev["dev"]
    return d


def fuse_official(frames: list[pd.DataFrame], fold_of: dict) -> pd.DataFrame:
    """frames：若干官方协议 preds（sid, split, y, yhat）。融合 y ≈ c + Σ w_j yhat_j（w_j ≥ 0）：
    train 行的权重按官方折交叉拟合在其他折的 OOF 上，dev 用全部 train OOF 拟合的权重。"""
    from sklearn.linear_model import LinearRegression

    m = frames[0][["sid", "split", "y", "yhat"]].rename(columns={"yhat": "p0"})
    for j, f in enumerate(frames[1:], 1):
        m = m.merge(f[["sid", "yhat"]].rename(columns={"yhat": f"p{j}"}), on="sid")
    m = m[m.split.isin(["train", "dev"])].reset_index(drop=True)
    cols = [f"p{j}" for j in range(len(frames))]
    tr = (m.split == "train").to_numpy()
    fold = m.sid.map(fold_of).to_numpy()
    X, y = m[cols].to_numpy(), m.y.to_numpy(float)
    raw = np.zeros(len(m))
    for f in sorted(set(fold[tr])):
        k = tr & (fold == f)
        raw[k] = LinearRegression(positive=True).fit(X[tr & ~k], y[tr & ~k]).predict(X[k])
    lr = LinearRegression(positive=True).fit(X[tr], y[tr])
    raw[~tr] = lr.predict(X[~tr])
    out = scale_frame(m.sid, m.split, y, raw, fold_of)
    out.attrs["weights"] = np.r_[lr.intercept_, lr.coef_]
    return out


def load_audit(root: Path, audit: str = "audit0") -> dict:
    """audit0 的官方协议预测：{"T", "M", "locked"}，行顺序相同。"""
    a = pd.read_csv(root / audit / "preds.csv")
    a = a[a.protocol == "official"]
    out = {k: a[a.config == c][C].sort_values("sid").reset_index(drop=True)
           for k, c in (("T", T_CFG), ("M", M_CFG), ("locked", LOCKED))}
    assert (out["T"].sid.to_numpy() == out["M"].sid.to_numpy()).all()
    return out


def load_zs_probs(cfg, sids) -> torch.Tensor:
    """冻结 Qwen3-4B 整场零样本的 8×4 分布 [N, 8, 4]（qwen4b-ctx 缓存的 zs/whole，h2_qwen.py 生成；不用标签）。"""
    zdir = resolve(cfg.paths.features) / "light" / "qwen4b-ctx"
    return torch.stack([torch.load(zdir / f"{int(s)}.pt", weights_only=False)["zs/whole"].float()
                        for s in sids]).softmax(-1)


def zs_expected_total(probs: torch.Tensor) -> np.ndarray:
    return (probs * torch.arange(4.0)).sum(-1).sum(-1).numpy()


def wrow(name: str, w) -> dict:
    return {"config": name, "intercept": w[0], **{f"w{j}": v for j, v in enumerate(w[1:])}}


def summarize_official(name: str, d: pd.DataFrame) -> list[dict]:
    rows = []
    for col, cal in (("yhat", "raw"), ("yhat_scale", "scale")):
        for sp, g in [("train", d[d.split == "train"]), ("dev", d[d.split == "dev"]),
                      ("train+dev", d[d.split.isin(["train", "dev"])])]:
            rows.append({"config": name, "protocol": "official", "split": sp, "cal": cal, "n": len(g),
                         **total_metrics(g.y, g[col])})
    return rows


def summarize_pooled(name: str, d: pd.DataFrame) -> list[dict]:
    rows = []
    for col, cal in (("yhat", "raw"), ("yhat_scale", "scale")):
        per = pd.DataFrame([total_metrics(g.y, g[col]) for _, g in d.groupby("repeat")])
        rows.append({"config": name, "protocol": "pooled", "split": "pool", "cal": cal, "n": d.sid.nunique(),
                     **per.mean().to_dict(), "ccc_sd": per.ccc.std()})
    return rows


def boot_official(off: dict, ref: str, sp: list[str]) -> list[dict]:
    r = off[ref]
    r = r[r.split.isin(sp)].set_index("sid").sort_index()
    rows = []
    for c, d in off.items():
        if c == ref:
            continue
        d = d[d.split.isin(sp)].set_index("sid").sort_index()
        common = r.index.intersection(d.index)
        b = paired_bootstrap(r.loc[common, "y"].to_numpy(), d.loc[common, "yhat_scale"].to_numpy(),
                             r.loc[common, "yhat_scale"].to_numpy(), n=4000)
        rows.append({"config": c, "ref": ref, "protocol": "official", "split": "+".join(sp), "n": len(common),
                     **b, "p_gt0": 1 - b["p_le0"]})
    return rows


def boot_pooled(pool: dict, ref: str) -> list[dict]:
    def mat(d):
        w = d.pivot_table(index="sid", columns="repeat", values="yhat_scale")
        return w.index.to_numpy(), d.groupby("sid").y.first().reindex(w.index).to_numpy(float), w.to_numpy(float).T

    rs, ry, rm = mat(pool[ref])
    rows = []
    for c, d in pool.items():
        if c == ref:
            continue
        cs, _, cm = mat(d)
        assert np.array_equal(cs, rs)
        b = paired_bootstrap(ry, cm, rm, n=2000)
        rows.append({"config": c, "ref": ref, "protocol": "pooled", "split": "pool", "n": len(rs), **b,
                     "p_gt0": 1 - b["p_le0"]})
    return rows


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--name", default="e123")
    ap.add_argument("--skip-pooled", action="store_true")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="缓存嵌入 <编码器>:<单元>（如 mentalbert-win:qa），加岭回归和 TF-IDF 融合两个配置")
    ap.add_argument("--multi", nargs="*", default=[],
                    help="多方融合：特征键用 + 连接（如 mentalbert-qa+mentalbert-chunk），和 TF-IDF 一起嵌套 Stack")
    ap.add_argument("--only", nargs="*", default=None, help="只跑这些配置名（调试用）")
    args = ap.parse_args()
    cfg = config_from_args(args)
    out_dir = exp_dir(cfg, args.name)
    save_config(cfg, out_dir)

    lab = load_labels(cfg)
    units = json.load(open(resolve(cfg.paths.features) / "light" / "units.json"))["sessions"]
    ok = lab[lab.sid.astype(str).isin(units.keys()) & lab.phq_total.notna()].reset_index(drop=True)
    sids, split = ok.sid.to_numpy(), ok.split.to_numpy()
    y_tot, y_items = ok.phq_total.to_numpy(float), ok[ITEM_COLS].to_numpy(float)
    folds = load_folds(cfg).set_index("sid")["fold"]
    fold = np.array([int(folds.get(s, -1)) for s in sids])
    pool_idx = np.where(np.isin(split, ["train", "dev"]))[0]
    seeds, k_in = list(cfg.light.seeds), cfg.light.inner_k

    texts = [" \n".join(units[str(s)]["whole"]) for s in sids]
    feats = {}
    for e in args.extra:
        emb, u = e.split(":")
        feats[f"{emb}-{u}"] = load_mean(cfg, emb, u, sids)
    print("[data]", len(ok), "人；特征：", {k: (None if v is None else v.shape) for k, v in feats.items()}, flush=True)

    def P(kind, texts_=None, feats_=None):
        return Predictor(kind, y_tot, y_items, texts_, feats_, seeds, k_in)

    configs = {REF: P("tfidf", texts_=texts)}
    for f, x in feats.items():
        if x is not None:
            configs[f"{f}/ridge"] = P("ridge", feats_=x)
            configs[f"tfidf+{f}/stack"] = Stack([P("tfidf", texts_=texts), P("ridge", feats_=x)], y_tot, k_in)
    for mk in args.multi:
        keys = mk.split("+")
        if all(feats.get(k) is not None for k in keys):
            configs[f"tfidf+{mk}/stack"] = Stack([P("tfidf", texts_=texts)] + [P("ridge", feats_=feats[k]) for k in keys],
                                                 y_tot, k_in)
    if args.only:
        configs = {k: v for k, v in configs.items() if k in args.only or k == REF}

    off, pool, rows, w_rows = {}, {}, [], []
    for name, pred in configs.items():
        t = time.time()
        d = run_official(pred, sids, split, fold, ("dev",))
        off[name] = d
        rows += summarize_official(name, d)
        msg = f"official dev {ccc(d[d.split == 'dev'].y, d[d.split == 'dev'].yhat_scale):.3f}"
        if not args.skip_pooled:
            dp = run_pooled(pred, pool_idx, sids, cfg.light.repeats, cfg.splits.n_folds)
            pool[name] = dp
            rows += summarize_pooled(name, dp)
            msg += f"  pooled {np.mean([ccc(g.y, g.yhat_scale) for _, g in dp.groupby('repeat')]):.3f}"
        if isinstance(pred, Stack):
            w_rows += [wrow(name, w) for w in pred.weights]
        print(f"[{name}] {time.time() - t:.0f}s  {msg}", flush=True)

    summ = pd.DataFrame(rows)
    summ.to_csv(out_dir / "summary.csv", index=False)
    allp = [d.assign(config=c, protocol="official") for c, d in off.items()]
    allp += [d.assign(config=c, protocol="pooled") for c, d in pool.items()]
    pd.concat(allp, ignore_index=True).to_csv(out_dir / "preds.csv", index=False)
    if w_rows:
        pd.DataFrame(w_rows).to_csv(out_dir / "stack_weights.csv", index=False)
    bt = boot_official(off, REF, ["train", "dev"]) + boot_official(off, REF, ["dev"])
    if pool:
        bt += boot_pooled(pool, REF)
    bt = pd.DataFrame(bt)
    bt.to_csv(out_dir / "bootstrap.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.float_format", "{:.3f}".format):
        s = summ[summ.cal == "scale"]
        print(s.pivot_table(index="config", columns=["protocol", "split"], values="ccc", sort=False).to_string())
        print(bt[["config", "ref", "protocol", "split", "n", "delta", "lo", "hi", "p_gt0"]].to_string(index=False))
        if w_rows:
            print(pd.DataFrame(w_rows).groupby("config").mean().to_string())


if __name__ == "__main__":
    main()
