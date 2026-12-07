"""TF-IDF / MentalBERT 的 Ridge 改学"真实总分和零样本教师总分的混合"，正式复核（CPU）。

  目标     (1 − w)·真实总分 + w·教师总分；教师总分 = 冻结 Qwen3-4B 整场零样本期望总分（qwen4b-ctx 的 zs/whole，
           不用标签），每次拟合都只用该次训练部分的均值 / SD 线性对齐到标签刻度。w = 0.5 是事先固定的主设置；
           0、0.25、0.75、1 只报告敏感性，不用来挑最优
  组件     T = TF-IDF（1–2 gram）+ Ridge；M = 冻结 MentalBERT 分窗口问答对均值 + 标准化 Ridge（宽 alpha 网格）
  融合     严格嵌套 Stack：外层训练部分内再分 5 折，T / M 在内层训练部分上拟合（目标同样按内层训练部分对齐），
           非负线性融合权重只在内层 OOF 上拟合，且拟合的是真实标签；外层验证 / dev 用外层训练部分上重拟合的 T / M
  协议     官方：train 5 折 OOF + dev（5 个折模型平均）；pooled：219 人 5 次重复 × 5 折（分层同 run_pooled）
           scale 校准：train 按折 cross-fit，dev 用全部 train；pooled 按每次重复的折 cross-fit
  学生     --students 列出的 outputs/light/<ft>/preds.csv 配置（如 KD-Total）和各 w 的 T、M 做 ooffuse 三方融合
  比较     预先指定的主比较（Holm 校正）：官方 T+M 嵌套 w=0.5 对 w=0；pooled 同上；T+M+KD-Total w=0.5 对 w=0
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402
import time  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from src.config import base_argparser, config_from_args, exp_dir, resolve, save_config  # noqa: E402
from src.light.fit import _kfold, paired_bootstrap, phq_bins, ridge_wide, tfidf_predict  # noqa: E402
from src.stage1.calibrate import calibrate_totals  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctx_task import load_data  # noqa: E402
from e123 import C, ccc, fuse_official, load_audit, load_mean, load_zs_probs, scale_frame, zs_expected_total  # noqa: E402

W_MAIN = 0.5


class Data:
    def __init__(self, cfg):
        _, ok, fold = load_data(cfg)
        m = ok.split.isin(["train", "dev"]).to_numpy()
        self.ok, self.fold = ok[m].reset_index(drop=True), fold[m]
        self.sids = self.ok.sid.to_numpy(int)
        self.split = self.ok.split.to_numpy()
        self.y = self.ok.phq_total.to_numpy(float)
        units = json.load(open(resolve(cfg.paths.features) / "light" / "units.json"))["sessions"]
        self.texts = [" \n".join(units[str(s)]["whole"]) for s in self.sids]
        self.t = zs_expected_total(load_zs_probs(cfg, self.sids))
        self.xm = load_mean(cfg, "mentalbert-win", "qa", self.sids)
        assert self.xm is not None and not np.isnan(self.xm).any()

    def target(self, tr: np.ndarray, w: float) -> np.ndarray:
        y, t = self.y[tr], self.t[tr]
        z = (t - t.mean()) / (t.std() + 1e-8) * y.std() + y.mean()
        return (1 - w) * y + w * z

    def base(self, tr: np.ndarray, ev: np.ndarray, w: float) -> np.ndarray:
        """[len(ev), 2]：T、M 在 tr 上拟合（目标按 tr 对齐）后对 ev 的预测。"""
        g = self.target(tr, w)
        pt = tfidf_predict([self.texts[i] for i in tr], g, [self.texts[i] for i in ev])
        pm = ridge_wide(self.xm[tr], g, self.xm[ev])
        return np.c_[pt, pm]

    def nested(self, tr: np.ndarray, ev: np.ndarray, w: float, seed: int) -> dict:
        """严格嵌套 Stack。返回 ev 上的 T、M、T+M 预测和融合权重。"""
        inner = np.zeros((len(tr), 2))
        for a, b in _kfold(tr, self.y, 5, seed):
            inner[b] = self.base(tr[a], tr[b], w)
        lr = LinearRegression(positive=True).fit(inner, self.y[tr])
        outer = self.base(tr, ev, w)
        return {"T": outer[:, 0], "M": outer[:, 1], "T+M": lr.predict(outer), "w": np.r_[lr.intercept_, lr.coef_]}


def frame(D: Data, raw: np.ndarray) -> pd.DataFrame:
    return scale_frame(D.sids, D.split, D.y, raw, dict(zip(D.sids, D.fold)))


def official(D: Data, w: float) -> tuple[dict, list]:
    trn, dv = np.where(D.split == "train")[0], np.where(D.split == "dev")[0]
    raw = {k: np.zeros(len(D.y)) for k in ("T", "M", "T+M")}
    devs = {k: [] for k in raw}
    ws = []
    for f in sorted(set(D.fold[trn])):
        tr, va = trn[D.fold[trn] != f], trn[D.fold[trn] == f]
        o = D.nested(tr, np.r_[va, dv], w, seed=31 + f)
        ws.append(o["w"])
        for k in raw:
            raw[k][va] = o[k][:len(va)]
            devs[k].append(o[k][len(va):])
    for k in raw:
        raw[k][dv] = np.mean(devs[k], 0)
    return {k: frame(D, v) for k, v in raw.items()}, ws


def pooled(D: Data, w: float, repeats: int, k: int) -> np.ndarray:
    """[repeats, N]：每次重复的 T+M 嵌套 OOF，按该次重复的折做 scale 校准。"""
    idx = np.arange(len(D.y))
    out = np.zeros((repeats, len(idx)))
    for r in range(repeats):
        raw, fid = np.zeros(len(idx)), np.zeros(len(idx), int)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=1000 + r)
        for f, (a, b) in enumerate(skf.split(idx, phq_bins(D.y))):
            raw[b] = D.nested(idx[a], idx[b], w, seed=100 * r + f)["T+M"]
            fid[b] = f
        out[r], _, _ = calibrate_totals(raw, D.y, fid, {}, "scale")
    return out


def scores(d: pd.DataFrame) -> dict:
    e = d[d.split == "dev"]
    return {"ccc219": ccc(d.y, d.yhat_scale), "cccdev": ccc(e.y, e.yhat_scale)}


def boot(D: Data, a: pd.DataFrame, b: pd.DataFrame, n: int) -> list[dict]:
    a, b = a.set_index("sid").loc[D.sids], b.set_index("sid").loc[D.sids]
    rows = []
    for spl in (["train", "dev"], ["dev"]):
        m = np.isin(D.split, spl)
        r = paired_bootstrap(D.y[m], a.yhat_scale.to_numpy()[m], b.yhat_scale.to_numpy()[m], n=n)
        rows.append({"split": "+".join(spl), "delta": r["delta"], "lo": r["lo"], "hi": r["hi"],
                     "p_gt0": 1 - r["p_le0"], "p_le0": r["p_le0"]})
    return rows


def holm(p: list[float]) -> list[float]:
    o = np.argsort(p)
    adj, run = np.zeros(len(p)), 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--name", default="mix_target")
    ap.add_argument("--audit", default="audit0")
    ap.add_argument("--ft", default="ftkd")
    ap.add_argument("--students", nargs="*", default=["lora_kdtot"])
    ap.add_argument("--ws", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--pooled-ws", nargs="*", type=float, default=[0.0, 0.5])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=4000)
    args = ap.parse_args()
    cfg = config_from_args(args)
    out_dir = exp_dir(cfg, args.name)
    root = out_dir.parent
    save_config(cfg, out_dir)
    D = Data(cfg)
    fold_of = dict(zip(D.sids, D.fold))
    t0 = time.time()

    locked = load_audit(root, args.audit)["locked"]
    st = pd.read_csv(root / args.ft / "preds.csv")
    stu = {v: st[st.config == f"gte/whole/{v}/independent"][C].set_index("sid").loc[D.sids].reset_index()
           for v in args.students}

    off, rows, w_rows = {}, [], []
    for w in args.ws:
        P, ws = official(D, w)
        for k, d in P.items():
            off[(k, w)] = d
            rows.append({"config": f"{k}/nested" if k == "T+M" else k, "w": w, **scores(d)})
        w_rows += [{"w": w, "fold": i, "intercept": x[0], "T": x[1], "M": x[2]} for i, x in enumerate(ws)]
        for v, d in stu.items():
            fz = fuse_official([P["T"], P["M"], d], fold_of)
            off[(f"T+M+{v}", w)] = fz
            rows.append({"config": f"T+M+{v}/ooffuse", "w": w, **scores(fz),
                         "w_student": fz.attrs["weights"][-1]})
        print(f"[official] w={w} 完成 {time.time() - t0:.0f}s", flush=True)
    summ = pd.DataFrame(rows)

    bt = []
    for w in args.ws:
        if w == 0:
            continue
        for r in boot(D, off[("T+M", w)], off[("T+M", 0.0)], args.n_boot):
            bt.append({"cmp": "T+M nested", "w": w, "ref": "w=0", **r})
        for r in boot(D, off[("T+M", w)], locked, args.n_boot):
            bt.append({"cmp": "T+M nested", "w": w, "ref": "locked", **r})
        for v in stu:
            for r in boot(D, off[(f"T+M+{v}", w)], off[(f"T+M+{v}", 0.0)], args.n_boot):
                bt.append({"cmp": f"T+M+{v} ooffuse", "w": w, "ref": "w=0", **r})
            for r in boot(D, off[(f"T+M+{v}", w)], locked, args.n_boot):
                bt.append({"cmp": f"T+M+{v} ooffuse", "w": w, "ref": "locked", **r})
    for r in boot(D, off[("T+M", 0.0)], locked, args.n_boot):         # 同一套代码的 w=0 对原锁定配置（应接近 0）
        bt.append({"cmp": "T+M nested", "w": 0.0, "ref": "locked", **r})

    pool_rows, pool = [], {}
    for w in args.pooled_ws:
        pool[w] = pooled(D, w, args.repeats, 5)
        pool_rows.append({"w": w, "ccc_pool": float(np.mean([ccc(D.y, p) for p in pool[w]]))})
        print(f"[pooled] w={w} 完成 {time.time() - t0:.0f}s", flush=True)
    for w in args.pooled_ws:
        if w == 0 or 0.0 not in pool:
            continue
        r = paired_bootstrap(D.y, pool[w], pool[0.0], n=args.n_boot)
        bt.append({"cmp": "T+M nested pooled", "w": w, "ref": "w=0", "split": "pool", "delta": r["delta"],
                   "lo": r["lo"], "hi": r["hi"], "p_gt0": 1 - r["p_le0"], "p_le0": r["p_le0"]})
    bt = pd.DataFrame(bt)
    prim = bt[(bt.w == W_MAIN) & (bt.ref == "w=0") & bt.split.isin(["train+dev", "pool"])
              & bt.cmp.isin(["T+M nested", "T+M nested pooled", *[f"T+M+{v} ooffuse" for v in stu]])].index
    bt["p_holm"] = np.nan
    bt.loc[prim, "p_holm"] = holm(bt.loc[prim, "p_le0"].tolist())

    summ.to_csv(out_dir / "summary.csv", index=False)
    bt.to_csv(out_dir / "bootstrap.csv", index=False)
    pd.DataFrame(w_rows).to_csv(out_dir / "stack_weights.csv", index=False)
    pd.DataFrame(pool_rows).to_csv(out_dir / "pooled.csv", index=False)
    pd.concat([d.assign(config=k, w=w) for (k, w), d in off.items()], ignore_index=True).to_csv(
        out_dir / "preds.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(summ.to_string(index=False))
        print(pd.DataFrame(pool_rows).to_string(index=False))
        print(pd.DataFrame(w_rows).groupby("w")[["intercept", "T", "M"]].mean().to_string())
        print(bt.to_string(index=False))


if __name__ == "__main__":
    main()
