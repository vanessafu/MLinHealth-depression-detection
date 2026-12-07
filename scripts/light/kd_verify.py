"""KD-Total 融合收益的复核（只读已有预测，CPU）。

  种子      ftkd（42–44）和 ftkd_rep（45–47，新种子复现）的 parts；每个种子单独、原 3 个、新 3 个、全部 6 个分别
            汇总成预测（train OOF + dev 的 5 折平均，scale 校准和 finetune.py 相同），和 T + M 做 ooffuse 融合
  参照      锁定的 T + M 嵌套 Stack；同协议的 T + M ooffuse；配对的 KD-ZS（同一组种子）
  多重比较  原 6 个蒸馏变体（ftkd 的 42–44）各自和 T + M 融合，对锁定配置的 219 Δ：同一次受访者重抽样里取
            max_k(Δ*_k − Δ_k) 的分布（max-T），给出同时置信下限和校正后的 P
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import base_argparser, config_from_args, exp_dir, save_config  # noqa: E402
from src.light.fit import _ccc_rows, paired_bootstrap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctx_task import load_data  # noqa: E402
from e123 import C, ccc, fuse_official, load_audit, scale_frame  # noqa: E402

SIX = ("lora_kd", "lora_mix", "lora_kdft", "lora_kdhard", "lora_kdtot", "lora_kditem")


def seed_preds(root: Path, name: str, variant: str, seeds: list[int], fold_of: dict, sids_ref: np.ndarray,
               split_of: dict, y_of: dict) -> pd.DataFrame:
    """parts -> 219 人的预测：train 是 OOF（所选种子平均），dev 是 5 折 × 所选种子平均；scale 校准同 finetune.py。"""
    f_sids = np.load(root / name / "sids.npy").astype(int)
    acc: dict = {}
    for s in seeds:
        files = sorted((root / name / "parts").glob(f"{variant}_independent_s{s}_f*.npz"))
        assert len(files) == 5, (name, variant, s, len(files))
        for p in files:
            z = np.load(p)
            for i, t in zip(z["ev_idx"], z["ev_total"]):
                sid = int(f_sids[i])
                if split_of.get(sid) in ("train", "dev"):
                    acc.setdefault(sid, []).append(float(t))
    return scale_frame(sids_ref, [split_of[s] for s in sids_ref], [y_of[s] for s in sids_ref],
                       [np.mean(acc[s]) for s in sids_ref], fold_of)


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--name", default="kd_verify")
    ap.add_argument("--audit", default="audit0")
    ap.add_argument("--orig", default="ftkd")
    ap.add_argument("--rep", default="ftkd_rep")
    ap.add_argument("--orig-seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--rep-seeds", nargs="+", type=int, default=[45, 46, 47])
    ap.add_argument("--n-boot", type=int, default=4000)
    args = ap.parse_args()
    cfg = config_from_args(args)
    out_dir = exp_dir(cfg, args.name)
    root = out_dir.parent
    save_config(cfg, out_dir)

    _, ok, fold = load_data(cfg)
    fold_of = {int(s): int(f) for s, f in zip(ok.sid, fold)}
    split_of = dict(zip(ok.sid.astype(int), ok.split))
    y_of = dict(zip(ok.sid.astype(int), ok.phq_total.astype(float)))
    mode = ok.set_index("sid")["mode"]

    base = load_audit(root, args.audit)
    T, M = base["T"], base["M"]
    sids_ref = T.sid.to_numpy(int)
    base["T+M"] = fuse_official([T, M], fold_of)

    def sp(name, v, seeds):
        return seed_preds(root, name, v, seeds, fold_of, sids_ref, split_of, y_of)

    groups = {f"s{s}": (args.orig, [s]) for s in args.orig_seeds}
    groups.update({f"s{s}": (args.rep, [s]) for s in args.rep_seeds})
    groups["orig3"] = (args.orig, args.orig_seeds)
    groups["rep3"] = (args.rep, args.rep_seeds)
    preds = {}
    for g, (name, seeds) in groups.items():
        for v in ("lora_kd", "lora_kdtot"):
            preds[(v, g)] = sp(name, v, seeds)
    for v in ("lora_kd", "lora_kdtot"):              # 全部 6 个种子：两个目录的预测各自平均后再平均（各 3 个种子，等权）
        o, r = preds[(v, "orig3")], preds[(v, "rep3")]
        preds[(v, "all6")] = scale_frame(o.sid, o.split, o.y, (o.yhat.to_numpy() + r.yhat.to_numpy()) / 2, fold_of)

    def boot(D, R):
        R = R.set_index("sid").sort_index()
        D = D.set_index("sid").loc[R.index]
        out = {}
        for spl, nm in ((["train", "dev"], "219"), (["dev"], "dev")):
            m = R.split.isin(spl).to_numpy()
            b = paired_bootstrap(R.y.to_numpy()[m], D.yhat_scale.to_numpy()[m], R.yhat_scale.to_numpy()[m],
                                 n=args.n_boot)
            out[f"d{nm}"], out[f"lo{nm}"], out[f"hi{nm}"], out[f"p{nm}"] = b["delta"], b["lo"], b["hi"], 1 - b["p_le0"]
        ai = (mode.reindex(R.index).to_numpy() == "ai")
        out["ai_dmae"] = float((D.y - D.yhat_scale).abs().to_numpy()[ai].mean()
                               - (R.y - R.yhat_scale).abs().to_numpy()[ai].mean())
        return out

    def score(d):
        d = d.set_index("sid")
        e = d[d.split == "dev"]
        return {"ccc219": ccc(d.y, d.yhat_scale), "cccdev": ccc(e.y, e.yhat_scale)}

    rows = []
    for g in [*groups, "all6"]:
        kd, kt = preds[("lora_kd", g)], preds[("lora_kdtot", g)]
        fz = {v: fuse_official([T, M, preds[(v, g)]], fold_of) for v in ("lora_kd", "lora_kdtot")}
        w = fz["lora_kdtot"].attrs["weights"]
        rows.append({"seeds": g, "what": "single kdtot", **score(kt), **{f"vs_kd_{k}": x for k, x in boot(kt, kd).items()}})
        rows.append({"seeds": g, "what": "T+M+kdtot", **score(fz["lora_kdtot"]), "w_kdtot": w[-1],
                     **{f"vs_locked_{k}": x for k, x in boot(fz["lora_kdtot"], base["locked"]).items()},
                     **{f"vs_TMoof_{k}": x for k, x in boot(fz["lora_kdtot"], base["T+M"]).items()},
                     **{f"vs_TMkd_{k}": x for k, x in boot(fz["lora_kdtot"], fz["lora_kd"]).items()}})
    res = pd.DataFrame(rows)

    # max-T：原 6 个变体（ftkd 原种子）融合后对锁定配置
    allp = pd.read_csv(root / args.orig / "preds.csv")
    R = base["locked"].set_index("sid").sort_index()
    m = R.split.isin(["train", "dev"]).to_numpy()
    y = R.y.to_numpy(float)[m]
    P = {}
    for v in SIX:
        d = allp[allp.config == f"gte/whole/{v}/independent"][C].reset_index(drop=True)
        P[v] = fuse_official([T, M, d], fold_of).set_index("sid").loc[R.index].yhat_scale.to_numpy()[m]
    ref = R.yhat_scale.to_numpy()[m]
    obs = {v: ccc(y, P[v]) - ccc(y, ref) for v in SIX}
    idx = np.random.default_rng(0).integers(0, len(y), (args.n_boot, len(y)))
    yb, rb = y[idx], _ccc_rows(y[idx], ref[idx])
    dev_b = np.stack([_ccc_rows(yb, P[v][idx]) - rb - obs[v] for v in SIX], 1)      # [B, 6]，居中
    mx = dev_b.max(1)
    q95 = float(np.quantile(mx, 0.95))
    mt = pd.DataFrame([{"variant": v, "delta219": obs[v], "simul_lo95_onesided": obs[v] - q95,
                        "p_adj": float((mx >= obs[v]).mean()),
                        "p_unadj": float((dev_b[:, i] >= obs[v]).mean())} for i, v in enumerate(SIX)])

    res.to_csv(out_dir / "verify.csv", index=False)
    mt.to_csv(out_dir / "maxT.csv", index=False)
    cols = ["seeds", "what", "ccc219", "cccdev", "w_kdtot", "vs_kd_d219", "vs_kd_p219", "vs_kd_ddev",
            "vs_locked_d219", "vs_locked_lo219", "vs_locked_p219", "vs_locked_ddev", "vs_locked_pdev",
            "vs_locked_ai_dmae", "vs_TMoof_d219", "vs_TMoof_p219", "vs_TMoof_ddev", "vs_TMkd_d219", "vs_TMkd_p219"]
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print(res[[c for c in cols if c in res]].to_string(index=False))
        print(mt.to_string(index=False))


if __name__ == "__main__":
    main()
