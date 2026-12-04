"""bench2 的 Stage 1 结果：(a) 在 train OOF 上拟合线性校准，看能否缓解高分段低估；(b) 高分段低估的误差分析。

不需要 GPU，只读 logs/bench2/runs/*.npz。
  python scripts/analysis/calib_error.py --out logs/bench2/calib_error.json --cases logs/bench2/underestimated.md
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("b2", ROOT / "scripts/evaluation/bench2.py")
b2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b2)
from src.evaluation.metrics import ccc  # noqa: E402
from src.labels import ITEM_COLS  # noqa: E402

DENY = re.compile(r"\b(i'?m (fine|good|okay|ok|alright)|pretty good|not really|no not really|i don'?t think so|"
                  r"never|nothing really|it'?s fine|not at all|i'?m happy)\b", re.I)
NEG_AFFECT = re.compile(r"\b(depress\w*|sad|down|hopeless|tired|exhaust\w*|anxi\w*|lonely|worthless|cry\w*|"
                        r"stress\w*|insomnia|can'?t sleep|suicid\w*|therap\w*|ptsd|medication)\b", re.I)


def load_preds(key, work):
    config, v = key.split("_", 1)
    cfg = b2.make_cfg(work, config, v)
    import src.stage1.train as s1t

    seeds = [s for s in b2.SEEDS if all((b2.RUNS / f"{key}_f{f}_s{s}.npz").exists() for f in range(b2.N_FOLDS))]
    if not seeds:
        return None
    Z = {(f, s): dict(np.load(b2.RUNS / f"{key}_f{f}_s{s}.npz")) for f in range(b2.N_FOLDS) for s in seeds}
    hb = "dev_bin" in Z[(0, seeds[0])]
    dev_sids = Z[(0, seeds[0])]["dev_sids"]
    pd_ = np.mean([z["dev_probs"] for z in Z.values()], 0)
    pb = np.mean([z["dev_bin"] for z in Z.values()], 0) if hb else None
    oof_s, oof_p, oof_b = [], [], []
    for f in range(b2.N_FOLDS):
        zs = [Z[(f, s)] for s in seeds]
        oof_s += zs[0]["oof_sids"].tolist()
        oof_p.append(np.mean([z["oof_probs"] for z in zs], 0))
        if hb:
            oof_b.append(np.mean([z["oof_bin"] for z in zs], 0))
    oof_p = np.concatenate(oof_p)
    return {"dev_sids": dev_sids, "dev": s1t.predict_total(cfg, pd_, pb), "dev_probs": pd_,
            "oof_sids": np.array(oof_s), "oof": s1t.predict_total(cfg, oof_p, np.concatenate(oof_b) if hb else None),
            "oof_probs": oof_p, "seeds": seeds}


def fit_calib(y, yhat):
    """线性：最小二乘 a + b·ŷ；方差匹配：让预测的均值 / 标准差与 train 标签一致（最大化 CCC 的那类拉伸）。"""
    b, a = np.polyfit(yhat, y, 1)
    s = y.std() / max(yhat.std(), 1e-6)
    return {"ols": (float(a), float(b)), "var_match": (float(y.mean() - s * yhat.mean()), float(s))}


def report(y, yhat, ai):
    bins = np.digitize(y, [5, 10, 15, 20])
    return {"ccc": ccc(y, yhat), "mae": float(np.abs(y - yhat).mean()),
            "rmse": float(np.sqrt(((y - yhat) ** 2).mean())), "pred_std": float(yhat.std()),
            "mae_15plus": float(np.abs(y - yhat)[y >= 15].mean()),
            "recall_phq10": float(((yhat >= 10) & (y >= 10)).sum() / max(1, (y >= 10).sum())),
            "precision_phq10": float(((yhat >= 10) & (y >= 10)).sum() / max(1, (yhat >= 10).sum())),
            "ccc_ai": ccc(y[ai], yhat[ai]), "ccc_woz": ccc(y[~ai], yhat[~ai]),
            "bin_mae": [float(np.abs(y - yhat)[bins == i].mean()) for i in range(5)]}


def transcript_stats(sid):
    f = next(iter((ROOT / "data/raw").glob(f"*/{sid}_P/{sid}_Transcript.csv")))
    d = pd.read_csv(f)
    t = d.Text.dropna().astype(str)
    words = sum(len(x.split()) for x in t)
    txt = " ".join(t)
    return {"n_lines": len(t), "words": words, "deny": len(DENY.findall(txt)),
            "neg_affect": len(NEG_AFFECT.findall(txt)), "neg_per_1k": 1000 * len(NEG_AFFECT.findall(txt)) / max(words, 1),
            "deny_per_1k": 1000 * len(DENY.findall(txt)) / max(words, 1)}, t.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "logs/bench2/calib_error.json"))
    ap.add_argument("--cases", default=str(ROOT / "logs/bench2/underestimated.md"))
    ap.add_argument("--case-key", default="ALLQA_base")
    ap.add_argument("--work", default="/tmp/calib_work")
    a = ap.parse_args()
    work = Path(a.work)
    cfg = b2.make_cfg(work, "R", "base")
    from src.labels import load_labels

    lab = load_labels(cfg).set_index("sid")
    res = {"calibration": {}}
    rng = np.random.default_rng(0)
    for c, vs in b2.VARIANTS.items():
        for v in vs:
            key = f"{c}_{v}"
            P = load_preds(key, work)
            if P is None:
                continue
            yo = lab.loc[P["oof_sids"], "phq_total"].to_numpy(float)
            yd = lab.loc[P["dev_sids"], "phq_total"].to_numpy(float)
            ai = (lab.loc[P["dev_sids"], "mode"] == "ai").to_numpy()
            cal = fit_calib(yo, P["oof"])
            r = {"seeds": P["seeds"], "fit_on_train_oof": cal, "raw": report(yd, P["dev"], ai)}
            idx = rng.integers(0, len(yd), (2000, len(yd)))
            for name, (a0, b0) in cal.items():
                yc = np.clip(a0 + b0 * P["dev"], 0, 24)
                r[name] = report(yd, yc, ai)
                d = np.array([ccc(yd[i], yc[i]) - ccc(yd[i], P["dev"][i]) for i in idx])
                r[name]["dccc_vs_raw"] = {"mean": float(d.mean()), "ci": np.percentile(d, [2.5, 97.5]).tolist(),
                                          "p_le_0": float((d <= 0).mean())}
            res["calibration"][key] = r
            print(f"{key:11s} raw CCC {r['raw']['ccc']:.3f} MAE15+ {r['raw']['mae_15plus']:.2f} | "
                  f"ols(a={cal['ols'][0]:.2f},b={cal['ols'][1]:.2f}) CCC {r['ols']['ccc']:.3f} | "
                  f"var(b={cal['var_match'][1]:.2f}) CCC {r['var_match']['ccc']:.3f} "
                  f"MAE {r['var_match']['mae']:.2f} MAE15+ {r['var_match']['mae_15plus']:.2f} "
                  f"dCCC {r['var_match']['dccc_vs_raw']['mean']:+.3f} p<=0 {r['var_match']['dccc_vs_raw']['p_le_0']:.3f}")

    # ---------------- 误差分析：train OOF + dev 合起来，y >= 15
    P = load_preds(a.case_key, work)
    sids = np.concatenate([P["oof_sids"], P["dev_sids"]])
    yhat = np.concatenate([P["oof"], P["dev"]])
    probs = np.concatenate([P["oof_probs"], P["dev_probs"]])
    L = lab.loc[sids]
    y = L.phq_total.to_numpy(float)
    rows = []
    for i, s in enumerate(sids):
        st, _ = transcript_stats(int(s))
        exp = (probs[i] * np.arange(4)).sum(-1)
        rows.append({"sid": int(s), "split": L.iloc[i]["split"], "mode": L.iloc[i]["mode"], "y": y[i],
                     "yhat": float(yhat[i]), "resid": float(yhat[i] - y[i]),
                     **{f"y{k + 1}": int(L.iloc[i][f"item{k + 1}"]) for k in range(8)},
                     **{f"p{k + 1}": float(exp[k]) for k in range(8)}, **st})
    df = pd.DataFrame(rows)
    hi = df[df.y >= 15].copy()
    under = hi[hi.resid <= -6]
    ok = hi[hi.resid > -3]
    low = df[df.y <= 4]
    cols = ["words", "n_lines", "deny_per_1k", "neg_per_1k"]
    grp = {"under(y>=15, resid<=-6)": under, "ok(y>=15, resid>-3)": ok, "low(y<=4)": low}
    res["error_analysis"] = {
        "case_key": a.case_key, "n_high": len(hi), "n_under": len(under), "n_ok": len(ok),
        "group_means": {g: d[cols].mean().round(2).to_dict() for g, d in grp.items()},
        "group_mode_ai_frac": {g: float((d["mode"] == "ai").mean()) for g, d in grp.items()},
        # 每题：高分段被低估的样本，真实 vs 预测的平均题分
        "under_item_true": [float(under[f"y{k}"].mean()) for k in range(1, 9)],
        "under_item_pred": [float(under[f"p{k}"].mean()) for k in range(1, 9)],
        "ok_item_true": [float(ok[f"y{k}"].mean()) for k in range(1, 9)],
        "ok_item_pred": [float(ok[f"p{k}"].mean()) for k in range(1, 9)],
        "high_sessions": hi.sort_values("resid")[["sid", "split", "mode", "y", "yhat", "resid", *cols]]
        .round(2).to_dict("records")}
    for g, d in grp.items():
        print(g, len(d), d[cols].mean().round(2).to_dict(), "AI frac", round((d["mode"] == "ai").mean(), 2))
    json.dump(res, open(a.out, "w"), indent=1, default=float)

    # 供人工阅读：最被低估的 6 个 session 的受访者原话（官方转写里较长的句子）
    with open(a.cases, "w") as fh:
        fh.write(f"# {a.case_key}: 高分段（PHQ>=15）中被低估最多的 session\n\n")
        for _, r in under.sort_values("resid").head(6).iterrows():
            _, lines = transcript_stats(int(r.sid))
            fh.write(f"## {int(r.sid)} ({r.split}, {r['mode']}) 真实 {r.y:.0f} 预测 {r.yhat:.1f}\n")
            fh.write("题分 真实 / 预测: " + ", ".join(f"{int(r[f'y{k}'])}/{r[f'p{k}']:.1f}" for k in range(1, 9)) + "\n\n")
            for ln in [x for x in lines if len(x.split()) >= 6][:40]:
                fh.write(f"- {ln.strip()}\n")
            fh.write("\n")
    print("->", a.out, a.cases)


if __name__ == "__main__":
    main()
