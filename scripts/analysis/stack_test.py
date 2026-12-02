"""stacking：Stage 1 OOF 总分 + 整场访谈特征（负面词、第一人称、停顿、回应延迟……）[+ 零样本整场分] -> 岭回归 [-> scale]。
不需要 GPU。train 用官方 5 折交叉拟合（和 Stage 1 OOF 同一套折）；dev / test 都用全部 train 拟合后预测
（dev / test 不参与任何拟合）。对比 原始 / scale 校准 / 加整场特征 / 加零样本 等，dev 和 test 上分别对
"文本 + scale" 做配对 bootstrap。--out 把全部指标写成 json。

  python scripts/analysis/stack_test.py --config config/qwen4b/W.yaml --extra outputs/zeroshot_global_q4/scores.csv
  python scripts/analysis/stack_test.py --config config/qwen4b/W.yaml --extra ... --also config/qwen4b/A.yaml \
      --out outputs/q4_W/stage1/stacking.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402
import re  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.config import base_argparser, config_from_args, exp_dir, load_config, resolve  # noqa: E402
from src.evaluation.metrics import ccc, mae, rmse, safe_auc  # noqa: E402
from src.labels import load_labels  # noqa: E402
from src.preprocessing import interim_path  # noqa: E402
from src.splits import load_folds  # noqa: E402
from src.stage1.calibrate import apply, fit  # noqa: E402
from src.stage1.teacher import load_teacher  # noqa: E402

FIRST = {"i", "i'm", "i've", "i'd", "i'll", "me", "my", "myself", "mine"}
# 事先拍定的小词表（没按标签挑过）
NEG = {"sad", "depressed", "depression", "tired", "lonely", "alone", "anxious", "anxiety", "stress", "stressed", "hard",
       "difficult", "bad", "worse", "hate", "cry", "crying", "hopeless", "worthless", "sleep", "therapy", "therapist",
       "medication", "ptsd", "angry", "afraid", "scared", "worried", "worry", "pain", "sick", "died", "death", "suicide"}
FEATS = ["neg_words", "first_person", "latency", "long_pause_frac", "pause_mean", "words_per_min"]
BASE = "文本 + scale 校准"


def session_features(cfg, sid: int) -> dict:
    tr = json.load(open(interim_path(cfg, "transcripts", sid, "json")))
    t0 = tr["interview_start"]
    segs = [s for s in tr["segments"] if s["end"] > t0]
    pw = [w for s in segs if s.get("speaker") == "PARTICIPANT" for w in s["words"]]
    if len(pw) < 20 or not segs:
        return {}
    gaps = [b["start"] - a["end"] for a, b in zip(pw, pw[1:]) if 0 < b["start"] - a["end"] < 5]
    lat = [b["start"] - a["end"] for a, b in zip(segs, segs[1:])
           if a.get("speaker") == "ELLIE" and b.get("speaker") == "PARTICIPANT" and 0 <= b["start"] - a["end"] < 15]
    toks = [re.sub(r"[^a-z']", "", w["word"].lower()) for w in pw]
    return {"neg_words": np.mean([t in NEG for t in toks]), "first_person": np.mean([t in FIRST for t in toks]),
            "latency": float(np.median(lat)) if lat else np.nan, "long_pause_frac": float(np.mean(np.array(gaps) > 1.0)),
            "pause_mean": float(np.mean(gaps)), "words_per_min": len(pw) / (segs[-1]["end"] - t0) * 60}


def metrics(y, p):
    return {"n": int(len(y)), "CCC": ccc(y, p), "MAE": mae(y, p), "RMSE": rmse(y, p),
            "AUROC": safe_auc(y >= 10, p)[0], "pred_sd": float(np.std(p)), "slope": float(np.polyfit(y, p, 1)[0])}


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--extra", default=None, help="零样本整场打分 csv（zeroshot_global.py 的输出）")
    ap.add_argument("--also", default=None, help="另一个 Stage 1 实验的配置（它的 OOF 总分作为 text_b 一起堆叠）")
    ap.add_argument("--out", default=None, help="把全部指标写到这个 json")
    args = ap.parse_args()
    cfg = config_from_args(args)
    t = load_teacher(exp_dir(cfg, "stage1") / "teacher_oof.npz")
    lab = load_labels(cfg).set_index("sid")
    folds = load_folds(cfg).set_index("sid")
    ex = (t["probs"] * np.arange(4)).sum(-1)
    df = pd.DataFrame({"sid": t["sids"].astype(int), "split": t["split"], "text": ex.sum(1)})
    for k in range(8):
        df[f"it{k + 1}"] = ex[:, k]
    TB = []
    if args.also:
        tb = load_teacher(exp_dir(load_config(args.also), "stage1") / "teacher_oof.npz")
        df = df.merge(pd.DataFrame({"sid": tb["sids"].astype(int),
                                    "text_b": (tb["probs"] * np.arange(4)).sum(-1).sum(1)}), on="sid", how="left")
        TB = ["text_b"]
    df["y"] = lab.reindex(df.sid)["phq_total"].to_numpy(float)
    df = df[df.y.notna()].reset_index(drop=True)                  # 只评估有总分标签的
    df["fold"] = folds.reindex(df.sid)["fold"].to_numpy()
    df = df.join(pd.DataFrame([session_features(cfg, s) for s in df.sid]))
    LLM = []
    if args.extra:
        LLM = ["sev_exp", "items_sum"]
        df = df.merge(pd.read_csv(args.extra)[["sid"] + LLM], on="sid", how="left")
    tr = df[df.split == "train"].reset_index(drop=True)
    ev = {s: df[df.split == s].reset_index(drop=True) for s in ["dev", "test"] if (df.split == s).any()}
    fill = tr[FEATS + LLM + TB].median()
    tr = tr.fillna(fill)
    ev = {s: d.fillna(fill) for s, d in ev.items()}

    def stack(cols, scale_after):
        def fit_pred(a, bs):
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(a[cols], a.y)
            pa = m.predict(a[cols])
            ab = fit(pa, a.y.to_numpy(), "scale") if scale_after else (1.0, 0.0)   # 岭回归收缩方差：按训练集拉回尺度
            return [np.clip(ab[0] * m.predict(b[cols]) + ab[1], 0, 24) for b in bs]
        oof = np.zeros(len(tr))
        for f in sorted(tr.fold.unique()):
            m = (tr.fold == f).to_numpy()
            oof[m] = fit_pred(tr[~m], [tr[m]])[0]
        return {"train": oof, **dict(zip(ev, fit_pred(tr, list(ev.values()))))}

    def scale_only():
        oof = np.zeros(len(tr))
        for f in sorted(tr.fold.unique()):
            m = (tr.fold == f).to_numpy()
            oof[m] = apply(tr.text[m], fit(tr.text[~m], tr.y[~m], "scale"))
        ab = fit(tr.text, tr.y, "scale")
        return {"train": oof, **{s: apply(d.text, ab) for s, d in ev.items()}}

    def col(c):
        return {"train": tr[c].to_numpy(), **{s: d[c].to_numpy() for s, d in ev.items()}}

    items = [f"it{k}" for k in range(1, 9)]
    runs = {"文本原始": col("text"), BASE: scale_only(),
            "文本 + 整场特征 + scale": stack(["text"] + FEATS, True),
            "8 题分 + 整场特征 + scale": stack(items + FEATS, True),
            "只有整场特征 + scale": stack(FEATS, True)}
    if LLM:
        runs.update({"只有 LLM 零样本 + scale": stack(LLM, True),
                     "文本 + LLM 零样本 + scale": stack(["text"] + LLM, True),
                     "文本 + 整场特征 + LLM 零样本 + scale": stack(["text"] + FEATS + LLM, True)})
    if TB:
        runs["文本 + 文本b + 整场特征 + scale"] = stack(["text"] + TB + FEATS, True)
        if LLM:
            runs["文本 + 文本b + 整场特征 + LLM 零样本 + scale"] = stack(["text"] + TB + FEATS + LLM, True)

    sets = {"train": tr, **ev}
    report = {"experiment": cfg.experiment.name, "extra": args.extra, "also": args.also, "metrics": {}, "bootstrap": {}}
    rows = []
    for name, preds in runs.items():
        report["metrics"][name] = {s: metrics(sets[s].y.to_numpy(), p) for s, p in preds.items()}
        rows.append({"方法": name, **{f"{s} {k}": report["metrics"][name][s][k] for s in sets for k in ("CCC", "MAE", "RMSE", "AUROC")}})
    pd.set_option("display.width", 260)
    print(pd.DataFrame(rows).set_index("方法").round(3).to_string())

    rng = np.random.default_rng(0)
    for s, d in ev.items():
        y, base = d.y.to_numpy(), runs[BASE][s]
        print(f"\n{s} 配对 bootstrap（2000 次），相对 {BASE} 的 CCC 差：")
        for name in [n for n in runs if "+ scale" in n and n != BASE]:
            p = runs[name][s]
            diff = []
            for _ in range(2000):
                i = rng.integers(0, len(y), len(y))
                diff.append(ccc(y[i], p[i]) - ccc(y[i], base[i]))
            lo, hi = np.percentile(diff, [2.5, 97.5])
            report["bootstrap"].setdefault(s, {})[name] = {"mean": float(np.mean(diff)), "lo": float(lo), "hi": float(hi)}
            print(f"  {name:34} {np.mean(diff):+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    cols = ["text"] + TB + FEATS + LLM
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(tr[cols], tr.y)
    report["coef"] = {k: float(v) for k, v in zip(cols, m[-1].coef_)}
    print("\n标准化系数（全部特征）：", {k: round(v, 2) for k, v in report["coef"].items()}, " alpha", round(float(m[-1].alpha_), 2))
    if args.out:
        out = resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(report, open(out, "w"), indent=1, ensure_ascii=False, default=float)
        # 每个 session 每种方法的预测（跨组配对 bootstrap 用）
        preds = pd.concat([pd.DataFrame({"sid": d.sid.to_numpy(), "split": s, "y": d.y.to_numpy(),
                                         **{name: runs[name][s] for name in runs}}) for s, d in sets.items()])
        preds.to_csv(out.with_name(out.stem + "_preds.csv"), index=False)
        print(f"-> {out}, {out.with_name(out.stem + '_preds.csv')}")


if __name__ == "__main__":
    main()
