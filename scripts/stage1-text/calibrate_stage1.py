"""Stage 1 总分事后校准 + 评估：读 outputs/<exp>/stage1/teacher_oof.npz，
写 predictions.csv（每个 session 的原始 / linear / scale 校准总分）和 calibration.json（参数 + 各 split 指标）。

  python scripts/stage1-text/calibrate_stage1.py --config config/qwen4b/W.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import base_argparser, config_from_args, exp_dir  # noqa: E402
from src.evaluation.metrics import ccc, mae, rmse, safe_auc  # noqa: E402
from src.labels import load_labels  # noqa: E402
from src.splits import load_folds  # noqa: E402
from src.stage1.calibrate import METHODS, calibrate_totals  # noqa: E402
from src.stage1.teacher import load_teacher  # noqa: E402


def metrics(y, yhat):
    m = ~np.isnan(y)
    y, yhat = y[m], yhat[m]
    return {"n": int(len(y)), "ccc": ccc(y, yhat), "mae": mae(y, yhat), "rmse": rmse(y, yhat),
            "auroc": safe_auc(y >= 10, yhat)[0], "pred_sd": float(yhat.std()), "true_sd": float(y.std())}


def main():
    args = base_argparser(__doc__).parse_args()
    cfg = config_from_args(args)
    s1 = exp_dir(cfg, "stage1")
    t = load_teacher(s1 / "teacher_oof.npz")
    lab = load_labels(cfg).set_index("sid")
    folds = load_folds(cfg).set_index("sid")
    total = (t["probs"] * np.arange(t["probs"].shape[-1])).sum(-1).sum(-1)
    df = pd.DataFrame({"sid": t["sids"], "split": t["split"], "pred_raw": total})
    df["y"] = lab.reindex(df.sid)["phq_total"].to_numpy(float)
    df["fold"] = folds.reindex(df.sid)["fold"].to_numpy()
    tr = df.split == "train"
    params = {}
    for method in METHODS:
        others = {s: df.loc[df.split == s, "pred_raw"].to_numpy() for s in df.split.unique() if s != "train"}
        cal_tr, cal_other, p = calibrate_totals(df.loc[tr, "pred_raw"].to_numpy(), df.loc[tr, "y"].to_numpy(),
                                                df.loc[tr, "fold"].to_numpy(), others, method)
        df.loc[tr, f"pred_{method}"] = cal_tr
        for s, v in cal_other.items():
            df.loc[df.split == s, f"pred_{method}"] = v
        params[method] = p
    df.to_csv(s1 / "predictions.csv", index=False)

    report = {"params": params, "final": cfg.stage1.get("calibration", "none"), "metrics": {}}
    for s in df.split.unique():
        d = df[df.split == s]
        report["metrics"][s] = {c: metrics(d.y.to_numpy(), d[c].to_numpy())
                                for c in ["pred_raw"] + [f"pred_{m}" for m in METHODS]}
    json.dump(report, open(s1 / "calibration.json", "w"), indent=1, default=float)
    for s, ms in report["metrics"].items():
        for c, m in ms.items():
            print(f"[{s:5}] {c:12} n={m['n']:3} CCC {m['ccc']:.3f}  MAE {m['mae']:.2f}  RMSE {m['rmse']:.2f}  "
                  f"AUROC {m['auroc']:.3f}  pred_sd {m['pred_sd']:.2f} (true {m['true_sd']:.2f})")
    print(f"-> {s1 / 'predictions.csv'}, {s1 / 'calibration.json'}")


if __name__ == "__main__":
    main()
