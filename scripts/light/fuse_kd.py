"""KD-Total 学生的评估和融合检验（只读已有预测，CPU 几秒）。

  单模型   finetune.py --name ftkd 的 lora（真实标签）/ lora_kd（KL + 总分）/ lora_kdtot（KD-Total），配对 bootstrap
  融合     audit0 的 T（TF-IDF）、M（MentalBERT 分窗口问答对）预测 + ftkd 的预测，官方协议 OOF 层融合（ooffuse，权重非负）；
           LoRA 预测不能在内层重训，所以不用嵌套 Stack。参照：锁定的嵌套 Stack、同方法的 T+M
  分组     219 人的 AI / WoZ 组 MAE；AI 组 MAE 的受访者配对 bootstrap
  参照     教师本身：冻结 Qwen3-4B 零样本 zs/whole 的期望总分（不用标签），和其他配置一样做 scale 校准
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import base_argparser, config_from_args, exp_dir, save_config  # noqa: E402
from src.light.fit import paired_bootstrap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctx_task import load_data  # noqa: E402
from e123 import C, ccc, fuse_official, load_audit, load_zs_probs, scale_frame, wrow, zs_expected_total  # noqa: E402

VARIANTS = ("lora", "lora_kd", "lora_kdtot")


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--name", default="fuse_kd")
    ap.add_argument("--audit", default="audit0")
    ap.add_argument("--ft", default="ftkd")
    args = ap.parse_args()
    cfg = config_from_args(args)
    out_dir = exp_dir(cfg, args.name)
    root = out_dir.parent
    save_config(cfg, out_dir)

    _, ok, fold = load_data(cfg)
    fold_of = {int(s): int(f) for s, f in zip(ok.sid, fold)}
    mode = ok.set_index("sid")["mode"]

    a = load_audit(root, args.audit)
    off = {"T": a["T"], "M": a["M"], "locked": a["locked"]}
    f = pd.read_csv(root / args.ft / "preds.csv")
    for v in VARIANTS:
        d = f[f.config == f"gte/whole/{v}/independent"][C].reset_index(drop=True)
        if len(d):                                          # --ft 目录里只有部分变体时（如复现）跳过缺的
            off[v] = d
    T = off["T"]
    off["teacher_zs"] = scale_frame(T.sid, T.split, T.y, zs_expected_total(load_zs_probs(cfg, T.sid)), fold_of)
    combos = {"T+M": ["T", "M"], "T+M+lora": ["T", "M", "lora"], "T+M+kd": ["T", "M", "lora_kd"],
              "T+M+kdtot": ["T", "M", "lora_kdtot"], "T+kdtot": ["T", "lora_kdtot"]}
    w_rows = []
    for k, parts in combos.items():
        if all(p in off for p in parts):
            off[k] = fuse_official([off[p] for p in parts], fold_of)
            w_rows.append(wrow(k, off[k].attrs["weights"]))

    rows = []
    for k, d in off.items():
        d = d.set_index("sid")
        r = {"config": k}
        for sp, nm in ((["train", "dev"], "219"), (["dev"], "dev")):
            e = d[d.split.isin(sp)]
            md = mode.reindex(e.index).to_numpy()
            err = (e.y - e.yhat_scale).abs()
            r[f"ccc_{nm}"], r[f"mae_{nm}"] = ccc(e.y, e.yhat_scale), err.mean()
            r[f"mae_ai_{nm}"], r[f"mae_woz_{nm}"] = err[md == "ai"].mean(), err[md == "woz"].mean()
        rows.append(r)

    pairs = [("lora_kd", "lora"), ("lora_kdtot", "lora"), ("lora_kdtot", "lora_kd"), ("teacher_zs", "lora"),
             ("lora_kdtot", "teacher_zs")]
    pairs += [(c, ref) for ref in ("locked", "T+M") for c in ("T+M+lora", "T+M+kd", "T+M+kdtot", "T+kdtot")]
    pairs += [("T+M+kdtot", "T+M+kd")]
    bt = []
    for c, ref in [(c, r) for c, r in pairs if c in off and r in off]:
        R = off[ref].set_index("sid").sort_index()
        D = off[c].set_index("sid").loc[R.index]
        for sp in (["train", "dev"], ["dev"]):
            m = R.split.isin(sp).to_numpy()
            b = paired_bootstrap(R.y.to_numpy()[m], D.yhat_scale.to_numpy()[m], R.yhat_scale.to_numpy()[m], n=4000)
            row = {"config": c, "ref": ref, "split": "+".join(sp), "n": int(m.sum()), "delta": b["delta"],
                   "lo": b["lo"], "hi": b["hi"], "p_gt0": 1 - b["p_le0"]}
            ai = m & (mode.reindex(R.index).to_numpy() == "ai")
            ea = (D.y - D.yhat_scale).abs().to_numpy()[ai]
            eb = (R.y - R.yhat_scale).abs().to_numpy()[ai]
            idx = np.random.default_rng(0).integers(0, ai.sum(), (4000, ai.sum()))
            row["ai_dmae"] = ea.mean() - eb.mean()
            row["p_ai_better"] = float(((ea[idx].mean(1) - eb[idx].mean(1)) < 0).mean())
            bt.append(row)

    summ, bt, wt = pd.DataFrame(rows), pd.DataFrame(bt), pd.DataFrame(w_rows)
    summ.to_csv(out_dir / "summary.csv", index=False)
    bt.to_csv(out_dir / "bootstrap.csv", index=False)
    wt.to_csv(out_dir / "weights.csv", index=False)
    pd.concat([d.assign(config=k) for k, d in off.items()], ignore_index=True).to_csv(out_dir / "preds.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(summ.to_string(index=False))
        print(wt.to_string(index=False))
        print(bt.to_string(index=False))


if __name__ == "__main__":
    main()
