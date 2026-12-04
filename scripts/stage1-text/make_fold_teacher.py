"""蒸馏用的每折老师文件：老师第 f 折模型对第 f 折训练样本（不含第 f 折验证样本）的预测，多个 run（seed）取平均。

用法:
  python scripts/stage1-text/make_fold_teacher.py --config config/qwen4b/W_fixed2_rs.yaml \
      --runs outputs/W_fixed2_rs_s42 outputs/W_fixed2_rs_s43 outputs/W_fixed2_rs_s44 \
      --out outputs/distill_teacher/q4_rs

输出 <out>/fold{f}.npz：sids [N]、probs [N, 8, 4]、fold、runs。供学生模型按折读取老师的逐题软标签
（轻量模型 S4；服务器上已有 outputs/distill_teacher/q4_rs，由 4B W_fixed2_rs 三个 seed 生成）。

为什么不直接用 teacher_oof.npz：那里每人的概率来自"没见过他"的那一折模型，而那个模型训练时见过学生当前的验证折，
验证集的标签信息会通过老师间接进到学生的训练目标里。这里第 f 折的软标签只来自老师第 f 折模型，它没见过第 f 折验证样本。

--config 必须是老师训练时的配置（读法 readout / readout_space、底座），和学生的配置无关。脚本会用同一个 adapter
重新预测第 f 折验证样本，和训练时存下的 fold{f}/probs.npz 比对：配置不对（比如读法不同）会对不上，直接报错。
最后打印软度：样本内（老师见过的训练样本）和 OOF 的平均最大概率、熵、总分 CCC。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402

from src.config import base_argparser, config_from_args, resolve  # noqa: E402
from src.evaluation.metrics import ccc  # noqa: E402
from src.labels import load_labels  # noqa: E402
from src.sessions import available_sids  # noqa: E402
from src.splits import fold_ids, load_folds  # noqa: E402

MAX_VAL_DIFF = 0.15   # 重新预测的验证折概率和训练时存的相比，允许的最大绝对差（bf16 不同算子的噪声约 0.06–0.09）


def softness(probs: np.ndarray, y_total: np.ndarray) -> str:
    h = -(probs * np.log(probs.clip(1e-9))).sum(-1)
    tot = (probs * np.arange(4)).sum(-1).sum(-1)
    return (f"mean max-prob {probs.max(-1).mean():.3f}  entropy {h.mean():.3f} (max {np.log(4):.3f})  "
            f"total CCC {ccc(y_total, tot):.3f}")


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--runs", nargs="+", required=True, help="老师各 seed 的输出目录（含 stage1/fold{f}/adapter）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = config_from_args(args)

    import torch
    from peft import PeftModel

    from src.stage1.model import ItemScorer
    from src.stage1.dataset import Stage1Sessions
    from src.stage1.train import predict

    lab = load_labels(cfg)
    folds = load_folds(cfg)
    folds = folds[folds.sid.isin(set(available_sids(cfg, lab, "train")))]
    y = lab.set_index("sid").phq_total
    n_folds, bs = cfg.splits.n_folds, cfg.stage1.train.eval_batch_sessions
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sc = ItemScorer(cfg, cfg.experiment.device, with_lora=False)
    base = sc.model
    acc = {f: [] for f in range(n_folds)}
    oof_sids, oof_probs = [], []
    for run in args.runs:
        s1 = resolve(run) / "stage1"
        for f in range(n_folds):
            tr, va = fold_ids(folds, f)
            saved = np.load(s1 / f"fold{f}" / "probs.npz")
            if sorted(saved["val_sids"].astype(int).tolist()) != sorted(int(s) for s in va):
                raise ValueError(f"{s1}/fold{f} 的验证样本和当前 folds.csv 不一致")
            sc.model = PeftModel.from_pretrained(base, s1 / f"fold{f}" / "adapter").eval()
            p_va = predict(sc, Stage1Sessions(cfg, [int(s) for s in saved["val_sids"]], None, None), bs)
            diff = float(np.abs(p_va - saved["val_probs"]).max())
            if diff > MAX_VAL_DIFF:
                raise ValueError(f"{s1}/fold{f}：重新预测的验证折和训练时存的差 {diff:.3f}，"
                                 f"--config 大概不是老师训练时的配置（读法？底座？）")
            acc[f].append(predict(sc, Stage1Sessions(cfg, list(tr), None, None), bs))
            oof_sids += saved["val_sids"].astype(int).tolist()
            oof_probs.append(saved["val_probs"])
            print(f"{run} fold{f}: train {len(tr)}  val check max|diff| {diff:.3f}", flush=True)
            base = sc.model.unload()
            torch.cuda.empty_cache()

    ins_sids, ins_probs = [], []
    for f in range(n_folds):
        tr, _ = fold_ids(folds, f)
        p = np.mean(acc[f], axis=0).astype(np.float32)
        np.savez(out / f"fold{f}.npz", sids=np.array(tr, dtype=np.int64), probs=p, fold=f, runs=np.array(args.runs))
        ins_sids += list(tr)
        ins_probs.append(p)
    ins = np.concatenate(ins_probs)
    oof = np.concatenate(oof_probs)
    print(f"\n老师 {len(args.runs)} 个 run 平均 -> {out}/fold0..{n_folds - 1}.npz")
    print("样本内（每折训练样本，蒸馏用的就是这个）:", softness(ins, y.loc[ins_sids].to_numpy()))
    print("OOF（单个 run，训练时存的验证折）       :", softness(oof, y.loc[oof_sids].to_numpy()))


if __name__ == "__main__":
    main()
