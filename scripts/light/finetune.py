"""整场访谈 + GTE-ModernBERT 注意力 LoRA（官方 5 折），训练 KD-Total 学生和它的对照。

  python scripts/light/finetune.py --config config/light/base.yaml --name ftkd --variants lora lora_kd lora_kdtot \\
      --seeds 42 43 44

变体（同一编码器、同一预测头、同样的步数，只差监督）：
  lora        真实条目标签（R4 的 stage1_loss）
  lora_kd     只用教师软标签：KL + 总分项（冻结 Qwen3-4B 整场零样本 8×4 分布，qwen4b-ctx 缓存的 zs/whole；不用 PHQ 标签）
  lora_kdtot  KD-Total：只用教师期望总分的平方误差 lambda_sum·(学生期望总分 − 教师期望总分)²/8
每个 (变体, seed, 折) 的结果单独存在 parts/ 下，重新提交会跳过已完成的部分；汇总时读 parts/ 里的全部变体
（包括以前的实验留下的），所以 preds.csv 不会丢掉旧变体。
train 是 OOF（各 seed 平均）；dev / test 是 5 个折模型 × 各 seed 的平均。scale 校准和 Stage 1 一样：
train 按折 cross-fit，dev / test 用全部 train OOF 拟合。fit = 训练集上的拟合（判断欠拟合，不是评估）。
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
from src.labels import ITEM_COLS, load_labels  # noqa: E402
from src.light.finetune import run_lora  # noqa: E402
from src.light.fit import total_metrics  # noqa: E402
from src.splits import load_folds  # noqa: E402
from src.stage1.calibrate import calibrate_totals  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e123 import load_zs_probs, zs_expected_total  # noqa: E402

KD_PARTS = {"lora": None, "lora_kd": "both", "lora_kdtot": "total"}      # None = 真实标签
VARIANTS = tuple(KD_PARTS)
HEAD = "independent"                                                      # parts 文件名沿用以前的头名


def tokenize(model_name: str, texts: list[str], max_len: int) -> tuple[list[torch.Tensor], int]:
    """超长时截访谈尾部，保留最后的 [SEP]。"""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    ids, cut = [], 0
    for t in texts:
        full = tok(t, add_special_tokens=True)["input_ids"]
        cut += len(full) > max_len
        ids.append(torch.tensor(full[:max_len - 1] + full[-1:] if len(full) > max_len else full))
    return ids, cut


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--name", default="ftkd")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--report-test", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    hp = dict(cfg.light.ft)
    hp["lora"] = dict(hp["lora"])
    device = cfg.experiment.device if torch.cuda.is_available() else "cpu"
    out_dir = exp_dir(cfg, args.name)
    parts = out_dir / "parts"
    parts.mkdir(exist_ok=True)
    save_config(cfg, out_dir)

    lab = load_labels(cfg)
    units = json.load(open(resolve(cfg.paths.features) / "light" / "units.json"))["sessions"]
    ok = lab[lab.sid.astype(str).isin(units.keys()) & lab.phq_total.notna()].reset_index(drop=True)
    sids, split = ok.sid.to_numpy(), ok.split.to_numpy()
    y_total, y_items = ok.phq_total.to_numpy(float), ok[ITEM_COLS].to_numpy(float)
    ids, cut = tokenize(hp["model"], [units[str(s)]["whole"][0] for s in sids], hp["max_len"])
    np.save(out_dir / "sids.npy", sids)
    lens = np.array([len(x) for x in ids])
    print(f"[data] {len(ok)} 人 {ok.split.value_counts().to_dict()}；token 中位数 {np.median(lens):.0f}，最大 {lens.max()}，"
          f"截断 {cut} 个；device={device}", flush=True)

    folds = load_folds(cfg).set_index("sid")["fold"]
    fold = np.array([int(folds.get(s, -1)) for s in sids])
    trn = np.where(split == "train")[0]
    ev_splits = ["dev", "test"] if args.report_test else ["dev"]
    ev_all = np.concatenate([np.where(split == s)[0] for s in ev_splits])
    fold_ids = args.folds if args.folds is not None else sorted(set(fold[trn]))

    soft = None
    if any(KD_PARTS[v] for v in args.variants):
        soft = load_zs_probs(cfg, sids)
        t_tot = zs_expected_total(soft)
        print(f"[kd] 教师零样本期望总分：train CCC {total_metrics(y_total[trn], t_tot[trn])['ccc']:.3f}，"
              f"均值 {t_tot[trn].mean():.2f}（真实 {y_total[trn].mean():.2f}）", flush=True)

    log_path = out_dir / "train_log.csv"
    for v in args.variants:
        for seed in args.seeds:
            for f in fold_ids:
                pf = parts / f"{v}_{HEAD}_s{seed}_f{f}.npz"
                if pf.exists():
                    continue
                tr, va = trn[fold[trn] != f], trn[fold[trn] == f]
                ev = np.concatenate([va, ev_all])
                tag = {"variant": v, "seed": seed, "fold": f}
                log: list = []
                t = time.time()
                o = run_lora(hp["model"], ids, tr, ev, y_items, y_total, {**hp, "kd_parts": KD_PARTS[v]}, seed,
                             device, log, tag, soft if KD_PARTS[v] else None)
                np.savez(pf, ev_idx=ev, tr_idx=tr, **{k: np.asarray(val) for k, val in o.items()})
                lg = pd.DataFrame(log)
                lg["sec"] = time.time() - t
                lg.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
                print(f"[{v} seed {seed} fold {f}] {time.time() - t:.0f}s  loss "
                      f"{log[0]['loss']:.3f} -> {log[-1]['loss']:.3f}  ({log[-1]['steps']} 步)", flush=True)

    summarize(out_dir, sids, split, fold, y_total, y_items, ev_splits)


def summarize(out_dir, sids, split, fold, y_total, y_items, ev_splits):
    """parts/ 里的每个变体：OOF + dev（+ test）汇总、scale 校准，写 summary.csv 和 preds.csv。"""
    rows, pred_rows = [], []
    found = sorted({p.name.split(f"_{HEAD}_s")[0] for p in (out_dir / "parts").glob(f"*_{HEAD}_s*_f*.npz")})
    trn = np.where(split == "train")[0]
    ev_idx = {s: np.where(split == s)[0] for s in ev_splits}
    for v in found:
        n = len(sids)
        acc = {k: [[] for _ in range(n)] for k in ("oof", "ev", "fit")}
        items = {k: [[] for _ in range(n)] for k in ("oof", "ev")}
        for p in sorted((out_dir / "parts").glob(f"{v}_{HEAD}_s*_f*.npz")):
            z = np.load(p)
            ev, tr = z["ev_idx"], z["tr_idx"]
            n_va = int(np.sum(split[ev] == "train"))
            exp = (z["ev_probs"] * np.arange(4)).sum(-1) if z["ev_probs"].size else None
            for j, i in enumerate(ev):
                key = "oof" if j < n_va else "ev"
                acc[key][i].append(z["ev_total"][j])
                if exp is not None:
                    items[key][i].append(exp[j])
            for j, i in enumerate(tr):
                acc["fit"][i].append(z["fit_total"][j])
        mean = {k: np.array([np.mean(a) if a else np.nan for a in acc[k]]) for k in acc}
        imean = {k: np.array([np.mean(a, 0) if a else np.full(8, np.nan) for a in items[k]]) for k in items}
        if np.isnan(mean["oof"][trn]).any() or any(np.isnan(mean["ev"][i]).any() for i in ev_idx.values()):
            print(f"[summary] {v}: 还有折没跑完，跳过")
            continue
        cal_tr, cal_ev, _ = calibrate_totals(mean["oof"][trn], y_total[trn], fold[trn],
                                             {s: mean["ev"][i] for s, i in ev_idx.items()}, "scale")
        name = f"gte/whole/{v}/{HEAD}"
        sets = [("train", trn, mean["oof"][trn], cal_tr, imean["oof"][trn])]
        sets += [(s, i, mean["ev"][i], cal_ev[s], imean["ev"][i]) for s, i in ev_idx.items()]
        for s, idx, raw, cal, ih in sets:
            for c, yh in (("raw", raw), ("scale", cal)):
                rows.append({"config": name, "split": s, "cal": c, "n": len(idx),
                             **total_metrics(y_total[idx], yh, y_items[idx], None if np.isnan(ih).all() else ih)})
            for j, i in enumerate(idx):
                pred_rows.append({"config": name, "split": s, "sid": sids[i], "y": y_total[i], "yhat": raw[j],
                                  "yhat_scale": cal[j]})
        rows.append({"config": name, "split": "fit(in-sample)", "cal": "raw", "n": len(trn),
                     **total_metrics(y_total[trn], mean["fit"][trn])})
    if not rows:
        return
    s = pd.DataFrame(rows)
    s.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out_dir / "preds.csv", index=False)
    cols = [c for c in ["config", "split", "cal", "ccc", "r", "mae", "slope", "sd_ratio", "err_15-19", "item_mae"]
            if c in s]
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(s[cols].to_string(index=False))


if __name__ == "__main__":
    main()
