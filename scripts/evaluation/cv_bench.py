"""protocol=cv 的 Stage 1 benchmark：train+dev 合并 219 人 5 折，所有比较只看 OOF；test 只在 final 评估一次。

配置 key = <输入>_<提示词>_<变体>
  输入    R（检索前 6 个 Q-A）/ ALLQA（全部 Q-A 对）/ OFF（整份官方转写，不经过音频）
  提示词  v1（原来的：每个回答截到 150 词，超长从左截断）
          v2（角色 + 判分原则 + 逐题评分标准 + 说话人标签；回答不截断，超长按 token 预算删最不相关的证据）
  变体    base / bin（4 档区间任务）/ w（按总分加权）/ wbin
          tot（不逐题：一条提示词直接预测总分，LoRA + 回归头，见 src/stage1/total.py）
固定训练 2 个 epoch、不做早停（FIXED_EPOCHS；之前大多数模型的最佳 epoch 是 0-1，约 20 人的早停集噪声很大），
所以外层训练折全部用来训练。每个模型的 LoRA 存到 $WORK/edaic-cv/adapters/<key>_f<f>_s<s>/，final 时用来预测 test。

子命令
  tasks     [--keys ...]                     打印任务表（数组下标）
  run       --index i [--keys ...]           训练一个 (key, fold, seed)，OOF 概率写到 logs/cv/runs/
  zeroshot  [--keys ...]                     不训练：219 人上比较提示词（零样本），写 logs/cv/zeroshot.json
  aggregate [--ref KEY]                      OOF 指标（总体 / AI / WoZ / 原 train / 原 dev）+ bootstrap + 交叉拟合校准
  final     --key KEY [--calib var_match]    选定的配置在 test 上评估一次（写 TEST_EVALUATED.json，第二次拒绝）
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import N_ITEMS  # noqa: E402
from src.audio import find_audio  # noqa: E402
from src.config import load_config  # noqa: E402
from src.labels import load_labels  # noqa: E402

_spec = importlib.util.spec_from_file_location("b2", ROOT / "scripts/evaluation/bench2.py")
b2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b2)
s1b, log = b2.s1b, b2.log

OUT = ROOT / "logs/cv"
RUNS = OUT / "runs"
# Alex：$WORK；Helma 的计算节点看不到 $WORK，scripts/env.sh 会把 EDAIC_ADAPTERS 设成 Helma 的 workspace
ADAPTERS = Path(os.environ.get("EDAIC_ADAPTERS") or os.path.expandvars("$WORK/edaic-cv/adapters"))
N_FOLDS, FIXED_EPOCHS = 5, 2
INNER = 0.0 if FIXED_EPOCHS else 0.15          # 只有做早停时才需要折内早停集
DEFAULT_KEYS = ["ALLQA_v2_base", "OFF_v2_base", "R_v2_base", "ALLQA_v1_base", "OFF_v1_base", "R_v1_base",
                "ALLQA_v2_tot", "OFF_v2_tot"]
BANK = str(ROOT / "resources/ellie_questions_mined.csv")
TEACHER = str(ROOT / "logs/cv/teacher/gptoss_allqa_v2.npz")      # scripts/evaluation/teacher_gptoss.py 生成


def make_cfg(work: Path, key: str, seed: int = 0):
    inp, pv, var = key.split("_")
    o = [f"paths.interim={work / 'interim'}", f"paths.outputs={work / 'outputs'}",
         f"paths.features={work / 'features'}", f"preprocessing.ellie.question_bank={BANK}",
         f"stage1.model.base={s1b.MODEL}", "experiment.device=cuda", f"experiment.name={key}",
         f"experiment.seed={42 + 100 * seed}", "evaluation.protocol=cv",
         f"stage1.retrieval.encoder={s1b.QWEN_EMB}", f"stage1.prompt.version={pv}"]
    if FIXED_EPOCHS:
        o.append(f"stage1.train.fixed_epochs={FIXED_EPOCHS}")
    if inp == "R":
        o += ["stage1.input=retrieval", "stage1.model.max_length=4096"]   # 4096 只影响区间题（候选并集）
    elif inp == "ALLQA":
        o += ["stage1.input=all_qa", "stage1.model.max_length=4096", "stage1.train.eval_batch_sessions=2"]
    elif inp == "OFF":
        o += ["stage1.input=official", "stage1.model.max_length=5120", "stage1.train.eval_batch_sessions=1"]
    else:
        raise ValueError(key)
    if pv == "v2":
        o += ["stage1.model.max_answer_words=0",
              f"stage1.prompt.truncation={'middle' if inp == 'OFF' else 'priority'}"]
    if var in ("w", "wbin"):
        o.append("stage1.loss.sample_weight=lds")
    if var in ("bin", "wbin"):
        o.append("stage1.severity.enabled=true")
    if var == "tot":
        o.append("stage1.target=total")
    if var == "pcl":                     # PCL-C 辅助回归（只在训练时）
        o.append("stage1.loss.aux_pcl=0.5")
    if var == "kd":                      # gpt-oss-20b 零样本老师的逐题蒸馏
        o += [f"stage1.loss.distill_path={TEACHER}", "stage1.loss.distill_alpha=0.5"]
    # lc50 / lc75：学习曲线，只在 cmd_run 里对每折训练集分层抽样，配置不变
    cfg = load_config(str(ROOT / "config/default.yaml"), o)
    cfg.stage1.retrieval.query_instruction = s1b.QWEN_INSTR
    return cfg


def pool_and_folds(cfg):
    import pandas as pd

    from src.splits import folds_path, make_folds

    lab = load_labels(cfg)
    fp = folds_path(cfg)                                   # data/splits/folds_cv.csv（prepare_labels.py 生成）
    folds = pd.read_csv(ROOT / "data/splits" / fp.name) if (ROOT / "data/splits" / fp.name).exists() \
        else make_folds(lab, cfg)
    return lab, folds


def prepare_inputs(cfg, sids, need_ret=True):
    """Q-A 对（挖掘的问题库重判说话人）+ 检索。OFF 不需要 Q-A；ALLQA 的检索只用来决定超长时删哪些。"""
    ret = None
    if cfg.stage1.input != "official":
        audio = find_audio(cfg)
        s1b.build_qa(cfg, sids, audio, reassign=True)
        if need_ret:
            import torch

            from src.stage1.retrieval import build_retrieval

            ret = build_retrieval(cfg, sids, "cuda")
            torch.cuda.empty_cache()
    return ret


def task_list(keys, seeds):
    return [(k, f, s) for k in keys for s in seeds for f in range(N_FOLDS)]


# ------------------------------------------------------------------ run
def cmd_run(a):
    key, f, seed = task_list(a.keys, a.seeds)[a.index]
    tag = f"{key}_f{f}_s{seed}"
    runs, adapters = (Path(a.work) / "smoke_runs", Path(a.work) / "smoke_adapters") if a.smoke else (RUNS, ADAPTERS)
    dst = runs / f"{tag}.npz"
    if dst.exists():
        log("exists", dst)
        return
    work = Path(a.work) / f"cv_{tag}"
    cfg = make_cfg(work, key, seed)
    lab, folds = pool_and_folds(cfg)
    if a.smoke:                                   # 冒烟测试：30 人、1 个 epoch，结果不进 logs/cv
        folds = folds.groupby("fold").head(6).reset_index(drop=True)
        cfg.stage1.train.fixed_epochs = 1
    pool = folds.sid.tolist()
    log(f"task {tag}: pool {len(pool)}")
    ret = prepare_inputs(cfg, pool)

    import src.stage1.train as s1t

    tr = folds.loc[folds.fold != f, "sid"].tolist()
    va = folds.loc[folds.fold == f, "sid"].tolist()
    perm = np.random.default_rng(1000 * seed + f).permutation(tr).tolist()
    n_in = int(round(len(perm) * INNER))
    stop, fit = sorted(perm[:n_in]), sorted(perm[n_in:])
    var = key.split("_")[2]
    if var.startswith("lc"):                      # 学习曲线：按 PHQ 粗分箱分层抽取 frac 的训练集，OOF 折不变
        frac = int(var[2:]) / 100
        yb = np.digitize(lab.set_index("sid").loc[fit, "phq_total"].to_numpy(), [5, 10, 15])
        rng = np.random.default_rng(7000 + 1000 * seed + f)
        keep = []
        for b in np.unique(yb):
            ids = np.array(fit)[yb == b]
            keep += rng.choice(ids, max(1, int(round(frac * len(ids)))), replace=False).tolist()
        fit = sorted(keep)
        log(f"learning curve: {frac:.0%} of fold-train -> {len(fit)} sessions")
    t0 = time.time()
    s1dir = work / "stage1"
    s1t.run_fold(cfg, f, fit, stop, {"oof": va}, ret, lab, s1dir, "cuda")   # 不碰 test
    z = dict(np.load(s1dir / f"fold{f}" / "probs.npz"))
    hist = json.load(open(s1dir / f"fold{f}" / "history.json"))
    runs.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **{k: v for k, v in z.items() if not k.startswith("val_")},
             best_epoch=hist["best_epoch"], minutes=(time.time() - t0) / 60)
    ad = adapters / tag
    if ad.exists():
        shutil.rmtree(ad)
    shutil.copytree(s1dir / f"fold{f}" / "adapter", ad)
    y = lab.set_index("sid").loc[z["oof_sids"], "phq_total"].to_numpy()
    yhat = z["oof_total"] if "oof_total" in z else s1t.predict_total(cfg, z["oof_probs"], z.get("oof_bin"))
    from src.evaluation.metrics import ccc

    log(f"{tag}: best_epoch {hist['best_epoch']}  fold-OOF CCC {ccc(y, yhat):.3f}  MAE {np.abs(y - yhat).mean():.2f}"
        f"  {(time.time() - t0) / 60:.1f} min -> {dst}, adapter -> {ad}")


# ------------------------------------------------------------------ zero-shot
def cmd_zeroshot(a):
    import torch

    from src.stage1.dataset import Stage1Sessions
    from src.stage1.model import ItemScorer
    from src.stage1.train import predict, predict_total

    from scipy.stats import pearsonr, spearmanr

    work = Path(a.work) / "cv_zeroshot"
    cfg0 = make_cfg(work, a.keys[0])
    lab, folds = pool_and_folds(cfg0)
    pool = folds.sid.tolist()[: a.limit] if a.limit else folds.sid.tolist()
    y = lab.set_index("sid").loc[pool, "phq_total"].to_numpy(float)
    res, preds, rets, probs_all = {}, {}, {}, {}
    scorer = None
    tag = (f"_{a.tag}" if a.tag else "") + ("_limit" if a.limit else "")
    OUT.mkdir(parents=True, exist_ok=True)
    for key in a.keys:
        cfg = make_cfg(work, key)
        inp = key.split("_")[0]
        t0 = time.time()
        if inp not in rets:
            rets[inp] = prepare_inputs(cfg, pool)
            log(f"{key}: inputs (Q-A + retrieval) ready in {time.time() - t0:.0f}s")
        if scorer is None:
            t1 = time.time()
            scorer = ItemScorer(cfg, "cuda", with_lora=False)
            log(f"model loaded in {time.time() - t1:.0f}s")
        scorer.cfg = cfg
        t1 = time.time()
        ds = Stage1Sessions(cfg, pool, rets[inp], None)
        t2 = time.time()
        _ = [ds.get(i) for i in range(len(ds))]          # 先把提示词建好（tokenizer 计数也在这里），单独计时
        t3 = time.time()
        probs, pb = predict(scorer, ds, cfg.stage1.train.eval_batch_sessions, return_bin=True)
        t4 = time.time()
        log(f"{key}: dataset init {t2 - t1:.0f}s, prompt build {t3 - t2:.0f}s, GPU predict {t4 - t3:.0f}s")
        yh = predict_total(cfg, probs, pb)
        preds[key], probs_all[key] = yh, probs
        # 零样本整体偏高，CCC 主要反映尺度；Pearson / Spearman / AUROC 只看排序，更适合比较提示词
        res[key] = {"pool": b2.metrics(lab, pool, yh, probs), "truncation": ds.truncation_stats(),
                    "pearson": float(pearsonr(y, yh)[0]), "spearman": float(spearmanr(y, yh)[0]),
                    **subsets(lab, pool, yh)}
        t = res[key]["pool"]["total"]
        log("zeroshot", key, f"CCC {t['ccc']:.3f} r {res[key]['pearson']:.3f} rho {res[key]['spearman']:.3f} "
            f"AUROC {res[key]['pool']['binary_phq10']['auroc']:.3f} MAE {t['mae']:.2f} "
            f"pred_mean {res[key]['pool']['pred_mean']:.2f}", ds.truncation_stats())
        json.dump(res, open(OUT / f"zeroshot{tag}.json", "w"), indent=1, default=float)
        np.savez(OUT / f"zeroshot{tag}_preds.npz", sids=np.array(pool),          # 逐人预测，供交叉拟合校准 / 与微调对比
                 **{k: v for k, v in preds.items()}, **{f"{k}__probs": v for k, v in probs_all.items()})
        torch.cuda.empty_cache()
    res["bootstrap"] = b2.bootstrap(y, preds, a.ref if a.ref in preds else None)
    out = OUT / f"zeroshot{tag}.json"
    json.dump(res, open(out, "w"), indent=1, default=float)
    log("->", out)


# ------------------------------------------------------------------ aggregate
def subsets(lab, sids, yhat):
    """AI / WoZ，以及原来的 train / dev 部分。"""
    from src.evaluation.metrics import total_report

    L = lab.set_index("sid").loc[list(sids)]
    y = L.phq_total.to_numpy(float)
    out = {}
    for name, m in (("ai", L["mode"] == "ai"), ("woz", L["mode"] == "woz"),
                    ("orig_train", L["split"] == "train"), ("orig_dev", L["split"] == "dev")):
        m = m.to_numpy()
        if m.sum() >= 3:
            out[name] = total_report(y[m], yhat[m], [0, 5, 10, 15, 20, 25])
    return out


def load_key(key, seeds):
    import src.stage1.train as s1t

    files = {(f, s): RUNS / f"{key}_f{f}_s{s}.npz" for f in range(N_FOLDS) for s in seeds}
    ok_seeds = [s for s in seeds if all(files[(f, s)].exists() for f in range(N_FOLDS))]
    if not ok_seeds:
        return None
    cfg = make_cfg(Path("/tmp/cv_cfg"), key)
    sids, probs, fold, bins, tots = [], [], [], [], []
    for f in range(N_FOLDS):
        zs = [dict(np.load(files[(f, s)])) for s in ok_seeds]
        sids += zs[0]["oof_sids"].tolist()
        fold += [f] * len(zs[0]["oof_sids"])
        if "oof_total" in zs[0]:                       # target=total：直接是总分
            tots.append(np.mean([z["oof_total"] for z in zs], 0))
            continue
        probs.append(np.mean([z["oof_probs"] for z in zs], 0))
        if "oof_bin" in zs[0]:
            bins.append(np.mean([z["oof_bin"] for z in zs], 0))
    if tots:
        yh = np.concatenate(tots)
        return {"sids": np.array(sids), "fold": np.array(fold), "probs": None, "bin": None, "seeds": ok_seeds,
                "yhat": yh}
    probs = np.concatenate(probs)
    pb = np.concatenate(bins) if bins else None
    return {"sids": np.array(sids), "fold": np.array(fold), "probs": probs, "bin": pb, "seeds": ok_seeds,
            "yhat": s1t.predict_total(cfg, probs, pb)}


def cross_fit_calib(y, yhat, fold):
    """方差匹配校准，交叉拟合：每折用其余 4 折的 OOF 拟合，避免在同一批数据上拟合又评估。"""
    out = np.zeros_like(yhat)
    for f in np.unique(fold):
        m = fold == f
        s = y[~m].std() / max(yhat[~m].std(), 1e-6)
        out[m] = y[~m].mean() + s * (yhat[m] - yhat[~m].mean())
    return np.clip(out, 0, 24)


def cmd_aggregate(a):
    from src.evaluation.metrics import ccc

    cfg = make_cfg(Path("/tmp/cv_cfg"), "OFF_v2_base")
    lab, folds = pool_and_folds(cfg)
    labi = lab.set_index("sid")
    keys = sorted({p.name.rsplit("_f", 1)[0] for p in RUNS.glob("*.npz")})
    res, preds, ref_sids = {"protocol": "cv (train+dev 219, 5 folds)", "keys": {}}, {}, None
    for key in keys:
        P = load_key(key, a.seeds)
        if P is None:
            continue
        order = np.argsort(P["sids"])
        sids, yhat, fold = P["sids"][order], P["yhat"][order], P["fold"][order]
        y = labi.loc[sids, "phq_total"].to_numpy(float)
        yc = cross_fit_calib(y, yhat, fold)
        Z = [dict(np.load(p)) for p in RUNS.glob(f"{key}_f*_s*.npz")]
        res["keys"][key] = {"seeds": P["seeds"],
                            "oof": b2.metrics(lab, sids, yhat, None if P["probs"] is None else P["probs"][order]),
                            **subsets(lab, sids, yhat), "calibrated_oof": b2.metrics(lab, sids, yc)["total"],
                            "calibrated_subsets": subsets(lab, sids, yc),
                            "best_epochs": [int(z["best_epoch"]) for z in Z],
                            "minutes_per_run": float(np.mean([z["minutes"] for z in Z]))}
        preds[key], preds[key + "+calib"] = yhat, yc
        ref_sids = sids if ref_sids is None else ref_sids
        assert (ref_sids == sids).all()
        t, c = res["keys"][key]["oof"]["total"], res["keys"][key]["calibrated_oof"]
        sub = res["keys"][key]
        log(f"{key:15s} OOF CCC {t['ccc']:.3f} MAE {t['mae']:.2f} | AI {sub['ai']['ccc']:.3f} WoZ {sub['woz']['ccc']:.3f}"
            f" | calib CCC {c['ccc']:.3f} MAE {c['mae']:.2f} MAE15+ {np.mean([c['binned_mae'][k] for k in ('15-19', '20-24')]):.2f}")
    if preds:
        y = labi.loc[ref_sids, "phq_total"].to_numpy(float)
        ref = a.ref if a.ref in preds else None
        res["bootstrap"] = b2.bootstrap(y, preds, ref)
        for key in list(res["keys"]):              # 校准相对未校准
            res["bootstrap"][key + "+calib"][f"dccc_vs_{key}"] = b2.bootstrap(
                y, {key: preds[key], key + "+calib": preds[key + "+calib"]}, key)[key + "+calib"][f"dccc_vs_{key}"]
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=float)
    log("->", OUT / "results.json")


# ------------------------------------------------------------------ final
def cmd_final(a):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from src.splits import guard_test_once
    from src.stage1.dataset import Stage1Sessions
    from src.stage1.model import ItemScorer
    from src.stage1.train import predict, predict_total

    work = Path(a.work) / "cv_final"
    cfg = make_cfg(work, a.key)
    cfg.evaluation.final = True
    lab, folds = pool_and_folds(cfg)
    test = lab.loc[lab.split == "test", "sid"].tolist()
    if cfg.stage1.input != "official":
        missing = [s for s in test if not (ROOT / f"data/interim/transcripts/{s}.json").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} 个 test session 还没有预处理（transcripts）：{missing[:8]} ...")
    P = load_key(a.key, a.seeds)
    if P is None:
        raise SystemExit(f"{a.key} 的 OOF 结果不全")
    guard_test_once(cfg, OUT / "final", a.key)                # 从这里开始算 "看过 test"
    ret = prepare_inputs(cfg, test)
    ds = Stage1Sessions(cfg, test, ret, None)
    scorer = ItemScorer(cfg, "cuda", with_lora=True)
    is_total = cfg.stage1.get("target", "items") == "total"
    all_p, all_b, all_t = [], [], []
    for s in P["seeds"]:
        for f in range(N_FOLDS):
            ad = ADAPTERS / f"{a.key}_f{f}_s{s}"
            set_peft_model_state_dict(scorer.model, load_file(str(ad / "adapter_model.safetensors")))
            if is_total:
                from src.stage1.total import load_head, predict_totals

                head = load_head(ad / "total_head.pt", scorer._parts()[1].weight.shape[1], "cuda")
                all_t.append(predict_totals(scorer, head, ds, cfg.stage1.train.eval_batch_sessions))
            else:
                p, b = predict(scorer, ds, cfg.stage1.train.eval_batch_sessions, return_bin=True)
                all_p.append(p)
                if b is not None:
                    all_b.append(b)
            log(f"test predicted with fold {f} seed {s}")
    probs = None if is_total else np.mean(all_p, 0)
    pb = np.mean(all_b, 0) if all_b else None
    yhat = np.mean(all_t, 0) if is_total else predict_total(cfg, probs, pb)
    labi = lab.set_index("sid")
    yo = labi.loc[P["sids"], "phq_total"].to_numpy(float)       # 校准参数只用 OOF（train+dev）拟合
    s = yo.std() / max(P["yhat"].std(), 1e-6)
    yc = np.clip(yo.mean() + s * (yhat - P["yhat"].mean()), 0, 24)
    out = {"key": a.key, "n_test": len(test), "seeds": P["seeds"], "raw": b2.metrics(lab, test, yhat, probs),
           "calibrated(var_match, fit on OOF)": b2.metrics(lab, test, yc), "calib_scale": s,
           "truncation": ds.truncation_stats(),
           "bootstrap": b2.bootstrap(labi.loc[test, "phq_total"].to_numpy(float), {"raw": yhat, "calib": yc}, "raw")}
    json.dump(out, open(OUT / "final" / f"test_{a.key}.json", "w"), indent=1, default=float)
    np.savez(OUT / "final" / f"test_{a.key}_pred.npz", sids=np.array(test), yhat=yhat, ycal=yc,
             **({} if probs is None else {"probs": probs}))
    for name, d in (("raw", out["raw"]), ("calibrated", out["calibrated(var_match, fit on OOF)"])):
        t = d["total"]
        log(f"TEST {a.key} {name}: CCC {t['ccc']:.3f} RMSE {t['rmse']:.2f} MAE {t['mae']:.2f} "
            f"AUROC {d['binary_phq10']['auroc']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tasks", "run", "zeroshot", "aggregate", "final"])
    ap.add_argument("--keys", nargs="*", default=DEFAULT_KEYS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--ref", default="R_v1_base")
    ap.add_argument("--limit", type=int, default=None, help="zeroshot 调试：只用前 N 个 session")
    ap.add_argument("--tag", default="", help="zeroshot 输出文件后缀（多个作业并行时区分）")
    ap.add_argument("--smoke", action="store_true", help="run 冒烟测试：每折 6 人、1 个 epoch，结果写到 --work")
    ap.add_argument("--work", default=os.environ.get("TMPDIR", "/tmp"))
    a = ap.parse_args()
    if a.cmd == "tasks":
        for i, t in enumerate(task_list(a.keys, a.seeds)):
            print(i, *t)
    elif a.cmd == "run":
        a.index = a.index if a.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        cmd_run(a)
    elif a.cmd == "zeroshot":
        cmd_zeroshot(a)
    elif a.cmd == "aggregate":
        cmd_aggregate(a)
    else:
        cmd_final(a)


if __name__ == "__main__":
    main()
