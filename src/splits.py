"""Stratified K-fold split (shared by Stage 1 and Stage 2) + 评估协议。

evaluation.protocol
  dev  （原来的）train 163 人做 5 折，dev 56 人用来比较 / 选择，test 不用
  cv   train + dev 合并 219 人做 5 折，所有比较 / 选择只看 OOF；test 56 人只在 evaluation.final=true 时评估一次
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import Cfg, resolve


def _strata(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].astype(str).agg("|".join, axis=1)


def protocol(cfg: Cfg) -> str:
    p = cfg.evaluation.get("protocol", "dev")
    if p not in ("dev", "cv"):
        raise ValueError(f"evaluation.protocol must be dev or cv, got {p}")
    return p


def pool_splits(cfg: Cfg) -> list[str]:
    """参与 K 折的 split。"""
    return ["train", "dev"] if protocol(cfg) == "cv" else ["train"]


def report_splits(cfg: Cfg) -> list[str]:
    """K 折之外要出预测 / 指标的 split。test 只在 evaluation.final=true 时出现。"""
    out = ["dev"] if protocol(cfg) == "dev" else []
    if cfg.evaluation.get("final", False):
        out.append("test")
    return out


def guard_test_once(cfg: Cfg, out_dir: Path, tag: str) -> None:
    """test 只评估一次：第一次写一个标记文件，再次评估会报错（evaluation.allow_retest=true 才放行）。"""
    import json
    import time

    out_dir.mkdir(parents=True, exist_ok=True)
    mark = out_dir / "TEST_EVALUATED.json"
    if mark.exists() and not cfg.evaluation.get("allow_retest", False):
        raise RuntimeError(f"test 已经评估过（{mark}）。确实要再评估，请设 evaluation.allow_retest=true，"
                           f"并在论文里说明。")
    with open(mark, "w") as f:
        json.dump({"tag": tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "experiment": cfg.experiment.name}, f)


def make_folds(lab: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    sc = cfg.splits
    tr = lab[lab["split"].isin(pool_splits(cfg))].copy()
    tr["phq_bin"] = np.digitize(tr["phq_total"], sc.phq_bin_edges[1:-1])
    tr["phq_bin3"] = np.digitize(tr["phq_total"], [5, 10])        # 粗分箱 0-4 / 5-9 / >=10，配合 mode 分层
    cols = list(sc.stratify_by_cv if protocol(cfg) == "cv" and sc.get("stratify_by_cv") else sc.stratify_by)
    # 某层人数少于折数时，从后往前去掉分层变量
    while cols:
        strata = _strata(tr, cols)
        if strata.value_counts().min() >= sc.n_folds:
            break
        cols = cols[:-1]
    strata = _strata(tr, cols) if cols else pd.Series("all", index=tr.index)
    skf = StratifiedKFold(n_splits=sc.n_folds, shuffle=True, random_state=sc.seed)
    tr["fold"] = -1
    for f, (_, idx) in enumerate(skf.split(tr, strata)):
        tr.iloc[idx, tr.columns.get_loc("fold")] = f
    tr.attrs["stratify_cols_used"] = cols
    return tr[["sid", "split", "fold", "phq_total", "gender", "mode"]].reset_index(drop=True)


def folds_path(cfg: Cfg) -> Path:
    return resolve(cfg.paths.splits) / ("folds.csv" if protocol(cfg) == "dev" else "folds_cv.csv")


def load_folds(cfg: Cfg) -> pd.DataFrame:
    p = folds_path(cfg)
    if not p.exists():
        raise FileNotFoundError(f"{p} 不存在，先运行 scripts/preprocessing/prepare_labels.py")
    return pd.read_csv(p)


def fold_ids(folds: pd.DataFrame, f: int) -> tuple[list[int], list[int]]:
    """(train sids, val sids) for fold f."""
    return folds.loc[folds.fold != f, "sid"].tolist(), folds.loc[folds.fold == f, "sid"].tolist()
