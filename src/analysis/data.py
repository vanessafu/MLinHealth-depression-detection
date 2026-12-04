"""标签、每个 session 的文本特征、OOF 预测的加载。"""
from __future__ import annotations

import glob
import json
import re
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/analysis"
CACHE = OUT / "cache"
RUNS = ROOT / "logs/cv/runs"
TEACHER = ROOT / "logs/cv/teacher/gptoss_allqa_v2.npz"
INTERIM = ROOT / "data/interim"
# ALLQA 实际输入（scripts/analysis/rebuild_allqa_inputs.py 生成）；没有时退回旧的 norapport（会警告）
QA_DIR = INTERIM / "analysis_allqa/qa_pairs/norapport"
QA_DIR_FALLBACK = INTERIM / "qa_pairs/norapport"
TRANSCRIPT_DIR = INTERIM / "analysis_allqa/transcripts"      # 说话人重判后的 WhisperX 转写
TRANSCRIPT_DIR_FALLBACK = INTERIM / "transcripts"

N_ITEMS = 8
ITEMS = [f"item{k}" for k in range(1, N_ITEMS + 1)]
ITEM_NAMES = ["NoInterest", "Depressed", "Sleep", "Tired", "Appetite", "Failure", "Concentration", "Psychomotor"]
ITEM_LABEL = {f"item{k + 1}": f"{k + 1} {n}" for k, n in enumerate(ITEM_NAMES)}
BIN_EDGES = [0, 5, 10, 15, 20, 25]
BIN_LABELS = ["0–4", "5–9", "10–14", "15–19", "20–24"]
N_FOLDS = 5

# 集成：成员 key 的 OOF 预测取平均（逐题期望也取平均）。ENS3 的成员在代码里没有固定写法，按报告里出现的三个最好的
# 单模型来定义；如果你的 ENS3 是别的组合，在 notebook 开头改 ENSEMBLES 即可。
ENSEMBLES = {
    "ENS3": ["ALLQA_v1_base", "ALLQA_v2_base", "OFF_v1_base"],
    "ENS_ALLQA_v1+v2": ["ALLQA_v1_base", "ALLQA_v2_base"],
    "ENS_ALLQA_v1+OFF_v1": ["ALLQA_v1_base", "OFF_v1_base"],
}


def phq_bin(y) -> pd.Categorical:
    return pd.cut(np.asarray(y, float), BIN_EDGES, right=False, labels=BIN_LABELS)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", str(text))


# ====================================================================== 标签
def load_labels(include_test: bool = False) -> pd.DataFrame:
    """一行一个 session：sid, split, gender, mode(ai/woz), phq_total, phq_binary, item1..8, age, PTSD_severity, fold, bin。

    PHQ 总分 / 逐题来自 data/splits/labels_merged.csv（prepare_labels.py 生成，逐题用修正过 485/486 的
    Detailed_PHQ8_Labels_all.csv）；年龄 / PCL-C 来自 data/labels/detailed_lables.csv；fold 来自 folds_cv.csv。
    """
    lab = pd.read_csv(ROOT / "data/splits/labels_merged.csv")
    det = pd.read_csv(ROOT / "data/labels/detailed_lables.csv").rename(columns={"Participant": "sid"})
    lab = lab.merge(det[["sid", "age", "PTSD_severity", "PTSD_label"]], on="sid", how="left")
    folds = pd.read_csv(ROOT / "data/splits/folds_cv.csv")[["sid", "fold"]]
    lab = lab.merge(folds, on="sid", how="left")
    if not include_test:
        lab = lab[lab.split.isin(["train", "dev"])]
        lab["fold"] = lab["fold"].astype(int)
    lab["bin"] = phq_bin(lab.phq_total)
    lab["gender"] = lab["gender"].astype(str).str.strip().str.lower()
    return lab.sort_values("sid").reset_index(drop=True)


def label_audit() -> dict[str, pd.DataFrame]:
    """缺失 / 异常标签检查。每一项返回一个 DataFrame（空 = 没问题）。

    - files:          每个标签文件的人数
    - missing:        合并表里的缺失值
    - out_of_range:   逐题不在 {0,1,2,3}、总分不在 [0,24]、年龄不合理
    - sum_mismatch:   逐题之和 != PHQ_Score（每个来源文件分别查）
    - binary_mismatch PHQ_Binary != (PHQ_Score >= 10)
    - file_disagree:  同一个人在不同文件里的分数不一致
    - duplicates:     重复的 Participant_ID
    """
    L = ROOT / "data/labels"
    split = pd.concat([pd.read_csv(L / f"{s}_split.csv").assign(split=s) for s in ("train", "dev", "test")],
                      ignore_index=True).rename(columns={"Participant_ID": "sid"})
    off = pd.read_csv(L / "Detailed_PHQ8_Labels.csv").rename(columns={"Participant_ID": "sid"})
    fixed = pd.read_csv(L / "Detailed_PHQ8_Labels_all.csv").rename(columns={"Participant_ID": "sid"})
    det = pd.read_csv(L / "detailed_lables.csv").rename(columns={"Participant": "sid"})
    icols_off = [c for c in off.columns if c.startswith("PHQ_8") and c != "PHQ_8Total"]
    icols_det = [c for c in det.columns if c.startswith("PHQ8_")]
    lab = load_labels(include_test=True)

    out = {"files": pd.DataFrame({"file": ["*_split.csv", "Detailed_PHQ8_Labels.csv (official)",
                                           "Detailed_PHQ8_Labels_all.csv (fixed)", "detailed_lables.csv",
                                           "labels_merged.csv"],
                                  "n": [len(split), len(off), len(fixed), len(det), len(lab)]})}
    cols = ["phq_total", "phq_binary", *ITEMS, "gender", "age"]
    miss = lab[cols].isna()
    out["missing"] = lab.loc[miss.any(axis=1), ["sid", "split", *cols]]
    bad = (~lab[ITEMS].isin([0, 1, 2, 3])).any(axis=1) | ~lab.phq_total.between(0, 24) | \
        ~lab.age.between(16, 100) | ~lab.gender.isin(["male", "female"])
    out["out_of_range"] = lab.loc[bad, ["sid", "split", "phq_total", *ITEMS, "age", "gender"]]

    rows = []
    for name, df, ic, tot in (("official Detailed_PHQ8_Labels", off, icols_off, None),
                              ("fixed Detailed_PHQ8_Labels_all", fixed, icols_off, None),
                              ("detailed_lables", det, icols_det, None),
                              ("labels_merged", lab, ITEMS, "phq_total")):
        m = df[["sid", *ic]].merge(split[["sid", "PHQ_Score"]], on="sid", how="inner")
        s = m[ic].sum(axis=1)
        for sid, a, b in zip(m.sid, s, m.PHQ_Score):
            if a != b:
                rows.append({"source": name, "sid": sid, "item_sum": a, "PHQ_Score(split csv)": b})
    out["sum_mismatch"] = pd.DataFrame(rows)
    out["binary_mismatch"] = split.loc[(split.PHQ_Score >= 10).astype(int) != split.PHQ_Binary,
                                       ["sid", "split", "PHQ_Score", "PHQ_Binary"]]
    m = off[["sid", *icols_off]].merge(fixed[["sid", *icols_off]], on="sid", suffixes=("_off", "_fix"))
    dis = [sid for sid, r in m.set_index("sid").iterrows()
           if any(r[f"{c}_off"] != r[f"{c}_fix"] for c in icols_off)]
    out["file_disagree"] = pd.DataFrame({"sid": dis, "note": "official vs fixed item scores differ"})
    dup = [(n, s) for n, df in (("split", split), ("official", off), ("detailed", det))
           for s in df.sid[df.sid.duplicated()]]
    out["duplicates"] = pd.DataFrame(dup, columns=["file", "sid"])
    return out


# ====================================================================== 原始文件
@lru_cache(maxsize=None)
def _official_paths() -> dict[int, Path]:
    out = {}
    for p in glob.glob(str(ROOT / "data/raw/**/*_Transcript.csv"), recursive=True):
        m = re.match(r"(\d+)_Transcript", Path(p).stem)
        if m:
            out[int(m.group(1))] = Path(p)
    return out


def load_official(sid: int) -> pd.DataFrame:
    """E-DAIC 官方转写（受访者麦克风上的 ASR，句级，带 Confidence；无说话人标签）。"""
    p = _official_paths().get(int(sid))
    if p is None:
        return pd.DataFrame(columns=["start", "end", "text", "conf"])
    d = pd.read_csv(p).rename(columns={"Start_Time": "start", "End_Time": "end", "Text": "text",
                                       "Confidence": "conf"})
    d["text"] = d["text"].fillna("").astype(str).str.strip()
    return d[d.text != ""].reset_index(drop=True)


def _dir_or_fallback(main: Path, fb: Path, what: str) -> Path:
    if main.exists() and any(main.glob("*.json")):
        return main
    warnings.warn(f"{main} 不存在：{what} 退回 {fb}（和 ALLQA 的实际输入不同）。"
                  f"先跑 python scripts/analysis/rebuild_allqa_inputs.py")
    return fb


def qa_dir() -> Path:
    return _dir_or_fallback(QA_DIR, QA_DIR_FALLBACK, "Q-A 对")


def transcript_dir() -> Path:
    return _dir_or_fallback(TRANSCRIPT_DIR, TRANSCRIPT_DIR_FALLBACK, "WhisperX 转写")


def load_qa(sid: int) -> dict:
    p = qa_dir() / f"{sid}.json"
    return json.load(open(p)) if p.exists() else {"pairs": [], "unmatched_ellie": []}


def load_whisperx(sid: int) -> dict:
    p = transcript_dir() / f"{sid}.json"
    return json.load(open(p)) if p.exists() else {"segments": []}


def load_vad(sid: int) -> dict:
    p = INTERIM / "vad" / f"{sid}.json"
    return json.load(open(p)) if p.exists() else {}


def allqa_text(sid: int) -> str:
    """近似 ALLQA 提示词里的证据部分（所有问答对，按时间顺序）。"""
    return "\n".join(f"Q: {p['question']}\nA: {p['answer']}" for p in load_qa(sid)["pairs"])


# ====================================================================== 每个 session 的特征
_YESNO = re.compile(r"^(yes|yeah|yep|no|nope|nah|mhm|uh huh|um|uh|hmm|okay|ok|sure|right|i don't know)[.!?,]*$",
                    re.I)


def _session_row(sid: int, tok=None) -> dict:
    vad, wx, qa, off = load_vad(sid), load_whisperx(sid), load_qa(sid), load_official(sid)
    snr = vad.get("snr", {})
    segs = wx.get("segments", [])
    t0 = wx.get("interview_start") or (segs[0]["start"] if segs else np.nan)
    part = [s for s in segs if s.get("speaker") == "PARTICIPANT"]
    ellie = [s for s in segs if s.get("speaker") == "ELLIE"]
    wscores = [w["score"] for s in segs for w in s.get("words", []) if w.get("score") is not None]
    wscores_p = [w["score"] for s in part for w in s.get("words", []) if w.get("score") is not None]
    lp_p = [s["avg_logprob"] for s in part if s.get("avg_logprob") is not None]
    pairs = qa.get("pairs", [])
    alen = np.array([len(words(p["answer"])) for p in pairs]) if pairs else np.array([])
    off_w = off.text.map(lambda t: len(words(t))).to_numpy() if len(off) else np.array([])
    r = {
        "sid": sid,
        # 时长
        "audio_dur_s": vad.get("duration", np.nan),
        "interview_dur_s": (segs[-1]["end"] - t0) if segs else np.nan,
        "part_speech_s": sum(s["end"] - s["start"] for s in part),
        # SNR（src/preprocessing/snr.py，VAD 步写进 vad/<sid>.json）
        "snr_floor_db": snr.get("floor_db", np.nan), "snr_loud_db": snr.get("snr_loud_db", np.nan),
        "snr_quiet_db": snr.get("snr_quiet_db", np.nan),
        "loud_minus_quiet_db": snr.get("loud_minus_quiet_db", np.nan),
        "level_dprime": snr.get("separation_dprime", np.nan),
        "ellie_is_loud": wx.get("speaker", {}).get("ellie_is_loud", np.nan),
        # WhisperX
        "wx_n_segments": len(segs),
        "wx_words_total": sum(len(words(s["text"])) for s in segs),
        "wx_words_part": sum(len(words(s["text"])) for s in part),
        "wx_words_ellie": sum(len(words(s["text"])) for s in ellie),
        "wx_n_part_utts": len(part),
        "wx_part_words_per_utt": np.mean([len(words(s["text"])) for s in part]) if part else np.nan,
        "wx_align_score_mean": np.mean(wscores) if wscores else np.nan,
        "wx_align_score_part": np.mean(wscores_p) if wscores_p else np.nan,
        "wx_frac_words_score_lt05": np.mean(np.array(wscores_p) < 0.5) if wscores_p else np.nan,
        "wx_avg_logprob_part": np.mean(lp_p) if lp_p else np.nan,
        "wx_frac_quiet_track_segs": np.mean([s.get("track") == "quiet" for s in segs]) if segs else np.nan,
        # 官方转写
        "off_n_lines": len(off), "off_words": int(off_w.sum()) if len(off_w) else 0,
        "off_conf_mean": off.conf.mean() if len(off) else np.nan,
        "off_conf_wmean": float((off.conf * off_w).sum() / max(off_w.sum(), 1)) if len(off) else np.nan,
        "off_frac_conf_lt07": float((off.conf < 0.7).mean()) if len(off) else np.nan,
        # Q-A 对（ALLQA 输入）
        "qa_n_pairs": len(pairs),
        "qa_answer_words_total": int(alen.sum()) if len(alen) else 0,
        "qa_answer_words_mean": float(alen.mean()) if len(alen) else np.nan,
        "qa_answer_words_median": float(np.median(alen)) if len(alen) else np.nan,
        "qa_frac_short_answers": float((alen <= 3).mean()) if len(alen) else np.nan,
        "qa_frac_yesno_answers": float(np.mean([bool(_YESNO.match(p["answer"].strip())) for p in pairs]))
        if pairs else np.nan,
        "qa_n_unmatched_ellie": len(qa.get("unmatched_ellie", [])),
        "qa_n_item_probes": sum(bool(p.get("items")) for p in pairs),
    }
    if tok is not None:
        r["allqa_tokens"] = len(tok(allqa_text(sid), add_special_tokens=False)["input_ids"])
        r["off_tokens"] = len(tok("\n".join(off.text), add_special_tokens=False)["input_ids"]) if len(off) else 0
    return r


def session_features(sids, tokenizer: str | None = "Qwen/Qwen3-4B-Instruct-2507", refresh: bool = False
                     ) -> pd.DataFrame:
    """每个 session 一行：时长、SNR、WhisperX / 官方转写 / Q-A 的长度和置信度、（可选）token 数。缓存到 outputs/analysis/cache。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    files = list(qa_dir().glob("*.json")) + list(transcript_dir().glob("*.json"))
    stamp = f"{len(files)}-{int(max((f.stat().st_mtime for f in files), default=0))}"   # 输入变了缓存自动失效
    tag = "qa-" + qa_dir().parent.parent.name + ("_tok" if tokenizer else "") + "_" + stamp
    path = CACHE / f"session_features_{tag}.csv"
    sids = [int(s) for s in sids]
    if path.exists() and not refresh:
        df = pd.read_csv(path)
        if set(sids) <= set(df.sid):
            return df[df.sid.isin(sids)].sort_values("sid").reset_index(drop=True)
    tok = None
    if tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer)
    df = pd.DataFrame([_session_row(s, tok) for s in sids])
    df.to_csv(path, index=False)
    return df


# ====================================================================== OOF 预测
def list_settings() -> list[str]:
    """logs/cv/runs 里 5 折齐全（至少一个 seed）的 key。"""
    keys = sorted({p.name.rsplit("_f", 1)[0] for p in RUNS.glob("*.npz")})
    return [k for k in keys if seeds_of(k)]


def seeds_of(key: str) -> list[int]:
    ss = sorted({int(p.stem.rsplit("_s", 1)[1]) for p in RUNS.glob(f"{key}_f*_s*.npz")})
    return [s for s in ss if all((RUNS / f"{key}_f{f}_s{s}.npz").exists() for f in range(N_FOLDS))]


def _expect(probs: np.ndarray) -> np.ndarray:
    return (probs * np.arange(probs.shape[-1])).sum(-1)


def load_oof(key: str) -> tuple[pd.DataFrame, np.ndarray | None]:
    """一个 setting 的 OOF（seed 平均，和 cv_bench.load_key 一致：先平均逐题概率，再取 8 题期望之和）。

    返回 (df, probs)：df 按 sid 排序，列 sid, fold, yhat, yhat_s<seed>..., ih1..ih8（逐题期望，tot 变体没有）；
    probs [N, 8, 4] 与 df 行对齐（tot 变体为 None）。
    """
    seeds = seeds_of(key)
    if not seeds:
        raise FileNotFoundError(key)
    rows = []
    for f in range(N_FOLDS):
        zs = {s: dict(np.load(RUNS / f"{key}_f{f}_s{s}.npz")) for s in seeds}
        z0 = zs[seeds[0]]
        d = pd.DataFrame({"sid": z0["oof_sids"].astype(int), "fold": f})
        if "oof_total" in z0:
            for s in seeds:
                d[f"yhat_s{s}"] = zs[s]["oof_total"]
            d["_probs"] = None
        else:
            for s in seeds:
                d[f"yhat_s{s}"] = _expect(zs[s]["oof_probs"]).sum(-1)
            d["_probs"] = list(np.mean([zs[s]["oof_probs"] for s in seeds], 0))
        rows.append(d)
    df = pd.concat(rows, ignore_index=True).sort_values("sid").reset_index(drop=True)
    df["yhat"] = df[[f"yhat_s{s}" for s in seeds]].mean(1)
    probs = None
    if df["_probs"].iloc[0] is not None:
        probs = np.stack(df["_probs"].to_list())
        df["yhat"] = _expect(probs).sum(-1)                       # 与 cv_bench 完全一致
        for k in range(N_ITEMS):
            df[f"ih{k + 1}"] = _expect(probs)[:, k]
    return df.drop(columns="_probs"), probs


def load_teacher() -> tuple[pd.DataFrame, np.ndarray]:
    """gpt-oss-20b 零样本老师（没有训练，fold 只是为了按折汇总）。"""
    z = np.load(TEACHER, allow_pickle=True)
    folds = pd.read_csv(ROOT / "data/splits/folds_cv.csv").set_index("sid")["fold"]
    order = np.argsort(z["sids"])
    sids, probs = z["sids"][order].astype(int), z["probs"][order]
    df = pd.DataFrame({"sid": sids, "fold": folds.loc[sids].to_numpy(), "yhat": _expect(probs).sum(-1)})
    for k in range(N_ITEMS):
        df[f"ih{k + 1}"] = _expect(probs)[:, k]
    return df, probs


def make_ensemble(members: dict[str, tuple[pd.DataFrame, np.ndarray | None]]) -> tuple[pd.DataFrame, np.ndarray | None]:
    """成员按 sid 对齐后平均（总分、逐题期望、概率）；额外给出成员间的标准差 member_sd。"""
    dfs = [m[0].set_index("sid").sort_index() for m in members.values()]
    sids = sorted(set.intersection(*(set(d.index) for d in dfs)))
    dfs = [d.loc[sids] for d in dfs]
    out = pd.DataFrame({"sid": sids, "fold": dfs[0]["fold"].to_numpy()})
    Y = np.stack([d["yhat"].to_numpy() for d in dfs])
    out["yhat"] = Y.mean(0)
    out["member_sd"] = Y.std(0)
    for name, d in zip(members, dfs):
        out[f"yhat_{name}"] = d["yhat"].to_numpy()
    probs = None
    if all(m[1] is not None for m in members.values()):
        P = []
        for (df, pr), d in zip(members.values(), dfs):
            idx = pd.Series(np.arange(len(df)), index=df.sid).loc[sids].to_numpy()
            P.append(pr[idx])
        probs = np.mean(P, 0)
        for k in range(N_ITEMS):
            out[f"ih{k + 1}"] = _expect(probs)[:, k]
    return out, probs


def load_all_settings(ensembles: dict | None = None, teacher: bool = True
                      ) -> dict[str, tuple[pd.DataFrame, np.ndarray | None]]:
    """所有 setting 的 OOF：logs/cv/runs 里的每个 key + 集成 + gpt-oss 老师。"""
    S = {k: load_oof(k) for k in list_settings()}
    for name, mem in (ENSEMBLES if ensembles is None else ensembles).items():
        if all(m in S for m in mem):
            S[name] = make_ensemble({m: S[m] for m in mem})
    if teacher and TEACHER.exists():
        S["TEACHER_gptoss_zs"] = load_teacher()
    return S


def with_labels(df: pd.DataFrame, lab: pd.DataFrame | None = None) -> pd.DataFrame:
    """OOF 表并上真实标签（y = phq_total, item1..8, split, mode, gender, bin）。"""
    lab = load_labels() if lab is None else lab
    cols = ["sid", "split", "mode", "gender", "age", "phq_total", "bin", *ITEMS]
    m = df.merge(lab[cols], on="sid", how="left", suffixes=("", "_lab"))
    m["y"] = m["phq_total"].astype(float)
    m["err"] = m["yhat"] - m["y"]
    m["ae"] = m["err"].abs()
    return m
