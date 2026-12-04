"""没有人工金标准转写时，怎样科学地评估转写质量。

思路：没有金标准 -> (1) 用 "独立来源" 做银标准（silver reference），(2) 用多个互相独立的代理指标，
(3) 代理指标之间、代理指标与下游误差之间做一致性 / 相关检验，(4) 分层随机抽样做小规模人工标注，
用标注估计真实错误率（Wilson 置信区间）并校准代理指标的精确率 / 召回率。

银标准：E-DAIC 官方转写（XXX_Transcript.csv）
  - 来自受访者麦克风上另一个 ASR 系统，句级时间戳，几乎全是受访者的话（少数是够响的 Ellie）。
  - 它和我们的 WhisperX 是两个独立系统：两者不一致 => 至少一方有错。所以
      跨系统 WER（cross-WER） 是 "两者之一出错" 的上界估计，也是 WhisperX 错误率的一个有偏但可比较的代理；
      在官方受访者时间段里被标成 ELLIE 的 WhisperX 词 / 不在任何官方句子附近却标成 PARTICIPANT 的词 => 说话人错误候选。

模块
  cross_asr(sid)            跨系统一致性：逐句 cross-WER、漏识别（官方有、WhisperX 没有）、置信度
  speaker_silver(sid)       说话人：以官方受访者区间为银标准的词级 P/R/F1 + 文本线索（像 Ellie 的受访者句等）
  qa_alignment(...)         Q-A 匹配：问题-回答语义相似度 vs 同一访谈内的置换零分布；"错位一格" 检测
  symptom_coverage(...)     症状覆盖：问题映射（Ellie 问到了没有）+ 词典 + 语义检索三种方法，WhisperX-QA vs 官方
  annotation_sample(...)    分层抽样导出人工标注表；wilson() / proxy_validity() 用标注结果估计错误率和代理指标的有效性
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from .data import CACHE, ITEMS, ROOT, load_official, load_qa, load_whisperx, words

PART, ELLIE = "PARTICIPANT", "ELLIE"


# ====================================================================== 共享
FILLERS = {"um", "uh", "hmm", "mm", "mhm", "uh-huh", "mm-hmm", "er", "ah", "eh", "oh", "huh"}


def norm_tokens(text: str, drop_fillers: bool = True) -> list[str]:
    from src.preprocessing.ellie import normalize

    t = normalize(str(text)).split()
    return [w for w in t if w not in FILLERS] if drop_fillers else t


def bad_official_line(start: float, end: float, n_words: int) -> bool:
    """官方转写的异常行：时间戳跨度不合理（> 30 s，或 > 10 s 但语速 < 0.5 词/秒）。"""
    d = end - start
    return d < 0 or d > 30 or (d > 10 and n_words / d < 0.5)


@lru_cache(maxsize=1)
def _cfg():
    from src.config import load_config

    return load_config(str(ROOT / "config/default.yaml"),
                       [f"preprocessing.ellie.question_bank={ROOT / 'resources/ellie_questions_mined.csv'}"])


@lru_cache(maxsize=1)
def ellie_like():
    """问题库 + ellie_phrases 的最高相似度（0–1，按句取最大，>= 3 词才计），与 repair.py 相同。"""
    from src.preprocessing.ellie import QuestionBank
    from src.preprocessing.repair import _EllieLike

    return _EllieLike(QuestionBank(_cfg()), _cfg())


@lru_cache(maxsize=1)
def question_bank():
    from src.preprocessing.ellie import QuestionBank

    return QuestionBank(_cfg())


def _lev(a: list[str], b: list[str]) -> int:
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(a, b)


def _wx_words(sid: int) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(load_whisperx(sid).get("segments", [])):
        for w in s.get("words", []):
            if w.get("start") is None:
                continue
            rows.append({"seg": i, "word": w["word"], "start": w["start"], "end": w["end"],
                         "mid": (w["start"] + w["end"]) / 2, "score": w.get("score", np.nan),
                         "speaker": w.get("speaker", s.get("speaker")), "seg_speaker": s.get("speaker"),
                         "avg_logprob": s.get("avg_logprob", np.nan), "track": s.get("track")})
    return pd.DataFrame(rows)


# ====================================================================== 1. 跨系统 ASR 一致性
def cross_asr(sid: int, tol: float = 0.5, ellie_thr: float = 0.8) -> tuple[dict, pd.DataFrame]:
    """官方转写每一句 vs 同一时间窗（±tol 秒）里的 WhisperX 词（不分说话人）。

    逐句：cross_wer = Levenshtein(官方词, WhisperX 词) / 官方词数；omitted = 窗口里 WhisperX 一个词都没有。
    像 Ellie 的官方句（>= ellie_thr）单独标出，不计入受访者统计。
    返回 (session 汇总, 逐句表)。逐句表可以用来检验 "置信度是否能预测错误"。
    """
    off, W = load_official(sid), _wx_words(sid)
    el = ellie_like()
    rows, n_bad = [], 0
    for o in off.itertuples():
        ref = norm_tokens(o.text)
        if not ref:
            continue
        if bad_official_line(o.start, o.end, len(ref)):
            n_bad += 1
            continue
        if len(W):
            m = (W.mid >= o.start - tol) & (W.mid <= o.end + tol)
            sub = W[m]
        else:
            sub = W
        hyp = norm_tokens(" ".join(sub.word)) if len(sub) else []
        rows.append({"sid": sid, "start": o.start, "end": o.end, "official": o.text, "whisperx": " ".join(sub.word)
                     if len(sub) else "", "n_ref": len(ref), "edits": _lev(ref, hyp), "omitted": len(hyp) == 0,
                     "official_conf": o.conf, "wx_align_score": sub.score.mean() if len(sub) else np.nan,
                     "wx_avg_logprob": sub.avg_logprob.mean() if len(sub) else np.nan,
                     "wx_frac_labelled_part": (sub.speaker == PART).mean() if len(sub) else np.nan,
                     "ellie_like": el(o.text)})
    L = pd.DataFrame(rows)
    if not len(L):
        return {"sid": sid}, L
    L["cross_wer"] = L.edits / L.n_ref
    P = L[L.ellie_like < ellie_thr]
    # WhisperX 的 PARTICIPANT 词里，有多少不在任何官方句子附近（插入 / 幻觉 / Ellie 被当成受访者的候选）
    iv = P[["start", "end"]].to_numpy()
    if len(W):
        wp = W[W.speaker == PART]
        inside = np.array([((iv[:, 0] - tol <= t) & (t <= iv[:, 1] + tol)).any() for t in wp.mid]) if len(iv) \
            else np.zeros(len(wp), bool)
        ins_frac = float((~inside).mean()) if len(wp) else np.nan
    else:
        ins_frac = np.nan
    summ = {"sid": sid, "n_official_lines": len(L), "n_official_bad_timestamps": n_bad, "n_official_ellie_like": int((L.ellie_like >= ellie_thr).sum()),
            "cross_wer": P.edits.sum() / max(P.n_ref.sum(), 1),
            "omitted_word_frac": P.loc[P.omitted, "n_ref"].sum() / max(P.n_ref.sum(), 1),
            "wx_part_words_outside_official": ins_frac,
            "official_conf_mean": P.official_conf.mean()}
    return summ, L


# ====================================================================== 2. 说话人（银标准）
_FIRST = {"i", "i'm", "me", "my", "mine", "myself", "i've", "i'd", "i'll", "we", "our", "us"}


def speaker_silver(sid: int, tol: float = 0.3, ellie_thr: float = 0.8) -> dict:
    """WhisperX 词级说话人标签 vs 银标准 "词中点在官方受访者句子 ±tol 内 = 受访者"。

    precision_part: 标成 PARTICIPANT 的词里在官方受访者区间内的比例（低 -> Ellie / 噪声被当成受访者）
    recall_part:    官方受访者区间内的词里被标成 PARTICIPANT 的比例（低 -> 受访者的话被当成 Ellie，进不了回答）
    另外三个文本线索（不依赖官方转写）：
      part_ellie_like_utts: 标成 PARTICIPANT 但和 Ellie 说法相似度 >= ellie_thr 的句数
      ellie_first_person_utts: 标成 ELLIE、不像 Ellie（< 0.6）且第一人称词 >= 15% 的句数（受访者被当成 Ellie）
      ellie_unmatched_frac: 标成 ELLIE 的句子里匹配不上问题库 / 常用说法的比例
    注意：银标准本身有误差（官方 ASR 偶尔也收进响的 Ellie）；用 annotation_sample() 抽样人工核对。
    """
    off, W = load_official(sid), _wx_words(sid)
    el = ellie_like()
    segs = load_whisperx(sid).get("segments", [])
    iv = np.array([(o.start, o.end) for o in off.itertuples() if el(o.text) < ellie_thr
                   and not bad_official_line(o.start, o.end, len(words(o.text)))]).reshape(-1, 2)
    r = {"sid": sid}
    if len(W) and len(iv):
        ref = np.array([((iv[:, 0] - tol <= t) & (t <= iv[:, 1] + tol)).any() for t in W.mid])
        pred = (W.speaker == PART).to_numpy()
        tp, fp, fn = (pred & ref).sum(), (pred & ~ref).sum(), (~pred & ref).sum()
        r.update(precision_part=tp / max(tp + fp, 1), recall_part=tp / max(tp + fn, 1),
                 f1_part=2 * tp / max(2 * tp + fp + fn, 1), n_words=len(W))
    sc = [(s, el(s["text"]), norm_tokens(s["text"])) for s in segs]
    part = [(s, e, t) for s, e, t in sc if s.get("speaker") == PART]
    ell = [(s, e, t) for s, e, t in sc if s.get("speaker") == ELLIE]
    r["part_ellie_like_utts"] = sum(e >= ellie_thr for _, e, _ in part)
    r["ellie_first_person_utts"] = sum(e < 0.6 and len(t) >= 4 and sum(w in _FIRST for w in t) / len(t) >= 0.15
                                       for _, e, t in ell)
    r["ellie_unmatched_frac"] = np.mean([e < 0.6 for _, e, t in ell if len(t) >= 3]) if ell else np.nan
    r["n_part_utts"], r["n_ellie_utts"] = len(part), len(ell)
    return r


def flagged_speaker_utts(sid: int, ellie_thr: float = 0.8) -> pd.DataFrame:
    """单个访谈里所有被文本线索标记的句子（用于人工查看 / 抽样）。"""
    el = ellie_like()
    rows = []
    for i, s in enumerate(load_whisperx(sid).get("segments", [])):
        e, t = el(s["text"]), norm_tokens(s["text"])
        fp = sum(w in _FIRST for w in t) / max(len(t), 1)
        flag = None
        if s.get("speaker") == PART and e >= ellie_thr:
            flag = "PART_but_ellie_like"
        elif s.get("speaker") == ELLIE and e < 0.6 and len(t) >= 4 and fp >= 0.15:
            flag = "ELLIE_but_first_person"
        rows.append({"sid": sid, "seg": i, "start": s["start"], "end": s["end"], "speaker": s.get("speaker"),
                     "text": s["text"].strip(), "ellie_like": e, "first_person": fp, "flag": flag})
    return pd.DataFrame(rows)


# ====================================================================== 嵌入（Q-A 匹配、症状覆盖）
def embed(texts: list[str], model: str = "Qwen/Qwen3-Embedding-0.6B", device: str | None = None,
          batch_size: int = 32) -> np.ndarray:
    """L2 归一化的句向量，按 (模型, 文本) 缓存到 outputs/analysis/cache/emb_*.npz。"""
    import torch
    from sentence_transformers import SentenceTransformer

    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5((model + "\x00" + "\x01".join(texts)).encode()).hexdigest()[:16]
    path = CACHE / f"emb_{key}.npz"
    if path.exists():
        return np.load(path)["e"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = SentenceTransformer(model, device=device)
    E = m.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 500)
    np.savez(path, e=E.astype(np.float32))
    return E


# ====================================================================== 3. Q-A 匹配
def qa_table(sids) -> pd.DataFrame:
    """所有 Q-A 对一行一个（ALLQA 输入）。"""
    rows = []
    for sid in sids:
        for p in load_qa(sid).get("pairs", []):
            rows.append({"sid": sid, "pair_id": p["pair_id"], "question": p["question"], "answer": p["answer"],
                         "t_start": p["t_start"], "t_end": p["t_end"], "items": p.get("items", []),
                         "answer_words": len(words(p["answer"]))})
    return pd.DataFrame(rows)


def qa_alignment(Q: pd.DataFrame, model: str = "Qwen/Qwen3-Embedding-0.6B", device: str | None = None
                 ) -> pd.DataFrame:
    """每个 Q-A 对的匹配度诊断（不需要金标准）。

    sim_own:     cos(问题, 回答)
    null_pct:    sim_own 在同一访谈里 "其他问题 vs 这个回答" 的相似度分布中的百分位（置换零分布）。
                 匹配正确时应该偏高；~ 均匀分布说明问题和回答没有关系。
    rank_own:    在本访谈所有问题里，自己的问题按相似度排第几（1 = 最像）
    best_shift:  最像这个回答的问题相对自己的位置偏移（-1 = 上一个问题；+1 = 下一个问题）
    shift_suspect: 上一个 / 下一个问题明显比自己的问题更像（差 >= 0.05）-> "错位一格" 嫌疑
                  （漏掉一个 Ellie 问题时，回答会被并到上一个问题下面）
    ellie_in_answer: 回答里像 Ellie 说法的最大相似度（>= 0.8 -> 回答里混进了 Ellie 的话）
    long_answer: 回答 >= 150 词（可能吞并了几个问题）
    """
    Q = Q.copy()
    qe = embed(Q.question.tolist(), model, device)
    ae = embed(Q.answer.tolist(), model, device)
    Q["sim_own"] = (qe * ae).sum(1)
    Q["null_pct"] = np.nan
    Q["rank_own"] = np.nan
    Q["best_shift"] = np.nan
    Q["sim_prev"] = np.nan
    Q["sim_next"] = np.nan
    for sid, g in Q.groupby("sid"):
        idx = g.index.to_numpy()
        S = ae[idx] @ qe[idx].T                       # [回答, 问题]
        n = len(idx)
        for a in range(n):
            others = np.delete(S[a], a)
            Q.loc[idx[a], "null_pct"] = (others < S[a, a]).mean() if n > 1 else np.nan
            Q.loc[idx[a], "rank_own"] = 1 + (S[a] > S[a, a]).sum()
            Q.loc[idx[a], "best_shift"] = int(np.argmax(S[a])) - a
            Q.loc[idx[a], "sim_prev"] = S[a, a - 1] if a > 0 else np.nan
            Q.loc[idx[a], "sim_next"] = S[a, a + 1] if a < n - 1 else np.nan
    Q["shift_suspect"] = (Q.sim_prev - Q.sim_own >= 0.05) | (Q.sim_next - Q.sim_own >= 0.05)
    el = ellie_like()
    Q["ellie_in_answer"] = Q.answer.map(el)
    Q["q_bank_match"] = Q.question.map(question_match)   # 问题文本（Ellie 轨 ASR）和问题库原句的相似度
    Q["long_answer"] = Q.answer_words >= 150
    return Q


def question_match(text: str) -> float:
    """问题里各句与问题库的最高 fuzz.ratio（0–1）。低 => Ellie 的问题被 ASR 听错 / 截断，或根本不是 Ellie 的话。"""
    from src.preprocessing.ellie import split_sentences

    bank = question_bank()
    return max((bank.match(s)[1] / 100 for s in split_sentences(text) or [text]), default=0.0)


def qa_session_summary(Q: pd.DataFrame) -> pd.DataFrame:
    g = Q.groupby("sid")
    return pd.DataFrame({
        "qa_n_pairs": g.size(), "qa_sim_own_mean": g.sim_own.mean(), "qa_null_pct_mean": g.null_pct.mean(),
        "qa_frac_rank1": g.rank_own.apply(lambda r: (r == 1).mean()),
        "qa_frac_shift_suspect": g.shift_suspect.mean(), "qa_q_bank_match_mean": g.q_bank_match.mean(), "qa_frac_ellie_in_answer": g.ellie_in_answer.apply(
            lambda x: (x >= 0.8).mean()), "qa_frac_long_answer": g.long_answer.mean()}).reset_index()


# ====================================================================== 4. 症状覆盖
# 词典：只判断 "有没有谈到这个症状"（不分肯定 / 否定），所以 "I sleep fine" 也算覆盖了睡眠。
LEXICON = {
    "item1": r"\b(fun|hobb(y|ies)|enjoy\w*|interest\w*|pleasure|motivat\w*|look(ing)? forward|bored|boring|"
             r"passion\w*|excit\w*|like to do|love to)\b",
    "item2": r"\b(depress\w*|sad(ness)?|down|hopeless\w*|low|blue|cry(ing)?|cried|tears|unhappy|miserable|"
             r"lonely|loneliness|empty|despair|grief|griev\w*|mood)\b",
    "item3": r"\b(sleep\w*|slept|insomnia|asleep|awake|wake|waking|woke|nightmares?|bed ?time|naps?|rest(ful|less)?)\b",
    "item4": r"\b(tired\w*|fatigue\w*|exhaust\w*|energy|energetic|drained|worn out|sluggish|lethargic|weary)\b",
    "item5": r"\b(appetite|eat(ing|s)?|ate|food|hungry|hunger|weight|meals?|diet\w*|overeat\w*|snack\w*|binge\w*)\b",
    "item6": r"\b(failure|fail(ed|ing)?|worthless\w*|guilt(y)?|regret\w*|ashamed|shame|disappoint\w*|let (\w+ )?down|"
             r"proud|blame|useless|not good enough|mistakes?|self[- ]esteem|confiden\w*)\b",
    "item7": r"\b(concentrat\w*|focus\w*|distract\w*|attention|memory|forget\w*|forgot|mind wander\w*|"
             r"can'?t think|scattered|adhd)\b",
    "item8": r"\b(restless\w*|fidget\w*|slow(ed|er|ly)?|sluggish|agitat\w*|can'?t sit still|pac(e|ing)|"
             r"temper|irritab\w*|anger|angry|moving)\b",
}


def lexicon_hits(text: str) -> dict[str, int]:
    t = str(text).lower()
    return {k: len(re.findall(p, t)) for k, p in LEXICON.items()}


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str, min_words: int = 3, max_words: int = 40) -> list[str]:
    """按句末标点切句；过长的句子（ASR 常不加标点）再按 max_words 切块，使两个来源的嵌入粒度一致。"""
    out = []
    for s in _SENT_SPLIT.split(str(text).strip()):
        w = s.split()
        for i in range(0, len(w), max_words):
            chunk = w[i:i + max_words]
            if len(words(" ".join(chunk))) >= min_words:
                out.append(" ".join(chunk))
    return out


def _item_queries() -> dict[str, list[str]]:
    import yaml

    d = yaml.safe_load(open(ROOT / "resources/item_queries.yaml"))
    return {f"item{int(k)}": v["queries"] for k, v in d.items()}


def symptom_coverage(sids, model: str = "Qwen/Qwen3-Embedding-0.6B", device: str | None = None,
                     sem_thr: float | None = None) -> dict[str, pd.DataFrame]:
    """每个 (session, 题) 是否被覆盖，三种方法 × 两个来源。

    方法
      probe     Ellie 问了映射到这道题的问题（问题库 items 列）——只对 WhisperX-QA 有意义
      lex       受访者文本里出现该题的词典词（LEXICON）
      sem       受访者某个句子级片段（两个来源都用 sentences() 切分）与该题检索查询（resources/item_queries.yaml）的最大余弦相似度 >= sem_thr
                sem_thr 默认取 "所有 (session,题) 最大相似度" 的经验分布与词典结果最一致的阈值（最大 Cohen's κ），
                并同时返回连续分数 sem_max，方便在 notebook 里做阈值敏感性分析。
    来源
      qa        ALLQA 的回答文本（WhisperX + 说话人判别 + Q-A 切分之后）
      off       官方转写（受访者麦克风 ASR，整份，不经过我们的管线）
    返回 dict：long（每个 session×题一行，所有方法 / 来源的 0/1 和分数）、lines（嵌入用的句子表）
    "我们的转写没提到但官方转写提到" = off 覆盖 & qa 未覆盖。
    """
    from sklearn.metrics import cohen_kappa_score

    Q = qa_table(sids)
    texts, owners = [], []
    for sid in sids:
        g = Q[Q.sid == sid]
        # 两个来源都切成句子级片段再嵌入：整段回答（多话题、~50 词）和官方单行的余弦相似度不可比，
        # 而且片段数不同会让 "取最大值" 的机会不同。sem_n_units 记录每个来源的片段数，便于检查。
        for a in g.answer:
            for t in sentences(a):
                texts.append(t)
                owners.append((sid, "qa"))
        for line in load_official(sid).text:
            if ellie_like()(line) < 0.8:
                for t in sentences(line):
                    texts.append(t)
                    owners.append((sid, "off"))
    lines = pd.DataFrame(owners, columns=["sid", "source"])
    lines["text"] = texts
    E = embed(texts, model, device)
    iq = _item_queries()
    qtexts = [q for k in ITEMS for q in iq[k]]
    qown = [k for k in ITEMS for _ in iq[k]]
    QE = embed(qtexts, model, device)
    S = E @ QE.T
    for k in ITEMS:
        lines[f"sem_{k}"] = S[:, [i for i, o in enumerate(qown) if o == k]].max(1)

    rows = []
    for sid in sids:
        g = Q[Q.sid == sid]
        probed = {f"item{i}" for its in g["items"] for i in its}
        qa_text = " ".join(g.answer)
        off_text = " ".join(t for t in load_official(sid).text if ellie_like()(t) < 0.8)
        lq, lo = lexicon_hits(qa_text), lexicon_hits(off_text)
        Ls = lines[lines.sid == sid]
        for k in ITEMS:
            rows.append({"sid": sid, "item": k, "probe_qa": int(k in probed),
                         "lex_qa_hits": lq[k], "lex_off_hits": lo[k],
                         "lex_qa": int(lq[k] > 0), "lex_off": int(lo[k] > 0),
                         "sem_max_qa": Ls.loc[Ls.source == "qa", f"sem_{k}"].max(),
                         "sem_max_off": Ls.loc[Ls.source == "off", f"sem_{k}"].max(),
                         "sem_n_units_qa": int((Ls.source == "qa").sum()),
                         "sem_n_units_off": int((Ls.source == "off").sum())})
    long = pd.DataFrame(rows)
    if sem_thr is None:                                   # 与词典最一致的阈值（只是一个合理的默认，见 notebook 敏感性分析）
        grid = np.round(np.arange(0.30, 0.80, 0.01), 2)
        both = pd.concat([long[["sem_max_qa", "lex_qa"]].set_axis(["s", "l"], axis=1),
                          long[["sem_max_off", "lex_off"]].set_axis(["s", "l"], axis=1)]).dropna()
        kap = [cohen_kappa_score(both.l, (both.s >= t).astype(int)) for t in grid]
        sem_thr = float(grid[int(np.nanargmax(kap))])
    long["sem_qa"] = (long.sem_max_qa >= sem_thr).astype(int)
    long["sem_off"] = (long.sem_max_off >= sem_thr).astype(int)
    long.attrs["sem_thr"] = sem_thr
    return {"long": long, "lines": lines, "sem_thr": sem_thr}


def content_recall(sid: int) -> dict:
    """官方转写里受访者的词（bigram）有多少出现在 ALLQA 的回答里：衡量管线（说话人判别、Q-A 切分、
    去掉开场 / 寒暄 / 结尾）丢掉了多少受访者内容。"""
    el = ellie_like()
    off = [norm_tokens(t) for t in load_official(sid).text if el(t) < 0.8]
    qa = norm_tokens(" ".join(p["answer"] for p in load_qa(sid).get("pairs", [])))

    def grams(t):
        return {tuple(t[i:i + 2]) for i in range(len(t) - 1)}

    G_off = set().union(*[grams(t) for t in off]) if off else set()
    G_qa = grams(qa)
    uni_off = [w for t in off for w in t]
    return {"sid": sid, "official_bigram_recall_in_qa": len(G_off & G_qa) / max(len(G_off), 1),
            "official_words": len(uni_off), "qa_answer_words": len(qa),
            "qa_bigram_precision_vs_official": len(G_off & G_qa) / max(len(G_qa), 1)}


# ====================================================================== 5. 人工标注抽样 + 估计
def annotation_sample(df: pd.DataFrame, n: int, strata: list[str], seed: int = 0, path=None) -> pd.DataFrame:
    """分层随机抽样（每层按比例，至少 1 个），加上空的 label 列，导出给人工标注。

    建议：说话人用 flagged_speaker_utts() 的句子按 flag 分层；Q-A 用 qa_alignment() 的结果按
    shift_suspect / null_pct 四分位分层；症状覆盖按 (题, 两种方法是否一致) 分层。
    """
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.groupby(strata, dropna=False):
        k = max(1, int(round(n * len(g) / len(df))))
        s = g.iloc[rng.choice(len(g), min(k, len(g)), replace=False)].copy()
        s["_stratum"] = "|".join(str(v) for v in s[strata].iloc[0])
        s["_stratum_N"], s["_stratum_n"] = len(g), len(s)
        parts.append(s)
    out = pd.concat(parts).sample(frac=1, random_state=seed)
    out["label"] = ""
    out["note"] = ""
    if path is not None:
        out.to_csv(path, index=False)
    return out


def stratified_rate(annot: pd.DataFrame, label_col: str = "label", positive="error", n_boot: int = 2000,
                    seed: int = 0) -> dict:
    """按层加权（权重 = 层的总体大小 N_h）估计总体错误率，bootstrap（层内重抽）95% 区间。"""
    a = annot.copy()
    a["_y"] = a[label_col].astype(str).str.strip().str.lower() == str(positive).lower()
    st = a.groupby("_stratum").agg(N=("_stratum_N", "first"), p=("_y", "mean"))
    est = float((st.N * st.p).sum() / st.N.sum())
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        ps = a.groupby("_stratum")["_y"].apply(lambda v: rng.choice(v.to_numpy(), len(v)).mean())
        bs.append(float((st.N * ps.loc[st.index]).sum() / st.N.sum()))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"estimate": est, "ci_low": lo, "ci_high": hi, "n_annotated": len(a), "population": int(st.N.sum())}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, c - h, c + h


def proxy_validity(annot: pd.DataFrame, proxy_col: str, label_col: str = "label", positive="error"
                   ) -> pd.DataFrame:
    """人工标注后：代理指标（0/1）对真实错误的精确率 / 召回率 / 特异度，带 Wilson 95% 区间。"""
    y = (annot[label_col].astype(str).str.strip().str.lower() == str(positive).lower()).to_numpy()
    f = annot[proxy_col].astype(bool).to_numpy()
    rows = []
    for name, k, n in (("precision (flag -> error)", (f & y).sum(), f.sum()),
                       ("recall (error -> flagged)", (f & y).sum(), y.sum()),
                       ("specificity", (~f & ~y).sum(), (~y).sum()),
                       ("error rate in sample", y.sum(), len(y))):
        p, lo, hi = wilson(int(k), int(n))
        rows.append({"metric": name, "k": int(k), "n": int(n), "estimate": p, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
