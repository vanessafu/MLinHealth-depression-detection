"""每个 session 的文本单元。只读已有的预处理产物（转写、Q-A 对），不重新跑预处理。

完整语境（P1）
  qa        "Ellie: 问题\\nParticipant: 回答"，一个 Q-A 对一个单元
  chunk     整场访谈（Ellie + 受访者，按说话轮次）切成 <= chunk_words 词的连续块
  whole     整场访谈一条序列（只给长上下文编码器用）
只用受访者（P2）
  ans       Q-A 对里的回答
  chunk_p   / whole_p   整场里受访者的话
只用访谈者（P3：访谈流程捷径能预测多少）
  q         Q-A 对里的问题（主问题 + 追问）
  chunk_e   / whole_e   整场里 Ellie 的话
访谈路径（P4，不看语义）：path 特征 = 主问题编号出现次数、Q-A 对数、追问句数、Ellie 词数 / 轮次数

qa / ans / q 的单元带问题编号 qid：主问题第一句和问题库的 main 条目模糊匹配，匹配不上为 0。
审计（Phase 0）：每个 session 记录 Q-A 回答覆盖了受访者多少词（coverage），以及受访者轮次里有多少句像 Ellie 的
问题库句子（ellie_like，说话人归属错误的粗略指标；只用受访者文本的设置受它影响）。
"""
from __future__ import annotations

import json

from ..config import Cfg
from ..preprocessing import interim_path
from ..preprocessing.ellie import QuestionBank, normalize, split_sentences

KINDS = ("qa", "ans", "q", "chunk", "chunk_p", "chunk_e", "whole", "whole_p", "whole_e")
QID_KINDS = ("qa", "ans", "q")


def turns(cfg: Cfg, sid: int) -> list[tuple[str, str]]:
    """访谈开始后的转写，按说话人轮次合并：[(who, text)]，who ∈ {Ellie, Participant}。"""
    tr = json.load(open(interim_path(cfg, "transcripts", sid, "json")))
    t0 = tr.get("interview_start", 0.0)
    out: list[list[str]] = []
    for s in tr["segments"]:
        text = s.get("text", "").strip()
        if s["end"] <= t0 - 0.5 or not text:
            continue
        who = "Ellie" if s.get("speaker") == "ELLIE" else "Participant"
        if out and out[-1][0] == who:
            out[-1][1] += " " + text
        else:
            out.append([who, text])
    return [(w, t) for w, t in out]


def chunk_lines(lines: list[str], max_words: int) -> list[str]:
    """连续的行拼成 <= max_words 词的块；单行超长时按词切开。"""
    chunks, cur, n = [], [], 0
    for line in lines:
        words = line.split()
        while len(words) > max_words:                     # 超长的一行先单独切
            if cur:
                chunks.append("\n".join(cur))
                cur, n = [], 0
            chunks.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if cur and n + len(words) > max_words:
            chunks.append("\n".join(cur))
            cur, n = [], 0
        if words:
            cur.append(" ".join(words))
            n += len(words)
    if cur:
        chunks.append("\n".join(cur))
    return chunks


class QidMatcher:
    """问题库 main 条目的编号（从 1 开始；0 = 未匹配）。"""

    def __init__(self, cfg: Cfg):
        bank = QuestionBank(cfg)
        self.bank = bank
        self.main = [i for i, e in enumerate(bank.entries) if e.type == "main"]
        self.texts = [bank.entries[i].text for i in self.main]
        self.labels = ["<other>"] + self.texts

    def __call__(self, question: str) -> int:
        from rapidfuzz import fuzz, process

        sents = split_sentences(question) or [question]
        q = normalize(sents[0])
        if not q:
            return 0
        hit = process.extractOne(q, self.texts, scorer=fuzz.ratio)
        return hit[2] + 1 if hit and hit[1] >= self.bank.threshold else 0

    def ellie_like(self, sentence: str) -> bool:
        """受访者轮次里的句子是否像 Ellie 的问题库句子（>= 4 个词才判，短句太容易撞上）。"""
        return len(normalize(sentence).split()) >= 4 and self.bank.match(sentence)[0] is not None


def session_units(cfg: Cfg, sid: int, qid: QidMatcher, chunk_words: int = 200) -> dict:
    qa_path = interim_path(cfg, "qa_pairs", sid, "json")
    pairs = json.load(open(qa_path))["pairs"] if qa_path.exists() else []
    tt = turns(cfg, sid)
    lines = [f"{w}: {t}" for w, t in tt]
    p_lines = [t for w, t in tt if w == "Participant"]
    e_lines = [t for w, t in tt if w == "Ellie"]
    p_words = sum(len(t.split()) for t in p_lines)
    a_words = sum(len(p["answer"].split()) for p in pairs)
    p_sents = [s for t in p_lines for s in split_sentences(t)]
    qids = [qid(p["question"]) for p in pairs]
    return {
        "qa": [f"Ellie: {p['question']}\nParticipant: {p['answer']}" for p in pairs],
        "ans": [p["answer"] for p in pairs],
        "q": [p["question"] for p in pairs],
        "qid": qids,
        "chunk": chunk_lines(lines, chunk_words),
        "chunk_p": chunk_lines(p_lines, chunk_words),
        "chunk_e": chunk_lines(e_lines, chunk_words),
        "whole": ["\n".join(lines)],
        "whole_p": ["\n".join(p_lines)],
        "whole_e": ["\n".join(e_lines)],
        "path": {"qid_counts": {str(k): qids.count(k) for k in set(qids)}, "n_pairs": len(pairs),
                 "n_followup_sents": sum(max(0, len(split_sentences(p["question"])) - 1) for p in pairs),
                 "ellie_words": sum(len(t.split()) for t in e_lines), "ellie_turns": len(e_lines)},
        "audit": {"participant_words": p_words, "answer_words": a_words,
                  "coverage": a_words / p_words if p_words else float("nan"),
                  "participant_sents": len(p_sents),
                  "ellie_like": sum(qid.ellie_like(s) for s in p_sents) / max(1, len(p_sents))},
    }
