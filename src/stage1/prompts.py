"""Prompt template (Section 4)."""
from __future__ import annotations

NO_EVIDENCE = "The interview does not discuss this item directly."


def _truncate(text: str, max_words: int) -> str:
    w = text.split()
    if not max_words or max_words <= 0:          # 0 = 不截断每个回答（v2 + 按 token 预算删证据时用）
        return text
    return text if len(w) <= max_words else " ".join(w[:max_words]) + " ..."


def build_prompt(k: int, item_text: str, pairs: list[dict], ev: int, max_answer_words: int) -> str:
    lines = [
        "You are rating one item of the PHQ-8 for the past two weeks.",
        f"Item {k}: {item_text}. 0 = not at all, 1 = several days, "
        "2 = more than half the days, 3 = nearly every day.",
        "Evidence from the interview (question / answer, in time order):",
    ]
    for n, p in enumerate(pairs, 1):
        lines.append(f"[{n}] Q: {p['question']} A: {_truncate(p['answer'], max_answer_words)}")
    if not ev:
        lines.append(NO_EVIDENCE)
    lines += ["Answer with a single digit 0-3.", "Score:"]
    return "\n".join(lines)


BIN_LEVELS = ("0 = minimal (total 0-4), 1 = mild (5-9), 2 = moderate (10-14), "
              "3 = moderately severe or severe (15-24)")


def build_bin_prompt(evidence_lines: list[str]) -> str:
    """整体严重程度区间（4 档），证据为若干行文本（Q-A 对或转写行）。"""
    return "\n".join([
        "You are estimating the overall PHQ-8 depression severity of the participant for the past two weeks.",
        f"Severity levels: {BIN_LEVELS}.",
        "Evidence from the interview (in time order):", *evidence_lines,
        "Answer with a single digit 0-3.", "Level:"])


def pair_lines(pairs: list[dict], max_answer_words: int) -> list[str]:
    return [f"[{n}] Q: {p['question']} A: {_truncate(p['answer'], max_answer_words)}" for n, p in enumerate(pairs, 1)]


# ---------------------------------------------------------------------------- prompt v2
# 结构：[角色 + 访谈背景 + 判分原则] -> [访谈证据] -> [这道题 + 0-3 每档的访谈化描述] -> "Score:"
# 题目和打分格式放在证据之后（离读分数的位置最近）；证据过长时由 dataset.fit_blocks 删减证据，头尾永远保留。
_V2_ROLE = (
    "You are an experienced clinician. Below is {source} between a virtual interviewer (Ellie) and a "
    "participant. Afterwards the participant filled in the PHQ-8 questionnaire about the past two weeks. "
    "Estimate how the participant answered the question asked at the end.")
_V2_RULES = [
    "Guidelines:",
    "- Only the participant's own statements are evidence; Ellie's questions and remarks are not.",
    "- Participants often downplay their difficulties (\"I'm fine\", \"pretty good\") while describing problems "
    "elsewhere. Weigh concrete descriptions of their life over general reassurances.",
    "- The interview rarely asks how many days; infer frequency from how the participant describes the problem.",
]
_SOURCES = {"pairs": "a semi-structured clinical interview, shown as question / answer exchanges in time order,",
            "official": "the transcript of a semi-structured clinical interview (no speaker labels; Ellie's lines "
                        "are usually short questions or remarks)"}
FREQ = ["not at all", "several days", "more than half the days", "nearly every day"]


def v2_head(source: str, cues: str | None, total: bool = False) -> str:
    """total=True（直接预测总分）：不加 "没谈到就是 0"——总分模式本来就要从整体印象推断没谈到的症状。"""
    rules = list(_V2_RULES)
    if cues:
        rules.append(f"- Indirect signs for this question: {cues}.")
    if total:
        rules.append("- Some symptoms may never be discussed; judge them from the overall picture "
                     "(mood, life situation, how the participant talks), not only from explicit mentions.")
    else:
        rules.append("- If the topic is never discussed and there are no indirect signs, the most likely answer is 0.")
    return "\n".join([_V2_ROLE.format(source=_SOURCES[source]), "", *rules, "", "Interview:"])


def v2_item_tail(k: int, rub: dict) -> str:
    lines = ["", f"PHQ-8 question {k}: Over the last two weeks, how often have you been bothered by: "
                 f"{rub['question']}?"]
    lines += [f"{s} = {FREQ[s]} (e.g. {rub['anchors'][s]})" for s in range(4)]
    lines += ["Answer with a single digit 0-3.", "Score:"]
    return "\n".join(lines)


def v2_bin_tail(rub: dict) -> str:
    lines = ["", f"Estimate {rub['question']}. Levels:"]
    lines += [f"{s} = {lv}" for s, lv in enumerate(rub["levels"])]
    lines += ["Answer with a single digit 0-3.", "Level:"]
    return "\n".join(lines)


def pair_block(p: dict, max_answer_words: int, speaker_tags: bool = True) -> str:
    if speaker_tags:
        return f"Ellie: {p['question']}\nParticipant: {_truncate(p['answer'], max_answer_words)}"
    return f"Q: {p['question']} A: {_truncate(p['answer'], max_answer_words)}"


# ---------------------------------------------------------------------------- 直接预测总分（stage1.target=total）
_ITEM_SHORT = ["little interest or pleasure in doing things", "feeling down, depressed, or hopeless",
               "trouble falling or staying asleep, or sleeping too much", "feeling tired or having little energy",
               "poor appetite or overeating", "feeling bad about yourself, or that you are a failure",
               "trouble concentrating on things", "moving or speaking slowly, or being fidgety or restless"]


def total_tail(version: str, rub: dict | None = None) -> str:
    if version == "v2" and rub is not None:
        items = [f"{k}. {rub[k]['question']}" for k in range(1, 9)]
    else:
        items = [f"{k}. {t}" for k, t in enumerate(_ITEM_SHORT, 1)]
    return "\n".join(["", "PHQ-8: over the last two weeks, how often has the participant been bothered by:", *items,
                      "Each item is rated 0 = not at all, 1 = several days, 2 = more than half the days, "
                      "3 = nearly every day; the total score is the sum (0-24).",
                      "Estimate the participant's PHQ-8 total score.", "Total score:"])


V1_TOTAL_HEAD = "You are rating the PHQ-8 depression questionnaire for the past two weeks from an interview."
