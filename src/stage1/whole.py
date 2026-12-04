"""stage1.context = whole：整场访谈作上下文，一条序列读出 8 道题。

  user      访谈开始后的完整转写（Ellie + 受访者）+ 8 道题的说明
  assistant "Item 1 score: " -> 读 0–3 的 logits；接着 "\\nItem 2 score: " -> 读 …… 一共 8 个读出位置
  标签以 ": " 结尾：Qwen 分词把 "score: 2" 切成 [':', ' ', '2']，数字前单独有一个空格 token；
  以 ":" 结尾时读出位置上模型预期的是空格，不是数字（零样本尤其吃亏）
转写只过一遍模型（不像逐题检索那样同一段问答重复读好几次），每人仍有 8 个题目标签做监督。
读出位置后面不填分数：第 k 题看不到前面几题的打分，只看得到题目，和逐题打分一样互相独立。
"""
from __future__ import annotations

import json

from .. import N_ITEMS
from ..config import Cfg
from ..preprocessing import interim_path

INTRO = ("Below is the transcript of a clinical screening interview between a virtual interviewer (Ellie) and a "
         "participant. Transcription is automatic and may contain errors.\n\n")


def interview_lines(cfg: Cfg, sid: int) -> list[str]:
    """访谈开始后的转写，按说话人轮次合并成行（"Ellie: …" / "Participant: …"）。"""
    tr = json.load(open(interim_path(cfg, "transcripts", sid, "json")))
    t0 = tr.get("interview_start", 0.0)
    lines, prev = [], None
    for s in tr["segments"]:
        text = s.get("text", "").strip()
        if s["end"] <= t0 - 0.5 or not text:
            continue
        who = "Ellie" if s.get("speaker") == "ELLIE" else "Participant"
        if who == prev:
            lines[-1] += " " + text
        else:
            lines.append(f"{who}: {text}")
        prev = who
    return lines


def cap_words(lines: list[str], max_words: int) -> list[str]:
    """超长时从开头整行丢（开头多是寒暄），保留后面的内容。"""
    out, n = [], 0
    for line in reversed(lines):
        w = len(line.split())
        if out and n + w > max_words:
            break
        out.append(line)
        n += w
    return out[::-1]


def build_whole(lines: list[str], items: dict[int, dict], readout_space: bool = True) -> tuple[str, list[str]]:
    """返回 (user 内容, 8 个读出标签)。readout_space=False：旧的以 ":" 结尾的标签（复现旧结果用）。"""
    spec = "\n".join(f"Item {k}: {items[k]['text']}" for k in range(1, N_ITEMS + 1))
    user = (INTRO + "\n".join(lines) + "\n\nRate each PHQ-8 item for the past two weeks, as the participant would "
            "report it on the questionnaire: 0 = not at all, 1 = several days, 2 = more than half the days, "
            "3 = nearly every day. If the interview does not discuss an item directly, estimate it from the overall "
            "picture.\n" + spec + "\nAnswer each item with a single digit 0-3.")
    labels = [("" if k == 1 else "\n") + f"Item {k} score:" + (" " if readout_space else "") for k in range(1, N_ITEMS + 1)]
    return user, labels
