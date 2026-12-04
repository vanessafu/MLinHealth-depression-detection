"""Session-level dataset: each item = one session's 8 prompts (so L_sum can be computed).

stage1.input
  retrieval  每题放检索出的前 top_n 个 Q-A 对（原来的做法；训练时随机 4-8 个、丢一个、打乱）
  all_qa     每题放全部 Q-A 对（按时间）；超长时按该题的检索相关度删掉最不相关的（需要 retrieval）
  official   每题放整份官方转写（每行一句，无说话人标签）；超长时从中间删
stage1.prompt.version
  v1         原来的提示词
  v2         角色 + 访谈背景 + 判分原则（只看受访者、提防淡化、间接线索、没提到倾向 0）+ 证据
             + 题目和 0-3 每档的访谈化描述（resources/phq8_rubric.yaml），Q-A 对带说话人标签
stage1.prompt.truncation
  left       （原来的）交给 tokenizer 从左截断——超长时连开头的指令一起截掉
  priority   按 token 预算删证据块：all_qa 删与该题最不相关的 Q-A 对，其余从中间删；头尾指令永远保留
  middle     从中间删证据块
"""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from .. import N_ITEMS
from ..config import Cfg, resolve
from ..preprocessing.pipeline import load_qa_pairs
from .prompts import (V1_TOTAL_HEAD, _truncate, build_bin_prompt, build_prompt, pair_block, pair_lines, total_tail,
                      v2_bin_tail, v2_head, v2_item_tail)
from .retrieval import load_item_defs

ROOT = Path(__file__).resolve().parents[2]
CHAT_OVERHEAD = 48          # 聊天模板的额外 token（Qwen3 约 10-20，留余量）


def bin_enabled(cfg: Cfg) -> bool:
    return bool(cfg.stage1.get("severity", {}).get("enabled", False))


def _pc(cfg: Cfg) -> dict:
    return cfg.stage1.get("prompt", {}) or {}


@lru_cache(maxsize=4)
def _tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


@lru_cache(maxsize=2)
def _rubric(path: str) -> dict:
    with open(path) as f:
        d = yaml.safe_load(f)
    return {(int(k) if str(k).isdigit() else k): v for k, v in d.items()}


def official_lines(sid: int) -> list[str]:
    import pandas as pd

    f = next(iter((ROOT / "data/raw").glob(f"*/{sid}_P/{sid}_Transcript.csv")))
    d = pd.read_csv(f).sort_values("Start_Time")
    return [t.strip() for t in d.Text.dropna().astype(str) if t.strip()]


class Stage1Sessions:
    def __init__(self, cfg: Cfg, sids: list[int], retrieval: dict | None, labels=None, train: bool = False,
                 seed: int = 0):
        self.cfg, self.sids, self.ret, self.train = cfg, list(sids), retrieval, train
        self.mode = cfg.stage1.get("input", "retrieval")
        pc = _pc(cfg)
        self.version = pc.get("version", "v1")
        self.trunc = pc.get("truncation", "left")
        self.items = load_item_defs(cfg)
        if self.mode == "official":
            self.lines = {sid: official_lines(sid) for sid in self.sids}
        else:
            self.pairs = {sid: {p["pair_id"]: p for p in load_qa_pairs(cfg, sid)} for sid in self.sids}
        if self.version == "v2":
            self.rub = _rubric(str(resolve(pc.get("rubric", "resources/phq8_rubric.yaml"))))
        self.labels = labels.set_index("sid") if labels is not None else None
        self.rng = random.Random(seed)
        self.n_prompts = self.n_truncated = self.n_blocks_dropped = 0
        self._ntok: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.sids)

    # ------------------------------------------------------------ token 预算
    def _len(self, text: str) -> int:
        n = self._ntok.get(text)
        if n is None:
            n = len(_tokenizer(self.cfg.stage1.model.base)(text, add_special_tokens=False)["input_ids"])
            if len(self._ntok) < 200_000:
                self._ntok[text] = n
        return n

    def fit_blocks(self, head: str, blocks: list[str], tail: str, priority: list[float] | None = None) -> str:
        """head + 证据块 + tail；超出 max_length 时删证据块（保持时间顺序），头尾不动。"""
        self.n_prompts += 1
        if self.trunc == "left":
            return "\n".join([head, *blocks, tail])
        budget = int(self.cfg.stage1.model.max_length) - CHAT_OVERHEAD - self._len(head) - self._len(tail)
        lens = [self._len(b) + 1 for b in blocks]
        if sum(lens) <= budget:
            return "\n".join([head, *blocks, tail])
        if self.trunc == "priority" and priority is not None:
            order = list(np.argsort(priority))                       # 先删最不相关的
        else:                                                        # 从中间往两边删：开头的寒暄和结尾都保留
            mid = (len(blocks) - 1) / 2
            order = sorted(range(len(blocks)), key=lambda i: abs(i - mid))
        keep, total = set(range(len(blocks))), sum(lens)
        for i in order:
            if total <= budget - 16:
                break
            keep.discard(i)
            total -= lens[i]
        self.n_truncated += 1
        self.n_blocks_dropped += len(blocks) - len(keep)
        out, gap = [], False
        for i, b in enumerate(blocks):
            if i in keep:
                if gap:
                    out.append("[...]")
                out.append(b)
                gap = False
            else:
                gap = True
        if gap:
            out.append("[...]")
        return "\n".join([head, *out, tail])

    # ------------------------------------------------------------ 证据选择
    def _select(self, ranked: list[int]) -> list[int]:
        ac, rc = self.cfg.stage1.augment, self.cfg.stage1.retrieval
        if not self.train:
            chosen = ranked[: rc.top_n]
            return sorted(chosen)                                  # 按访谈时间排序
        n = self.rng.randint(ac.n_min, ac.n_max)
        chosen = ranked[:n]
        if len(chosen) > 1 and self.rng.random() < ac.drop_one_prob:
            drop = self.rng.randrange(len(chosen))
            chosen = [c for i, c in enumerate(chosen) if i != drop]
        chosen = sorted(chosen)
        if self.rng.random() < ac.shuffle_prob:
            self.rng.shuffle(chosen)
        return chosen

    def _relevance(self, sid: int, k: int | None, pids: list[int]) -> list[float] | None:
        """每个 Q-A 对与第 k 题的检索分；k=None 时取 8 题中的最大值（区间题用）。没有检索结果时 None。"""
        if not self.ret or sid not in self.ret:
            return None
        ks = [k] if k else range(1, N_ITEMS + 1)
        best = {}
        for kk in ks:
            r = self.ret[sid][kk]
            for pid, sc in zip(r["ranked"], r["scores"]):
                best[pid] = max(best.get(pid, -1.0), float(sc))
        return [best.get(p, -1.0) for p in pids]

    def _evidence(self, sid: int, k: int | None) -> tuple[list[str], list[float] | None, int, list[int]]:
        """返回 (证据块, 优先级, ev, 用到的 pair_id)。"""
        mw = self.cfg.stage1.model.max_answer_words
        tags = self.version == "v2"
        if self.mode == "official":
            return self.lines[sid], None, 1, []
        if self.mode == "all_qa":
            pids = sorted(self.pairs[sid])
            ev = 1
        else:
            r = self.ret[sid][k] if k else None
            pids = self._select(r["ranked"]) if r else []
            ev = r["ev"] if r else 1
        blocks = [pair_block(self.pairs[sid][p], mw, tags) if tags else
                  f"[{n}] Q: {self.pairs[sid][p]['question']} A: {_truncate(self.pairs[sid][p]['answer'], mw)}"
                  for n, p in enumerate(pids, 1)]
        return blocks, self._relevance(sid, k, pids), ev, pids

    # ------------------------------------------------------------ 提示词
    def _item_prompt(self, sid: int, k: int) -> tuple[str, list[int]]:
        blocks, prio, ev, pids = self._evidence(sid, k)
        if self.version == "v2":
            src = "official" if self.mode == "official" else "pairs"
            head = v2_head(src, self.rub[k]["cues"])
            if not ev:
                blocks = blocks + ["(The interview does not appear to discuss this topic directly.)"]
                prio = None if prio is None else prio + [1e9]
            return self.fit_blocks(head, blocks, v2_item_tail(k, self.rub[k]), prio), pids
        # v1
        if self.mode == "retrieval" and self.trunc == "left":
            pairs = [self.pairs[sid][p] for p in pids]
            return build_prompt(k, self.items[k]["text"], pairs, ev, self.cfg.stage1.model.max_answer_words), pids
        head = "\n".join(["You are rating one item of the PHQ-8 for the past two weeks.",
                          f"Item {k}: {self.items[k]['text']}. 0 = not at all, 1 = several days, "
                          "2 = more than half the days, 3 = nearly every day.",
                          "Full interview transcript (interviewer and participant, no speaker labels, in time order):"
                          if self.mode == "official" else "Evidence from the interview (question / answer, in time order):"])
        tail = ("The interview does not discuss this item directly.\n" if not ev else "") + \
            "Answer with a single digit 0-3.\nScore:"
        return self.fit_blocks(head, blocks, tail, prio), pids

    def _bin_prompt(self, sid: int, used: set[int]) -> str:
        if self.mode == "retrieval":                  # 8 道题用到的 Q-A 对的并集（按时间）
            pids = sorted(used)
            mw = self.cfg.stage1.model.max_answer_words
            blocks = [pair_block(self.pairs[sid][p], mw, self.version == "v2") for p in pids]
            prio = self._relevance(sid, None, pids)
        else:
            blocks, prio, _, _ = self._evidence(sid, None)
        if self.version == "v2":
            src = "official" if self.mode == "official" else "pairs"
            return self.fit_blocks(v2_head(src, None), blocks, v2_bin_tail(self.rub["severity"]), prio)
        if self.mode == "retrieval" and self.trunc == "left":
            return build_bin_prompt(pair_lines([self.pairs[sid][p] for p in sorted(used)],
                                               self.cfg.stage1.model.max_answer_words))
        full = build_bin_prompt(["<<EVIDENCE>>"])
        head, tail = full.split("<<EVIDENCE>>")
        return self.fit_blocks(head.rstrip("\n"), blocks, tail.lstrip("\n"), prio)

    def _total_prompt(self, sid: int) -> str:
        """一条提示词直接问总分；证据：检索 = 8 道题候选的并集，其余 = 全部。"""
        if self.mode == "retrieval":
            used = set()
            for k in range(1, N_ITEMS + 1):
                used.update(self._select(self.ret[sid][k]["ranked"]))
            pids = sorted(used)
            mw = self.cfg.stage1.model.max_answer_words
            blocks = [pair_block(self.pairs[sid][p], mw, self.version == "v2") for p in pids]
            prio = self._relevance(sid, None, pids)
        else:
            blocks, prio, _, _ = self._evidence(sid, None)
        src = "official" if self.mode == "official" else "pairs"
        if self.version == "v2":
            return self.fit_blocks(v2_head(src, None, total=True), blocks, total_tail("v2", self.rub), prio)
        head = V1_TOTAL_HEAD + ("\nFull interview transcript (no speaker labels, in time order):" if src == "official"
                                else "\nEvidence from the interview (question / answer, in time order):")
        return self.fit_blocks(head, blocks, total_tail("v1"), prio)

    def get(self, idx: int) -> dict:
        sid = self.sids[idx]
        prompts, used = [], set()
        if self.cfg.stage1.get("target", "items") == "total":
            out = {"sid": sid, "prompts": [], "total_prompt": self._total_prompt(sid)}
            if self.labels is not None:
                row = self.labels.loc[sid]
                out["y_items"] = np.array([row[f"item{k}"] for k in range(1, N_ITEMS + 1)], dtype=np.int64)
                out["y_total"] = float(row["phq_total"])
            return out
        for k in range(1, N_ITEMS + 1):
            p, pids = self._item_prompt(sid, k)
            prompts.append(p)
            used.update(pids)
        out = {"sid": sid, "prompts": prompts}
        if bin_enabled(self.cfg):
            out["bin_prompt"] = self._bin_prompt(sid, used)
        if self.labels is not None:
            row = self.labels.loc[sid]
            out["y_items"] = np.array([row[f"item{k}"] for k in range(1, N_ITEMS + 1)], dtype=np.int64)
            out["y_total"] = float(row["phq_total"])
        return out

    def truncation_stats(self) -> dict:
        return {"prompts": self.n_prompts, "truncated": self.n_truncated, "blocks_dropped": self.n_blocks_dropped}
