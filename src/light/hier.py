"""MentalBERT 分窗口编码（冻结），给 M 分支提供单元向量。

  单元     每场访谈的问答对（"Ellie: 问题\\nParticipant: 回答"）；没有问答对的访谈改用 200 词切块
  分窗口   单元超过 512 token 时按回答切成多个窗口：[CLS] 问题前 q_prefix 个 token + 回答片段 [SEP]，
           相邻回答片段重叠 overlap 个 token。不截断任何回答内容
  编码     冻结的 MentalBERT，每个窗口做掩码均值池化（含 [CLS] / [SEP]，和 sentence-transformers 一致）
  汇总     窗口 -> 单元（均值）-> 访谈（均值）
"""
from __future__ import annotations

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch  # noqa: E402


# ---------------------------------------------------------------- tokenization
def split_qa(text: str) -> tuple[str, str]:
    i = text.find("\nParticipant:")
    return (text[:i], text[i + 1:]) if i >= 0 else ("", text)


def windows(q_ids: list[int], a_ids: list[int], cls: int, sep: int, max_len: int = 512, q_prefix: int = 64,
            overlap: int = 64) -> list[list[int]]:
    """一个单元 -> 若干窗口（token id 列表）。不超长时就是 [CLS] 问题 回答 [SEP]。"""
    if len(q_ids) + len(a_ids) + 2 <= max_len:
        return [[cls] + q_ids + a_ids + [sep]]
    q = q_ids[:q_prefix]
    room = max_len - 2 - len(q)
    step = max(1, room - overlap)
    out = []
    for s in range(0, len(a_ids), step):
        out.append([cls] + q + a_ids[s:s + room] + [sep])
        if s + room >= len(a_ids):
            break
    return out


def session_windows(tok, units: list[str], max_len: int = 512, q_prefix: int = 64, overlap: int = 64
                    ) -> tuple[list[list[int]], list[int]]:
    """返回 (窗口列表, 每个窗口所属的单元编号)。"""
    wins, owner = [], []
    for j, t in enumerate(units):
        q, a = split_qa(t)
        q_ids = tok(q, add_special_tokens=False)["input_ids"] if q else []
        a_ids = tok(a, add_special_tokens=False)["input_ids"]
        for w in windows(q_ids, a_ids, tok.cls_token_id, tok.sep_token_id, max_len, q_prefix, overlap):
            wins.append(w)
            owner.append(j)
    return wins, owner


# ---------------------------------------------------------------- encoder
def load_bert(name_or_model, device: str):
    """冻结的编码器（不加 pooling 层）。"""
    if isinstance(name_or_model, str):
        from transformers import AutoModel

        enc = AutoModel.from_pretrained(name_or_model, add_pooling_layer=False)
    else:
        enc = name_or_model
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.to(device).eval()


def session_vector(enc, wins: list[list[int]], owner: list[int], device: str, pad_id: int = 0,
                   return_units: bool = False):
    """一场访谈 -> [1, d]（窗口均值 -> 单元均值 -> 访谈均值）。所有窗口一次前向（按长度补齐）。"""
    L = max(len(w) for w in wins)
    ids = torch.full((len(wins), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(wins), L), dtype=torch.long)
    for i, w in enumerate(wins):
        ids[i, :len(w)] = torch.tensor(w)
        mask[i, :len(w)] = 1
    ids, mask = ids.to(device), mask.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        h = enc(input_ids=ids, attention_mask=mask).last_hidden_state
    h = h.float()
    m = mask.unsqueeze(-1).float()
    win = (h * m).sum(1) / m.sum(1)                                   # [W, d]
    own = torch.as_tensor(owner, device=device)
    n_units = int(own.max()) + 1
    unit = torch.zeros(n_units, win.shape[1], device=device).index_add_(0, own, win)
    unit = unit / torch.bincount(own, minlength=n_units).unsqueeze(1).float()
    sess = unit.mean(0, keepdim=True)
    return (sess, unit) if return_units else sess


@torch.no_grad()
def encode_sessions(enc, sess_wins: list, idx, device: str, pad_id: int = 0, units: bool = False):
    enc.eval()
    out = [session_vector(enc, *sess_wins[i], device, pad_id, return_units=units) for i in idx]
    if units:
        return [u.cpu() for _, u in out]
    return torch.cat(out).cpu()

