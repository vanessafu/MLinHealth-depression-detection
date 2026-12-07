"""src/light/hier 的冒烟测试：随机初始化的小 BERT（不下载权重），CPU。"""
import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from src.light.hier import encode_sessions, load_bert, session_vector, split_qa, windows  # noqa: E402


def tiny():
    from transformers import BertConfig, BertModel

    torch.manual_seed(0)
    return BertModel(BertConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                intermediate_size=48, max_position_embeddings=64), add_pooling_layer=False)


def sessions(n=20):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        k = int(rng.integers(1, 5))
        wins, own = [], []
        for j in range(k):
            for _ in range(int(rng.integers(1, 3))):          # 有的单元有 2 个窗口
                wins.append([1] + list(rng.integers(5, 64, int(rng.integers(3, 30)))) + [2])
                own.append(j)
        out.append((wins, own))
    return out


def test_split_and_windows():
    q, a = split_qa("Ellie: how are you?\nParticipant: fine thanks")
    assert q == "Ellie: how are you?" and a == "Participant: fine thanks"
    assert windows([7, 7], [9] * 5, 1, 2, max_len=16) == [[1, 7, 7, 9, 9, 9, 9, 9, 2]]
    a_ids = list(range(100, 140))                                   # 40 个回答 token
    ws = windows([7] * 10, a_ids, 1, 2, max_len=16, q_prefix=4, overlap=3)
    assert all(len(w) <= 16 and w[0] == 1 and w[-1] == 2 and w[1:5] == [7] * 4 for w in ws)
    covered = set(t for w in ws for t in w[5:-1])
    assert covered == set(a_ids)                                     # 回答内容一个都不丢


def test_frozen_pooling_and_encode():
    enc = load_bert(tiny(), "cpu")
    assert not any(p.requires_grad for p in enc.parameters()) and not enc.training
    wins = [[1, 5, 6, 2], [1, 7, 8, 9, 10, 2], [1, 11, 2]]
    with torch.no_grad():                                         # 补齐长度不同也应得到同样的向量
        sess, unit = session_vector(enc, wins, [0, 0, 1], "cpu", return_units=True)
        h0 = session_vector(enc, wins[:2], [0, 0], "cpu")
        h1 = session_vector(enc, wins[2:], [0], "cpu")
    assert sess.shape == (1, 32) and unit.shape == (2, 32)
    assert torch.allclose(sess, (h0 + h1) / 2, atol=1e-5)           # 访谈 = 单元均值，单元 = 窗口均值
    feats = encode_sessions(enc, sessions(), range(3), "cpu")
    assert feats.shape == (3, 32)
