"""轻量模型（src/light）的冒烟测试：合成特征，不需要转写和编码器。"""
import numpy as np
import pytest

from src.config import load_config
from src.light.fit import Predictor, Stack, mean_units, paired_bootstrap, run_official, run_pooled, total_metrics
from src.light.units import QidMatcher, chunk_lines


def synth(n=120, d=24, seed=0):
    """每人一个潜在严重度 z；8 题 = 阈值化的 z + 噪声；每个单元嵌入 = z * 方向 + 噪声。"""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    items = np.clip(np.round(1.0 + 0.9 * z[:, None] + 0.6 * rng.normal(size=(n, 8))), 0, 3)
    direction = rng.normal(size=d)
    embs = [z[i] * direction[None] + rng.normal(size=(rng.integers(3, 12), d)) for i in range(n)]
    embs[5] = np.zeros((0, d))                                    # 一个没有单元的 session
    sids = np.arange(300, 300 + n)
    return sids, mean_units({"sids": list(sids), "emb": embs}, sids), items.sum(1), items


def test_mean_units_empty_is_zero():
    sids, x, _, _ = synth(n=10)
    assert x.shape == (10, 24) and np.allclose(x[5], 0) and not np.allclose(x[4], 0)


@pytest.mark.parametrize("kind", ["ridge", "ridgew"])
def test_protocols_learn_signal(kind):
    sids, x, y, yi = synth(n=120)
    pred = Predictor(kind, y, yi, feats=x, seeds=[0])
    split = np.array(["train"] * 90 + ["dev"] * 30)
    fold = np.array([i % 5 for i in range(90)] + [-1] * 30)
    df = run_official(pred, sids, split, fold)
    assert set(df.split) == {"train", "dev"} and df.yhat_scale.notna().all()
    assert len(df[df.split == "train"]) == 90 and len(df[df.split == "dev"]) == 30
    dev = df[df.split == "dev"]
    assert total_metrics(dev.y, dev.yhat)["ccc"] > 0.3
    pooled = run_pooled(pred, np.arange(120), sids, repeats=1, k=5)
    assert sorted(pooled.sid) == sorted(sids)
    assert total_metrics(pooled.y, pooled.yhat)["r"] > 0.3


def test_stack_nonnegative_weights():
    sids, x, y, yi = synth(n=100)
    noise = np.random.default_rng(1).normal(size=x.shape)
    st = Stack([Predictor("ridge", y, yi, feats=x, seeds=[0]), Predictor("ridge", y, yi, feats=noise, seeds=[0])], y)
    o = st.fit_predict(np.arange(80), np.arange(80, 100))
    assert o["total"].shape == (20,) and np.isfinite(o["total_scale"]).all()
    w = st.weights[0]
    assert (w[1:] >= 0).all() and w[1] > w[2]


def test_validation_labels_unused():
    """外层验证集的标签不影响它自己的预测（包括 scale 校准）。"""
    sids, x, y, yi = synth(n=80)
    tr, va = np.arange(60), np.arange(60, 80)
    a = Predictor("ridge", y, yi, feats=x).fit_predict(tr, va)
    y2 = y.copy()
    y2[va] = 24 - y2[va]
    b = Predictor("ridge", y2, yi, feats=x).fit_predict(tr, va)
    assert np.allclose(a["total_scale"], b["total_scale"]) and np.allclose(a["total"], b["total"])


def test_tfidf_and_bootstrap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 24, 60).astype(float)
    texts = [" ".join(["sad"] * int(v) + ["fine"] * (24 - int(v)) + list(rng.choice(["a", "b", "c"], 5)))
             for v in y]
    pred = Predictor("tfidf", y, np.full((60, 8), np.nan), texts=texts)
    o = pred.fit_predict(np.arange(40), np.arange(40, 60))
    assert o["probs"] is None and np.corrcoef(o["total"], y[40:])[0, 1] > 0.5
    # 重复 CV 的 [R, N] 预测：统计量是各次重复 CCC 的平均
    yy = y[40:]
    a = np.stack([yy + rng.normal(scale=2, size=20) for _ in range(3)])
    b = np.stack([yy + rng.normal(scale=6, size=20) for _ in range(3)])
    bt = paired_bootstrap(yy, a, b, n=300)
    expect = np.mean([total_metrics(yy, r)["ccc"] for r in a]) - np.mean([total_metrics(yy, r)["ccc"] for r in b])
    assert bt["delta"] == pytest.approx(expect, abs=1e-6)
    assert bt["lo"] <= bt["delta"] <= bt["hi"] and bt["delta"] > 0
    assert np.isfinite(bt["delta_repeat_sd"])


def test_chunk_lines():
    lines = ["a " * 5, "b " * 5, "c " * 25]
    ch = chunk_lines([s.strip() for s in lines], 10)
    assert all(len(c.split()) <= 10 for c in ch)
    assert sum(len(c.split()) for c in ch) == 35


def test_qid_matcher():
    qm = QidMatcher(load_config("config/light/base.yaml"))
    a = qm("Where are you from originally? Oh nice.")
    assert a > 0 and "where are you from originally" in qm.labels[a]
    assert qm("blah blah totally unrelated words") == 0
    assert qm.ellie_like("where are you from originally") and not qm.ellie_like("i grew up in a small town")
