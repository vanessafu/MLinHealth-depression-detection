"""Smoke tests on synthetic data (no audio, no GPU models needed)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import N_ITEMS
from src.config import load_config
from src.evaluation.metrics import ccc
from src.evaluation.report import build_final, evaluate
from src.labels import ITEM_COLS, consistency_report, load_labels
from src.preprocessing import feature_path, interim_path
from src.preprocessing.ellie import QuestionBank, classify_ellie_sentences, identify_ellie
from src.preprocessing.qa_pairs import build_qa_pairs
from src.preprocessing.segments import make_segments
from src.splits import make_folds
from src.stage1.dataset import Stage1Sessions
from src.stage1.losses import class_weights, stage1_loss
from src.stage1.teacher import save_teacher, teacher_features
from src.stage2.dataset import Bags
from src.stage2.model import ResidualMIL
from src.stage2.train import run_cv


@pytest.fixture()
def cfg(tmp_path):
    c = load_config("config/default.yaml", [
        f"paths.labels_dir={tmp_path}/labels", f"paths.interim={tmp_path}/interim",
        f"paths.features={tmp_path}/features", f"paths.outputs={tmp_path}/out", "experiment.device=cpu",
        "stage2.train.max_epochs=3", "stage2.train.patience=2", "stage2.train.seeds=[0]",
    ])
    return c


def _write_labels(cfg, n_train=40, n_dev=10, seed=0):
    rng = np.random.default_rng(seed)
    d = (cfg.paths.labels_dir)
    import os
    os.makedirs(d, exist_ok=True)
    sids = np.arange(300, 300 + n_train + n_dev)
    sids[n_train // 2:n_train] += 300   # half the train set in the AI range
    items = rng.integers(0, 4, size=(len(sids), N_ITEMS))
    total = items.sum(1)
    det = pd.DataFrame(items, columns=cfg.labels.item_cols)
    det.insert(0, "Participant_ID", sids)
    det.to_csv(f"{d}/{cfg.labels.detailed_file}", index=False)
    for split, sl in [("train", slice(0, n_train)), ("dev", slice(n_train, None))]:
        pd.DataFrame({"Participant_ID": sids[sl], "Gender": rng.integers(0, 2, len(sids))[sl],
                      "PHQ_Binary": (total[sl] >= 10).astype(int), "PHQ_Score": total[sl]}
                     ).to_csv(f"{d}/{cfg.labels.split_files[split]}", index=False)
    return sids


def test_config_inheritance():
    c = load_config("config/eval_baseline.yaml")
    assert c.experiment.name == "baseline" and c.stage2.teacher.kind == "zeroshot"
    assert c.stage2.loss.w_tired == 0.5           # inherited
    a = load_config("config/ablations/A6_no_aux.yaml", ["stage2.loss.lambda_res=0.1"])
    assert a.stage2.loss.w_tired == 0.0 and a.stage2.loss.lambda_res == 0.1


def test_labels_and_folds(cfg):
    _write_labels(cfg)
    lab = load_labels(cfg)
    rep = consistency_report(lab)
    assert rep["sum_mismatch_sids"] == [] and rep["binary_mismatch_sids"] == []
    folds = make_folds(lab, cfg)
    assert sorted(folds.fold.unique()) == list(range(5)) and len(folds) == 40


def _fake_utts():
    w = lambda t, s, e, spk: {"word": t, "start": s, "end": e, "speaker": spk}  # noqa: E731
    utts = [
        ("A", 0, 3, "hi i'm ellie thanks for coming in today."),
        ("A", 3, 5, "where are you from originally?"),
        ("B", 5.5, 8, "i am from ohio"),
        ("A", 9, 12, "mhm. how easy is it for you to get a good night's sleep?"),
        ("B", 12.5, 40, " ".join(["word"] * 60)),
        ("A", 41, 43, "can you tell me more about that?"),
        ("B", 43.5, 46, "it is hard"),
        ("A", 47, 49, "thanks for sharing your thoughts with me."),
        ("B", 49.5, 50, "bye"),
    ]
    out = []
    for spk, s, e, text in utts:
        toks = text.split()
        step = (e - s) / len(toks)
        words = [w(t, s + i * step, s + (i + 1) * step - 0.01, spk) for i, t in enumerate(toks)]
        out.append({"speaker": spk, "start": s, "end": e, "text": text, "words": words})
    return out


def test_ellie_qa_segments(cfg):
    bank = QuestionBank(cfg)
    utts = _fake_utts()
    ellie, _ = identify_ellie(utts, bank)
    assert ellie == "A"
    events = classify_ellie_sentences(utts, ellie, bank, cfg)
    pairs, ellie_iv = build_qa_pairs(events, cfg)
    # rapport question dropped (keep_rapport=false); closing trimmed; follow-up merged
    assert len(pairs) == 1 and pairs[0]["items"] == [3]
    assert "tell me more" in pairs[0]["question"] and "it is hard" in pairs[0]["answer"]
    segs = make_segments(pairs, ellie_iv, 60.0, cfg)
    assert all(s["end"] - s["start"] <= 20.0 + 2 * 0.2 + 1e-6 for s in segs) and len(segs) >= 2
    for s in segs:   # never overlaps Ellie
        assert not any(s["start"] < b and s["end"] > a for a, b in ellie_iv)

    cfg.preprocessing.qa.keep_rapport = True
    pairs2, _ = build_qa_pairs(events, cfg)
    assert len(pairs2) == 2


def test_stage1_loss_and_prompt(cfg):
    y = np.random.default_rng(0).integers(0, 4, (20, N_ITEMS))
    w = class_weights(y)
    assert torch.allclose(torch.tensor([w[k, y[:, k]].mean().item() for k in range(N_ITEMS)]),
                          torch.ones(N_ITEMS), atol=1e-5)
    logits = torch.randn(2, N_ITEMS, 4, requires_grad=True)
    loss, _ = stage1_loss(logits, torch.tensor(y[:2]), torch.tensor(y[:2].sum(1), dtype=torch.float32),
                          w, 0.5, 0.5)
    loss.backward()
    assert logits.grad is not None

    # prompt building from cached Q-A pairs
    sid = 300
    pairs = [{"pair_id": j, "question": f"q{j}", "answer": f"a{j}", "t_start": j, "t_end": j + 1,
              "items": [], "words": []} for j in range(10)]
    json.dump({"pairs": pairs}, open(interim_path(cfg, "qa_pairs", sid, "json"), "w"))
    ret = {sid: {k: {"ranked": list(range(9, 1, -1)), "scores": [0.5] * 8, "max_r": 0.5, "ev": int(k != 5)}
                 for k in range(1, 9)}}
    ds = Stage1Sessions(cfg, [sid], ret)
    p = ds.get(0)["prompts"]
    assert len(p) == 8 and p[0].endswith("Score:") and "[6]" in p[0] and "[7]" not in p[0]
    assert "does not discuss" in p[4] and "does not discuss" not in p[0]


def test_teacher_features():
    probs = np.full((3, N_ITEMS, 4), 0.25)
    tf = teacher_features(probs)
    assert np.allclose(tf["y_text"], 12.0)
    assert np.allclose(tf["tau"][:, 0], np.log(3)) and np.allclose(tf["tau"][:, 1], 0.0)


def test_stage2_zero_init():
    m = ResidualMIL(n_layers=5, feat_dim=16)
    B, M = 3, 7
    yt = torch.tensor([3.0, 10.0, 22.0])
    tau, nu = torch.randn(B, 2), torch.randn(B)
    mask = torch.ones(B, M, dtype=torch.bool)
    mask[0, 4:] = False
    out = m(torch.randn(B, M, 5, 16), torch.rand(B, M), mask, yt, tau, nu)
    assert torch.allclose(out["y_tot"], yt) and torch.allclose(out["tired_logits"], tau)
    assert torch.allclose(out["attn"].sum(-1), torch.ones(B)) and (out["attn"][0, 4:] == 0).all()


def test_stage2_cv_and_eval(cfg):
    sids = _write_labels(cfg)
    lab = load_labels(cfg)
    folds = make_folds(lab, cfg)
    rng = np.random.default_rng(0)
    for s in sids:
        m = int(rng.integers(3, 12))
        torch.save({"feats": torch.randn(m, 5, 16).half(), "seg_ids": torch.arange(m),
                    "pos": torch.rand(m), "layers": "all"}, feature_path(cfg, int(s)))
    probs = rng.dirichlet(np.ones(4), size=(len(sids), N_ITEMS)).astype(np.float32)
    tdir = cfg.paths.outputs + "/main/stage1"
    import os
    os.makedirs(tdir, exist_ok=True)
    split = lab.set_index("sid").loc[sids, "split"].to_numpy()
    save_teacher(f"{tdir}/teacher_oof.npz", sids, split, probs)

    bags = Bags(cfg, [int(s) for s in sids], f"{tdir}/teacher_oof.npz", lab)
    dev_idx = [i for i, s in enumerate(bags.sids) if s in set(lab.sid[lab.split == "dev"])]
    res = run_cv(cfg, bags, folds, {"dev": dev_idx}, "cpu")
    assert np.isfinite(res["cv_ccc"]) and res["eval"]["dev"]["y_tot"].shape == (10,)

    from src.stage2.train import predictions_frame
    pred = pd.concat([predictions_frame(bags, res["train_idx"], res["oof"], "train"),
                      predictions_frame(bags, dev_idx, res["eval"]["dev"], "dev")])
    final, info = build_final(pred, lab, list(cfg.fusion.beta_grid))
    t = {"sids": np.asarray(sids), "split": split, "probs": probs}
    metrics = evaluate(final, lab, t, cfg)
    assert 0 <= info["beta"] <= 1 and "dev" in metrics and "items" in metrics["dev"]
    assert set(metrics["dev"]["items"]) == set(f"item{k}" for k in range(1, 9))
    assert ITEM_COLS[0] == "item1"


def test_ccc():
    y = np.arange(10.0)
    assert ccc(y, y) == pytest.approx(1.0) and ccc(y, y + 5) < 1.0


# ---------------------------------------------------------------- transcribe.method = compressed
def _seg(t0, t1, text):
    toks = text.split()
    step = (t1 - t0) / len(toks)
    return {"start": t0, "end": t1, "text": text,
            "words": [{"word": w, "start": t0 + i * step, "end": t0 + (i + 1) * step - 0.01, "score": 0.9}
                      for i, w in enumerate(toks)]}


def test_compress_lifts_quiet_keeps_loud():
    from src.preprocessing.compress import compress

    sr = 16000
    rng = np.random.default_rng(0)
    t = np.arange(sr) / sr
    tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    wav = np.concatenate([1e-4 * rng.standard_normal(sr), 0.3 * tone, 0.003 * tone,
                          1e-4 * rng.standard_normal(sr)]).astype(np.float32)
    out, _ = compress(wav, sr)
    rms = lambda x: float(np.sqrt((x ** 2).mean()))  # noqa: E731
    assert abs(rms(out[sr + 4000:2 * sr - 4000]) / rms(wav[sr + 4000:2 * sr - 4000]) - 1) < 0.1   # loud untouched
    assert rms(out[2 * sr + 4000:3 * sr - 4000]) > 10 * rms(wav[2 * sr + 4000:3 * sr - 4000])    # quiet lifted
    assert rms(out[:sr - 4000]) < 2 * rms(wav[:sr - 4000])                                       # noise gated


def test_asr_merge_repeats_drift_and_fill():
    from src.preprocessing.asr_merge import collapse_repeats, drift_guard, merge_passes

    loop = [_seg(10 + i, 10.8 + i, "i'm from new york") for i in range(5)]
    out, n = collapse_repeats(loop, [_seg(10, 11, "something else")])
    assert len(out) == 1 and n == 4
    real = [_seg(10 + i, 10.8 + i, "i'm trying") for i in range(4)]
    assert len(collapse_repeats(real, [_seg(10, 14, "i'm trying i'm trying i'm trying")])[0]) == 4

    raw = [_seg(20, 22, "think of me as a friend today"), _seg(30, 32, "your answers are totally confidential"),
           _seg(50, 52, "where are you from originally")]
    comp = [_seg(14, 16, "think of me as a friend today"), _seg(22, 24, "your answers are totally confidential"),
            _seg(50, 52, "where are you from originally"), _seg(60, 62, "only the quiet pass heard this")]
    kept, demoted = drift_guard(comp, [raw])
    assert [s["text"] for s in demoted][:2] == [comp[0]["text"], comp[1]["text"]]
    assert comp[3] in kept

    units, info = merge_passes({"comp": comp, "raw": raw, "novad": raw}, ["comp", "raw"], refs=["raw", "novad"])
    texts = [u["text"] for u in units]
    assert "only the quiet pass heard this" in texts                     # comp-only content kept
    assert sum("think of me as a friend" in t for t in texts) == 1       # drifted duplicate not doubled
    starts = {u["text"]: u["start"] for u in units}
    assert abs(starts["think of me as a friend today"] - 20) < 0.5       # raw timing wins in drifted region


def test_script_score_and_voice_classify():
    from src.preprocessing.asr_merge import to_units
    from src.preprocessing.speaker import text_scores
    from src.preprocessing.voiceprint import classify

    units = to_units([_seg(0, 2, "Hi, I'm Allie."), _seg(3, 5, "I moved here last year.")], "comp", 2.0)
    sc = text_scores(units, ["hi i'm ellie", "thanks for coming in today"])
    assert sc[0] > 0.8 and sc[1] < 0.5

    rng = np.random.default_rng(0)
    cE, cP = rng.standard_normal(16), rng.standard_normal(16)
    is_e = np.array([1] * 8 + [0] * 12, bool)
    emb = np.stack([(cE if e else cP) + 0.3 * rng.standard_normal(16) for e in is_e])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    txt = np.where(is_e, 0.6, 0.3)
    txt[:3] = 0.95                                                        # Ellie anchors
    nw = np.full(20, 6)
    vc = {"anchor_e": 0.85, "anchor_p": 0.5, "knn": 5, "voice_weight": 3.0, "text_weight": 4.0}
    pred, _, info = classify(emb, txt, nw, np.full(20, 2.0), np.zeros(20), vc)
    assert (pred == is_e).all() and info["n_anchor_E"] == 3


def test_switch_to_two_track_preset():
    from src.config import load_config

    d, t = load_config("config/default.yaml"), load_config("config/two_track.yaml")
    assert d.preprocessing.transcribe.method == "compressed" and t.preprocessing.transcribe.method == "two_track"
    assert d.paths.interim != t.paths.interim                                    # 缓存分开
    assert d.to_dict()["stage1"] == t.to_dict()["stage1"]                         # 其余不变


# ---------------------------------------------------------------- calibration / whole-interview context
def test_calibration_crossfit():
    from src.stage1.calibrate import calibrate_totals

    rng = np.random.default_rng(0)
    y = rng.uniform(0, 20, 60)
    x = 5 + 0.3 * y + rng.normal(0, 0.5, 60)                 # right order, squashed scale
    fold = np.arange(60) % 5
    tr, other, p = calibrate_totals(x, y, fold, {"dev": x[:10]}, "scale")
    assert abs(tr.std() - y.std()) < 1.5 and ccc(y, tr) > ccc(y, x) + 0.3
    assert set(p["per_fold"]) == set(range(5)) and len(other["dev"]) == 10
    y2 = y.copy()
    y2[fold == 0] += 100                                      # fold 0 的标签不能影响 fold 0 自己的校准参数
    _, _, p0 = calibrate_totals(x, y, fold, {}, "linear")
    _, _, p1 = calibrate_totals(x, y2, fold, {}, "linear")
    assert p0["per_fold"][0] == p1["per_fold"][0] and p0["per_fold"][1] != p1["per_fold"][1]


def test_whole_context_prompt(cfg):
    from src.stage1.dataset import Stage1Sessions
    from src.stage1.retrieval import load_item_defs
    from src.stage1.whole import build_whole, cap_words

    sid = 300
    segs = [{"start": 0, "end": 1, "text": "Testing one two.", "speaker": "PARTICIPANT"},
            {"start": 5, "end": 6, "text": "Hi I'm Ellie.", "speaker": "ELLIE"},
            {"start": 7, "end": 8, "text": "How are you?", "speaker": "ELLIE"},
            {"start": 9, "end": 12, "text": "I have been sleeping badly.", "speaker": "PARTICIPANT"}]
    json.dump({"segments": segs, "interview_start": 5.0}, open(interim_path(cfg, "transcripts", sid, "json"), "w"))
    json.dump({"pairs": []}, open(interim_path(cfg, "qa_pairs", sid, "json"), "w"))     # 0 个 Q-A 对也能打分
    cfg.stage1.context = "whole"
    user, labels = Stage1Sessions(cfg, [sid], {sid: {}}).get(0)["whole"]
    assert "Testing" not in user                                                 # 访谈开始前丢掉
    assert "Ellie: Hi I'm Ellie. How are you?\nParticipant: I have been sleeping badly." in user   # 同一人合并成一行
    assert len(labels) == 8 and labels[0] == "Item 1 score: " and labels[7] == "\nItem 8 score: "
    assert build_whole(["Ellie: hi"], load_item_defs(cfg), readout_space=False)[1][0] == "Item 1 score:"   # 旧格式
    assert cap_words(["a b c", "d e", "f g h i"], 6) == ["d e", "f g h i"]       # 超长从开头整行丢


def test_train_model_keeps_learning_after_warmup(cfg, tmp_path):
    """回归：fixed_epochs 下预热结束后 lr 不能变成 0（曾因变量和 lr_lambda 闭包读的 total 重名），最后一个 epoch 参数仍在变。"""
    from src.stage1.train import train_model

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(3, N_ITEMS * 4)

        def save_pretrained(self, path):
            pass

    snaps = []

    class FakeScorer:
        def __init__(self):
            self.model = FakeModel()

        def score_batch(self, batch):
            if len(batch) == 40:                                            # 每个 epoch 末验证（整批 40 个）时记一次参数
                snaps.append(self.model.lin.weight.detach().clone())
            x = torch.tensor(np.stack([b["x"] for b in batch]), dtype=torch.float32)
            return self.model.lin(x).view(len(batch), N_ITEMS, 4)

        def lora_state(self):
            return {k: v.clone() for k, v in self.model.state_dict().items()}

        def load_lora_state(self, st):
            self.model.load_state_dict(st)

    rng = np.random.default_rng(1)
    data = [{"x": rng.normal(size=3), "y_items": rng.integers(0, 4, N_ITEMS)} for _ in range(40)]

    class FakeDS:
        sids = list(range(40))
        labels = pd.DataFrame({"phq_total": [float(d["y_items"].sum()) for d in data]}, index=range(40))

        def __len__(self):
            return 40

        def get(self, i):
            return {**data[i], "y_total": float(data[i]["y_items"].sum())}

    cfg.stage1.train.sessions_per_step = 2
    cfg.stage1.train.micro_batch_sessions = 1
    cfg.stage1.train.eval_batch_sessions = 40
    cfg.stage1.train.warmup_ratio = 0.2
    train_model(cfg, FakeScorer(), FakeDS(), FakeDS(), tmp_path / "f", fixed_epochs=3)
    assert len(snaps) == 3
    assert not torch.equal(snaps[1], snaps[2]), "最后一个 epoch 参数没变：预热后 lr 为 0"


def test_independent_readout_matches_separate_sequences():
    """whole.readout=independent 的一次前向（4D 掩码 + 位置编号）必须等于每题单独一条序列。需要本机缓存的 Qwen3 分词器。"""
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer, Qwen3Config, Qwen3Model
    from src.stage1.model import ItemScorer
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 分词器没有缓存")
    torch.manual_seed(0)
    conf = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    conf._attn_implementation = "sdpa"
    m = Qwen3Model(conf).eval()
    sc = ItemScorer.__new__(ItemScorer)
    sc.tok, sc.device = tok, "cpu"
    prefix = tok.encode("Ellie: how are you doing today\nParticipant: not great honestly", add_special_tokens=False)
    labels = [("" if k == 1 else "\n") + f"Item {k} score: " for k in range(1, 9)]
    with torch.no_grad():
        h = sc._independent_hidden(m, prefix, labels)
        for k, lab in enumerate(labels):
            ids = prefix + tok.encode(lab.lstrip("\n"), add_special_tokens=False)
            ref = m(input_ids=torch.tensor([ids])).last_hidden_state[0, -1]
            assert torch.allclose(h[k], ref, atol=1e-4), k
