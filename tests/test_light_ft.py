"""src/light/finetune 的冒烟测试：随机初始化的小 ModernBERT（不下载权重），CPU。"""
import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from src.light.finetune import cls_vector, load_encoder, run_lora, soft_loss  # noqa: E402

HP = {"lora": {"r": 4, "alpha": 8, "dropout": 0.1}, "lr_lora": 1e-3, "lr_head": 1e-2, "weight_decay": 0.0,
      "epochs": 2, "eff_batch": 4, "warmup_ratio": 0.1, "max_grad_norm": 1.0, "grad_ckpt": True, "mu": 0.5,
      "lambda_sum": 0.5}


def tiny():
    from transformers import ModernBertConfig, ModernBertModel

    c = ModernBertConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                         num_attention_heads=2, global_attn_every_n_layers=3, local_attention=16,
                         max_position_embeddings=256, pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1,
                         sep_token_id=2, reference_compile=False, attn_implementation="eager")
    torch.manual_seed(0)
    return ModernBertModel(c)


def data(n=24):
    rng = np.random.default_rng(0)
    ids = [torch.tensor([1] + list(rng.integers(3, 64, rng.integers(10, 60))) + [2]) for _ in range(n)]
    items = rng.integers(0, 4, (n, 8)).astype(float)
    return ids, items, items.sum(1)


def test_lora_only_attention_and_changes_output():
    enc, params = load_encoder(tiny(), {"r": 4, "alpha": 8, "dropout": 0.0}, False, "cpu")
    names = [n for n, p in enc.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n and ".attn." in n for n in names)
    assert not any(".mlp." in n for n in names)
    # 3 层 × [Wqkv (32 -> 96) + Wo (32 -> 32)] × r=4
    assert sum(p.numel() for p in params) == 3 * 4 * ((32 + 96) + (32 + 32))
    ids, _, _ = data(4)
    enc.eval()
    with torch.no_grad():
        before = torch.cat([cls_vector(enc, x, "cpu") for x in ids])     # LoRA B = 0：和原模型相同
        for p in params:
            p.add_(0.1 * torch.randn_like(p))
        after = torch.cat([cls_vector(enc, x, "cpu") for x in ids])
    assert not torch.allclose(before, after)


def test_lora_label_runs():
    ids, items, total = data()
    log = []
    o = run_lora(tiny(), ids, np.arange(16), np.arange(16, 24), items, total, HP, 0, "cpu", log, {"v": "lora"})
    assert o["ev_total"].shape == (8,) and o["fit_total"].shape == (16,) and np.isfinite(o["ev_total"]).all()
    assert len(log) == 2 and np.isfinite(log[-1]["loss"]) and log[-1]["steps"] == 8 and o["n_lora_params"] > 0
    assert o["ev_probs"].shape == (8, 8, 4) and np.allclose(o["ev_probs"].sum(-1), 1, atol=1e-4)


def test_soft_loss_parts_decompose():
    torch.manual_seed(0)
    p_t = torch.softmax(torch.randn(5, 8, 4), -1)
    out = {"logits": p_t.log(), "total": (p_t * torch.arange(4.0)).sum(-1).sum(-1)}
    assert float(soft_loss(out, p_t, 0.5)) < 1e-5                           # 学生 = 教师时损失为 0
    lg = torch.randn(5, 8, 4)
    out = {"logits": lg, "total": (lg.softmax(-1) * torch.arange(4.0)).sum(-1).sum(-1) + 1.0}
    both, tot = float(soft_loss(out, p_t, 0.5, "both")), float(soft_loss(out, p_t, 0.5, "total"))
    assert tot > 0 and both > tot
    out2 = {"logits": lg, "total": (p_t * torch.arange(4.0)).sum(-1).sum(-1)}    # 总分对上、分布不同
    assert float(soft_loss(out2, p_t, 0.5, "total")) < 1e-8 and float(soft_loss(out2, p_t, 0.5, "both")) > 0


@pytest.mark.parametrize("parts", ["both", "total"])
def test_lora_kd_runs_and_moves_toward_teacher(parts):
    ids, items, total = data()
    soft = torch.softmax(torch.randn(len(ids), 8, 4) * 2, -1)
    log = []
    o = run_lora(tiny(), ids, np.arange(16), np.arange(16, 24), items, total, {**HP, "epochs": 4, "kd_parts": parts},
                 0, "cpu", log, {}, soft)
    assert np.isfinite(o["ev_total"]).all() and log[-1]["loss"] < log[0]["loss"]


def test_script_variants():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "light" / "finetune.py"
    spec = importlib.util.spec_from_file_location("ft_script", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.VARIANTS == ("lora", "lora_kd", "lora_kdtot")
    assert m.KD_PARTS == {"lora": None, "lora_kd": "both", "lora_kdtot": "total"}
