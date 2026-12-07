"""构建文本单元并用冻结编码器缓存嵌入（需要 GPU 的只有这一步）。

  python scripts/light/embed.py --config config/light/base.yaml --models minilm gte-mbert --kinds qa ans q chunk chunk_p chunk_e
  python scripts/light/embed.py --config config/light/base.yaml --models gte-mbert --kinds whole whole_p whole_e
  python scripts/light/embed.py --config config/light/base.yaml --units-only     # 只写 units.json（TF-IDF 用）

产物：<paths.features>/light/units.json（所有 session 的文本单元 + 问题编号）
      <paths.features>/light/<model>/<kind>.pt  {"sids", "emb": [fp16 [U, D]], "qid", "n_tokens", "truncated"}
whole / whole_p 只给 max_len >= 4096 的编码器；会打印 token 数分布和被截断的 session 数。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402
import os  # noqa: E402

# transformers 里的 ModernBERT 默认 torch.compile 嵌入层；只做推理用不着，而且 NixOS 节点上 inductor 找不到
# /sbin/ldconfig 会直接报错
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.config import base_argparser, config_from_args, resolve  # noqa: E402
from src.labels import load_labels  # noqa: E402
from src.light.units import KINDS, QID_KINDS, QidMatcher, session_units  # noqa: E402

# 都是编码器（非生成式），参数量都 < 200M。token 级池化（CLS / mean）用各模型自带的 sentence-transformers 配置
# （modules.json），不统一改；访谈级聚合在 e123.load_mean 里统一做。所有单元嵌入都 L2 归一化（余弦训练的嵌入本来就按
# 归一化使用；对 ridge 的 StandardScaler 和投影层 + LayerNorm 影响很小，但让不同编码器的尺度一致）。
# 前缀：bge 的文档侧、gte、MiniLM 都不用前缀；nomic 要求任务前缀，回归 / 分类特征用 "classification: "。
MODELS = {
    "minilm": {"name": "sentence-transformers/all-MiniLM-L6-v2", "max_len": 256, "prefix": ""},        # 22.7M
    "bge-base": {"name": "BAAI/bge-base-en-v1.5", "max_len": 512, "prefix": ""},                         # 109M
    "gte-mbert": {"name": "Alibaba-NLP/gte-modernbert-base", "max_len": 8192, "prefix": ""},             # 149M
    "nomic-mbert": {"name": "nomic-ai/modernbert-embed-base", "max_len": 8192, "prefix": "classification: "},
    # 原始 MLM 权重 + 均值池化：只用来说明 "未经嵌入训练的编码器冻结后表征差"，不作为主候选
    "mbert-raw": {"name": "answerdotai/ModernBERT-base", "max_len": 8192, "prefix": ""},
    # E6 领域编码器：Reddit 心理健康语料上继续 MLM 预训练的 BERT-base（110M，HF 门控，需登录）。
    # 没有句向量训练，sentence-transformers 默认均值池化；最长 512，只能编码短单元（qa / ans / chunk）
    "mentalbert": {"name": "mental/mental-bert-base-uncased", "max_len": 512, "prefix": ""},
    "bert-base": {"name": "google-bert/bert-base-uncased", "max_len": 512, "prefix": ""},   # MentalBERT 的起点（对照）
    "mentalroberta": {"name": "mental/mental-roberta-base", "max_len": 512, "prefix": ""},   # 125M，同样门控
    "roberta-base": {"name": "FacebookAI/roberta-base", "max_len": 512, "prefix": ""},       # MentalRoBERTa 的起点（对照）
}


def units_path(cfg) -> Path:
    p = resolve(cfg.paths.features) / "light"
    p.mkdir(parents=True, exist_ok=True)
    return p / "units.json"


def build_units(cfg, sids) -> dict:
    qm = QidMatcher(cfg)
    out, missing = {}, []
    for sid in tqdm(sids, desc="units"):
        try:
            out[str(sid)] = session_units(cfg, sid, qm, cfg.light.chunk_words)
        except FileNotFoundError:
            missing.append(sid)
    if missing:
        print(f"[units] 没有转写的 session（跳过）: {missing}")
    n_qa = [len(u["qa"]) for u in out.values()]
    unmatched = np.mean([q == 0 for u in out.values() for q in u["qid"]]) if n_qa else float("nan")
    print(f"[units] {len(out)} sessions；每人 Q-A 对 中位数 {np.median(n_qa):.0f}（{min(n_qa)}–{max(n_qa)}），"
          f"问题未匹配比例 {unmatched:.1%}；空 Q-A 的 session {sum(n == 0 for n in n_qa)}")
    audit = [{"sid": int(s), **u["audit"]} for s, u in out.items()]
    a = pd.DataFrame(audit)
    print(f"[audit] Q-A 回答覆盖受访者词数：中位数 {a.coverage.median():.1%}，P10 {a.coverage.quantile(.1):.1%}；"
          f"受访者轮次中像 Ellie 问题库的句子：中位数 {a.ellie_like.median():.1%}，P90 {a.ellie_like.quantile(.9):.1%}，"
          f"最大 {a.ellie_like.max():.1%}（sid {int(a.sid[a.ellie_like.idxmax()])}）")
    return {"qid_labels": qm.labels, "chunk_words": cfg.light.chunk_words, "sessions": out}


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--models", nargs="*", default=["minilm", "gte-mbert"], choices=list(MODELS))
    ap.add_argument("--kinds", nargs="*", default=["qa", "ans", "q", "chunk", "chunk_p", "chunk_e"], choices=list(KINDS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--units-only", action="store_true")
    ap.add_argument("--rebuild-units", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)

    up = units_path(cfg)
    if up.exists() and not args.rebuild_units:
        units = json.load(open(up))
        if units.get("chunk_words") != cfg.light.chunk_words:
            sys.exit(f"{up} 的 chunk_words={units.get('chunk_words')} 和配置不同，加 --rebuild-units")
    else:
        sids = load_labels(cfg)["sid"].astype(int).tolist()
        units = build_units(cfg, sids)
        json.dump(units, open(up, "w"))
        print(f"[units] -> {up}")
    if args.units_only:
        return

    from sentence_transformers import SentenceTransformer

    sess = units["sessions"]
    sids = sorted(int(s) for s in sess)
    device = cfg.experiment.device if torch.cuda.is_available() or cfg.experiment.device != "cuda" else "cpu"
    for key in args.models:
        spec = MODELS[key]
        kinds = [k for k in args.kinds if not (k.startswith("whole") and spec["max_len"] < 4096)]
        todo = [k for k in kinds if args.overwrite or not (up.parent / key / f"{k}.pt").exists()]
        if not todo:
            continue
        model = SentenceTransformer(spec["name"], device=device, trust_remote_code=False)
        model.max_seq_length = spec["max_len"]
        tok = model.tokenizer
        n_params = sum(p.numel() for p in model.parameters())
        pooling = []
        for m in model:
            if type(m).__name__ == "Pooling":
                c = m.get_config_dict()
                # sentence-transformers >= 5：{"pooling_mode": "cls"}；更早：pooling_mode_cls_token=True 之类的开关
                mode = c.get("pooling_mode")
                pooling += [str(mode)] if mode else [k.replace("pooling_mode_", "") for k, v in c.items()
                                                     if k.startswith("pooling_mode") and v is True]
        revision = getattr(getattr(model[0], "auto_model", None), "config", None)
        revision = getattr(revision, "_commit_hash", None)
        print(f"[{key}] {spec['name']}@{revision}  {n_params / 1e6:.1f}M 参数  max_len={spec['max_len']}  "
              f"池化={pooling}  模块={[type(m).__name__ for m in model]}")
        for kind in todo:
            texts = [spec["prefix"] + t for s in sids for t in sess[str(s)][kind]]
            owner = np.repeat(np.arange(len(sids)), [len(sess[str(s)][kind]) for s in sids])
            n_tok = np.array([len(tok(t, add_special_tokens=True)["input_ids"]) for t in texts])
            bs = 2 if kind.startswith("whole") else args.batch
            emb = model.encode(texts, batch_size=bs, convert_to_numpy=True, show_progress_bar=True,
                               normalize_embeddings=True)
            emb = torch.tensor(emb, dtype=torch.float16)
            per = [emb[owner == i] for i in range(len(sids))]
            obj = {"model": spec["name"], "revision": revision, "pooling": pooling, "prefix": spec["prefix"],
                   "max_len": spec["max_len"], "normalized": True, "kind": kind, "sids": sids, "emb": per,
                   "qid": [sess[str(s)]["qid"] for s in sids] if kind in QID_KINDS else None,
                   "n_tokens": n_tok.tolist(), "truncated": int((n_tok > spec["max_len"]).sum())}
            out = up.parent / key / f"{kind}.pt"
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(obj, out)
            q = np.percentile(n_tok, [50, 90, 100]) if len(n_tok) else [0, 0, 0]
            print(f"[{key}/{kind}] {len(texts)} 个单元，token 中位数/P90/最大 {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}，"
                  f"超过 max_len 被截断 {obj['truncated']} 个 -> {out}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
