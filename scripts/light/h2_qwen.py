"""H2：冻结 Qwen3-4B-Instruct 的上下文消融——Qwen 的优势是否来自跨问答对的上下文。

  python scripts/light/h2_qwen.py --config config/light/base.yaml --stage extract   # GPU
  python scripts/light/h2_qwen.py --config config/light/base.yaml --stage eval      # CPU

所有条件用同一批问答单元文本（units.json 的 qa，和 MentalBERT 实验相同），同一个冻结模型（不加 LoRA），
同样的读出（标准化 + 岭回归，alpha 网格 1e-1..1e7），只改模型读每个单元时能看到多少上下文：
  unit/local   G2  每个单元单独一条序列：[模板 user 开头] INTRO 单元
  unit/ctx2    G3  前两个单元 + 本单元，只池化本单元的 token
  unit/whole   G1  整场访谈一条序列，每个单元的 token 在整场上下文里编码后池化
  单元向量 = 单元 token 隐状态均值，访谈向量 = 单元均值（和 MentalBERT 的均值池化同口径）。层：LAYERS。
任务读出（和 stage1 context=whole 同样的提示词：INTRO + 转写 + PHQ-8 说明 + "Item k score:" × 8）：
  read/whole   整场访谈 + 说明，8 个读出位置的隐状态取均值
  read/local   每个单元单独 + 说明，读出隐状态在单元之间取均值
  zs/whole     零样本：读出位置 "0".."3" 的 logits -> 期望条目分之和（再经岭回归 = 线性校准）
  zs/local     每个单元单独零样本，期望总分在单元之间取均值
评估：两种协议；配对 bootstrap（官方 219 / dev / pooled）：unit/whole 和 unit/ctx2 对同层 unit/local，
read/whole 对同层 read/local，zs/whole 对 zs/local；每个配置和 TF-IDF 做 OOF 层融合，对 TF-IDF 单独 bootstrap。
产物：data/features/light/qwen4b-ctx/<sid>.pt；outputs/light/<name>/ preds.csv、summary.csv、bootstrap.csv

--model 选小编码器（gte-mbert / nomic-mbert / mbert-raw，均为 ModernBERT-base 149M，8k 上下文）时做匹配对照：
同样的单元文本、同样的 G1 / G2 / G3 和按 token 区间池化，序列为 [CLS] 单元… [SEP]（双向注意力，G1 里单元也看得到
后面的单元；G3 只给前两个单元）。另加 cls/whole：整场序列最后一层的 CLS 向量（复现之前的 GTE 整场冻结设置）。
没有任务读出和零样本。特征存到 data/features/light/<model>-ctx/。
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")          # ModernBERT 默认 torch.compile，集群上缺 ldconfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402
import time  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.config import base_argparser, config_from_args, exp_dir, resolve, save_config  # noqa: E402

LAYERS = [6, 12, 18, 24, 30, 36]
# 规模曲线：同样的 G1 / G2 / G3 + 任务读出 + 零样本。层取总层数的 1/6 … 6/6
DECODERS = {"qwen4b": "Qwen/Qwen3-4B-Instruct-2507", "qwen1.7b": "Qwen/Qwen3-1.7B", "qwen0.6b": "Qwen/Qwen3-0.6B",
            "smol360": "HuggingFaceTB/SmolLM2-360M-Instruct", "smol135": "HuggingFaceTB/SmolLM2-135M-Instruct"}
ENCODERS = {"gte-mbert": "Alibaba-NLP/gte-modernbert-base", "nomic-mbert": "nomic-ai/modernbert-embed-base",
            "mbert-raw": "answerdotai/ModernBERT-base"}
ENC_LAYERS = [4, 8, 12, 16, 20, 22]           # ModernBERT-base 共 22 层；22 用 last_hidden_state（含最终归一化）
INTRO = ("Below is the transcript of a clinical screening interview between a virtual interviewer (Ellie) and a "
         "participant. Transcription is automatic and may contain errors.\n\n")


def instruction(items: dict) -> str:
    spec = "\n".join(f"Item {k}: {items[k]['text']}" for k in range(1, 9))
    return ("\nRate each PHQ-8 item for the past two weeks, as the participant would report it on the questionnaire: "
            "0 = not at all, 1 = several days, 2 = more than half the days, 3 = nearly every day. If the interview "
            "does not discuss an item directly, estimate it from the overall picture.\n" + spec +
            "\nAnswer each item with a single digit 0-3.")


# ---------------------------------------------------------------- extract
def dec_layers(n_layers: int) -> list[int]:
    return [int(round(n_layers * k / 6)) for k in range(1, 7)]


class Enc:
    def __init__(self, name: str, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16,
                                                          attn_implementation="sdpa").to(device).eval()
        self.device = device
        n = self.model.config.num_hidden_layers
        self.layers = LAYERS if n == 36 else dec_layers(n)
        t = self.tok.apply_chat_template([{"role": "user", "content": "\x00"}], tokenize=False,
                                         add_generation_prompt=True)
        pre, post = t.split("\x00")
        self.pre, self.post = self.ids(pre), self.ids(post)
        self.intro = self.ids(INTRO)
        sc = [self.ids(str(d)) for d in range(4)]
        assert all(len(s) == 1 for s in sc)
        self.w_score = self.model.lm_head.weight[[s[0] for s in sc]].float()       # [4, H]
        self.labels = [self.ids(("" if k == 1 else "\n") + f"Item {k} score:") for k in range(1, 9)]

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def run(self, ids: list[int], spans: list[tuple[int, int]], read: bool):
        """spans：要池化的 token 区间。返回 units [L, U, D]、read [L, 8, D] 或 None、zs logits [8, 4] 或 None。"""
        read_pos = []
        if read:
            ids = ids + self.post
            for lab in self.labels:
                ids = ids + lab
                read_pos.append(len(ids) - 1)
        x = torch.tensor([ids], device=self.device)
        out = self.model.model(input_ids=x, output_hidden_states=True)
        hs = out.hidden_states
        units = torch.stack([torch.stack([hs[li][0, a:b].float().mean(0) for a, b in spans]) for li in self.layers])
        if not read:
            return units.half().cpu(), None, None
        rd = torch.stack([hs[li][0, read_pos].float() for li in self.layers])
        zs = out.last_hidden_state[0, read_pos].float() @ self.w_score.T
        return units.half().cpu(), rd.half().cpu(), zs.cpu()


def extract_session(enc: Enc, qa: list[str], instr: list[int]) -> dict:
    u_ids = [enc.ids(t + "\n") for t in qa]
    head = enc.pre + enc.intro
    # G1 整场 + 读出
    ids, spans = list(head), []
    for u in u_ids:
        spans.append((len(ids), len(ids) + len(u)))
        ids += u
    uw, rw, zw = enc.run(ids + instr, spans, read=True)
    # G2 单独（同时做单元级读出）、G3 前两个单元作上下文
    ul, rl, zl, uc = [], [], [], []
    for j, u in enumerate(u_ids):
        a, b, c = enc.run(head + u + instr, [(len(head), len(head) + len(u))], read=True)
        ul.append(a)
        rl.append(b)
        zl.append(c)
        ctx = [t for v in u_ids[max(0, j - 2):j] for t in v]
        s = len(head) + len(ctx)
        uc.append(enc.run(head + ctx + u, [(s, s + len(u))], read=False)[0])
    return {"unit/whole": uw, "unit/local": torch.cat(ul, 1), "unit/ctx2": torch.cat(uc, 1),
            "read/whole": rw, "read/local": torch.stack(rl).float().mean(0).half(),
            "zs/whole": zw, "zs/local": torch.stack(zl), "n_tokens_whole": len(ids) + len(instr), "layers": enc.layers}


class SmallEnc:
    """双向小编码器（ModernBERT 系），G1 / G2 / G3 + 整场 CLS。"""

    def __init__(self, name: str, device: str):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.cls, self.sep = self.tok.cls_token_id, self.tok.sep_token_id

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def run(self, ids: list[int], spans: list[tuple[int, int]]):
        x = torch.tensor([ids], device=self.device)
        out = self.model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True)
        hs = list(out.hidden_states)
        hs[-1] = out.last_hidden_state
        units = torch.stack([torch.stack([hs[li][0, a:b].float().mean(0) for a, b in spans]) for li in ENC_LAYERS])
        return units.half().cpu(), out.last_hidden_state[0, 0].float().cpu()


def extract_small(enc: SmallEnc, qa: list[str]) -> dict:
    u_ids = [enc.ids(t + "\n") for t in qa]
    ids, spans = [enc.cls], []
    for u in u_ids:
        spans.append((len(ids), len(ids) + len(u)))
        ids += u
    uw, cls = enc.run(ids + [enc.sep], spans)
    ul, uc = [], []
    for j, u in enumerate(u_ids):
        ul.append(enc.run([enc.cls] + u + [enc.sep], [(1, 1 + len(u))])[0])
        ctx = [t for v in u_ids[max(0, j - 2):j] for t in v]
        uc.append(enc.run([enc.cls] + ctx + u + [enc.sep], [(1 + len(ctx), 1 + len(ctx) + len(u))])[0])
    return {"unit/whole": uw, "unit/local": torch.cat(ul, 1), "unit/ctx2": torch.cat(uc, 1), "cls/whole": cls,
            "n_tokens_whole": len(ids) + 1}


def feat_dir_of(cfg, model: str) -> Path:
    return resolve(cfg.paths.features) / "light" / ("qwen4b-ctx" if model == "qwen4b" else f"{model}-ctx")


def extract(cfg, args):
    feat_dir = feat_dir_of(cfg, args.model)
    feat_dir.mkdir(parents=True, exist_ok=True)
    units = json.load(open(resolve(cfg.paths.features) / "light" / "units.json"))["sessions"]
    items = {int(k): v for k, v in yaml.safe_load(open(resolve("resources/item_queries.yaml"))).items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    small = args.model in ENCODERS
    enc = SmallEnc(ENCODERS[args.model], device) if small else Enc(DECODERS[args.model], device)
    instr = None if small else enc.ids(instruction(items))
    sids = sorted(units, key=int)[: args.limit or None]
    t0 = time.time()
    for i, s in enumerate(sids):
        p = feat_dir / f"{s}.pt"
        if p.exists():
            continue
        qa = units[s]["qa"] or units[s]["chunk"]                  # 没有问答对的访谈改用 200 词切块（和 MentalBERT 相同）
        torch.save(extract_small(enc, qa) if small else extract_session(enc, qa, instr), p)
        if i % 20 == 0:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0
            print(f"[extract] {i + 1}/{len(sids)} {time.time() - t0:.0f}s  峰值显存 {mem:.1f} GB", flush=True)
    print("[extract] done", flush=True)


# ---------------------------------------------------------------- eval
def zs_total(logits: torch.Tensor) -> float:
    """[..., 8, 4] logits -> 期望总分（多个单元时先各自求和再取均值）。"""
    p = torch.softmax(logits.float(), -1)
    return float((p * torch.arange(4)).sum(-1).sum(-1).mean())


def evaluate(cfg, args):
    import warnings

    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e123 import boot_official, boot_pooled, ccc, fuse_official, summarize_official, summarize_pooled

    from src.labels import ITEM_COLS, load_labels
    from src.light.fit import Predictor, run_official, run_pooled
    from src.splits import load_folds

    out_dir = exp_dir(cfg, args.name)
    save_config(cfg, out_dir)
    feat_dir = feat_dir_of(cfg, args.model)
    first = torch.load(next(feat_dir.glob("*.pt")), weights_only=False)
    layers = first.get("layers") or (ENC_LAYERS if args.model in ENCODERS else LAYERS)
    units = json.load(open(resolve(cfg.paths.features) / "light" / "units.json"))["sessions"]
    lab = load_labels(cfg)
    have = {int(p.stem) for p in feat_dir.glob("*.pt")}
    ok = lab[lab.sid.isin(have) & lab.phq_total.notna()].reset_index(drop=True)
    sids, split = ok.sid.to_numpy(), ok.split.to_numpy()
    y_tot, y_items = ok.phq_total.to_numpy(float), ok[ITEM_COLS].to_numpy(float)
    folds = load_folds(cfg).set_index("sid")["fold"]
    fold = np.array([int(folds.get(s, -1)) for s in sids])
    fold_of = {int(s): int(f) for s, f in zip(sids, fold)}
    pool_idx = np.where(np.isin(split, ["train", "dev"]))[0]
    seeds, k_in = list(cfg.light.seeds), cfg.light.inner_k

    F: dict[str, list] = {}
    ntok = []
    for s in sids:
        d = torch.load(feat_dir / f"{s}.pt", weights_only=False)
        ntok.append(d["n_tokens_whole"])
        for c in ("unit/whole", "unit/ctx2", "unit/local", "read/whole", "read/local"):
            if c not in d:
                continue
            m = d[c].float().mean(1)                                     # [L, D]：单元均值 / 8 个读出位置均值
            for li, L in enumerate(layers):
                F.setdefault(f"{c}/L{L}", []).append(m[li].numpy())
        if "cls/whole" in d:
            F.setdefault("cls/whole", []).append(d["cls/whole"].numpy())
        if "zs/whole" in d:
            F.setdefault("zs/whole", []).append([zs_total(d["zs/whole"])])
            F.setdefault("zs/local", []).append([zs_total(d["zs/local"])])
    F = {k: np.asarray(v, np.float32) for k, v in F.items()}
    print(f"[data] {len(ok)} 人；整场 token 中位 {int(np.median(ntok))}，最多 {max(ntok)}", flush=True)

    texts = [" \n".join(units[str(s)]["whole"]) for s in sids]

    def SP(kind, feats=None, texts_=None):
        return Predictor(kind, y_tot, y_items, texts_, feats, seeds, k_in)

    configs = {"tfidf/ridge": SP("tfidf", texts_=texts)}
    configs.update({k: SP("ridgew", v) for k, v in F.items()})
    if args.only:
        configs = {k: v for k, v in configs.items() if k in args.only or k == "tfidf/ridge"}

    off, pool, rows = {}, {}, []
    for name, pred in configs.items():
        t = time.time()
        d = run_official(pred, sids, split, fold, ("dev",))
        off[name] = d
        rows += summarize_official(name, d)
        td = d[d.split.isin(["train", "dev"])]
        msg = f"official 219 {ccc(td.y, td.yhat_scale):.3f} dev {ccc(d[d.split == 'dev'].y, d[d.split == 'dev'].yhat_scale):.3f}"
        if not args.skip_pooled:
            dp = run_pooled(pred, pool_idx, sids, cfg.light.repeats, cfg.splits.n_folds)
            pool[name] = dp
            rows += summarize_pooled(name, dp)
            msg += f"  pooled {np.mean([ccc(g.y, g.yhat_scale) for _, g in dp.groupby('repeat')]):.3f}"
        print(f"[{name}] {time.time() - t:.0f}s  {msg}", flush=True)

    fused = {}
    for name in [k for k in off if k != "tfidf/ridge"]:
        fused[f"tfidf+{name}"] = fz = fuse_official([off["tfidf/ridge"], off[name]], fold_of)
        rows += summarize_official(f"tfidf+{name}", fz)
    summ = pd.DataFrame(rows)
    summ.to_csv(out_dir / "summary.csv", index=False)
    allp = [d.assign(config=c, protocol="official") for c, d in {**off, **fused}.items()]
    allp += [d.assign(config=c, protocol="pooled") for c, d in pool.items()]
    pd.concat(allp, ignore_index=True).to_csv(out_dir / "preds.csv", index=False)

    pairs = []
    for L in layers:
        pairs += [(f"unit/whole/L{L}", f"unit/local/L{L}"), (f"unit/ctx2/L{L}", f"unit/local/L{L}"),
                  (f"unit/whole/L{L}", f"unit/ctx2/L{L}"), (f"read/whole/L{L}", f"read/local/L{L}")]
    pairs.append(("zs/whole", "zs/local"))
    pairs += [(f"unit/whole/L{layers[-1]}", "cls/whole")]
    bt = []
    for a, r in pairs:
        if a not in off or r not in off:
            continue
        sub = {a: off[a], r: off[r]}
        bt += boot_official(sub, r, ["train", "dev"]) + boot_official(sub, r, ["dev"])
        if a in pool and r in pool:
            bt += boot_pooled({a: pool[a], r: pool[r]}, r)
    bt += boot_official({"tfidf/ridge": off["tfidf/ridge"], **fused}, "tfidf/ridge", ["train", "dev"])
    bt = pd.DataFrame(bt)
    bt.to_csv(out_dir / "bootstrap.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.float_format", "{:.3f}".format):
        s = summ[summ.cal == "scale"]
        print(s.pivot_table(index="config", columns=["protocol", "split"], values="ccc", sort=False).to_string())
        print(bt[["config", "ref", "protocol", "split", "n", "delta", "lo", "hi", "p_gt0"]].to_string(index=False))


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--stage", choices=["extract", "eval"], required=True)
    ap.add_argument("--name", default="h2")
    ap.add_argument("--model", default="qwen4b", choices=[*DECODERS, *ENCODERS])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-pooled", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    cfg = config_from_args(args)
    extract(cfg, args) if args.stage == "extract" else evaluate(cfg, args)


if __name__ == "__main__":
    main()
