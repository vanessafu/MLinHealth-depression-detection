"""冻结 MentalBERT 的分窗口单元向量（M 分支的特征）。分窗口 / 池化见 src/light/hier.py。

  python scripts/light/hier_ft.py --config config/light/base.yaml

产物：data/features/light/mentalbert-win/<units>.pt（{"sids", "emb": 每场 [U_i, 768]}）；
之后用 e123.py --extra mentalbert-win:qa 做岭回归和与 TF-IDF 的嵌套 Stack（锁定配置）。已存在时跳过。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402
import time  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.config import base_argparser, config_from_args, resolve  # noqa: E402
from src.labels import load_labels  # noqa: E402
from src.light.hier import encode_sessions, load_bert, session_windows  # noqa: E402


def main():
    ap = base_argparser(__doc__)
    args = ap.parse_args()
    cfg = config_from_args(args)
    hp = dict(cfg.light.hier)
    device = cfg.experiment.device if torch.cuda.is_available() else "cpu"
    p = resolve(cfg.paths.features) / "light" / "mentalbert-win" / f"{hp['units']}.pt"
    if p.exists():
        print(f"[frozen_win] 已存在 {p}")
        return

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hp["model"])
    lab = load_labels(cfg)
    units = json.load(open(resolve(cfg.paths.features) / "light" / "units.json"))["sessions"]
    ok = lab[lab.sid.astype(str).isin(units.keys()) & lab.phq_total.notna()].reset_index(drop=True)
    sids = ok.sid.to_numpy()
    src = [units[str(s)][hp["units"]] or units[str(s)]["chunk"] for s in sids]
    sess_wins = [session_windows(tok, u, hp["max_len"], hp["q_prefix"], hp["overlap"]) for u in src]
    n_win = sum(len(w) for w, _ in sess_wins)
    tokens = np.array([sum(len(x) for x in w) for w, _ in sess_wins])
    print(f"[data] {len(ok)} 人；{sum(len(u) for u in src)} 个单元 -> {n_win} 个窗口；"
          f"没有问答对改用切块 {sum(not units[str(s)][hp['units']] for s in sids)} 场；"
          f"每场 token 中位数 {np.median(tokens):.0f}，最大 {tokens.max()}；device={device}", flush=True)

    t = time.time()
    enc = load_bert(hp["model"], device)
    emb = encode_sessions(enc, sess_wins, range(len(sids)), device, tok.pad_token_id or 0, units=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"sids": [int(s) for s in sids], "emb": [e.half() for e in emb], "qid": None, "truncated": 0,
                "model": hp["model"], "pooling": ["mean"], "windows": n_win}, p)
    print(f"[frozen_win] {len(emb)} 场的单元向量 -> {p}，{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
