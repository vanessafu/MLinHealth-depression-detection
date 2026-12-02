"""零样本"整场访谈"打分：不训练、不用标签，让 LLM 读访谈开始后的完整转写（Ellie + 受访者），给出
  sev   严重程度档 A–E（PHQ-8 0–4 / 5–9 / 10–14 / 15–19 / 20–24）的概率 -> 期望总分（各档中点加权）
  item  8 道题各自 0–3 的期望分（整场访谈作上下文，不做检索）-> 求和
输出 outputs/zeroshot_global/scores.csv，给 stack_test.py --extra 用。

  python scripts/analysis/zeroshot_global.py --config config/qwen4b/W.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json  # noqa: E402

import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src import N_ITEMS  # noqa: E402
from src.config import base_argparser, config_from_args, resolve  # noqa: E402
from src.labels import load_labels  # noqa: E402
from src.preprocessing import interim_path  # noqa: E402
from src.stage1.retrieval import load_item_defs  # noqa: E402

SEV = ["A", "B", "C", "D", "E"]
SEV_MID = np.array([2.0, 7.0, 12.0, 17.0, 22.0])
INTRO = ("Below is the full transcript of a clinical screening interview between a virtual interviewer (Ellie) "
         "and a participant. Transcription is automatic and may contain errors.\n\n")


def interview_text(cfg, sid: int) -> str:
    tr = json.load(open(interim_path(cfg, "transcripts", sid, "json")))
    t0 = tr["interview_start"]
    lines, prev = [], None
    for s in tr["segments"]:
        if s["end"] <= t0 - 0.5 or not s.get("text", "").strip():
            continue
        who = "Ellie" if s.get("speaker") == "ELLIE" else "Participant"
        if who == prev:
            lines[-1] += " " + s["text"].strip()
        else:
            lines.append(f"{who}: {s['text'].strip()}")
        prev = who
    return "\n".join(lines)


def main():
    ap = base_argparser(__doc__)
    ap.add_argument("--out", default="outputs/zeroshot_global/scores.csv")
    args = ap.parse_args()
    cfg = config_from_args(args)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mc = cfg.stage1.model
    tok = AutoTokenizer.from_pretrained(mc.base)
    model = AutoModelForCausalLM.from_pretrained(mc.base, torch_dtype=torch.bfloat16,
                                                 attn_implementation=mc.attn_implementation).to("cuda").eval()
    head = model.get_output_embeddings().weight

    def tid(t):
        ids = tok.encode(t, add_special_tokens=False)
        assert len(ids) == 1, (t, ids)
        return ids[0]
    sev_ids = torch.tensor([tid(x) for x in SEV], device="cuda")
    dig_ids = torch.tensor([tid(str(x)) for x in range(4)], device="cuda")
    items = load_item_defs(cfg)
    lab = load_labels(cfg)
    lab = lab[lab.split.isin(["train", "dev", "test"])]

    questions = [("sev", "Based on the whole interview, how severe are the participant's depressive symptoms over the "
                         "past two weeks, as they would report them on the PHQ-8 questionnaire? "
                         "A = none (0-4), B = mild (5-9), C = moderate (10-14), D = moderately severe (15-19), "
                         "E = severe (20-24). Answer with a single letter.", sev_ids)]
    for k in range(1, N_ITEMS + 1):
        questions.append((f"it{k}", f"Rate PHQ-8 item {k} for the past two weeks, as the participant would report it: "
                                    f"{items[k]['text']}. 0 = not at all, 1 = several days, 2 = more than half the days, "
                                    "3 = nearly every day. If the interview does not discuss it directly, estimate it "
                                    "from the overall picture. Answer with a single digit 0-3.", dig_ids))

    rows = []
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for sid, split in tqdm(list(zip(lab.sid, lab.split))):
        p_tr = interim_path(cfg, "transcripts", sid, "json")
        if not p_tr.exists():
            continue
        text = interview_text(cfg, sid)
        r = {"sid": int(sid), "split": split, "n_words": len(text.split())}
        for name, q, ids in questions:
            msg = tok.apply_chat_template([{"role": "user", "content": INTRO + text + "\n\n" + q}], tokenize=False,
                                          add_generation_prompt=True)
            enc = tok(msg, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                h = model.model(**enc).last_hidden_state[:, -1, :]
                p = (h @ head[ids].T).float().softmax(-1)[0].cpu().numpy()
            if name == "sev":
                r.update({f"sev_{c}": float(x) for c, x in zip(SEV, p)})
                r["sev_exp"] = float(p @ SEV_MID)
            else:
                r[name] = float(p @ np.arange(4))
        r["items_sum"] = sum(r[f"it{k}"] for k in range(1, N_ITEMS + 1))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"{len(df)} sessions -> {out}  (max words {df.n_words.max()})")


if __name__ == "__main__":
    main()
