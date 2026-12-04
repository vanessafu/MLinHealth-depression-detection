"""预计算 notebooks/03_transcript_quality.ipynb 里耗时的部分（句向量），GPU 上 1–2 分钟，CPU 上几个小时。

句向量按 (模型, 文本列表) 的哈希缓存在 outputs/analysis/cache/emb_*.npz，notebook 用同样的 sids / 模型时直接读缓存。
同时把三张结果表写到 outputs/analysis/：qa_alignment.csv、symptom_coverage.csv、transcript_quality_raw.csv。

  sbatch scripts/analysis/transcript_quality.sbatch          # 推荐（GPU）
  python scripts/analysis/transcript_quality.py --subset 10  # 本地试跑
前提：先跑过 scripts/analysis/rebuild_allqa_inputs.py（ALLQA 的 Q-A 对）。
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.analysis import data as D, quality as Q  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--device", default=None)
    ap.add_argument("--subset", type=int, default=None)
    a = ap.parse_args()
    lab = D.load_labels()
    sids = lab.sid.tolist()[: a.subset] if a.subset else lab.sid.tolist()
    print(f"{len(sids)} sessions, Q-A dir {D.qa_dir()}", flush=True)
    qa = Q.qa_alignment(Q.qa_table(sids), a.model, a.device)
    qa.drop(columns=["items"]).to_csv(D.OUT / "qa_alignment.csv", index=False)
    print("qa_alignment done", flush=True)
    cov = Q.symptom_coverage(sids, a.model, a.device)
    cov["long"].assign(sem_thr=cov["sem_thr"]).to_csv(D.OUT / "symptom_coverage.csv", index=False)
    print("symptom_coverage done, threshold", cov["sem_thr"], flush=True)
    rows = []
    for sid in sids:
        rows.append({**Q.cross_asr(sid)[0], **Q.speaker_silver(sid), **Q.content_recall(sid)})
    pd.DataFrame(rows).to_csv(D.OUT / "transcript_quality_raw.csv", index=False)
    print("done ->", D.OUT, flush=True)


if __name__ == "__main__":
    main()
