"""准备 test 集：标签 + 音频 / 官方转写。原有的 train/dev 标签文件不动。

来源：data/labels/detailed_lables.csv（275 人，含 test 的 PHQ-8 逐题分，列名与官方 split 文件不同）
输出：
  data/labels/test_split.csv                 Participant_ID, Gender, PHQ_Binary, PHQ_Score（与 train/dev 同格式）
  data/labels/Detailed_PHQ8_Labels_all.csv   train/dev/test 全部 275 人的逐题分（与 Detailed_PHQ8_Labels.csv 同格式）
  data/raw/test/XXX_P/{XXX_AUDIO.wav, XXX_Transcript.csv}   从 $HPCVAULT/data 复制
同时检查 train/dev 在两个标签来源里是否一致（已知：官方文件里 485 / 486 的逐题分互换了，新文件用 detailed_lables.csv）。

  python scripts/data/prepare_test_split.py [--no-copy]
"""
import argparse
import os
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "data/labels"
ITEMS = ["PHQ_8NoInterest", "PHQ_8Depressed", "PHQ_8Sleep", "PHQ_8Tired", "PHQ_8Appetite", "PHQ_8Failure",
         "PHQ_8Concentrating", "PHQ_8Moving"]
SRC_ITEMS = ["PHQ8_1_NoInterest", "PHQ8_2_Depressed", "PHQ8_3_Sleep", "PHQ8_4_Tired", "PHQ8_5_Appetite",
             "PHQ8_6_Failure", "PHQ8_7_Concentration", "PHQ8_8_Psychomotor"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--src", default=os.path.expandvars("$HPCVAULT/data"))
    a = ap.parse_args()

    det = pd.read_csv(LAB / "detailed_lables.csv")
    det = det.rename(columns={"Participant": "Participant_ID", **dict(zip(SRC_ITEMS, ITEMS))})
    det["PHQ_Score"] = det[ITEMS].sum(1)
    mism = det[det.PHQ_Score != det.Depression_severity]
    print(f"items sum != Depression_severity: {len(mism)} sessions {mism.Participant_ID.tolist()[:10]}")

    # train/dev 一致性
    old = pd.read_csv(LAB / "Detailed_PHQ8_Labels.csv")
    m = old.merge(det[["Participant_ID", *ITEMS]], on="Participant_ID", suffixes=("", "_new"))
    diff = [c for c in ITEMS if (m[c] != m[c + "_new"]).any()]
    print(f"train/dev overlap {len(m)}/{len(old)} sessions, item columns differing: {diff or 'none'}")

    test = det[det.split == "test"].copy()
    test["Gender"] = test.gender
    test["PHQ_Binary"] = (test.PHQ_Score >= 10).astype(int)
    test[["Participant_ID", "Gender", "PHQ_Binary", "PHQ_Score"]].to_csv(LAB / "test_split.csv", index=False)
    # 全部用 detailed_lables.csv：官方 Detailed_PHQ8_Labels.csv 里 485 / 486 两行的逐题分是互换的
    # （逐题之和与 split 文件的 PHQ_Score 对不上），detailed_lables.csv 与 PHQ_Score 一致
    allp = det[["Participant_ID", *ITEMS]].assign(PHQ_8Total=det.PHQ_Score).sort_values("Participant_ID")
    allp.to_csv(LAB / "Detailed_PHQ8_Labels_all.csv", index=False)
    print(f"test {len(test)} sessions (AI {int((test.Participant_ID >= 600).sum())}), "
          f"PHQ mean {test.PHQ_Score.mean():.2f}, >=10: {int((test.PHQ_Score >= 10).sum())}")
    print(f"-> {LAB / 'test_split.csv'}, {LAB / 'Detailed_PHQ8_Labels_all.csv'} ({len(allp)} rows)")

    if a.no_copy:
        return
    n = 0
    for sid in test.Participant_ID:
        dst = ROOT / f"data/raw/test/{sid}_P"
        dst.mkdir(parents=True, exist_ok=True)
        for name in (f"{sid}_AUDIO.wav", f"{sid}_Transcript.csv"):
            s, d = Path(a.src) / f"{sid}_P" / name, dst / name
            if s.exists() and not d.exists():
                shutil.copy2(s, d)
                n += 1
            elif not s.exists():
                print("missing", s)
    print(f"copied {n} files -> data/raw/test/")


if __name__ == "__main__":
    main()
