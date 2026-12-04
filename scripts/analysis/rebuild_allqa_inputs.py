"""把 cv_bench 里 ALLQA 实际看到的 Q-A 对在本地重建一份，供分析 notebook 使用（CPU，不训练）。

cv_bench.cmd_run 每个任务在临时目录 <work>/cv_<tag>/interim 里重建 Q-A 对（挖掘的问题库 + 说话人重判），
那份文件没有保留；data/interim/qa_pairs/norapport 是更早用原始问题库生成的，和模型输入不一样。
这里用和 cv_bench.make_cfg / prepare_inputs 完全相同的配置重跑一次 "说话人重判 + qa" 两步：

  source scripts/env.sh
  python scripts/analysis/rebuild_allqa_inputs.py                 # 219 人 -> data/interim/analysis_allqa/
  python scripts/analysis/rebuild_allqa_inputs.py --sids 300 301  # 只跑几个人

输出：data/interim/analysis_allqa/{transcripts,qa_pairs/norapport}/<sid>.json
（transcripts 是重判后的说话人，qa_pairs 就是 ALLQA 提示词里的问答对）
"""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data/interim/analysis_allqa"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sids", nargs="*", type=int, default=None)
    ap.add_argument("--key", default="ALLQA_v1_base", help="只影响配置（ALLQA_v1 / v2 的 Q-A 对是同一份）")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("cvb", ROOT / "scripts/evaluation/cv_bench.py")
    cvb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cvb)
    from src.audio import find_audio

    cfg = cvb.make_cfg(OUT.parent / "_cfg_unused", a.key)
    cfg.paths.interim = str(OUT)              # 结果写到固定目录，而不是 cv 的临时目录
    cfg.experiment.device = "cpu"
    _, folds = cvb.pool_and_folds(cfg)
    sids = a.sids or folds.sid.tolist()
    audio = find_audio(cfg)
    missing = [s for s in sids if s not in audio]
    if missing:
        print("no audio for", missing)
    sids = [s for s in sids if s in audio]
    print(f"rebuilding Q-A pairs for {len(sids)} sessions -> {OUT}")
    cvb.s1b.build_qa(cfg, sids, audio, reassign=True)
    print("done")


if __name__ == "__main__":
    main()
