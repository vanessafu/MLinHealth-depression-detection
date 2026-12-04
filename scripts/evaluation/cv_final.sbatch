#!/bin/bash -l
# 选定配置在 test 上评估【一次】（第二次会被 TEST_EVALUATED.json 拒绝）。
# 前提：OOF 已全部跑完；输入不是 OFF 时，56 个 test session 已经预处理（见 reports/evaluation_protocol.md）。
#   sbatch scripts/evaluation/cv_final.sbatch --key ALLQA_v2_base
#SBATCH --job-name=cv-final
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/hpc/b279bb/b279bb39/Abschlussarbeit-multilingual-math-reasoning/MLinHealth-depression-detection/logs/cv/%x-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
set -euo pipefail
cd /home/hpc/b279bb/b279bb39/Abschlussarbeit-multilingual-math-reasoning/MLinHealth-depression-detection
source scripts/env.sh
python scripts/evaluation/cv_bench.py final --work "$TMPDIR" "$@"
