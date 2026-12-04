#!/bin/bash -l
# protocol=cv 的 Stage 1 训练任务（数组，一个任务 = 一个 (配置, 折, seed)）。已有结果的任务直接跳过。
#   python scripts/evaluation/cv_bench.py tasks --keys OFF_v2_base ALLQA_v2_base        # 看下标
#   sbatch --array=0-4 --time=03:30:00 --job-name=cv-off  scripts/evaluation/cv_run.sbatch --keys OFF_v2_base
#   sbatch --array=0-4 --time=03:00:00 --job-name=cv-allqa scripts/evaluation/cv_run.sbatch --keys ALLQA_v2_base
#   sbatch --array=0-4 --time=01:30:00 --job-name=cv-r     scripts/evaluation/cv_run.sbatch --keys R_v2_base
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --output=/home/hpc/b279bb/b279bb39/Abschlussarbeit-multilingual-math-reasoning/MLinHealth-depression-detection/logs/cv/%x-%A_%a.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
set -euo pipefail
cd /home/hpc/b279bb/b279bb39/Abschlussarbeit-multilingual-math-reasoning/MLinHealth-depression-detection
source scripts/env.sh
python scripts/evaluation/cv_bench.py run --work "$TMPDIR" "$@"
