#!/bin/bash -l
# 零样本比较提示词（219 人，不训练、不碰 test）-> logs/cv/zeroshot.json
#   sbatch scripts/evaluation/cv_zeroshot.sbatch [--keys ...]
#SBATCH --job-name=cv-zeroshot
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/hpc/b279bb/b279bb39/Abschlussarbeit-multilingual-math-reasoning/MLinHealth-depression-detection/logs/cv/%x-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
set -euo pipefail
cd /home/hpc/b279bb/b279bb39/Abschlussarbeit-multilingual-math-reasoning/MLinHealth-depression-detection
source scripts/env.sh
python scripts/evaluation/cv_bench.py zeroshot --work "$TMPDIR" "$@"
