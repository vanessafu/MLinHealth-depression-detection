#!/bin/bash -l
# gpt-oss-20b 零样本老师（逐题软标签）。  sbatch scripts/evaluation/teacher_gptoss.sbatch --mode direct
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --time=02:00:00
#SBATCH --job-name=teacher-gptoss
#SBATCH --output=/home/hpc/b279bb/b279bb39/Abschlussarbeit-multilingual-math-reasoning/MLinHealth-depression-detection/logs/cv/%x-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
set -euo pipefail
cd /home/hpc/b279bb/b279bb39/Abschlussarbeit-multilingual-math-reasoning/MLinHealth-depression-detection
source scripts/env.sh
python scripts/evaluation/teacher_gptoss.py --work "$TMPDIR" "$@"
