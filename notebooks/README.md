# 分析 notebook

| notebook | 任务 | 依赖 |
|---|---|---|
| `01_label_distribution` | 1.1 总分分布、10 分断层检验、train/dev 一致性；1.2 逐题分布、题间 / 题总相关、标签审计 | 只读标签 |
| `02_train_dev_covariates` | 1.3 train vs dev（SMD、Love plot）、缺失 / 异常、PHQ 与长度 / 回答方式、5 折组成 | ① |
| `03_transcript_quality` | 1.4 SNR、ASR 置信度、跨系统 cross-WER、说话人银标准、Q-A 匹配、症状覆盖、人工标注抽样与估计 | ① ② |
| `04_oof_error_analysis` | 1.5 每个 setting × 每一折；2 OOF 分段表、四张诊断图、RMSE 影响、最难的患者、病例卡 | ① |
| `05_item_level` | 3 逐题 r / MAE / RMSE / CCC / SD、题间相关坍缩、"只靠严重程度" 基线、症状特异偏相关 | （03 的覆盖表可选） |

一次性准备：

```bash
source scripts/env.sh
# ipykernel 已装进 .venv（Helma 没有 uv 模块时：.venv/bin/python -m ensurepip && .venv/bin/python -m pip install ipykernel）
python scripts/analysis/rebuild_allqa_inputs.py        # ① 重建 ALLQA 实际看到的 Q-A 对（CPU，单进程约 1 分钟/人；可用 --sids 分块并行）
sbatch scripts/analysis/transcript_quality.sbatch      # ② notebook 03 的句向量（GPU 几分钟；CPU 要几个小时）
```

每张图 / 每张表怎么读：见 [READING_GUIDE.md](READING_GUIDE.md)。

共享代码在 `src/analysis/`（data / stats / quality / plots），所有表和图写到 `outputs/analysis/`
（`figures/`、`cases/` 病例卡、`annotation/` 人工标注表、`cache/`）。
