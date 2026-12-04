"""数据分析 / 误差分析用的共享代码（notebooks/*.ipynb 调用）。只读 data/ 和 logs/，结果写 outputs/analysis/。

  data.py     标签、5 折、每个 session 的长度 / 转写 / Q-A 特征、OOF 预测（各 setting + 集成）
  stats.py    回归指标（MAE / RMSE / r / CCC）、bootstrap、分段指标、组间检验、信度
  quality.py  无人工金标准时的转写质量诊断（SNR、ASR 置信度、跨系统一致性、说话人、Q-A 匹配、症状覆盖）
  plots.py    统一配色的 matplotlib 图
"""
