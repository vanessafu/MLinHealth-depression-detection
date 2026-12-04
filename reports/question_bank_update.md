# Ellie 问题库更新（2026-12-04）与现有模型清单

## 1. 这次加了什么

文件：`resources/ellie_questions_mined.csv`，从 213 行（含表头）增加到 222 行，新增 9 条，没有删除或修改任何已有条目。
新增条目的 `notes` 列统一写为 `added:daic_topics`，用 `grep added:daic_topics` 可以全部找出来。
来源是 DAIC-WOZ 话题表（83 个话题，每个话题附一句 Ellie 的示例问题）。逐句与库做模糊匹配，挑出库里没有、或者只有被 ASR 转错版本的问题。

| # | text | type | rapport | items | 加入原因 |
|---|---|---|---|---|---|
| 1 | what's the hardest thing about being a parent | main | 0 | – | 库里只有 ASR 转错的 "…about being a child"（旧条目保留） |
| 2 | do you find it easy to be a parent | main | 0 | – | 库里只有 ASR 转错的 "do you find it easy with your parents"（旧条目保留） |
| 3 | do you have disturbing thoughts | main | 0 | – | 库里没有 |
| 4 | are they triggered by something | followup | 0 | – | 库里没有；在访谈中跟在睡眠问题后面 |
| 5 | what's it like for you living with them | main | 0 | – | 库里没有 |
| 6 | did you ever see combat | main | 0 | – | 库里没有 |
| 7 | how did serving in the military change you | main | 0 | – | 库里没有 |
| 8 | can you tell me about that | followup | 0 | – | 措辞不同：库里只有 "can you tell me more about that" |
| 9 | why don't we talk about that later | followup | 0 | – | 措辞不同：库里只有 "let's come back to that later" |

没有加入的：
- 表里其余 70 个话题已经在库里，其中包括星号标出的 8 个关键话题。
- why_move_la、therapist_affect、avoid 这三个话题，库里只有 ASR 转错的版本，这次没有加标准句。
- job 话题的示例 "what are you" 是截断的句子，没有加。
- 新条目都没有打题目标签（items），不会改变 probe 覆盖率。

**这次修改会影响什么**：问题库决定了 Ellie 的说话人判定（`identify_ellie`）、句子分类，以及 Q-A 切分（阈值 `match_threshold=0.60`，rapidfuzz ratio）。改库之后：
- 用到 Q-A 对的输入（R、ALLQA）以及零样本老师的输入都会变化；
- OFF（官方转写）不经过问题库，不受影响。

## 2. 现有模型都是在什么设置下跑的

### 共同设置

| 项目 | 取值 |
|---|---|
| 协议 | `evaluation.protocol=cv`：train + dev 共 219 人，5 折（`data/splits/folds_cv.csv`，每折 6 个 AI 访谈），只看 OOF；test 没有使用 |
| 基座模型 | Qwen/Qwen3-4B-Instruct-2507 + LoRA（r=16，α=32，dropout 0.05，作用于 q/k/v/o_proj） |
| 训练 | 固定 2 个 epoch，不做早停；lr 1e-4，warmup 5%，每步 2 个 session × 8 题，梯度裁剪 1.0 |
| 种子 | 每个配置 2 个 seed（42、142），OOF 取两者概率的平均 |
| 逐题任务 | 每题输出 0–3 的分布，总分 = 8 题期望之和（`tot` 变体除外） |
| 问题库 | **所有现有结果都用旧版库**（213 行，commit ae9b804，2026-11-25 02:01）。最早的 run 生成于 2026-11-25 19:35，最晚的生成于 2026-12-03 06:10，期间库没有改动 |
| 代码与结果 | `scripts/evaluation/cv_bench.py`（`make_cfg`）；OOF 在 `logs/cv/runs/<key>_f<fold>_s<seed>.npz` |

### 每个配置

配置名的格式是 `<输入>_<提示词>_<变体>`。

| 配置 | 输入 | 提示词 | 变体 | max_length | 每个 run 约用时 | 受问题库影响 |
|---|---|---|---|---|---|---|
| R_v1_base | 每题检索前 6 个 Q-A（Qwen3-Embedding-0.6B + 指令） | v1 | 逐题 | 4096 | 5 min | 是 |
| R_v2_base | 同上 | v2 | 逐题 | 4096 | – | 是 |
| ALLQA_v1_base | 全部 Q-A 对（去掉 rapport 问题） | v1 | 逐题 | 4096 | 12 min | 是 |
| ALLQA_v2_base | 同上 | v2（超长时按检索优先级删证据） | 逐题 | 4096 | – | 是 |
| ALLQA_v1_lc50 | 同 ALLQA_v1 | v1 | 学习曲线：每折训练集按 PHQ 分层抽取 50%（约 88 人） | 4096 | – | 是 |
| ALLQA_v1_lc75 | 同上 | v1 | 抽取 75%（约 131 人） | 4096 | – | 是 |
| ALLQA_v1_pcl | 同上 | v1 | 加 PCL-C 辅助回归（权重 0.5，只在训练时用） | 4096 | – | 是 |
| ALLQA_v2_tot | 同 ALLQA_v2 | v2 | 不逐题打分，一条提示词 + 回归头直接预测总分 | 4096 | 2 min | 是 |
| OFF_v1_base | 整份官方转写（不经过音频和问题库） | v1 | 逐题 | 5120 | 14 min | 否 |
| OFF_v2_base | 同上 | v2（超长时从中间截断） | 逐题 | 5120 | – | 否 |
| OFF_v2_tot | 同上 | v2 | 直接预测总分 | 5120 | – | 否 |

两种提示词的区别：
- v1：每个回答最多保留 150 词，超长部分从左边截断。
- v2：加入角色说明、判分原则、逐题评分标准和说话人标签；回答不截断，超出 token 预算时按策略删减证据。

### 集成与零样本老师（不训练）

| 名称 | 组成 | 说明 |
|---|---|---|
| ENS3 | ALLQA_v1_base + ALLQA_v2_base + OFF_v1_base | 等权平均逐题概率。成员组合按 cv_benchmark 报告的约定，代码里没有固定定义（`src/analysis/data.py` 的 `ENSEMBLES`） |
| ENS_ALLQA_v1+v2 | ALLQA_v1_base + ALLQA_v2_base | 同上 |
| ENS_ALLQA_v1+OFF_v1 | ALLQA_v1_base + OFF_v1_base | 同上 |
| TEACHER_gptoss_zs | gpt-oss-20b 零样本，direct 模式（不推理，直接读 "0"–"3" 的概率） | 输入和提示词与 ALLQA_v2 相同，**受问题库影响**；结果在 `logs/cv/teacher/gptoss_allqa_v2.npz`（2026-12-03） |

### 分析用的中间数据

`data/interim/analysis_allqa/`（notebook 03/04/05 用到的 Q-A 对）是用旧版库重建的，和上面的模型结果一致。

## 3. 改库之后要做什么

在重跑之前，旧结果和新库是不对应的：现有的所有数字都对应旧版库。

1. 先确认新库确实改变了 Q-A 切分。比较新旧库下每个会话的 Q-A 对数，重点看之前 Q-A 少于 10 对的 35 人和没有 Q-A 的 6 人。
2. 如果有变化，需要重跑的是 R_*、ALLQA_*、零样本老师，以及包含 ALLQA 成员的集成。OFF_* 不需要重跑。
3. 重建分析用的 Q-A（`python scripts/analysis/rebuild_allqa_inputs.py`），然后重跑 notebook 03–05。
4. 新结果与旧结果对比时，用配对 bootstrap（`cv_bench.py aggregate`），并在报告里注明所用问题库的版本。
