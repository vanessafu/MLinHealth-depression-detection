# 评估方式切换：train + dev 合并 5 折，test 只评估一次

## 1. 为什么换

- dev 只有 56 人，CCC 的 bootstrap 95% 区间宽约 ±0.2，配置之间 0.03–0.07 的差距分辨不出来；而且我们已经在 dev 上比较了十几种配置，dev 分数会偏乐观。
- test 标签其实是有的（`data/labels/detailed_lables.csv`），而且 test 与 train / dev 分布不同：

| split | 人数 | AI 访谈（ID ≥ 600） | 平均 PHQ | PHQ ≥ 10 |
|---|---|---|---|---|
| train | 163 | 20 | 6.66 | 50 |
| dev | 56 | 10 | 6.59 | 15 |
| test | 56 | **56** | **8.12** | **21** |

新协议：train + dev = 219 人做 5 折，**所有比较 / 选择都只看 OOF**（219 人，置信区间约窄一半）；选定最终方案后在 test 上**只评估一次**；所有结果分 AI / WoZ 报告。

## 2. 一次性准备（已完成）

```bash
python scripts/data/prepare_test_split.py          # test 标签 + 复制 test 音频 / 官方转写
python scripts/preprocessing/prepare_labels.py --set evaluation.protocol=cv   # -> data/splits/folds_cv.csv
```

- `data/labels/test_split.csv`、`data/labels/Detailed_PHQ8_Labels_all.csv`（275 人）。
  **注意**：官方 `Detailed_PHQ8_Labels.csv` 里 485 / 486 的逐题分互换了（逐题之和与 `PHQ_Score` 对不上），新文件已改用一致的来源，`config/default.yaml` 的 `labels.detailed_file` 已指向新文件。
- test 音频放在 `$WORK/edaic-cache/raw/test`（`/home/hpc` 配额快满了），`data/raw/test` 是软链接。
- 5 折按 PHQ 粗分箱（0–4 / 5–9 / ≥10）× 采集方式分层（`splits.stratify_by_cv`），每折 6 个 AI 访谈、5–8 个 PHQ ≥ 15。

## 3. 怎么切换

所有切换都是配置项，默认值保持原来的行为：

```yaml
evaluation:
  protocol: dev     # dev：原来的（train 5 折 + dev）；cv：train+dev 5 折，只看 OOF
  final: false      # true：同时在 test 上出预测 / 指标（第一次写 TEST_EVALUATED.json，第二次报错）
  allow_retest: false
```

| 用法 | 命令 |
|---|---|
| 主管线（Stage 1 / 2 / 融合） | 各脚本加 `--set evaluation.protocol=cv`；最后一次加 `evaluation.final=true` |
| benchmark（推荐） | `scripts/evaluation/cv_bench.py`（见下） |

主管线在 `protocol=cv` 下的行为：K 折 = 219 人，`teacher_oof.npz` / `predictions.csv` 里 `split=train` 的行就是 219 人的 OOF；β、校准都在 OOF 上选；dev 不再单独出预测；test 只有 `final=true` 时才出现，`evaluate.py` 会同时报告 AI / WoZ 子集。

### benchmark 流程（`cv_bench.py`）

配置 key = `<输入>_<提示词>_<变体>`：输入 `R`（检索）/ `ALLQA`（全部 Q-A）/ `OFF`（官方转写）；提示词 `v1` / `v2`；变体 `base` / `bin` / `w` / `wbin`。

```bash
# 0) 零样本比较提示词（不训练，几十分钟）           -> logs/cv/zeroshot.json
sbatch scripts/evaluation/cv_zeroshot.sbatch

# 1) 训练：一个数组任务 = 一个 (配置, 折, seed)；LoRA 存到 $WORK/edaic-cv/adapters/
python scripts/evaluation/cv_bench.py tasks --keys OFF_v2_base ALLQA_v2_base     # 看下标
sbatch --array=0-4 --time=03:30:00 --job-name=cv-off   scripts/evaluation/cv_run.sbatch --keys OFF_v2_base
sbatch --array=0-4 --time=03:00:00 --job-name=cv-allqa scripts/evaluation/cv_run.sbatch --keys ALLQA_v2_base
sbatch --array=0-4 --time=01:30:00 --job-name=cv-r     scripts/evaluation/cv_run.sbatch --keys R_v2_base
#    多个 seed：加 --seeds 0 1，数组下标相应翻倍

# 2) 汇总（CPU 即可）：OOF 总体 / AI / WoZ / 原 train / 原 dev，bootstrap，交叉拟合校准 -> logs/cv/results.json
python scripts/evaluation/cv_bench.py aggregate --ref R_v1_base

# 3) 全部消融做完、方案定下来之后，test 只评估一次
#    输入不是 OFF 时，先把 56 个 test session 预处理（不用标签，随时可以跑）：
sbatch --array=0-3 --time=04:00:00 --job-name=test-prep --wrap "cd $PWD && source scripts/env.sh && \
  python scripts/preprocessing/run_preprocess.py --sid-file data/interim/test_sids.txt \
  --chunk \${SLURM_ARRAY_TASK_ID}/4 --steps vad transcribe qa --log data/interim/preprocess_log_test_\${SLURM_ARRAY_TASK_ID}.json" \
  --partition=a40 --gres=gpu:a40:1
sbatch scripts/evaluation/cv_final.sbatch --key <选定的 key>
```

`final` 做的事：5 折 ×（各 seed）的 LoRA 分别预测 test 再平均；校准参数只用 OOF（219 人）拟合；结果 / 预测写到 `logs/cv/final/`。test 全是 AI 访谈，所以和 OOF 里 AI 子集的结果对照着看。

## 4. 提示词 v2

结构（`src/stage1/prompts.py`，评分标准在 `resources/phq8_rubric.yaml`）：

```
[角色 + 背景] 有经验的临床医生；这是虚拟采访者 Ellie 与受访者的半结构化访谈；受访者之后填了 PHQ-8
[判分原则] 只把受访者的话当证据 / 受访者常淡化（"I'm fine"），具体描述比笼统的安慰更重要
          / 访谈很少问天数，从描述推断频率 / 这道题的间接线索 / 完全没提到且无间接迹象时最可能是 0
[访谈]     Ellie: ... / Participant: ...（官方转写：原样逐行）
[题目]     PHQ-8 官方题干 + 0–3 每档（官方频率 + 访谈化描述）
Score:
```

设计依据：
- 角色 / 逐题评分标准 / 先逐题再求和：与 RISEN（PLOS Digital Health）、AgentMental、HiMA-MDD 等一致。
- 不用 CoT：CoT 需要生成，推理成本成倍增加，而且在 LoRA 微调后提示词的作用已经很小（官方转写零样本 CCC 0.09 → LoRA 0.58）。
- "提防淡化"：误差分析显示，PHQ ≥ 15 却被低估 ≥ 6 分的受访者，"I'm fine / pretty good" 一类说法的频率是被正确估计的高分者的 2.6 倍。
- 题目放在证据之后：离读分数的位置最近；而且超长时只删证据，题目和指令永远保留。

## 5. 超长截断

问题：
1. v1 用 tokenizer 从左截断，超长时**最先丢掉的是开头的指令和题目**。
2. v1 每个回答最多 150 词：**9.2% 的回答被截断，丢掉了 19.5% 的受访者原话**（最长的回答有 1669 词），而长回答往往是受访者在详细讲自己的情况。

v2 的处理（`stage1.prompt.truncation`、`stage1.model.max_answer_words=0`）：回答不再截断；按 token 预算组装提示词，超出时只删证据块——ALLQA 先删与该题检索相关度最低的 Q-A 对，官方转写从中间往两边删（保留开头和结尾），被删处留 "[...]"；指令和题目永远保留。

实测（219 人，v2，回答不截断）：

| 输入 | max_length | token 中位数 / p95 / 最大 | 需要删减的 session |
|---|---|---|---|
| ALLQA | 4096 | 1683 / 3036 / 5149 | 1 个（每题删 5 个最不相关的 Q-A） |
| OFF | 5120 | 1708 / – / 5043 | 0 |

所以截断问题用 token 预算就能解决，不需要另外的抽取模型。

## 6. 要不要用 DepRoBERTa 先抽取相关文本

结论：**主流程不需要，可以作为消融。**
- DepRoBERTa（`rafalposwiata/deproberta-large-depression`，355M）是在 Reddit 帖子上训练的三分类（not / moderate / severe），领域和访谈口语差别很大，输入上限 512 token；Sadeghi 等人用它是因为管线里先用 GPT-3.5 把访谈压缩成摘要，再交给 RoBERTa。
- 我们的 LLM 本来就能看完整场访谈（最长 5.1k token），截断已经用 token 预算解决；E-DAIC 上的结果也显示 "全部 Q-A 对" 不比检索差（dev CCC 0.616 vs 0.551）——**先筛选反而可能丢掉证据**。
- 他们报告的 dev MAE 是 3.65（BHI 2023），我们目前 dev MAE 3.24–3.48。
- 如果要做消融：用 DepRoBERTa 给每个回答打 "抑郁程度" 分，作为超长时的删减优先级，或作为一个额外的 session 级特征。
