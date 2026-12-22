# W4A16 与 W16A4 量化消融实验

[项目首页](../README.md) · [四组得分与差值](../results/ablation/scores.csv) · [MMLU 分学科结果](../results/ablation/mmlu.csv)

在 LLaMA-2-7B 上，单独量化激活对六项选择题均分的影响更大。相对 BF16，单独量化权重使均分下降 **0.97 个百分点**，单独量化激活下降 **2.37 个百分点**，同时量化两者下降 **3.51 个百分点**。

按普通准确率计算，六项选择题中 W4A16 的得分均高于 W16A4。两组选择题均分相差 **1.39 个百分点**。GSM8K 上，W4A16 比 W16A4 多答对 51 题，差距为 **3.87 个百分点**。

![四组得分与单侧量化的配对差值](ablation.svg)

## 四组实测结果

| 任务 | BF16 | W4A16 | W16A4 | W4A4 | W4A16 − W16A4（百分点） | 近似 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| PIQA | 77.97% | 78.02% | 76.50% | 77.09% | +1.52 | +0.37 至 +2.68 |
| ARC-Easy | 76.30% | 75.84% | 74.45% | 74.12% | +1.39 | +0.32 至 +2.45 |
| ARC-Challenge | 43.26% | 42.49% | 41.55% | 39.68% | +0.94 | -0.85 至 +2.73 |
| WinoGrande | 68.98% | 69.85% | 67.48% | 66.46% | +2.37 | +0.06 至 +4.68 |
| HellaSwag | 57.20% | 56.65% | 55.12% | 53.81% | +1.53 | +1.13 至 +1.93 |
| MMLU | 40.72% | 35.74% | 35.12% | 32.21% | +0.61 | -0.20 至 +1.42 |
| 六项选择题均分 | 60.74% | 59.77% | 58.37% | 57.23% | +1.39 | +0.82 至 +1.97 |
| GSM8K | 15.62% | 13.34% | 9.48% | 7.73% | +3.87 | +2.06 至 +5.67 |

各项变化先根据答对题数计算，再分别四舍五入。表中区间针对两组单侧量化结果之差。ARC-Challenge 和 MMLU 的区间包含零，单看这两项还难以判定哪一侧影响更大。

## 优先保留激活精度

与原来的 W4A4 相比，将激活恢复为 BF16（W4A16）后六项选择题均分回升 **2.54 个百分点**，将权重恢复为 BF16（W16A4）后回升 **1.14 个百分点**。两组新增实验均使用 BF16 矩阵乘法，和 W4A4 的对比也包含计算路径的变化。

- **数学推理**　GSM8K 上 BF16 答对 206 题，W4A16 答对 176 题，W16A4 答对 125 题，W4A4 答对 102 题。从 W4A4 改为 W4A16 净多答对 74 题，改为 W16A4 净多答对 23 题。
- **多学科知识**　MMLU 上 W4A16 的得分为 35.74%，W16A4 为 35.12%。57 个学科中有 25 个学科的 W4A16 得分更高。各学科题量差异较大。
- **评分口径**　按选项长度归一化后，PIQA 的 W4A16 得分为 77.64%，W16A4 为 78.35%，与普通准确率的排序相反。GSM8K 放宽答案格式后，两者仍相差 3.79 个百分点。
- **后续实验**　建议固定权重配置，先对照激活截断系数 0.9 与 1.0，再比较激活分组大小 128 和 32。每次只改变一个因素。本次分数只对应当前模型、码本和截断参数。

## 批量形状检查

取 GSM8K 实际评测的首批 16 道题，比较第一个生成位置的输出。两组在批次形状相同时，关闭缓存的完整前向与评测路径的 logits 逐元素相等。将右侧填充位置的 token 从 0 改成 1，各题首个生成位置的 logits 保持不变。使用独立拼接的 KV 和掩码复核第一个缓存解码步也通过了逐元素比较。

改为逐条前向后，W4A16 有 16/16 道题的首选 token 与批量结果一致，W16A4 有 15/16 道一致。W16A4 的最低 logits 余弦相似度约 0.805。该检查只覆盖首批的起始位置，单请求生成的完整得分仍需另测。查看 [W4A16 检查记录](../results/ablation/checks/w4a16.json) 和 [W16A4 检查记录](../results/ablation/checks/w16a4.json)。

## 实验设计

两组新增实验都使用 LLaMA-2-7B 和 RTX 3090 24 GB。模型分片、分词器与上次实验的 [SHA-256 校验值](../results/downstream/model.sha256) 一致。每个评测进程使用一张卡，不同配置和任务可以并行运行。运行环境为 PyTorch 2.2.1+cu121、Triton 2.2.0、Transformers 4.40.1 和 lm-evaluation-harness 0.4.2。

| 配置 | 线性层权重 | 线性层输入激活 | 矩阵乘法 |
|---|---|---|---|
| BF16 | BF16 | BF16 | BF16 |
| W4A16 | 加载时量化至 E2M1 | BF16 | BF16 |
| W16A4 | BF16 | 每次前向动态量化至 E2M1 | BF16 |
| W4A4 | E2M1 | E2M1 | 分组整数 GEMM，输出 BF16 |

**量化范围。** 在 32 层的注意力 Q、K、V、O 和前馈 Gate、Up、Down 共 224 个线性投影中，沿输入维度每 128 个值共享一个 FP32 尺度。权重截断系数为 1.0，激活截断系数为 0.9。嵌入层、输出头和生成用的 KV Cache 保持 BF16。两组新增实验均使用[原有量化函数](../w4a4/kernels/int8gemm.py)，在进入矩阵乘法前将量化值还原为 BF16。这样可以比较两侧分别引入的精度变化，无法据此推算低位内核的速度或显存节省。

**计分。** 六项选择题均采用 0-shot 普通准确率。MMLU 的 57 个学科按题量加权。选择题均分取六个任务准确率的算术平均。GSM8K 使用训练集前 4 道示例题、贪心解码、最多生成 256 个 token，严格匹配首个 `####` 后的数值。MMLU 批大小为 8，其余均为 16。数据划分、归一化准确率和宽松匹配规则见[上次评测](downstream.md)。

**逐题核对。** 本次运行 W4A16 和 W16A4，复用[上次 BF16 和 W4A4 的逐题结果](../results/downstream/pairs.csv.gz)。四组按任务、学科、题号配对，并核对每道题的输入摘要。每组各有 32,056 道有效题。重复题号、漏题、输入摘要不一致或示例数量不符会中止汇总。

**如何判断哪一侧更敏感。** 直接比较 W4A16 和 W16A4，两者的乘法实现相同。以 BF16 得分减去各自得分，得到单独量化权重和激活时的损失。图中的差值等于 W4A16 得分减 W16A4 得分。正值表示单独量化激活的损失更大，负值表示单独量化权重的损失更大。主表中的 `joint_minus_sum_pp` 为联合损失减去两项单独损失之和。该差值还可能包含矩阵乘法路径不同带来的舍入差异，不能视为纯粹的量化交互效应。

**区间的含义。** 每道题计算两组对错之差（−1、0 或 1），用配对差的样本标准差除以题数的平方根估计标准误。图中显示均值上下 1.96 个标准误的近似 95% 区间。六项均分按独立任务估计，方差取各任务均值方差之和除以 36。区间仅描述题目抽样带来的不确定性，未涵盖提示模板、批次形状和模型选择的影响。

## 复算与复测

在项目根目录可用 Python 标准库复算四组得分并运行测试。

```bash
python3 -m benchmarks.ablation_report
python3 -m unittest discover -s tests -v
```

重新运行两组 GPU 实验前，按[运行方法](../README.md#reproducing-the-results)准备 CUDA 环境和模型。首次使用评测框架可能需要联网缓存评分组件。下列命令按顺序在一张可用卡上运行，已有结果会续跑，更换设置时请另选一个空目录。

```bash
python -m pip install -r requirements-eval.txt
python -m benchmarks.prepare_tasks
python -m benchmarks.prepare_tasks --check
export MODEL=/path/to/llama-2-7b
export CUDA_VISIBLE_DEVICES=0
OUT=runs/ablation-01
for mode in w4a16 w16a4
do
  python -m benchmarks.tasks "$mode" piqa arc_easy arc_challenge winogrande hellaswag --batch 16 --out "$OUT"
  python -m benchmarks.tasks "$mode" mmlu --batch 8 --out "$OUT"
  python -m benchmarks.gsm "$mode" --batch 16 --out "$OUT"
  python -m benchmarks.shape_check "$mode" --out "$OUT/checks"
done
python -m benchmarks.ablation_report --from-runs "$OUT" --out "$OUT-summary"
```

可用 `--reference` 指定自行复测得到的 BF16 与 W4A4 配对文件。默认读取项目内的旧基线。两组新增实验的逐题文件含题号、学科、提示摘要和评分标记，不含模型权重和原题文本。

[单侧量化代码](../w4a4/ablation.py) · [评分与统计](../benchmarks/ablation_report.py) · [新增逐题记录](../results/ablation/pairs.csv.gz) · [辅助指标](../results/ablation/auxiliary.csv) · [MMLU 分学科得分](../results/ablation/mmlu.csv)
