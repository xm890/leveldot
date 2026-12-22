# W4A4 在 Hadamard 旋转后加入 GPTQ 的精度变化

[项目首页](../README.md) · [全部得分](../results/gptq/scores.csv) · [仅旋转的实验](hadamard.md)

固定 LLaMA-2-7B 的 Hadamard 旋转与 E2M1 权重组尺度后，加入 GPTQ 权重误差补偿，六项选择题均分从 **57.21%** 升至 **57.96%**，GSM8K 严格匹配率从 **8.72%** 升至 **12.21%**。两项分别补回仅旋转版与 BF16 差距的 **21.2%** 和 **50.5%**。

![各任务得分与 GPTQ 的配对增量](gptq.svg)

## 逐项得分

表中 H 代表带随机符号的分块 Hadamard 旋转。两列 H 配置均采用 W4A4。增量以仅旋转版为起点，区间与增量的单位均为百分点。

| 任务 | 题量 | BF16 | W4A4 | + H | + H + GPTQ | 增量 | 恢复比例 | 增量的近似 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PIQA | 1,838 | 77.97% | 77.09% | 76.77% | 77.53% | +0.76 | 63.6% | -0.37 至 +1.89 |
| ARC-Easy | 2,376 | 76.30% | 74.12% | 72.35% | 73.91% | +1.56 | 39.4% | +0.40 至 +2.71 |
| ARC-Challenge | 1,172 | 43.26% | 39.68% | 39.68% | 38.99% | -0.68 | -19.0% | -2.51 至 +1.15 |
| WinoGrande | 1,267 | 68.98% | 66.46% | 66.38% | 66.22% | -0.16 | -6.1% | -2.54 至 +2.22 |
| HellaSwag | 10,042 | 57.20% | 53.81% | 54.46% | 54.95% | +0.49 | 17.8% | +0.11 至 +0.86 |
| MMLU | 14,042 | 40.72% | 32.21% | 33.65% | 36.18% | +2.53 | 35.8% | +1.66 至 +3.40 |
| 六项均分 | 30,737 | 60.74% | 57.23% | 57.21% | 57.96% | +0.75 | 21.2% | +0.16 至 +1.34 |
| GSM8K | 1,319 | 15.62% | 7.73% | 8.72% | 12.21% | +3.49 | 50.5% | +1.68 至 +5.30 |

七项任务中五项得分上升。**收益最大的是 GSM8K 和 MMLU**，分别提高 3.49 和 2.53 个百分点。ARC-Challenge 和 WinoGrande 分别少答对 8 题和 2 题，两项变化的配对区间都包含零，单次结果不足以确认稳定下降。ARC-Easy 较仅旋转版提高了 1.56 个百分点，仍比原始 W4A4 低 0.21 个百分点。

- **MMLU**　仅旋转时答对 4,725 题，加入 GPTQ 后答对 5,080 题。2,138 题由错变对，1,783 题由对变错，净多答对 355 题。57 个学科中有 44 个得分上升，12 个下降，1 个持平。
- **GSM8K**　仅旋转时答对 115 题，加入 GPTQ 后答对 161 题。98 题由错变对，52 题由对变错，净多答对 46 题。放宽答案格式后，得分由 8.87% 变为 12.21%。
- **与原始 W4A4 的对比**　两项优化合计使六项均分提高 0.73 个百分点，GSM8K 提高 4.47 个百分点。

## 保持相同的 4 位激活，对比三种权重方案

| 指标 | W16A4 + H | W4A4 + H | W4A4 + H + GPTQ | 加 GPTQ 后与 W16A4 + H 之差（百分点） |
|---|---:|---:|---:|---:|
| 六项均分 | 59.21% | 57.21% | 57.96% | -1.25 |
| GSM8K | 14.78% | 8.72% | 12.21% | -2.58 |

若关注 4 位权重带来的损失，可以把同样启用旋转的 W16A4 作为参照。GPTQ 补回了 W4A4 与 W16A4 之间选择题均分差距的 **37.5%**，以及 GSM8K 差距的 **57.5%**（净多答对 46 题，原差距 80 题）。这两组使用相同的激活量化规则，但权重变化会影响后续层的输入。该比较反映整条推理路径的得分差异，不能据此把全部剩余差距归因于单一误差来源。

## GPTQ 改动了哪些权重

在这次对照中，Hadamard 旋转负责变换输入通道，GPTQ 在这个新坐标系里决定每个权重取哪个 E2M1 码值。按组直接舍入时，每个权重都独立取最近值。GPTQ 利用校准样本里不同输入通道的相关性，将当前列的舍入误差分摊给后面尚未量化的列，尽量保住整层输出。变化发生在离线校准阶段。

1. **保留原旋转与尺度。** 沿用 256 维带随机符号的 Hadamard 旋转，种子 2026。每 128 个值一组，权重和激活沿用 E2M1，截断系数分别为 1.0 和 0.9。权重组尺度固定为旋转后直接量化时的值，激活仍在推理时动态量化。
2. **收集输入统计。** 用 WikiText-2 raw v1 训练集的 128 个不重叠窗口，每段 2,048 个 token，共 262,144 个 token。将训练集文本以双换行拼接后分成不重叠窗口，按种子 20260919 打乱顺序并取前 128 段，校验 token 摘要。校准不使用七项下游测试题。每层先记录当前层未量化时的旋转输入，Q/K/V 共用一份统计，Gate/Up 共用一份，O 和 Down 各一份。
3. **在旋转后的权重上执行 GPTQ。** 令 $X$ 表示旋转后、激活量化前的输入，$H=X^T X/N$。按对角线均值的 1% 添加阻尼，求上三角因子 $U$ 使 $U^TU=(H+\lambda I)^{-1}$。保持原始列序，按 128 列分块处理。第 $j$ 列量化为 $q_j$ 后，用 $(w_j-q_j)/U_{jj}$ 乘以 $U$ 第 $j$ 行的后续元素，更新尚未量化的权重。跨块更新同样保留。
4. **逐层传播。** 每个 Transformer 层的 7 个投影全部替换后，用实际 W4A4 路径重算该层输出并传给下一层。32 层共 224 个投影。评测时直接加载补偿后的整数码和原组尺度，沿用原推理算子，避免再次量化。

### 独立检查校准效果

每个投影比较相同输入 $X$ 下的输出重构误差 $\|X(W-\hat W)^T\|_F^2/\|XW^T\|_F^2$。每类投影先对 32 层等权平均，再计算降幅。直接舍入和 GPTQ 使用同一组当前层输入，该指标只衡量局部权重量化误差。

| 投影 | 直接舍入 | GPTQ | 误差降幅 | 选码改变的权重占比 |
|---|---:|---:|---:|---:|
| q_proj | 0.2790% | 0.1233% | 55.8% | 15.16% |
| k_proj | 0.2034% | 0.0889% | 56.3% | 15.15% |
| v_proj | 1.3102% | 0.5023% | 61.7% | 15.11% |
| o_proj | 0.9517% | 0.3803% | 60.0% | 19.21% |
| gate_proj | 0.5285% | 0.2932% | 44.5% | 15.08% |
| up_proj | 0.8191% | 0.4556% | 44.4% | 15.07% |
| down_proj | 1.0497% | 0.5691% | 45.8% | 15.07% |
| 全部 | 0.7345% | 0.3447% | 53.1% | 15.43% |

全部 224 个投影的重构误差均降低。校准误差只反映这些训练样本上的局部拟合程度，任务恢复比例按下游得分单独计算。[逐层统计](../results/gptq/calibration.json)

首次校准在第二层遇到数值分解失败。正式运行从第一层重新开始，以每 1,024 行输入为一段累加 Gram 矩阵，采用反向 Cholesky 分解和三角求解。第二层 Down 投影使用 FP64 完成分解，其余 127 次分解采用 FP32，阻尼保持 1%。在另一个小型随机输入上，分块内核与逐列参考实现的量化码逐个一致。用单位阵代替补偿因子后，选码与直接舍入一致。[内核校验](../results/gptq/checks/kernel.json)

## 评测口径

- 使用 LLaMA-2-7B 和 RTX 3090 24 GB。每个进程独占一张卡。此次运行 W4A4 + Hadamard + GPTQ，复用此前的 [BF16 和 W4A4](../results/downstream/pairs.csv.gz) 以及[旋转版](../results/hadamard/pairs.csv.gz)结果。核对了[模型和分词器](../results/downstream/model.sha256)及[数据文件](../benchmarks/task_files.json)的 SHA-256，按任务、学科、题号和提示摘要逐题配对。
- 六项选择题均为 0-shot，使用普通准确率，六项等权。MMLU 先合并 57 个学科的 14,042 题。GSM8K 为 4-shot，贪心生成最多 256 个 token，按最终答案严格匹配，单独报告。MMLU 的批大小为 8，其余任务为 16。HellaSwag 的选项按完整批次分到两张卡，合并时检查 40,168 个得分无重复或缺失。GSM8K 按完整批次分到三张卡。在 GSM8K 首批 16 题的第一个生成位置，关闭静态缓存或改变填充值后 logits 均保持不变。逐题无填充前向的首选 token 有 16/16 一致。[检查记录](../results/gptq/checks/w4a4hg.json)
- 恢复比例 =（加入 GPTQ 后的得分 − 仅旋转得分）÷（BF16 得分 − 仅旋转得分）。以未舍入数值计算，正值表示差距缩小，负值表示差距扩大。仅旋转得分达到或超过 BF16 时留空。
- 近似 95% 区间取逐题对错之差的均值加减 1.96 个标准误。六项均分的方差按任务独立假设取方差之和除以 36。区间只估计试题抽样的不确定性，未涵盖改换校准样本、随机旋转或提示词带来的波动。本轮没有复测推理速度。

## 复现

在项目根目录用 Python 标准库复算得分、检查逐题配对和图表。

```bash
python3 -m benchmarks.gptq_report
python3 -m unittest discover -s tests
```

要在 GPU 上复测，先按[运行方法](../README.md#reproducing-the-results)安装 CUDA 版 PyTorch，准备本地 LLaMA-2-7B 和 WikiText-2 raw v1 训练集 Parquet 文件。仓库保留代码、配置、逐题得分和校准统计，不含权重和数据集。以下命令可在单卡上顺序执行，请为新实验使用独立目录。

```bash
python -m pip install -r requirements-eval.txt
python -m benchmarks.prepare_tasks
python -m benchmarks.prepare_tasks --check
export MODEL=/path/to/llama-2-7b
export CUDA_VISIBLE_DEVICES=0
export GPTQ_DIR=checkpoints/gptq-01
OUT=runs/gptq-01
python -m benchmarks.prepare_calibration --train /path/to/wikitext-2-raw-v1/train.parquet --out data/calib128.pt
python -m benchmarks.check_gptq
python -m benchmarks.calibrate_gptq --calib data/calib128.pt --out "$GPTQ_DIR" --batch 4
python -m benchmarks.tasks w4a4hg piqa arc_easy arc_challenge winogrande hellaswag --batch 16 --out "$OUT"
python -m benchmarks.tasks w4a4hg mmlu --batch 8 --out "$OUT"
python -m benchmarks.gsm w4a4hg --batch 16 --out "$OUT"
python -m benchmarks.shape_check w4a4hg --out "$OUT/checks"
python -m benchmarks.gptq_report --from-runs "$OUT" --out "$OUT-summary"
```

[校准程序](../benchmarks/calibrate_gptq.py) · [GPTQ 内核](../w4a4/gptq.py) · [逐题记录](../results/gptq/answers.csv.gz) · [按学科结果](../results/gptq/mmlu.csv) · [辅助指标](../results/gptq/auxiliary.csv)
