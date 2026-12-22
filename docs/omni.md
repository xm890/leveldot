# 在 E2M1 W4A4 上比较 OmniQuant 和 GPTQ

[项目首页](../README.md) · [逐项得分](../results/omni/scores.csv) · [57 个学科](../results/omni/mmlu.csv) · [辅助指标](../results/omni/auxiliary.csv) · [四项得分](../results/omni/four_tasks.csv)

**本轮保留 GPTQ 作为推荐配置。** 在 LLaMA-2-7B 上，OmniQuant 的通道缩放和权重裁剪可以接入 E2M1 W4A4 和分组整数算子。使用相同的 Hadamard 旋转和自生成校准集，OmniQuant 适配版的六项选择题均分为 **56.65%**，比 GPTQ 低 **2.03 个百分点**。GSM8K 严格匹配率为 **8.72%**，比 GPTQ 低 **2.88 个百分点**。

![同一份自生成校准集上 OmniQuant 适配版相对 GPTQ 的得分差及配对区间](omni.svg)

## 同一批 32,056 道题

H 表示 W4A4 加 Hadamard 旋转。GPTQ 和 OmniQuant 两列均以 H 为起点，校准数据完全相同。变化为 OmniQuant 适配版减去 GPTQ，单位为百分点。先用未舍入分数计算，最后保留两位小数。

| 任务 | BF16 | H | H + GPTQ | H + OmniQuant | 变化 | 近似 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| PIQA | 77.97% | 76.77% | 77.69% | 75.90% | -1.80 | -2.96 至 -0.63 |
| ARC-Easy | 76.30% | 72.35% | 74.03% | 71.51% | -2.53 | -3.82 至 -1.23 |
| ARC-Challenge | 43.26% | 39.68% | 40.70% | 39.51% | -1.19 | -3.10 至 +0.71 |
| WinoGrande | 68.98% | 66.38% | 67.72% | 67.64% | -0.08 | -2.51 至 +2.35 |
| HellaSwag | 57.20% | 54.46% | 55.34% | 54.12% | -1.21 | -1.63 至 -0.80 |
| MMLU | 40.72% | 33.65% | 36.60% | 31.26% | -5.34 | -6.29 至 -4.40 |
| 六项选择题均分 | 60.74% | 57.21% | 58.68% | 56.65% | -2.03 | -2.64 至 -1.41 |
| GSM8K | 15.62% | 8.72% | 11.60% | 8.72% | -2.88 | -4.77 至 -1.00 |

七项任务的得分都低于 GPTQ。差距最大的是 MMLU，57 个学科中有 46 个下降，2 个持平，9 个上升，总计少答对 750 题。WinoGrande 仅少答对 1 题。若只和旋转后的 W4A4 比较，OmniQuant 适配版在 WinoGrande 上提高 1.26 个百分点，六项均分仍低 0.56 个百分点，GSM8K 答对总数相同。

GSM8K 的格式匹配率从 GPTQ 的 92.80% 升至 94.54%，但放宽答案格式要求后，OmniQuant 适配版仍少答对 36 题。格式变化无法解释这次下降。[首个生成位置检查](../results/omni/shape.json)显示，第一批 16 道题在关闭静态缓存、更换填充符或单独去除填充后，首步 logits 均与原批次一致。

### 哪些题的结果发生了变化

| 任务 | GPTQ 答对 | OmniQuant 答对 | 错转对 | 对转错 | 净变化 |
|---|---:|---:|---:|---:|---:|
| PIQA | 1,428 | 1,395 | 43 | 76 | -33 |
| ARC-Easy | 1,759 | 1,699 | 94 | 154 | -60 |
| ARC-Challenge | 477 | 463 | 58 | 72 | -14 |
| WinoGrande | 858 | 857 | 123 | 124 | -1 |
| HellaSwag | 5,557 | 5,435 | 161 | 283 | -122 |
| MMLU | 5,139 | 4,389 | 1,942 | 2,692 | -750 |
| GSM8K | 153 | 115 | 62 | 100 | -38 |

### 按 RoSpike 的四项指标计分

这 6,653 题已经包含在上表中。WinoGrande 使用普通准确率，两个 ARC 任务和 PIQA 使用长度归一化准确率。这里沿用四项评分方式，比较的模型都来自本项目。

| 任务 | BF16 | H | H + GPTQ | H + OmniQuant | 变化 | 近似 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| WinoGrande | 68.98% | 66.38% | 67.72% | 67.64% | -0.08 | -2.51 至 +2.35 |
| ARC-Challenge | 45.99% | 41.81% | 43.34% | 41.13% | -2.22 | -4.06 至 -0.37 |
| ARC-Easy | 74.62% | 71.13% | 71.30% | 68.10% | -3.20 | -4.50 至 -1.90 |
| PIQA | 78.94% | 77.48% | 78.35% | 76.88% | -1.47 | -2.66 至 -0.28 |
| RoSpike 四项均分 | 67.13% | 64.20% | 65.18% | 63.44% | -1.74 | -2.62 至 -0.86 |

## 如何保留 E2M1 和分组整数矩阵乘法

[OmniQuant 论文](https://arxiv.org/abs/2308.13137)和[官方校准代码](https://github.com/OpenGVLab/OmniQuant/blob/main/quantize/omniquant.py)用块输出误差联合学习等价变换（LET）和权重裁剪（LWC）。本次把这两项优化移植到对称 E2M1 码本上，保留本项目的旋转、量化分组与整数算子。表中的 OmniQuant 均指这一适配版。它采用通道缩放和对称裁剪，省去平移、非对称零点及额外的注意力变换。两条路径分别使用 GPTQ 和 OmniQuant。

1. **先旋转，再调节各通道的量级。** 对行向量输入 X 和按输出通道存放的权重 W，两者右乘相同的 256 维分块带符号 Hadamard 正交矩阵 R。对角矩阵 D 的元素均为正，旋转后的输入除以 D，权重乘以 D。量化前有 `(XR D⁻¹)(WR D)ᵀ = XWᵀ`。一个通道的激活过大时，可以把它缩小，让对应权重承担一部分数值范围。Q、K、V 共用一套缩放，Gate 和 Up 也共用一套，O 和 Down 各自学习一套。
2. **按组学习裁剪阈值。** 每个输出通道沿输入维度分为 128 个数一组。每组的权重尺度为 `max(abs(WR D)) × sigmoid(a) / 12`，下限为 6.25 × 10⁻¹⁰。学习参数 a 可以让少量大权重饱和，让更多中小权重得到更小的量化步长。幅值仍取 0、1、2、3、4、6、8、12，符号独立编码。激活保留每次前向动态量化和 0.9 截断系数。
3. **按 Transformer 块拟合。** 冻结原模型，最小化量化块和 BF16 教师对应块的输出均方误差。教师接收自身前一块的输出，学生接收前一块部署后的输出。优化期间用模拟量化和直通估计器求梯度，每块完成后切换到真实整数内核，再生成下一块输入。最终评测加载 32 个块共 224 个投影，嵌入、输出头和 KV Cache 保留 BF16。
4. **部署时保留整数计算路径。** 权重侧的通道变换和裁剪在装载时并入量化码和分组尺度。激活侧仍需在旋转后乘以通道逆尺度。线性层将输入展平为一行时用打包的融合 GEMV，多行时用分组 INT8 GEMM。这里仅测任务精度，基础 W4A4 的吞吐量不能直接用于这套配置。

[量化和部署实现](../w4a4/omni.py) · [校准程序](../benchmarks/calibrate_omni.py) · [GPU 数值检查](../benchmarks/check_omni.py) · [逐层校准记录](../results/omni/calibration.json)

## 实验与统计口径

- 两组共用同一份 LLaMA-2-7B BF16 [自生成数据](self_calibration.md)，128 条序列，每条 2,048 个 Token。直接复用原张量，逐字节校验 Token 哈希。训练和评分分离，校准未读取测试题或答案。旋转种子为 2026，分块大小为 256，激活和权重组大小均为 128。
- 校准采用 6 张 RTX 3090 数据并行，每块 10 轮，每轮 6 次 AdamW 更新。每轮所有样本恰好使用一次，梯度按各微批的实际样本数加权。通道缩放初值为 1，学习率 0.005。裁剪参数初值为 3，保留比例约 95.26%，学习率 0.01。使用第 10 轮参数。初始误差来自单位缩放、无额外裁剪的模拟量化块，最终误差来自部署算子，二者都使用已量化前缀的输入。该误差含前序层误差与舍入差异，只用于诊断。
- 评测每个副本使用单张 RTX 3090。MMLU 批量为 8，其他任务为 16。六项普通准确率等权平均，MMLU 在 57 个学科内合并计分。GSM8K 为 4-shot 贪心生成，最多 256 个新 Token，严格匹配单独报告。GSM8K 和 HellaSwag 按完整批次并行，保留批内填充和题目顺序。
- 逐题按任务、学科、题号及提示词 SHA-256 配对。以每题正确性之差的样本方差估算均值标准误，使用正态近似计算 95% 区间。宏平均按独立任务的方差合成。区间只反映这次固定模型下的题目波动，不含校准采样和优化随机性的变化。仅用一份自生成数据，下游任务未单独消融 LET 或 LWC。

## 第 31 块的误差诊断

仅第 31 块在校准结束时的输出误差高于初始值。保持前 30 个已校准块和 BF16 教师不变，使用全部 262,144 个校准 Token，在**同一套部署算子**上分别关闭已学到的缩放或裁剪。所有结果都以 BF16 教师为参照。表中的误差占比是误差最高的 0.1% Token 占全部平方误差的比例。

| 第 31 块设置 | 输出 MSE | Token 误差中位数 | Token 误差 P99 | 前 0.1% 误差占比 | 平均余弦相似度 |
|---|---:|---:|---:|---:|---:|
| 不加缩放和裁剪 | 0.7361 | 0.43629 | 1.6510 | 29.39% | 0.931278 |
| 仅保留权重裁剪 | 0.6655 | 0.43280 | 1.6436 | 23.09% | 0.931886 |
| 仅保留通道缩放 | 5.4202 | 0.43988 | 1.6600 | 75.25% | 0.929426 |
| 保留两项优化 | 2.9394 | 0.43103 | 1.6473 | 69.48% | 0.930618 |

在同一套整数算子上，保留裁剪、去掉通道缩放后，误差从 2.9394 降至 0.6655。两项都打开时，Token 误差中位数略优于两项都关闭的结果，但误差最高的 0.1% Token 占总平方误差的 69.48%。这一层的异常集中在少数 Token，且与已学到的通道缩放有关。要判断它对整模型准确率的影响，需要独立的下游对照。

该检查只切换已学参数，没有重新训练各个组合，也未用它挑选下游评测的模型。可用 `python -m benchmarks.omni_diagnostic --block 31` [复测](../benchmarks/omni_diagnostic.py)。[原始记录](../results/omni/block_check.json)

## 复核与复现

直接在项目根目录用 Python 标准库复算得分及区间。

```bash
python3 -m benchmarks.omni_report
python3 -m unittest discover -s tests
```

重新校准时，按[项目说明](../README.md#reproducing-the-results)配置 CUDA 环境，准备本地模型及前次自校准时保存的同一份二维整数张量。以下命令可在一张卡上依次运行。已有本轮校准参数时，可把 `OMNI_DIR` 指向含 calibration.json 和 32 个 safetensors 文件的目录，跳过校准命令。

```bash
python -m pip install -r requirements-eval.txt
export CUDA_VISIBLE_DEVICES=0
export MODEL=/path/to/llama-2-7b
export CALIB=/path/to/Llama-2-7B-self-calibration-128x2048.pt
BASE=runs/omni-01
export OMNI_DIR="$BASE/checkpoint"
python -m benchmarks.check_omni
python -m benchmarks.calibrate_omni
python -m benchmarks.prepare_tasks
python -m benchmarks.prepare_tasks --check
python -m benchmarks.tasks w4a4ho piqa arc_easy arc_challenge winogrande hellaswag --batch 16 --out "$BASE/eval"
python -m benchmarks.tasks w4a4ho mmlu --batch 8 --out "$BASE/eval"
python -m benchmarks.gsm w4a4ho --batch 16 --out "$BASE/eval"
python -m benchmarks.shape_check w4a4ho --out "$BASE/eval/checks"
python -m benchmarks.omni_report --from-runs "$BASE/eval" --checkpoint "$OMNI_DIR" --out "$BASE/report"
```

如需复用本次并行配置，在六张可用卡上执行 `torchrun --standalone --nproc_per_node=6 -m benchmarks.calibrate_omni`，随后恢复单卡可见再评测。中断时可在同一模型、校准数据和配置下加 `--resume`。换卡数可能改变浮点归约顺序。重新采样生成的 Token 哈希若有变化，报告脚本会拒绝将其标为同一校准集对照。

[原始逐题打分](../results/omni/answers.csv.gz)仅含题号、提示词指纹和得分标记。项目包不含模型权重、自生成样本、校准参数或测试题原文。
