# 用模型自生成的数据校准 W4A4

[项目首页](../README.md) · [得分与逐题变化](../results/self_calibration/scores.csv) · [生成代码](../benchmarks/self_calibration.py) · [WikiText-2 校准对照](gptq.md)

对 LLaMA-2-7B 的 W4A4 + Hadamard + GPTQ，只把校准集从 WikiText-2 训练集换成模型自生成的等量样本。六项选择题均分由 57.96% 变为 58.68%，GSM8K 严格匹配率由 12.21% 变为 11.60%。

**六项选择题的普通准确率均有提高，均分增加 0.72 个百分点。GSM8K 少答对 8 题。以通用选择题为主时可优先采用自校准，数学推理仍需用不同生成种子复测。**

![两组校准数据的逐项结果与配对区间](self_calibration.svg)

## 七项下游任务

两列 GPTQ 得分使用相同的量化配置。变化按自校准减去 WikiText-2 校准计算，单位为百分点。所有差值均以未舍入分数计算。

| 评测 | BF16 | WikiText-2 | 自校准 | 变化（百分点） | 变化的近似 95% 区间 |
|---|---:|---:|---:|---:|---:|
| PIQA | 77.97% | 77.53% | 77.69% | +0.16 | -0.83 至 +1.16 |
| ARC-Easy | 76.30% | 73.91% | 74.03% | +0.13 | -0.94 至 +1.19 |
| ARC-Challenge | 43.26% | 38.99% | 40.70% | +1.71 | -0.01 至 +3.43 |
| WinoGrande | 68.98% | 66.22% | 67.72% | +1.50 | -0.77 至 +3.77 |
| HellaSwag | 57.20% | 54.95% | 55.34% | +0.39 | +0.04 至 +0.74 |
| MMLU | 40.72% | 36.18% | 36.60% | +0.42 | -0.42 至 +1.26 |
| 六项选择题均分 | 60.74% | 57.96% | 58.68% | +0.72 | +0.16 至 +1.27 |
| GSM8K | 15.62% | 12.21% | 11.60% | -0.61 | -2.44 至 +1.23 |

ARC-Challenge 和 WinoGrande 提升最多，分别净多答对 20 题和 19 题，合计贡献了均分增量的约四分之三。相对 WikiText-2 校准，这次换数据补回了六项均分与 BF16 差距的 25.8%。均分增量的配对区间高于零，GSM8K 的区间跨过零。此次只使用了一组自生成样本，无法确定更换生成种子后是否保持相同的收益。

- **MMLU**　答对题数从 5,080 变为 5,139，其中 1,853 题由错变对，1,794 题由对变错。[57 个学科](../results/self_calibration/mmlu.csv)中有 28 个得分上升、26 个下降、3 个持平。
- **GSM8K**　答对题数从 161 变为 153，其中 72 题由错变对，80 题由对变错。放宽格式要求后，得分由 12.21% 变为 11.60%。[辅助指标](../results/self_calibration/auxiliary.csv)
- **首个生成位置**　对 GSM8K 第一批 16 题，关闭静态缓存或改变右填充值后 logits 完全一致。单条无填充前向的首选 token 有 16/16 一致。[数值检查](../results/self_calibration/shape.json)

## 与上次 RoSpike 对比相同的四项口径

WinoGrande 采用普通准确率，ARC 和 PIQA 按选项字符长度归一化对数似然后评分，四项等权。这一节复用同一批评测题目的辅助指标。[四项明细](../results/self_calibration/four_tasks.csv)

| 评测 | BF16 | WikiText-2 | 自校准 | 变化（百分点） | 变化的近似 95% 区间 |
|---|---:|---:|---:|---:|---:|
| WinoGrande | 68.98% | 66.22% | 67.72% | +1.50 | -0.77 至 +3.77 |
| ARC-Challenge | 45.99% | 41.47% | 43.34% | +1.88 | +0.16 至 +3.60 |
| ARC-Easy | 74.62% | 71.68% | 71.30% | -0.38 | -1.52 至 +0.77 |
| PIQA | 78.94% | 77.80% | 78.35% | +0.54 | -0.49 至 +1.58 |
| 四项均分 | 67.13% | 64.29% | 65.18% | +0.89 | +0.08 至 +1.69 |

在这 6,653 题上，自校准均分比上次实测的 RoSpike T=4（63.27%）高 1.91 个百分点，比 T=6（65.53%）低 0.35 个百分点，比 T=8（66.02%）低 0.85 个百分点。与 T=6 分差的近似 95% 配对区间为 −1.12 至 +0.42 个百分点，未能确定领先方向。此处引用的是 [RoSpike](https://atomgit.com/c_h_l_/RoSpike) 初始旋转版本的本地测量，未加载 CE200 训练后的旋转。它保留 FP16 权重，T 表示编码步数。四项均分不能直接与上表的六项均分混用。

## 校准数据如何生成

参照 Williams 等人的 [Self-calibration for Language Model Quantization and Pruning](https://aclanthology.org/2025.naacl-long.509/) 主实验，使用未量化的 LLaMA-2-7B 基座模型，精度为 BF16。从起始符 BOS 开始，以温度 1.0 在全词表中采样，不做 top-k 或 top-p 截断。遇到 EOS 时再从 BOS 开始，重置位置和可见的 KV 缓存范围，将生成片段拼到 2,048 个 token。没有向生成器提供训练语料、下游题目或答案。

共 16 批，每批生成 8 条序列。随机种子取 20261222 加批次编号，编号从 0 开始。128 条序列互不相同，共 356 个片段，合计 262,144 个 token，含特殊符号。生成时检查了 EOS 后新片段的第一个预测与独立起始预测一致。在另一张 RTX 3090 上单独重跑最后一批，8 条序列的 16,384 个 token 均与原记录一致。校准时将每条拼接序列作为连续上下文处理，沿用原有输入方式。

| 校准集 | 校准矩阵 | 不同 token ID 数 | 序列内四元组重复占比均值 |
|---|---:|---:|---:|
| WikiText-2 训练集 | 128 × 2,048 | 12,142 | 10.25% |
| 模型自生成 | 128 × 2,048 | 18,283 | 6.62% |

对每条序列，统计所有连续四个 token 组成的 2,045 个四元组，用 1 减去不同四元组数与 2,045 的比值，再对 128 条序列取平均。词表覆盖和重复率描述输入分布，无法单独预测下游准确率。[生成参数与校验值](../results/self_calibration/generator.json)

## 如何保持对照一致

- **量化配置**　[上次实验](gptq.md)使用 WikiText-2 raw v1 训练集，本轮完全替换为自生成 token。从同一模型重新校准 32 层的 224 个投影，沿用 256 维带随机符号的 Hadamard 旋转、E2M1 码本、128 元素分组、原始组尺度和 1% 阻尼。权重与激活截断系数分别为 1.0 和 0.9，不重排通道。各层的量化输出逐层传给下一层。两次均优先使用 FP32 分解矩阵，仅在数值分解失败时重试 FP64。WikiText-2 校准触发 1 次重试，自校准未触发。[逐层校准记录](../results/self_calibration/calibration.json)
- **下游评测**　每个进程使用一张 RTX 3090，按任务或完整批次并行。复用上次的 BF16、仅旋转 W4A4 和 WikiText-2 校准 GPTQ 的逐题记录，本轮只重测自校准模型。核对模型权重、分词器和数据文件摘要，再按任务、学科、题号和提示摘要对齐 32,056 题。MMLU 批大小为 8，其他任务为 16。[逐题得分](../results/self_calibration/answers.csv.gz)
- **评分**　六项选择题使用 0-shot 普通准确率，任务等权。MMLU 将 57 个学科的 14,042 题合并计分。GSM8K 单列 4-shot 贪心生成的严格匹配率，最多生成 256 个 token。RoSpike 四项是前述任务的子集。
- **不确定性**　对每道题取两组的对错差，用均值加减 1.96 个标准误估计近似 95% 区间。宏平均按任务独立假设合并方差。区间仅反映题目抽样，未包含更换校准样本或生成种子带来的波动，未校正多重比较。本轮未测速度和显存。

## 复现推荐配置

**W4A4 + Hadamard + GPTQ + Self-Calibration** 使用评测模式 `w4a4hg`。该模式也能加载 WikiText-2 校准的权重，两者通过校准输入和生成的检查点目录区分。推荐配置使用下面的自生成样本和独立的 `GPTQ_DIR`，无需加载 OmniQuant 参数。

在项目根目录用 Python 标准库复算表格并运行一致性测试。

```bash
python3 -m benchmarks.self_report
python3 -m unittest discover -s tests
```

在 GPU 上复测时，按[项目运行方法](../README.md#reproducing-the-results)安装 CUDA 版 PyTorch。首次使用评测框架需要准备评分组件。请使用新目录，避免混入另一个校准集的结果。可在一张卡上顺序运行。

```bash
python -m pip install -r requirements-eval.txt
export MODEL=/path/to/llama-2-7b
export CUDA_VISIBLE_DEVICES=0
BASE=runs/self-01
export GPTQ_DIR="$BASE/checkpoint"
mkdir -p "$BASE/generated"
cp ../Llama-2-7B-self-calibration-128x2048.pt "$BASE/generated/self.pt"
cp results/self_calibration/generator.json "$BASE/generated/"
python -m benchmarks.calibrate_gptq --calib "$BASE/generated/self.pt" --out "$GPTQ_DIR" --batch 4
python -m benchmarks.prepare_tasks
python -m benchmarks.prepare_tasks --check
python -m benchmarks.tasks w4a4hg piqa arc_easy arc_challenge winogrande hellaswag --batch 16 --out "$BASE/eval"
python -m benchmarks.tasks w4a4hg mmlu --batch 8 --out "$BASE/eval"
python -m benchmarks.gsm w4a4hg --batch 16 --out "$BASE/eval"
python -m benchmarks.shape_check w4a4hg --out "$BASE/eval/checks"
python -m benchmarks.self_report --from-runs "$BASE/eval" --checkpoint "$GPTQ_DIR" --generated "$BASE/generated" --out "$BASE/report"
```

上面的命令从项目根目录执行，假设另存的校准张量和项目目录在同一层。该文件包含 128 × 2048 个 int64 Token ID。其连续内存原始字节的 SHA-256 见 `generator.json` 的 `input_sha256`。项目压缩包只含代码、统计和逐题得分，未打包模型权重或校准张量。

没有原始张量时，可将两条 `cp` 命令替换为以下两条生成命令。复核同一份样本时请比对 `input_sha256`。

```bash
python -m benchmarks.self_calibration --out "$BASE/generated"
python -m benchmarks.self_calibration --out "$BASE/generated" --merge
```
