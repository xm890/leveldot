# 实验设计与数据来源

[返回首页](../README.md) · [完整报告](../results/rtx3090/REPORT.md) · [算子原理](method.md)

## 主实验

模型为 LLaMA-2-7B，Batch 1。硬件为单张 RTX 3090 24 GB。三组整模型前向与四组完整请求使用相同的输入块、SDPA 和预分配 KV Cache。所有计时排除权重加载、离线量化、编译、预热、图捕获、分词和网络请求。激活量化计入整模型耗时。

| 记录 | 代码 | 计量方法 |
|---|---|---|
| [固定输入的逐轮记录](../results/rtx3090/rounds.csv) | [forward.py](../benchmarks/forward.py) | 2,048-token Prefill 每配置 7 轮。512-token 提示后连续输入 128 个固定 token，Decode 在 Eager 下测 3 轮、图回放下测 5 轮。同步 GPU 后用墙钟时间计算吞吐 |
| [完整请求逐轮记录](../results/rtx3090/trials.csv) | [request.py](../benchmarks/request.py) | 2,048 个输入，128 个生成 token，忽略 EOS。各配置测 3 轮。总耗时含贪心选词，首 token 和后续阶段用 CUDA Event 分段计时 |
| [第一层七个投影](../results/rtx3090/ops.json) | [projections.py](../benchmarks/projections.py) | 真实第一层权重和输入，统一开启图回放。去除 W4A4 共有的激活编码，预热 2 轮后测 9 轮，轮换顺序，用 CUDA Event 计时 |

原始前向文件分别对应 [BF16](../results/rtx3090/bf16.json)、[显式反量化](../results/rtx3090/ref.json)、[算子优化](../results/rtx3090/opt.json)。[完整请求 JSON](../results/rtx3090/e2e.json) 额外包含仅替换 Prefill GEMM 的对照。所有主实验先求各配置的耗时中位数，再用基线耗时除以优化耗时。分段独立取中位数后，二者之和可能与总耗时中位数存在微小差异。

```bash
python3 -m benchmarks.report
python3 -m benchmarks.figure --out /tmp/w4a4-performance.svg
python3 -m unittest discover -s tests -v
```

## 数值检查

- 将同一输入按 4 位打包和 INT8 展开两种格式解码，检查 BF16 输出逐元素相等。检查拆分 GEMV 与融合 GEMV 的结果是否逐元素相等。
- 在 128 个固定的后续位置中，优化组与 BF16 的首选 token 有 115 个一致，优化组与显式反量化组有 118 个一致。详见[原始输出比较](../results/rtx3090/summary.json)。该样本仅用于数值检查，无法据此判断语言理解和数学推理任务的准确率。
- [整理后的 GPU 检查记录](../results/validation.txt) 来自重新运行的算子与短前向检查。首页的性能基准来自此前完整计时。此次整理保留原始数据，并用标准库从逐次计时重新计算表格。

## 独立的量化粒度实验

[32 个值](../results/group-size/step9_w4a4_32.json)、[128 个值](../results/group-size/step9_w4a4_128.json) 和 [整行](../results/group-size/step9_w4a4_row.json) 三份历史结果来自 RoSpike 的另一条评测流程。该流程对线性层使用 E2M1，其他编码点保留 EPMTN T=4，同时使用旋转和融合算子。对 2,048 个输入 token 关闭 KV Cache，预热 2 次后用 CUDA Event 测 10 次取平均。PPL 分别评估 WikiText-2 的 166 个块和 C4 的 256 个块，每块 2,048 个 token。

这三份记录用于观察分组粒度变化。其模型配置、计时方法和 KV Cache 设置与主实验不同。当前仓库没有包含复现整套历史流程所需的额外模型组件。

## 代码来源和复测范围

- 算子整理自 `rospike_accel` 的 `8faa0665e058f9761b4d01438e2bdaccda387e3b` 版本。合并两套复测脚本前，按其 SHA-256 清单核对了四个上游文件。保留测量时采用的 BF16 输出，默认分组设为 128，截取量化模块所需的 FP32 倒数计算。
- [原始文件校验值](upstream.sha256) 对应上游文件，整理后的文件名和源码已有调整。当前实现将原先固定的模型路径和输入路径改为命令行参数，并把选择执行路径的逻辑集中在 [linear.py](../w4a4/linear.py)。
- 主实验输入是一个 `torch.int64` 的 `[1, 2048]` 张量。其连续字节的 SHA-256 为 `8e2fe8e70b134c1a8d429157a16f45fea03e63d75a739166de4db2170b209a47`。不同的分词或样本拼接方式会改变输入，复测时应核对结果中的 `input_sha256`。
- GPU 检查只需要 CUDA 依赖，短模型检查与完整计时另需本地权重、配置和 token 文件。仓库没有附带服务器登录配置、模型权重、训练数据或第三方模型授权。
