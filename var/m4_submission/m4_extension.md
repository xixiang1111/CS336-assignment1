# M4 扩展实验：梯度累积次数对照与 BF16

- 姓名/学号：奚响/525033910013
- 代码 commit： `9cbac92`

## 1. 不同梯度累积次数

在 `configs/m4_pilot.json` 基础上构造两组配置，保持**有效 batch = 32**（`batch_size × gradient_accumulation`）：

| 配置 | batch_size | grad_accum | 有效 batch |
|---|---|---|---|
| 基线 | 8 | 4 | 32 |
| 对照 | 2 | 16 | 32 |

两组各跑 500 步，结果：

| 指标 | 基线（B=8, accum=4） | 对照（B=2, accum=16） |
|---|---|---|
| val_loss | 2.7783044911921024 | 2.7783045284450054 |
| perplexity | 16.09171416202525 | 16.09171476148833 |
| tokens_per_second | 62,910 | 19,866 |
| wall_seconds | 65.1 | 206.2 |
| peak_cuda_bytes | 792,868,352（约 793 MB） | 396,931,584（约 397 MB） |

结论：
- **正确性**：两组 `val_loss` 差异在 `1e-8` 量级，训练结果完全等价。
- **吞吐**：基线快约 3.2 倍（62.9k vs 19.9k tokens/s），小 batch 的 GPU 利用率下降明显。
- **显存**：对照峰值显存减半（793 MB → 397 MB）。

## 2. BF16 训练

在 `configs/m4_pilot.json` 基础上设置 `precision: "bf16"`，同一数据、500 步：

| 指标 | FP32 基线 | BF16 |
|---|---|---|
| val_loss | 2.7783044911921024 | 2.7783329263329506 |
| perplexity | 16.09171416202525 | 16.092171738689537 |
| tokens_per_second | 62,910 | 66,563 |
| wall_seconds | 65.1 | 61.5 |
| peak_cuda_bytes | 792,868,352（793 MB） | 758,444,544（758 MB） |

结论：
- **正确性**：`val_loss` 差异约 `2.8e-5`，在 BF16 精度范围内，曲线几乎重合。
- **吞吐**：BF16 比 FP32 快 **5.8%**。
- **显存**：峰值显存减少 **4.3%**。

小模型上 BF16 收益有限（计算不是瓶颈），但趋势正确：更快、更省显存，精度几乎无损。

## 3. KV cache（选做，副本实现）

在 `var/m4_extension/kv_cache/` 的代码副本中实现 KV cache，未修改基线 `transformer_lab_code/`。改动：
- `attention_kv.py`：`MultiHeadSelfAttention.forward` 支持 `past_key_value`，返回 `(output, (k, v))`。
- `model_kv.py`：`TransformerBlock` 和 `TransformerLM` 透传 `past_key_values` 和 `start_pos`。
- `generate_kv.py`：对比朴素生成和 KV cache 生成。

结果（贪心生成，prompt 长度 8，生成 32 token，d_model=64、2 层）：

| 方式 | 耗时 |
|---|---|
| 朴素生成 | 118.2 ms |
| KV cache | 63.7 ms |
| 加速比 | **1.85x** |

`same tokens: True`，说明 KV cache 与朴素生成的 token 序列完全一致。

## 3. KV cache（副本实现）

在 `var/m4_extension/kv_cache/` 的副本中实现 KV cache，未修改基线 `transformer_lab_code/`。`attention_kv.py` 支持 `past_key_value`，`model_kv.py` 透传 `past_key_values` 和 `start_pos`。

贪心生成，prompt 长度 8、生成 32 token、`d_model=64`、2 层：

| 方式 | 耗时 |
|---|---|
| 朴素生成 | 118.2 ms |
| KV cache | 63.7 ms |
| 加速比 | **1.85x** |

`same tokens: True`，KV cache 与朴素生成 token 序列完全一致。

## 4. 编译（torch.compile）

`d_model=64`、2 层、`B=8, T=16`，warmup 后测 50 次：

| 方式 | 单次耗时 |
|---|---|
| eager | 2.091 ms |
| compiled | 0.842 ms |
| 加速比 | **2.48x** |

首次编译有开销（5.29 秒），适合长时间推理/训练，不适合一次性短任务。

## 5. 多样本并行生成

在 `var/m4_extension/batch_generate.py` 中实现 `[B, T]` 批量生成，未修改基线 `generate`。

`B=4, T=8`，生成 32 token，贪心：

| 方式 | 耗时 |
|---|---|
| 串行逐条 generate | 306.5 ms |
| 批量并行 | 146.6 ms |
| 加速比 | **2.09x** |

`same tokens: True`，批量并行与逐条串行结果一致。

## 6. 大模型训练尝试

在 `m5_trial` 基础上放大：`d_model=512, num_layers=8, num_heads=8, d_ff=1408`，100 步：

| 指标 | 数值 |
|---|---|
| 参数量 | 约 4 倍于 `m4_pilot` |
| 峰值显存 | 2,155,398,656 字节（约 2.0 GB） |
| tokens_per_second | 20,136 |
| val_loss | 3.8021 → 3.5346（100 步） |

5060 8G 显存可跑 `d_model=512, 8 层` 的模型；更大规模需降低 batch 或换更大显存。