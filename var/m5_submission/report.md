# M5 优化研究报告

## 实现与版本

- 代码 commit：`9cbac92`（实验所用 M4 完整代码）；M5 材料最终提交见 `git log`，未修改基线模型代码。
- 修改内容：新增 `configs/m5_baseline.json`（RoPE）和 `configs/m5_no_rope.json`（NoPE），仅 `model.use_rope` 不同；另做 500 步短试跑、第二种子、SwiGLU vs SiLU、OWT 跨语料、`rope_theta`、融合 attention 端到端、RoPE/NoPE 10000 步。
- 正确性检查：`uv run python -m lab_tools.check m5` → 91 passed；基线模型代码未改动，M1–M4 验收仍通过。

## 假设与计划

- **研究问题**：在 TinyStories、256 上下文长度下，RoPE 与 NoPE 的验证 loss 和生成质量有何差异？
- **动机**：位置编码是 Transformer 的关键组件。RoPE 被 LLaMA/GPT-3 等广泛采用，但在简单语料、短序列上是否必要，值得对照。
- **预期影响**：RoPE 预期略优或持平；若 NoPE 明显更差，说明位置信息对故事生成重要；若持平，说明短序列下位置编码收益有限。
- **主指标**：验证 loss（同 token 数下的最终 val_loss 和曲线）。
- **修改什么**：只改 `model.use_rope`（true → false）。
- **保持什么**：数据、tokenizer、模型宽度/深度、`d_ff`、`batch_size`、`gradient_accumulation`、学习率日程、`total_steps`、`seed=42`、验证范围全部相同。
- **比较方式**：按**相同训练 token 数**比较。主实验 5000 步（40,960,000 token）；补充包括 500 步、第二种子（seed=123）、SwiGLU vs SiLU、OWT 跨语料、`rope_theta`、融合 attention、RoPE/NoPE 10000 步。
- **训练配置**：`configs/m5_baseline.json` vs `configs/m5_no_rope.json`，仅 `use_rope` 不同。
- **停止条件**：跑满 5000/10000 步；若出现 NaN/inf 或 OOM，记录失败并停止。

## 配置与结果

### 完整 5000 步（40,960,000 token）

| 运行 | 改动 | 参数量 | 训练 tokens | 时间 | 验证 loss | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline（RoPE） | use_rope=true | 约 2.5M | 40,960,000 | 609.9 s | 1.8500 | 67,163 tokens/s | 792.9 MB |
| candidate（NoPE） | use_rope=false | 约 2.5M | 40,960,000 | 561.7 s | 1.9808 | 72,924 tokens/s | 794.1 MB |

### 补充：10000 步（81,920,000 token）

| 运行 | 训练 tokens | 时间 | 验证 loss | perplexity | 吞吐 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| RoPE（10000 步） | 81,920,000 | 1162.9 s | 1.7227 | 5.60 | 70,447 tokens/s | 792.9 MB |
| NoPE（10000 步） | 81,920,000 | 1085.8 s | 1.8187 | 6.16 | 75,448 tokens/s | 794.1 MB |

RoPE 相比 5000 步的 1.8500 降到 1.7227；NoPE 从 1.9808 降到 1.8187。10000 步下 RoPE 仍领先 0.096，差距比 5000 步的 0.13 缩小，但方向一致。NoPE 吞吐快 7.1%。

### 补充：500 步短试跑（两个种子）

| 运行 | seed | 验证 loss | 吞吐 |
|---|---:|---:|---:|
| RoPE | 42 | 2.6281 | 63,304 tokens/s |
| NoPE | 42 | 2.9903 | 70,792 tokens/s |
| RoPE | 123 | 2.6401 | 63,216 tokens/s |
| NoPE | 123 | 3.0077 | 69,965 tokens/s |

### 补充消融：SwiGLU vs SiLU（500 步）

| 运行 | ffn_type | d_ff | 验证 loss | perplexity | 吞吐 | 峰值显存 |
|---|---|---|---:|---:|---:|---:|
| SwiGLU | swiglu | 704 | 2.6281 | 13.85 | 61,836 tokens/s | 792.9 MB |
| SiLU | silu | 1024 | 2.7369 | 15.44 | 62,641 tokens/s | 791.1 MB |

参数量接近（SwiGLU `3×704≈2112`，SiLU `2×1024=2048`）。SwiGLU 的 val_loss 低约 0.11，perplexity 低约 10%，质量更好；SiLU 吞吐略快 1.3%，显存几乎相同。门控的收益大于其计算成本。

### 补充消融：rope_theta（500 步）

| rope_theta | 验证 loss | perplexity | 吞吐 |
|---|---:|---:|---:|
| 5000 | 2.6290 | 13.86 | 60,704 tokens/s |
| 10000（默认） | 2.6281 | 13.85 | 61,836 tokens/s |
| 20000 | 2.6273 | 13.84 | 62,050 tokens/s |

三组差异在 0.002 以内，吞吐差异在噪声范围。256 上下文、TinyStories、500 步下 `rope_theta` 不敏感；LLaMA 调大 theta 主要针对长上下文。

### 补充：融合 attention（SDPA）对照

在副本 `var/m5_extension/fused_attention/attention_fused.py` 中把 `scaled_dot_product_attention` 换成 `torch.nn.functional.scaled_dot_product_attention`，未修改基线。

单层 microbenchmark，`B=8, H=8, T=256, D=32`：

| 方式 | 单次耗时 |
|---|---|
| 手写 einsum+softmax | 0.442 ms |
| F.scaled_dot_product_attention | 0.191 ms |
| 加速比 | **2.32x** |

`max diff` = 2.03e-06，数值一致。

端到端训练，副本 `var/m5_extension/fused_model/model_fused.py`，`B=8, T=256, d_model=256, num_layers=4`，50 步（前向+反向+AdamW）：

| 模型 | 每步耗时 |
|---|---|
| 基线（手写 einsum+softmax） | 26.5 ms |
| 副本（F.scaled_dot_product_attention） | 27.1 ms |
| 加速比 | **0.98x** |

单层 attention 中 SDPA 快 2.32 倍，但完整模型端到端训练没有收益（略慢 2%）。原因是 attention 只占完整模型计算的一部分，FFN、Norm、Embedding、LM head 和优化器更新占大头；小模型下 SDPA 的收益被摊薄。SDPA 的收益在更大模型、更长序列、推理场景下才会显著。

### 补充：OWT 跨语料对照（500 步）

用 OWT 前 100MB 编码的数据（train 11.4M token，valid 11.4M token，vocab 32000）：

| 运行 | 改动 | 验证 loss | perplexity | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|
| RoPE | use_rope=true | 6.0844 | 438.9 | 38,447 tokens/s | 1.51 GB |
| NoPE | use_rope=false | 6.2815 | 534.6 | 41,253 tokens/s | 1.51 GB |
| SwiGLU | swiglu | 6.0844 | 438.9 | 38,983 tokens/s | 1.51 GB |
| SiLU | silu | 6.2396 | 512.7 | 40,138 tokens/s | 1.51 GB |

OWT 上 RoPE 的 val_loss 低 0.197，SwiGLU 低 0.155，方向和 TinyStories 一致；NoPE 和 SiLU 吞吐更快。

### 补充：OWT 5000 步跨语料对照（40,960,000 token）

| 运行 | 改动 | 验证 loss | perplexity | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|
| RoPE | use_rope=true | 5.3010 | 200.5 | 41,292 tokens/s | 1.51 GB |
| NoPE | use_rope=false | 5.4616 | 235.5 | 43,853 tokens/s | 1.51 GB |

OWT 5000 步下 RoPE 的 val_loss 低 0.16，perplexity 低约 15%，趋势与 500 步和 TinyStories 一致；NoPE 吞吐快 6.2%。

- 数据：TinyStories `var/course_data`（主实验、500 步补充、10000 步、`rope_theta`）；OWT `var/owt_course_data`（跨语料对照）。
- 验证窗口：`eval_batches=64, eval_batch_size=8, eval_context_length=256`，`seed=42`。
- 曲线：`curve.svg`（tokens 横轴）、`time_curve.svg`（wall_seconds 横轴），均为 5000 步基线 vs 候选。
- 没有失败或提前停止的试跑。

## 生成比较

prompt：`"Once upon a time"`，`max_new_tokens=128`，`temperature=1.0`，`top_p=1.0`，`seed=0`。

**baseline（RoPE, 5000 步）**：
> Once upon a time, there was a big mattress. It was very ancient. Many animals lived in the middle of the big park. The large mattress had many friends, like a lion, a purple, and a little monkey. They all liked to play and have fun together.
> One day, the wide mattress felt a lot of pain in the gas. It was a big giant snake, and it was dead. The snake did not know how to get to the other alone. The giant woke up and wanted to be a brave knight.
> The tiny mouse had an idea. He decided to play a fun game. He jumped and jumped, trying to

**candidate（NoPE, 5000 步）**：
> Once upon a time, there was a big sky. In the moon, there were many colors. The moon was red, and yellow. They were all very happy together.
> One day, the moon found a little yellow color. The moon looked at the moon and said, "I want to see what is behind the flowers." The moon smiled and said, "Yes, but only one day it has time. What a foolish little magical land in the moon?"
> A little star, all day came to the end. They were having so much fun! But soon, the moon was so small. A little girl saw the moon and laughed. They

观察：
- RoPE 生成有较完整的叙事结构（mattress 和动物朋友、遇到蛇、mouse 想办法），只有少量语义瑕疵。
- NoPE 能成句，但重复和指代混乱明显（"The moon looked at the moon"、"a big sky / in the moon"），情节跳跃，连贯性弱于 RoPE。

## 解释与局限

- **证据是否支持假设**：支持。5000 步下 RoPE 的 val_loss 1.8500 低于 NoPE 的 1.9808；10000 步下 RoPE 1.7227 低于 NoPE 1.8187。两个训练量下 RoPE 都更好，perplexity 分别 6.36 vs 7.25、5.60 vs 6.16。生成质量上 RoPE 也更连贯。NoPE 吞吐快约 7–8.6%，但质量代价明显。
- **两个种子**：500 步短试跑在 seed 42 和 123 下，RoPE 的 val_loss 分别为 2.6281 和 2.6401，NoPE 为 2.9903 和 3.0077，差距稳定（约 0.35–0.37）。
- **5000→10000 步**：差距从约 0.13 缩小到 0.096，但方向一致，NoPE 追近但未反超。
- **SwiGLU vs SiLU**：TinyStories 500 步下 SwiGLU 2.6281，SiLU 2.7369；OWT 500 步下 6.0844 vs 6.2396。门控质量更好，SiLU 吞吐略快（1.3%–3.0%）。
- **rope_theta**：5000/10000/20000 差异 <0.002，短序列下不敏感。
- **跨语料对照**：OWT 500 步和 5000 步下 RoPE 都比 NoPE 好，方向和 TinyStories 一致，说明 RoPE 的优势不依赖特定语料。
- **融合 attention**：单层快 2.32 倍，端到端 0.98x；小模型下收益被其他计算摊薄，SDPA 更适合大模型/长序列/推理。
- **混杂因素**：RoPE 对照只改了一个开关，配置、数据、seed 都相同，混杂很小。
- **局限**：10000 步仍不是大规模训练；只有 seed 42 的完整 5000/10000 步，第二个种子只做了 500 步；SwiGLU vs SiLU 和 OWT 对照只做了 500 步（OWT RoPE/NoPE 做了 5000 步）、单 seed；融合 attention 端到端只测了 50 步。
- **无收益也如实报告**：本次 RoPE 和 SwiGLU 有收益；`rope_theta` 不敏感、SDPA 端到端无收益，均如实记录。
- **下一步最有价值的实验**：10000 步跑第二个种子确认稳定性；在 OWT 上跑 SwiGLU/SiLU 5000 步；融合 attention 在更大模型/更长序列上验证；尝试不同 `rope_theta` 在长上下文下的效果。