# M5 优化研究报告

## 实现与版本

- 代码 commit：`9cbac92`（实验所用 M4 完整代码）；M5 材料最终提交 `7c82582`，未修改基线模型代码。
- 修改内容：新增 `configs/m5_baseline.json`（RoPE）和 `configs/m5_no_rope.json`（NoPE），仅 `model.use_rope` 不同；另用 `m5_base_trial` / `m5_nope_trial` 做 500 步短试跑和第二个种子。
- 正确性检查：`uv run python -m lab_tools.check m5` → 91 passed；基线模型代码未改动，M1–M4 验收仍通过。

## 假设与计划

- **研究问题**：在 TinyStories、256 上下文长度下，RoPE 与 NoPE 的验证 loss 和生成质量有何差异？
- **动机**：位置编码是 Transformer 的关键组件。RoPE 被 LLaMA/GPT-3 等广泛采用，但在简单语料、短序列上是否必要，值得对照。
- **预期影响**：RoPE 预期略优或持平；若 NoPE 明显更差，说明位置信息对故事生成重要；若持平，说明短序列下位置编码收益有限。
- **主指标**：验证 loss（同 token 数下的最终 val_loss 和曲线）。
- **修改什么**：只改 `model.use_rope`（true → false）。
- **保持什么**：数据、tokenizer、模型宽度/深度、`d_ff`、`batch_size`、`gradient_accumulation`、学习率日程、`total_steps`、`seed=42`、验证范围全部相同。
- **比较方式**：按**相同训练 token 数**比较。主实验 5000 步（40,960,000 token）；另做 500 步短试跑（4,096,000 token）和第二个种子（seed=123）作补充。
- **训练配置**：`configs/m5_baseline.json` vs `configs/m5_no_rope.json`，仅 `use_rope` 不同。
- **停止条件**：跑满 5000 步；若出现 NaN/inf 或 OOM，记录失败并停止。

## 配置与结果

### 完整 5000 步（40,960,000 token）

| 运行 | 改动 | 参数量 | 训练 tokens | 时间 | 验证 loss | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline（RoPE） | use_rope=true | 约 2.5M | 40,960,000 | 609.9 s | 1.8500 | 67,163 tokens/s | 792.9 MB |
| candidate（NoPE） | use_rope=false | 约 2.5M | 40,960,000 | 561.7 s | 1.9808 | 72,924 tokens/s | 794.1 MB |

### 补充：500 步短试跑（两个种子）

| 运行 | seed | 验证 loss | 吞吐 |
|---|---:|---:|---:|
| RoPE | 42 | 2.6281 | 63,304 tokens/s |
| NoPE | 42 | 2.9903 | 70,792 tokens/s |
| RoPE | 123 | 2.6401 | 63,216 tokens/s |
| NoPE | 123 | 3.0077 | 69,965 tokens/s |

- 数据：TinyStories `var/course_data`，tokenizer 为自实现 BPE（vocab 10000，`<|endoftext|>`）。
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

- **证据是否支持假设**：支持。5000 步下 RoPE 的 val_loss 1.8500 低于 NoPE 的 1.9808，perplexity 6.36 vs 7.25；生成质量上 RoPE 也更连贯。NoPE 吞吐快约 8.6%（72,924 vs 67,163 tokens/s），但质量代价明显，速度收益不值得。
- **两个种子**：500 步短试跑在 seed 42 和 123 下，RoPE 的 val_loss 分别为 2.6281 和 2.6401，NoPE 为 2.9903 和 3.0077，差距稳定（约 0.35–0.37），说明短训练下 RoPE 的优势不是单 seed 偶然。
- **完整 5000 步**：差距从 500 步的约 0.36 缩小到 0.13，但方向一致，短试跑趋势在完整规模上保持。
- **混杂因素**：只改了一个开关，配置、数据、seed 都相同，混杂很小。唯一变量是 RoPE 的 cos/sin 计算和位置旋转。
- **局限**：5000 步仍不是大规模训练；只有 seed 42 的完整 5000 步，第二个种子只做了 500 步。更长训练、多 seed 下差距可能进一步变化。
- **无收益也如实报告**：本次 RoPE 有收益；若反向结果，也会如实记录。
- **下一步最有价值的实验**：完整 5000 步跑第二个种子确认稳定性；尝试不同 `rope_theta`（如 5000/20000）看是否进一步改善；在 OWT 上重复对照，观察跨语料差异。
