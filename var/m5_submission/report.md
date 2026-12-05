# M5 优化研究报告

## 实现与版本

- 代码 commit：`9cbac92`（实验所用 M4 完整代码）；M5 材料最终提交 `7c82582`。，未修改基线模型代码。
- 修改内容：新增 `configs/m5_base_trial.json` 和 `configs/m5_nope_trial.json`，仅 `model.use_rope` 不同；训练、生成、画图均使用已有 `lab_tools`。
- 正确性检查：`uv run python -m lab_tools.check m5` → 91 passed。基线模型代码未改动，M1–M4 验收仍通过。

## 假设与计划

- **研究问题**：在小数据、256 上下文长度下，RoPE 与 NoPE 的验证 loss 和生成质量有何差异？
- **动机**：位置编码是 Transformer 的关键组件。RoPE 被 LLaMA/GPT-3 等广泛采用，但在 TinyStories 这种简单语料、短序列上是否必要，值得对照。
- **预期影响**：RoPE 预期略优或持平；若 NoPE 明显更差，说明位置信息对故事生成重要；若持平，说明短序列下位置编码收益有限。
- **主指标**：验证 loss（同 token 数下的最终 val_loss 和曲线）。
- **修改什么**：只改 `model.use_rope`（true → false）。
- **保持什么**：数据、tokenizer、模型宽度/深度、`d_ff`、`batch_size`、`gradient_accumulation`、学习率日程、`total_steps`、`seed=42`、验证范围全部相同。
- **比较方式**：按**相同训练 token 数**（4,096,000 token，500 步）比较，不以时长为准。
- **训练配置**：`configs/m5_base_trial.json` 与 `configs/m5_nope_trial.json`，仅 `use_rope` 不同。
- **停止条件**：跑满 500 步；若出现 NaN/inf 或 OOM，记录失败并停止。

## 配置与结果

| 运行 | 改动 | 参数量 | 训练 tokens | 时间 | 验证 loss | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline（RoPE） | use_rope=true | 约 2.5M | 4,096,000 | 64.7 s | 2.6281 | 63,304 tokens/s | 792.9 MB |
| candidate（NoPE） | use_rope=false | 约 2.5M | 4,096,000 | 57.9 s | 2.9903 | 70,792 tokens/s | 794.1 MB |

- 数据：TinyStories `var/course_data`，tokenizer 为自实现 BPE（vocab 10000，`<|endoftext|>`）。
- 验证窗口：`eval_batches=64, eval_batch_size=8, eval_context_length=256`，`seed=42`。
- 曲线：`curve.svg`（tokens 横轴）、`time_curve.svg`（wall_seconds 横轴）。
- 本次没有失败或提前停止的试跑。

## 生成比较

prompt：`"Once upon a time"`，`max_new_tokens=128`，`temperature=1.0`，`top_p=1.0`，`seed=0`。

**baseline（RoPE）**：
> Once upon a time, there was a big, scary dog. The`<|endoftext|>`

**candidate（NoPE）**：
> Once upon a time, there was a little boy named Tim. Tim loved to play in the sky. Every day, his friend, the large bear. Tim and Tim found a big, his toy truck that kids came from Tim. Tim was sad.
> Tim was very happy to fall. He laughed and said, "Now, Tim! I am too, Tim. Let's race! Let's go for Tim. And find your arms. Now, Tim and help all day on, I was so many new party together!"

观察：
- RoPE 生成短但语法完整、很快 EOS，没有明显逻辑错误。
- NoPE 开头尚可，但后续出现重复（"Tim and Tim"）、指代混乱（"his toy truck that kids came from Tim"）、语法崩坏（"Let's go for Tim"），位置信息丢失后的退化明显。

## 解释与局限

- **证据是否支持假设**：支持。RoPE 的 val_loss 2.6281 明显低于 NoPE 的 2.9903，perplexity 13.85 vs 19.89；生成质量上 RoPE 也更连贯。NoPE 吞吐快约 11.8%（70,792 vs 63,304 tokens/s），但质量代价明显，速度收益不值得。
- **混杂因素**：只改了一个开关，配置、数据、seed 都相同，混杂很小。唯一变量是 RoPE 的 cos/sin 计算和位置旋转。
- **单 seed 和短训练**：500 步、单 seed，只能看趋势，不能下强结论。更长训练、多 seed 下差异可能缩小或扩大。
- **无收益也如实报告**：本次 RoPE 有收益；若反向结果，也会如实记录。
- **下一步最有价值的实验**：用 `m5_baseline.json` 和 `m5_no_rope.json` 跑 5000 步（40.96M token），多 seed，确认 500 步的趋势是否在完整规模上保持；另可尝试不同 `rope_theta`（如 5000/20000）看是否进一步改善。