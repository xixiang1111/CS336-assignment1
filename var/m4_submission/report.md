# M4 实验报告

## 实现与版本

代码来源 commit：[运行 `git log -1 --format="%H"` 填入]
主要修改：
- 实现 `data.get_batch`：随机采样窗口，构造 `x` 和错一位的 `y`，支持教师固定起点。
- 实现 `student.train_step`：梯度累积、非有限 loss 检查、梯度裁剪、AdamW 更新。
- 实现 `student.weighted_validation_loss`：按有效 token 数加权合并各 batch 的平均 loss。
- 实现 `forward_loss`：可选 CUDA BF16 autocast，损失在 FP32 下计算。
- 实现采样链路：`last_logits`（取最后一个时间步）、`temperature_probabilities`（温度缩放）、`nucleus_keep`（Top-P 掩码）、`sample_next`（采样并映射回原词表）、`generate`（自回归生成，支持 EOS 与上下文截断）。

排错记录：`nucleus_keep` 最初使用“错位保护”保留临界词，导致测试期望 `[True, False, False]` 而实际返回 `[True, True, False]`；改为直接 `~(cumulative_probs > top_p)` 后通过。

## 正确性

- 阶段验收结果：`uv run python -m lab_tools.check m4`，86 passed, 0 failed。
- 输入/目标错一位的例子：长序列 `[0,1,2,3,4,5,6,7]`，起点 `s=1`、`T=3` 时，`x=[1,2,3]`，`y=[2,3,4]`。
- 固定 batch 过拟合初始/最终 loss：`verify_training` 输出 `overfit: 5.6969 → 0.0005`。
- 连续训练与恢复训练的差异：`var/m4_debug` 连续跑 40 步最终 `valid=4.7969`；`var/m4_resume` 先跑 20 步（`valid=5.0272`）再恢复跑 20 步，最终 `valid=4.7969`，与连续训练完全一致。恢复内容包括模型权重、优化器状态（AdamW 的 m/v）、随机数状态和训练步数。
- 梯度累积与一次大 batch 的对照：`test_gradient_accumulation_matches_full_batch` 通过，说明梯度累积与等价大 batch 的梯度一致。
- 实际排查的问题：`nucleus_keep` 的错位逻辑导致多保留临界词，测试失败；证据是 `assert [[True, True, False]] == [[True, False, False]]`；修复为直接返回 `~(cumulative_probs > top_p)`。

## 短训练

- 数据：TinyStories 本地下载（train 2.1G，valid 22M）。
- Tokenizer：自实现 BPE，`vocab_size=10000`，special token `<|endoftext|>`，EOS id=256。
- 训练 token 数：`541,787,715`（train），`5,471,401`（valid）。
- 模型配置：`configs/m4_pilot.json`。
- 精度：FP32（`--device cuda`，默认精度）。
- 耗时：68.14 秒，吞吐 60,108 tokens/s，峰值显存 793 MB。
- 训练 token 数：4,096,000（500 步 × 8192）。
- 验证范围：最后验证 `val_tokens=131,072`，最终 `val_loss=2.7783`，perplexity=16.09。
- 曲线：见 `curve.svg`，train 从 3.7142 降到 2.9039，valid 从 3.6883 降到 2.7783，持续下降且 train/valid 接近。
- 配置选择原因：`m4_pilot.json` 是课程推荐的短训练配置，500 步足以观察 loss 下降和生成效果，同时能在单卡上快速完成。

## 生成

- 固定 prompt：`"Once upon a time"`
- 随机种子：42
- temperature=1.0，top_p=0.9
- 生成记录：
  > Once upon a time, there was a big forest. All the neighbor was very polite and Max could not go to each other.
- 最后位置 logits：生成时每步只取 `logits[:, -1, :]`，因为自回归生成只需要基于已生成序列的最后一个位置预测下一个 token。
- EOS：生成到 `<|endoftext|>`（id=256）时停止，避免生成超出故事边界。
- 上下文截断：当已生成序列超过模型 `context_length` 时，只保留最后 `context_length` 个 token 作为模型输入。

## 流程理解

说明一段训练或生成核心代码：
`train_step` 中先 `optimizer.zero_grad()` 清空梯度；对每个 microbatch 调用 `forward_loss` 得到 loss，并执行 `(loss / len(batches)).backward()` 累加梯度；循环结束后计算平均 loss，检查 `torch.isfinite`；然后 `clip_gradients` 裁剪全局梯度范数；最后 `optimizer.step()` 更新一次参数。关键不变量：**梯度累积时每个 microbatch 的 loss 必须除以 microbatch 数，否则等效学习率会被放大**。验证时确认了 `test_gradient_accumulation_matches_full_batch` 通过，说明累积梯度与一次大 batch 的梯度一致。