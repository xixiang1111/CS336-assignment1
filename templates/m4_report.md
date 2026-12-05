# M4 实验报告

## 实现与版本

代码来源 commit：`9cbac92`（M4: implement data loader, train step, sampling and generation）

主要修改：
- `training_lab_code/data.py`：实现 `get_batch`，随机采样起点，构造 `x` 和右移一位的 `y`。
- `training_lab_code/student.py`：实现 `train_step`（梯度累积、有限性检查、梯度裁剪、AdamW 更新）和 `weighted_validation_loss`（按 token 数加权）。
- `generation_lab_code/sampling.py`：实现 `last_logits`、`temperature_probabilities`、`nucleus_keep`、`sample_next`、`generate`。

排错记录：`nucleus_keep` 最初用“错位保护”保留临界词，导致 `test_sampling_boundaries` 期望 `[True, False, False]` 而实际返回 `[True, True, False]`；改为直接 `~(cumulative_probs > top_p)` 后通过。

## 正确性

- 阶段验收结果：`uv run python -m lab_tools.check m4`，86 passed, 0 failed。
- 输入/目标错一位的例子：长序列 `[0,1,2,3,4,5,6,7]`，`T=3`，起点 `s=1` 时 `x=[1,2,3]`，`y=[2,3,4]`。
- 固定 batch 过拟合：`verify_training` 输出 `overfit: 5.6969 → 0.0005`。
- 连续训练与恢复：`var/m4_debug` 连续 40 步最终 `valid=4.7969`；`var/m4_resume` 先跑 20 步再恢复跑 20 步，最终 `valid=4.7969`，完全一致。恢复内容包括模型权重、优化器状态（AdamW 的 m/v）、随机数状态和训练步数。
- 梯度累积与一次大 batch：`test_gradient_accumulation_matches_full_batch` 通过；M3 扩展中用 `autograd.grad` 对比，`max grad diff = 2.235e-08`。
- 实际排查的问题：`nucleus_keep` 错位逻辑多保留临界词，证据是 `[[True, True, False]] != [[True, False, False]]`，修复为直接返回 `~(cumulative_probs > top_p)`。

## 短训练

- 数据：TinyStories 本地下载（train 2.1G，valid 22M）。
- Tokenizer：自实现 BPE，`vocab_size=10000`，special token `<|endoftext|>`，EOS id=256。
- 模型配置：`configs/m4_pilot.json`。
- 精度：FP32。
- 训练 token 数：4,096,000（500 步 × 8192）。
- 耗时：68.14 秒，吞吐 60,108 tokens/s，峰值显存 793 MB。
- 验证：最终 `val_tokens=131,072`，`val_loss=2.7783`，perplexity=16.09。
- 曲线：`curve.svg`，train 从 3.7142 降到 2.9039，valid 从 3.6883 降到 2.7783，持续下降且 train/valid 接近。
- 配置选择原因：`m4_pilot.json` 是课程推荐的短训练配置，500 步足以观察 loss 下降和生成效果，同时能在单卡上快速完成。

## 生成

- 固定 prompt：`"Once upon a time"`
- 随机种子：42
- temperature=1.0，top_p=0.9
- 生成记录：
  > Once upon a time, there was a big forest. All the neighbor was very polite and Max could not go to each other.
- 最后位置 logits：自回归生成每次只取 `logits[:, -1, :]`，因为只有最后一个位置的预测对应“下一个 token”。
- EOS：生成到 `<|endoftext|>`（id=256）时停止，避免越过故事边界。
- 上下文截断：已生成序列超过 `context_length` 时，只保留最后 `context_length` 个 token 作为模型输入，防止超长报错。

## 流程理解

`train_step` 核心：`optimizer.zero_grad()` → 对每个 microbatch 调 `forward_loss` 并 `(loss / len(batches)).backward()` 累加梯度 → 检查 `torch.isfinite` → `clip_gradients` → `optimizer.step()`。

验证过的不变量：**梯度累积与一次大 batch 等价**。`test_gradient_accumulation_matches_full_batch` 通过，M3 扩展中 `max grad diff ≈ 2.2e-08`，在浮点误差范围内。