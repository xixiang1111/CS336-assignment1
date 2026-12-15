# CS336 Assignment 1

- 姓名/学号：奚响/525033910013
- GitHub：https://github.com/xixiang1111/CS336-assignment1
- 最终 commit：见 `git log -1 --format="%H"`
- 阶段 tag：m1-submission、m1-b-submission、m1-extension、m2-submission、m2-extension、m3-submission、m3-extension、m4-submission、m4-extension、m5-submission

## 新增和修改的代码文件

### M1 Tokenizer
- `tokenizer_lab_code/naive.py`：A1–A4（count_pairs、select_pair、merge_sequence、record_merge）
- `tokenizer_lab_code/incremental.py`：B1–B3（build_index、update_counts、update_index）
- `tokenizer_lab_code/tokenizer.py`：C1–C2（encode_pretoken、decode）
- `merge_counts.py`：OWT 分块缓存合并脚本

### M2 Transformer
- `transformer_lab_code/layers.py`：Linear、Embedding、RMSNorm、silu、SwiGLU、softmax
- `transformer_lab_code/attention.py`：scaled_dot_product_attention、RotaryPositionalEmbedding、causal_mask
- `transformer_lab_code/model.py`：TransformerBlock、TransformerLM

### M3 损失与优化器
- `training_lab_code/losses.py`：cross_entropy
- `training_lab_code/optimizer.py`：AdamW、cosine_schedule、clip_gradients

### M4 训练与生成
- `training_lab_code/data.py`：get_batch
- `training_lab_code/student.py`：train_step、weighted_validation_loss
- `generation_lab_code/sampling.py`：last_logits、temperature_probabilities、nucleus_keep、sample_next、generate

### M5 实验配置与扩展
- `configs/m5_baseline.json`、`configs/m5_no_rope.json`、`configs/m5_trial.json` 等
- `var/m5_extension/`：融合 attention 与端到端对照副本
- 扩展报告：`var/m1_submission/m1_extension.md` 等

## 实验报告
- M1：`var/m1_submission/report.md`、`var/m1_submission/m1_extension.md`
- M2：`var/m2_submission/report.md`、`var/m2_submission/m2_extension.md`
- M3：`var/m3_submission/report.md`、`var/m3_submission/m3_extension.md`
- M4：`var/m4_submission/report.md`、`var/m4_submission/m4_extension.md`
- M5：`var/m5_submission/report.md`
