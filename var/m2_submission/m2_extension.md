# M2 扩展实验：形状检查与 RoPE 相对位置

- 姓名/学号：奚响/525033910013
- 代码 commit：`160315f`
## 1. 不同 batch / 序列长度下的形状检查

使用 `TransformerLM(vocab_size=280, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64)` 测试：

| B | T | logits.shape |
|---|---|---|
| 1 | 1 | `[1, 1, 280]` |
| 2 | 8 | `[2, 8, 280]` |
| 3 | 16 | `[3, 16, 280]` |
| 4 | 16 | `[4, 16, 280]` |

所有组合输出形状均为 `[B, T, vocab_size]`，符合预期。

### 超长序列
当 `T > context_length` 时，模型正确抛出 `ValueError`：
```
输入长度必须在 [1, context_length] 内
```
说明长度边界检查生效，不会静默截断或越界。

## 2. RoPE 的相对位置含义

RoPE 通过对每个位置的 Q/K 向量施加旋转矩阵来编码位置。对位置 `i` 和 `j`：
\[
 q_i \cdot k_j = (R(i\theta) q)^\top (R(j\theta) k) = q^\top R((i-j)\theta) k 
\]
因此注意力分数只依赖相对位置差 `i - j`，而不是绝对位置。这带来两个好处：
- 模型学到的相对位置模式可以泛化到训练时未见过的更长序列；
- 不需要额外的位置嵌入参数，位置信息直接融入 Q/K 的旋转中。

在实现中，`RotaryPositionalEmbedding` 对每个 head 的最后一维两两配对做旋转，`token_positions` 决定每个 token 的旋转角度，从而让注意力分数体现相对位置。

## 3. 未做的部分

融合 QKV、KV cache、FlashAttention 不属于 M2 必做；M5 的配置开关保持默认基线（`use_rope=True`、`use_norm=True`、`ffn_type="swiglu"`），确保原作业测试通过。