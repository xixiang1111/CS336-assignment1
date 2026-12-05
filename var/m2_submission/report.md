# M2 报告

- 姓名/学号：奚响/525033910013；代码 commit：`6547ded`（M2 扩展）；测试结果：`uv run python -m lab_tools.check m2` 68 passed。

## 张量形状

| 环节 | 输入形状 | 输出形状 | 哪个维度的含义发生变化 |
|---|---|---|---|
| Embedding | `[B, T]` | `[B, T, D]` | 将离散的 token ID 映射成稠密的 `D` 维特征向量 |
| Q/K/V 投影与拆头 | `[B, T, D]` | `[B, H, T, D_k]` | 特征维度 `D` 拆分成多头：`H` 和 `D_k` |
| attention 分数和 softmax | Q: `[B, H, T, D_k]`<br>K: `[B, H, T, D_k]` | `[B, H, T, T]` | Q 和 K 在 `D_k` 维度上点积求和，产生序列长度关联 `T x T` |
| 合头、输出投影 | `[B, H, T, D_k]` | `[B, T, D]` | 多个头的输出拼接，重新变回 `D` 维 |
| FFN | `[B, T, D]` | `[B, T, D]` | 维度先升到 `D_ff` 再降回 `D` |
| LM head | `[B, T, D]` | `[B, T, V]` | 从特征维度 `D` 映射到词表维度 `V` |

## 理解与验证

- **Parameter、buffer、ModuleList**：
  - Parameter：可学习参数（如权重矩阵 `W`），反向传播时自动计算梯度并更新。
  - buffer：不参与梯度更新的状态变量（如 RoPE 的 `cos/sin`），随模型保存和移动设备，但反向传播时不更新。
  - ModuleList：注册各层，保证 `.parameters()`、`.to(device)`、`state_dict()` 能找到它们。

- **因果 mask 包含对角线；softmax 沿 key 维度**：
  - 包含对角线：当前词可以看自己，`query_i` 与 `key_i` 的关联是允许的。
  - 沿 key 维度：每个 Query 对所有 Key 的注意力权重需要归一化，沿最后一维（Key 维）做 softmax。

- **pre-norm 残差的两步数据流；模型为什么返回 logits**：
  - 数据流：`y = x + Attention(RMSNorm(x))`，`z = y + FFN(RMSNorm(y))`；最后 `logits = RMSNorm(h_L) W_outᵀ`。
  - 返回 logits：交叉熵需要未归一化分数，数值更稳定，可直接配合 `CrossEntropyLoss` 或自实现交叉熵。

- **因果性检查；有限梯度**：
  - 因果性：第 `t` 个位置的输出只依赖 `≤ t` 的输入，改未来输入不影响过去输出。
  - 有限梯度：所有 Parameter 的 `.grad` 没有 NaN/inf；RMSNorm、Softmax 数值稳定性、合理初始化共同保证。

## 资源

假设 `D=256, T=256, D_ff=704, H=8, D_k=32`：

- **QKV 投影**：`[256,256] @ [256,256]`，FLOPs = `6×256×256² ≈ 1.0e8`
- **QKᵀ**：`[8,256,32] @ [8,32,256]`，FLOPs = `2×256²×256 ≈ 3.3e7`
- **对 V 加权**：`[8,256,256] @ [8,256,32]`，FLOPs = `2×256²×256 ≈ 3.3e7`
- **O 投影**：`[256,256] @ [256,256]`，FLOPs = `2×256×256² ≈ 3.3e7`
- **FFN（SwiGLU）**：`[256,256] @ [256,704]` 共 3 次，FLOPs = `3×2×256×256×704 ≈ 2.7e8`

**T 变长时变化最大的部分**：QKᵀ 和对 V 加权，计算量正比于 `T²`；其他项只正比于 `T`。长文本时注意力分数是主要瓶颈。