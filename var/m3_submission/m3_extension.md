# M3 扩展实验：随机梯度对照、激活显存估计与不做项说明

- 姓名/学号：奚响/525033910013
- 代码 commit：`c58e8e8`（M3）
## 1. 随机梯度对照

用 `TransformerLM(vocab_size=100, context_length=8, d_model=16, num_layers=1, num_heads=2, d_ff=32)` 对比：
- 一次大 batch（B=4）的梯度
- 拆成 2 个 micro-batch（各 B=2），每个 loss 除以 2 后累加

结果：
```
max grad diff (big batch vs 2 micro-batches): 2.2351741790771484e-08
```
差异在浮点误差量级，证明梯度累积与一次大 batch 等价。

## 2. 激活显存估计

每层 Transformer 块的激活约 `12 × B × T × D`，加上最后的 RMSNorm、输出投影输入、logits、targets：
```
total ≈ L × 12 × B × T × D + B × T × D + B × T × D + B × T × V + B × T
bytes = total × 4   # float32
```

三组配置的估算：

| B | T | D | L | V | 估算激活显存 |
|---|---|---|---|---|---|
| 1 | 8 | 16 | 1 | 100 | 0.010 MB |
| 4 | 16 | 32 | 2 | 280 | 0.285 MB |
| 8 | 32 | 64 | 4 | 1000 | 4.302 MB |

激活显存随 `B × T × D × L` 线性增长，随词表 `V` 线性增长（logits 部分）。这是量级估算，不含临时变量、反向传播中间结果和显存碎片。

## 3. Loss 曲线

M3 扩展不单独绘制玩具曲线。训练 loss 曲线见 M4 提交材料 `var/m4_submission/curve.svg`：在 TinyStories 上训练 500 步，train loss 从 3.7142 降到 2.9039，valid loss 从 3.6883 降到 2.7783，持续下降且 train/valid 接近。

## 4. 未做的部分

原作业的 H100 MFU 推算和 GPT-2 XL 复杂内存推导不属于必做；本扩展只做随机梯度对照、激活显存量级估算，并复用 M4 的真实 loss 曲线，不运行大模型。