import torch
from transformer_lab_code.model import TransformerLM

model = TransformerLM(vocab_size=280, context_length=16, d_model=32, num_layers=2, num_heads=4, d_ff=64)

for B, T in [(1, 1), (2, 8), (3, 16), (4, 16)]:
    x = torch.randint(0, 280, (B, T))
    logits = model(x)
    print(f"B={B}, T={T} -> logits.shape={logits.shape}")
    assert logits.shape == (B, T, 280), "shape mismatch"

try:
    model(torch.randint(0, 280, (1, 17)))
except ValueError as e:
    print("T > context_length 正确报错:", e)
