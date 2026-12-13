import sys, time, torch
sys.path.insert(0, "var/m5_extension/fused_attention")
from attention_fused import scaled_dot_product_attention as fused_sdpa
from transformer_lab_code.attention import scaled_dot_product_attention as manual_sdpa

torch.manual_seed(0)
B, H, T, D = 8, 8, 256, 32
q = torch.randn(B, H, T, D, device="cuda")
k = torch.randn(B, H, T, D, device="cuda")
v = torch.randn(B, H, T, D, device="cuda")
mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device="cuda"))

# 正确性
out_manual = manual_sdpa(q, k, v, mask)
out_fused = fused_sdpa(q, k, v, mask)
print("max diff:", (out_manual - out_fused).abs().max().item())

def bench(fn, iters=50):
    for _ in range(5):
        fn(q, k, v, mask)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn(q, k, v, mask)
    torch.cuda.synchronize()
    return (time.time() - t0) / iters

t_manual = bench(manual_sdpa)
t_fused = bench(fused_sdpa)
print(f"manual: {t_manual*1000:.3f} ms")
print(f"fused:  {t_fused*1000:.3f} ms")
print(f"speedup: {t_manual/t_fused:.2f}x")