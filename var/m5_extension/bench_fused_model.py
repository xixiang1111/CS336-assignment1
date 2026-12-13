import sys, time, torch
sys.path.insert(0, "var/m5_extension/fused_model")
from model_fused import TransformerLM as FusedLM
from transformer_lab_code.model import TransformerLM as BaseLM
from training_lab_code.losses import cross_entropy

cfg = dict(vocab_size=10000, context_length=256, d_model=256, num_layers=4, num_heads=8, d_ff=704)
B, T = 8, 256
steps = 50

def run(model):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 10000, (B, T)).cuda()
    y = torch.randint(0, 10000, (B, T)).cuda()
    # warmup
    for _ in range(5):
        opt.zero_grad()
        loss = cross_entropy(model(x).view(-1, 10000), y.view(-1))
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad()
        loss = cross_entropy(model(x).view(-1, 10000), y.view(-1))
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / steps

torch.manual_seed(0)
base = BaseLM(**cfg).cuda()
fused = FusedLM(**cfg).cuda()

t_base = run(base)
t_fused = run(fused)
print(f"base:  {t_base*1000:.1f} ms/step")
print(f"fused: {t_fused*1000:.1f} ms/step")
print(f"speedup: {t_base/t_fused:.2f}x")