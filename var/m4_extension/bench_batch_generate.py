import sys, time, torch
sys.path.insert(0, "var/m4_extension")
from batch_generate import batch_generate
from generation_lab_code.sampling import generate
from transformer_lab_code.model import TransformerLM

cfg = dict(vocab_size=100, context_length=64, d_model=64, num_layers=2, num_heads=4, d_ff=128)
torch.manual_seed(0)
model = TransformerLM(**cfg).cuda().eval()

B, T, n = 4, 8, 32
prompt = torch.randint(0, 100, (B, T)).cuda()

def bench(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters

def serial():
    for i in range(B):
        generate(model, prompt[i:i+1], max_new_tokens=n, temperature=0, seed=0)

def parallel():
    batch_generate(model, prompt, max_new_tokens=n, temperature=0, seed=0)

t_serial = bench(serial)
t_parallel = bench(parallel)
print(f"serial: {t_serial*1000:.1f} ms")
print(f"parallel: {t_parallel*1000:.1f} ms")
print(f"speedup: {t_serial/t_parallel:.2f}x")

out_batch = batch_generate(model, prompt, max_new_tokens=n, temperature=0, seed=0)
ok = True
for i in range(B):
    single = generate(model, prompt[i:i+1], max_new_tokens=n, temperature=0, seed=0)
    ok &= torch.equal(single, out_batch[i:i+1])
print("same tokens:", ok)
