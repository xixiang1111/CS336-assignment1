import sys, time, torch

sys.path.insert(0, "var/m4_extension/kv_cache")
from model_kv import TransformerLM as KVLM
from transformer_lab_code.model import TransformerLM as BaseLM

@torch.no_grad()
def gen_naive(model, prompt, n):
    ids = prompt
    for _ in range(n):
        logits = model(ids)
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=-1)
    return ids

@torch.no_grad()
def gen_kv(model, prompt, n):
    ids = prompt
    logits, kvs = model(ids, start_pos=0)
    for step in range(n):
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=-1)
        logits, kvs = model(nxt, past_key_values=kvs, start_pos=prompt.shape[-1] + step)
    return ids

def bench(fn, model, prompt, n, iters=5):
    fn(model, prompt, n)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn(model, prompt, n)
    torch.cuda.synchronize()
    return (time.time() - t0) / iters

if __name__ == "__main__":
    cfg = dict(vocab_size=100, context_length=64, d_model=64, num_layers=2, num_heads=4, d_ff=128)
    torch.manual_seed(0)
    base = BaseLM(**cfg).cuda().eval()
    kv = KVLM(**cfg).cuda().eval()
    kv.load_state_dict(base.state_dict(), strict=False)

    prompt = torch.randint(0, 100, (1, 8)).cuda()
    n = 32

    t_naive = bench(gen_naive, base, prompt, n)
    t_kv = bench(gen_kv, kv, prompt, n)
    print(f"naive: {t_naive*1000:.1f} ms")
    print(f"kv cache: {t_kv*1000:.1f} ms")
    print(f"speedup: {t_naive/t_kv:.2f}x")

    out_naive = gen_naive(base, prompt, n)
    out_kv = gen_kv(kv, prompt, n)
    print("same tokens:", torch.equal(out_naive, out_kv))
