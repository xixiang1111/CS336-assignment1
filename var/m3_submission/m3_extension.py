import torch
from transformer_lab_code.model import TransformerLM
from training_lab_code.losses import cross_entropy

torch.manual_seed(0)
model = TransformerLM(vocab_size=100, context_length=8, d_model=16, num_layers=1, num_heads=2, d_ff=32)
model.train()

x_big = torch.randint(0, 100, (4, 8))
y_big = torch.randint(0, 100, (4, 8))

init_state = {k: v.clone() for k, v in model.state_dict().items()}

logits = model(x_big)
loss_big = cross_entropy(logits.view(-1, 100), y_big.view(-1))
grad_big = torch.autograd.grad(loss_big, list(model.parameters()))

model.load_state_dict(init_state)
model.zero_grad()
for i in range(2):
    x = x_big[i*2:(i+1)*2]
    y = y_big[i*2:(i+1)*2]
    logits = model(x)
    loss = cross_entropy(logits.view(-1, 100), y.view(-1)) / 2
    loss.backward()
grad_micro = [p.grad.clone() for p in model.parameters()]

max_diff = max((g1 - g2).abs().max().item() for g1, g2 in zip(grad_big, grad_micro))
print("max grad diff (big batch vs 2 micro-batches):", max_diff)

def activation_estimate(B, T, D, L, vocab):
    per_layer = 12 * B * T * D
    total = L * per_layer
    total += B * T * D
    total += B * T * D
    total += B * T * vocab
    total += B * T
    return total * 4

for B, T, D, L, V in [(1, 8, 16, 1, 100), (4, 16, 32, 2, 280), (8, 32, 64, 4, 1000)]:
    mem = activation_estimate(B, T, D, L, V)
    print(f"B={B}, T={T}, D={D}, L={L}, V={V} -> est. activations = {mem/1e6:.3f} MB")
