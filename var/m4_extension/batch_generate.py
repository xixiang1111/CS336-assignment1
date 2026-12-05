import torch
from generation_lab_code.sampling import last_logits, sample_next

@torch.no_grad()
def batch_generate(model, token_ids, max_new_tokens=32, temperature=1.0, top_p=1.0, eos_id=None, seed=0):
    if token_ids.ndim != 2 or token_ids.shape[1] == 0:
        raise ValueError("要求非空 [B,T] prompt")
    B = token_ids.shape[0]
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=token_ids.device).manual_seed(seed)
    finished = torch.zeros(B, dtype=torch.bool, device=token_ids.device)
    try:
        for _ in range(max_new_tokens):
            context = token_ids[:, -model.config.context_length:]
            logits = last_logits(model(context))
            token = sample_next(logits, temperature, top_p, generator)
            if eos_id is not None:
                token = torch.where(finished.unsqueeze(-1), torch.full_like(token, eos_id), token)
                finished |= (token.squeeze(-1) == eos_id)
            token_ids = torch.cat([token_ids, token], dim=-1)
            if eos_id is not None and finished.all():
                break
        return token_ids
    finally:
        model.train(was_training)
