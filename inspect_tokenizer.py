import sys
from tokenizer_lab_code.storage import load_model

tokenizer = load_model(sys.argv[1])
specials = {s.encode("utf-8") for s in tokenizer.special_tokens}
token_id, raw = max(
    ((i, b) for i, b in tokenizer.vocab.items() if b not in specials),
    key=lambda item: len(item[1]),
)
print("vocab_size =", len(tokenizer.vocab), "merges =", len(tokenizer.merges))
print("longest ordinary token:", token_id, len(raw), repr(raw))
print("UTF-8 preview:", raw.decode("utf-8", errors="replace"))
