import json, sys
from collections import Counter

total = Counter()
meta = None

for path in sys.argv[1:]:
    with open(path) as f:
        data = json.load(f)
    if meta is None:
        meta = {k: data[k] for k in ("format", "special_tokens", "pattern")}
    for hex_str, count in data["counts"]:
        total[hex_str] += count

out = {
    "format": meta["format"],
    "special_tokens": meta["special_tokens"],
    "pattern": meta["pattern"],
    "source": "data/owt_train.txt (split into 6 parts)",
    "source_sha256": None,
    "counts": [[h, c] for h, c in total.items()],
}
with open("var/m1/owt-counts.json", "w") as f:
    json.dump(out, f, ensure_ascii=False)
print("merged unique pretokens:", len(total))
print("merged occurrences:", sum(total.values()))
