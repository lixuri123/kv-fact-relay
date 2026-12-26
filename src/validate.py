"""Check that paired non-repeating histories become identical after stripping the tool record."""

import json
from collections import defaultdict

from transformers import AutoTokenizer

from data import MODELS, ROOT, encode, examples

rows = [json.loads(s) for s in (ROOT / "data/pilot.jsonl").read_text().splitlines()]
assert rows == list(examples())
for m in ["Qwen3-4B", "Qwen3-8B"]:
    tokenizer = AutoTokenizer.from_pretrained(MODELS / m, local_files_only=True)
    assert tokenizer.encode("5", add_special_tokens=False) == [20]
    for spelled in [False, True]:
        pairs = defaultdict(list)
        locations = defaultdict(set)
        for r in rows:
            if spelled:
                r = dict(r, user=r["user"].replace("550", "five hundred and fifty"))
            e = encode(tokenizer, r)
            x = e["x"]
            a, b, q, v, d = [e[k] for k in ["a", "b", "q", "v", "rand"]]
            assert len(x) == 512 and d + b - a < a < v < v + 3 <= b < q
            assert x[v : v + 3] == e["val"]
            assert (int(r["target"]) < 550) == (int(r["foil"]) < 550)
            if r["group"] in ["explicit", "words"]:
                continue
            remain = x[:a] + x[b:]
            assert r["target"] not in tokenizer.decode(remain)
            pairs[r["pair"], r["group"]].append(remain)
            locations[r["pair"]].add((a, b, q, v, d))
        assert len(pairs) == 150 and all(len(p) == 2 and p[0] == p[1] for p in pairs.values())
        assert len(locations) == 50 and all(len(a) == 1 for a in locations.values())
        print(
            m,
            "spelled limit",
            spelled,
            "verified 150 equal remaining token sequences, 50 matched span layouts",
        )
