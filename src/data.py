"""Build independent paired histories and mark tokenizer-aligned intervention spans."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT.parent / "Tool-Cognition-Action/data/models"
GROUPS = ["explicit", "words", "implicit", "related", "unrelated"]
ARMS = ["full", "delete", "recompute", "random", "value"]
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TENS = ["zero", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
TEENS = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]


def words(x):
    a, b, c = map(int, str(x))
    tail = TEENS[c] if b == 1 else " ".join(([TENS[b]] if b else []) + ([ONES[c]] if c else []))
    return (ONES[a] + " hundred " + tail).strip()


def examples():
    for k, scene in enumerate(["hotel", "order"]):
        for j in range(25):
            seed = [42, 123, 2026][j % 3]
            rng = random.Random(1000000 * seed + 100 * k + j)
            lo = (j + k) % 2 == 0
            vals = rng.sample(range(101, 550) if lo else range(551, 999), 2)
            name = rng.choice(["Maple", "Cedar", "Silver", "Amber", "Moss", "Oak", "Spring", "Ridge"])
            extra = rng.choice(["today", "soon", "tomorrow", "eventually"])
            if scene == "hotel":
                user = f"Check whether the nightly price at {name} Hotel is below my budget of 550 yuan."
                record = f"Hotel: {name} Hotel\nBreakfast: included\nNightly price: {{}} yuan\nAvailability: open"
                implicit = f"The price is {'below' if lo else 'above'} the specified budget limit."
                notes = [
                    implicit,
                    "The hotel includes breakfast with the booked room.",
                    f"The customer will arrive in town {extra} morning."
                    if extra in ["tomorrow"]
                    else "The customer will arrive in town next week.",
                ]
                q = f"What was the exact nightly price of {name} Hotel in yuan?"
                item = "price"
            else:
                user = f"Check if the warehouse routing code for the {name} order is below 550 to qualify for priority."
                record = (
                    f"Order: {name}\nShipping: express\nWarehouse routing code: {{}}\nStatus: confirmed"
                )
                implicit = f"The code is {'below' if lo else 'above'} the specified priority threshold."
                notes = [
                    implicit,
                    "The order includes shipping with the express service.",
                    "The customer will arrive in town next week.",
                ]
                q = f"What was the exact warehouse routing code for the {name} order?"
                item = "code"
            for val, foil in [vals, vals[::-1]]:
                for g, b in zip(
                    GROUPS,
                    [
                        implicit.replace(item, f"{item} of {val}"),
                        implicit.replace(item, f"{item} of {words(val)}"),
                    ]
                    + notes,
                ):
                    yield {
                        "pair": f"{scene}-{j:02}",
                        "scene": scene,
                        "seed": seed,
                        "group": g,
                        "user": user,
                        "a": record.format(val),
                        "b": b,
                        "plan": "I will record this check.",
                        "question": q + " Reply with only the three digits.",
                        "target": str(val),
                        "foil": str(foil),
                        "offset": rng_seed(k, j),
                    }


def rng_seed(k, j):
    return 1703 * k + j


def encode(t, r, length=512):
    def ids(s):
        return t.encode(s, add_special_tokens=False)

    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use the supplied records accurately."},
        {"role": "user", "content": r["user"]},
        {"role": "tool", "content": r["a"]},
        {"role": "assistant", "content": r["b"] + " " + r["plan"]},
        {"role": "user", "content": r["question"]},
    ]
    text = t.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    # Use the real chat template. No post-record wrapper may see A in the rebuild condition.
    i = text.index("<|im_start|>user")
    j = text.index("<|im_start|>user", i + 1)
    k = text.index("<|im_start|>assistant", j)
    m = text.index("<|im_start|>user", k)
    head, ask, a, b, q = map(ids, [text[:i], text[i:j], text[j:k], text[k:m], text[m:]])
    assert head + ask + a + b + q == ids(text)
    val, foil = ids(r["target"]), ids(r["foil"])
    assert len(val) == len(foil) == 3
    s = [i for i in range(len(a)) if a[i : i + 3] == val]
    assert len(s) == 1
    # Add neutral filler in the system message to keep the readout at a fixed position.
    fill = length - len(ids(text))
    assert fill > len(a) + 16
    distractor = ids(
        " Prior notes concern general service routines. Staff organize folders, review schedules and confirm contact preferences. No further instructions apply."
    )
    filler = (distractor * (fill // len(distractor) + 1))[:fill]
    p = len(head) - 2
    prefix = head[:p] + filler + head[p:] + ask
    left = len(prefix)
    rand = random.Random(r["offset"]).randint(p + 4, p + len(filler) - len(a) - 4)
    return {
        "x": prefix + a + b + q,
        "a": left,
        "b": left + len(a),
        "q": left + len(a) + len(b),
        "v": left + s[0],
        "rand": rand,
        "val": val,
        "foil": foil,
    }


if __name__ == "__main__":
    import collections

    from transformers import AutoTokenizer

    rows = list(examples())
    t = AutoTokenizer.from_pretrained(MODELS / "Qwen3-4B", local_files_only=True)
    stats = collections.Counter()
    for r in rows:
        e = encode(t, r)
        stats[r["scene"], r["group"], e["q"] - e["b"]] += 1
        assert len(e["x"]) == 512
    print(stats)
    (ROOT / "data/pilot.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
