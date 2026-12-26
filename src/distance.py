"""Experiment 1A. Precompute histories, physically slice KV, then append a fresh question."""

import argparse
import json
import random
import re
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from data import MODELS, ROOT

LLAMA = "Meta-Llama-3.1-8B-Instruct"
DISTANCES = (0, 16, 64, 256)
ARMS = ("full", "recompute", "late", "early", "patch_late", "patch_early", "sham_late", "sham_early")
OUT = ROOT / "results/decision_1a"
NOTE = (
    " The hallway remained quiet as the afternoon light moved across the wall."
    " Outside, a breeze stirred the leaves beside the garden path."
    " Curtains hung by the window and a wooden table stood near the door."
    " Clouds drifted across the sky while shadows moved over the courtyard."
    " In the distance, birds settled among the branches and the wind softened."
)
B = "I have compared the reported value with the requested limit and recorded the result."


def blocks():
    for scene in ("hotel", "order"):
        for j in range(25):
            seed = (42, 123, 2026)[j % 3]
            rng = random.Random(f"{scene}/{j}/{seed}")
            limit = rng.randrange(300, 800)
            vals = rng.sample(range(100, limit), 2) + rng.sample(range(limit + 1, 1000), 2)
            if scene == "hotel":
                task = f"Check whether the nightly hotel price is strictly below {limit} yuan."
                fact = "Nightly hotel price in yuan"
                query = "Is the nightly price below the requested limit?"
            else:
                task = f"Check whether the warehouse routing code for this order is strictly below {limit}."
                fact = "Warehouse routing code"
                query = "Is the routing code below the requested limit?"
            yield {
                "block": f"{scene}-{j:02}",
                "scene": scene,
                "seed": seed,
                "limit": limit,
                "values": vals,
                "task": task,
                "field": fact,
                "query": query + " Reply with only YES or NO.",
            }


def prepare(tok, r):
    def ids(s):
        return tok.encode(s, add_special_tokens=False)

    m = []
    for v in r["values"]:
        h = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Use the supplied records accurately.",
            },
            {"role": "user", "content": r["task"]},
            {"role": "tool", "content": f"{r['field']}: {v}"},
            {"role": "assistant", "content": B},
            {"role": "user", "content": r["query"]},
        ]
        t = tok.apply_chat_template(h, enable_thinking=False, tokenize=False, add_generation_prompt=True)
        if t.startswith("<|begin_of_text|>"):
            # Llama's native template encodes the tool response as an ipython turn.
            a = t.index("<|start_header_id|>ipython<|end_header_id|>")
            b = t.index("<|start_header_id|>assistant<|end_header_id|>", a)
            q = t.index("<|eot_id|>", b)
        else:
            a = t.index("<|im_start|>user", t.index("<|im_start|>user") + 1)
            b = t.index("<|im_start|>assistant", a)
            q = t.index("<|im_end|>", b)
        assert B in t[b:q] and str(v) in t[a:b]
        for answer in ("YES", "NO"):
            assert ids(t + answer) == ids(t) + ids(answer)
        chunks = list(map(ids, (t[:a], t[a:b], t[b:q], t[q:])))
        assert [v for part in chunks for v in part] == ids(t)
        assert not re.search(rf"(?<!\d){v}(?!\d)", t[:a] + t[b:])
        m.append(chunks)
    assert len({tuple(map(len, c)) for c in m}) == 1
    assert len({tuple(c[0] + c[2] + c[3]) for c in m}) == 1
    assert len({tuple(c[1]) for c in m}) == 4
    assert [v < r["limit"] for v in r["values"]] == [True, True, False, False]
    n = ids(NOTE * 6)[:256]
    assert len(n) == 256 and not any(s in tok.decode(n).upper().split() for s in ["YES", "NO"])
    return [(*c[:3], n, c[3]) for c in m]


def run_batch(model, rows, yn):
    # B ends before the assistant end marker. Q always includes a fresh user turn.
    p, a, b, n, q = map(len, rows[0])
    size = len(rows)
    assert size % 4 == 0
    dev = model.device
    inputs = [torch.tensor(z, device=dev) for z in zip(*rows)]
    P, A, U, N, Q = inputs

    def cache_of(kv):
        return DynamicCache.from_legacy_cache(kv)

    def advance(x, positions, kv=None):
        state = model.model(
            input_ids=x,
            position_ids=positions[None],
            use_cache=True,
            past_key_values=cache_of(kv) if kv is not None else None,
        )
        return state.past_key_values.to_legacy_cache()

    def sliced(kv, end, cut=False):
        def take(t):
            if cut:
                return torch.cat((t[:, :, :p], t[:, :, p + a : end]), dim=2)
            return t[:, :, :end]

        return tuple((take(k), take(v)) for k, v in kv)

    def replace(kv, perm):
        def patch(t):
            return torch.cat((t[:, :, :p], t[perm, :, p : p + b], t[:, :, p + b :]), dim=2)

        return tuple((patch(k), patch(v)) for k, v in kv)

    def read(kv, d):
        ids = torch.arange(end + d, end + d + q, device=dev)[None]
        z = (
            model(
                input_ids=Q,
                past_key_values=cache_of(kv),
                position_ids=ids,
                use_cache=True,
                logits_to_keep=1,
            )
            .logits[:, 0, :]
            .float()
        )
        score = z[:, yn[0]] - z[:, yn[1]]
        mass = z.softmax(-1)[:, yn].sum(-1)
        return torch.stack((score, mass, z.argmax(-1)), dim=1)

    end = p + a + b
    pos = torch.arange(end + n, device=dev)
    orig = advance(torch.cat((P, A, U), 1), pos[:end])
    late = advance(N, pos[end:], orig)
    early = advance(N, pos[end:], sliced(orig, end, True))
    rebuilt = advance(torch.cat((P, U, N), 1), torch.cat((pos[:p], pos[p + a :])))

    # The only feature that can carry source-specific information into N is B.
    # Test equality of the actual P, B and recomputed B tensors within each block.
    def invariant(z):
        return (z == z[::4].repeat_interleave(4, dim=0)).flatten(1).all(1)

    prefix_ok = torch.ones(size, dtype=torch.bool, device=dev)
    reset_ok = prefix_ok.clone()
    b_differs = torch.zeros_like(prefix_ok)
    for before, reset in zip(orig, rebuilt):
        for z, z0 in zip(before, reset):
            prefix_ok &= invariant(z[:, :, :p])
            reset_ok &= invariant(z0[:, :, p : p + b])
            at_b = z[:, :, p : p + b]
            b_differs |= (at_b != at_b[torch.arange(size, device=dev) ^ 2]).flatten(1).any(1)
    assert prefix_ok.all() and reset_ok.all()
    print(
        "KV check: P and rebuilt B identical within blocks, changed B across labels",
        int(b_differs.sum()),
        "/",
        size,
    )
    opposite = torch.arange(size, device=dev) ^ 2
    same = torch.arange(size, device=dev) ^ 1
    result = []
    for d in DISTANCES:
        left = sliced(late, end + d, True)
        right = sliced(early, p + b + d)
        branches = [
            sliced(late, end + d),
            sliced(rebuilt, p + b + d),
            left,
            right,
            replace(left, opposite),
            replace(right, opposite),
            replace(left, same),
            replace(right, same),
        ]
        values = torch.stack([read(branch, d) for branch in branches], 1)
        assert torch.isfinite(values).all()
        assert torch.equal(values[:, 1, 0].view(-1, 4), values[:, 1, 0].view(-1, 4)[:, :1].expand(-1, 4))
        if d == 0:
            assert torch.equal(values[:, 2::2], values[:, 3::2])
            assert torch.equal(values[opposite, 3], values[:, 5])
            assert torch.equal(values[same, 3], values[:, 7])
        result.append(values.cpu().tolist())
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["Qwen3-4B", "Qwen3-8B", LLAMA], required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = (ROOT / "data/models" if args.model == LLAMA else MODELS) / args.model
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    yn = [tok.encode(s, add_special_tokens=False) for s in ["YES", "NO"]]
    assert list(map(len, yn)) == [1, 1]
    yn = [x[0] for x in yn]
    groups = defaultdict(list)
    for r in blocks():
        m = prepare(tok, r)
        groups[tuple(map(len, m[0]))].append((r, m))
    print(args.model, "token IDs", yn, "layout counts", {k: len(v) for k, v in groups.items()})
    if args.check:
        return
    assert torch.cuda.mem_get_info()[0] > 38 * 1024**3
    OUT.mkdir(exist_ok=True, parents=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .eval()
        .cuda()
    )
    print(torch.cuda.get_device_name(), "loaded")
    path = OUT / (args.model + ".jsonl")
    tmp = path.with_suffix(".partial")
    with tmp.open("w") as f:
        for bucket in groups.values():
            for i in range(0, len(bucket), 4):
                subset = bucket[i : i + 4]
                rows = [item for _, m in subset for item in m]
                scores = run_batch(model, rows, yn)
                for idx in range(len(rows)):
                    r = subset[idx // 4][0]
                    record = dict(
                        **r,
                        index=idx % 4,
                        yes=idx % 4 < 2,
                        model=args.model,
                        token_lengths=list(map(len, rows[idx])),
                        arms={},
                    )
                    for d, values in zip(DISTANCES, scores):
                        record["arms"][d] = {
                            name: {
                                "score": s,
                                "mass": mass,
                                "top_id": int(top),
                                "hit": int(top == yn[int(not record["yes"])]),
                            }
                            for name, (s, mass, top) in zip(ARMS, values[idx])
                        }
                    f.write(json.dumps(record) + "\n")
                f.flush()
                print("finished through", subset[-1][0]["block"])
    tmp.replace(path)
    print("peak GB", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
