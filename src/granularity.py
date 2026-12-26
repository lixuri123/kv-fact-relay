"""1B. Independent paired probes, no calibration or threshold fitting."""

import argparse
import json
import random
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from data import MODELS, ROOT
from distance import LLAMA, NOTE, B

MODEL_NAMES = ["Qwen3-4B", "Qwen3-8B", LLAMA]
OUT = ROOT / "results/granularity_1b"
KINDS = ["original", "new_limit", "hundreds", "tens", "exact"]
ARMS = ["full", "early", "late", "recompute"]
N = 64


def cases():
    for scene in ("hotel", "order"):
        for j in range(32):
            rng = random.Random(f"1b-v1-{scene}-{j}")
            low = j % 2 == 0
            lim = rng.randrange(401, 700)
            h, k = rng.sample([1, 2, 3] if low else [7, 8, 9], 2)
            t, t2 = rng.sample(range(10), 2)
            u, u2 = rng.sample(range(10), 2)
            x = 100 * h + 10 * t + u
            cross = 100 * rng.choice([7, 8, 9] if low else [1, 2, 3]) + 10 * t + u
            same = x + 100 * (k - h)
            secondary = (x + same) // 2
            assert min(x, same) < secondary < max(x, same)
            if scene == "hotel":
                task = f"Check whether the nightly hotel price is strictly below {lim} yuan."
                name = "nightly price"
                field = "Nightly hotel price in yuan"
            else:
                task = f"Check whether the warehouse routing code for this order is strictly below {lim}."
                name = "routing code"
                field = "Warehouse routing code"
            for i, (kind, other) in enumerate(
                zip(KINDS, [cross, same, same, x + 10 * (t2 - t), x + u2 - u])
            ):
                if i < 2:
                    bound = [lim, secondary][i]
                    q = f"Is the {name} below " + ("the requested limit?" if i == 0 else f"{bound}?")
                    yes = x < bound
                    assert yes != (other < bound)
                else:
                    yes = (j // 2 + i) % 2 == 0
                    digit = str(x if yes else other)[: i - 1]
                    assert str(x)[: i - 1] != str(other)[: i - 1]
                    q = [
                        f"Is the first digit of the {name} {digit}?",
                        f"Are the first two digits of the {name} {digit}?",
                        f"Is the {name} exactly {digit}?",
                    ][i - 2]
                assert ((x < lim) == (other < lim)) == (i != 0)
                yield {
                    "scene": scene,
                    "block": f"{scene}-{j:02}",
                    "kind": kind,
                    "task": task,
                    "field": field,
                    "query": q + " Reply with only YES or NO.",
                    "values": [x, other],
                    "yes": [yes, not yes],
                    "limit": lim,
                }


def layout(tok, task, record, query):
    def ids(s):
        return tok.encode(s, add_special_tokens=False)

    hist = [
        {"role": "system", "content": "You are a helpful assistant. Use the supplied records accurately."},
        {"role": "user", "content": task},
        {"role": "tool", "content": record},
        {"role": "assistant", "content": B},
        {"role": "user", "content": query},
    ]
    text = tok.apply_chat_template(hist, enable_thinking=False, tokenize=False, add_generation_prompt=True)
    llama = text.startswith("<|begin_of_text|>")
    user = "<|start_header_id|>user" if llama else "<|im_start|>user"
    start = text.index(user)
    a = text.index("<|start_header_id|>ipython" if llama else user, start + 1)
    b = text.index("<|start_header_id|>assistant" if llama else "<|im_start|>assistant", a)
    q = text.index("<|eot_id|>" if llama else "<|im_end|>", b)
    pieces = list(map(ids, [text[:start], text[start:a], text[a:b], text[b:q], text[q:]]))
    assert [x for part in pieces for x in part] == ids(text)
    assert all(ids(text + s) == ids(text) + ids(s) for s in ["YES", "NO"])
    return (*pieces[:4], ids(NOTE * 6)[:N], pieces[4])


def init(name, check=False):
    path = (ROOT / "data/models" if name == LLAMA else MODELS) / name
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    candidates = [tok.encode(s, add_special_tokens=False) for s in ("YES", "NO")]
    assert all(len(s) == 1 for s in candidates)
    eot = "<|eot_id|>" if name == LLAMA else "<|im_end|>"
    end = tok.convert_tokens_to_ids(eot)
    assert all(
        tok.encode(s + eot, add_special_tokens=False) == v + [end]
        for v, s in zip(candidates, ["YES", "NO"])
    )
    model = None
    if not check:
        assert torch.cuda.mem_get_info()[0] > 36 * 1024**3
        model = (
            AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
            )
            .eval()
            .cuda()
        )
    return tok, model, ([v[0] for v in candidates], end)


def advance(model, x, pos, kv=None):
    return model.model(
        input_ids=x,
        position_ids=pos[None],
        use_cache=True,
        past_key_values=None if kv is None else DynamicCache.from_legacy_cache(kv),
    ).past_key_values.to_legacy_cache()


def without(kv, l, r):
    def cut(z):
        return torch.cat((z[:, :, :l], z[:, :, r:]), 2)

    return tuple((cut(k), cut(v)) for k, v in kv)


def read(model, kv, pos, q, candidates):
    yn, end = candidates
    ids = torch.tensor(yn, device=model.device).repeat(len(q))
    y = torch.cat([q.repeat_interleave(2, 0), ids[:, None]], dim=1)
    cache = DynamicCache.from_legacy_cache(
        tuple((k.repeat_interleave(2, 0), v.repeat_interleave(2, 0)) for k, v in kv)
    )
    z = (
        model(
            input_ids=y,
            position_ids=torch.arange(pos, pos + y.size(1), device=model.device)[None],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=2,
        )
        .logits.float()
        .log_softmax(-1)
    )
    tol = 0 if z.is_cuda else 2e-6
    torch.testing.assert_close(z[::2, 0][:, yn], z[1::2, 0][:, yn], atol=tol, rtol=0)
    start = z[torch.arange(len(y), device=model.device), 0, ids].view(-1, 2)
    whole = start + z[:, 1, end].view(-1, 2)
    # Positive values favour YES. Use all vocabulary probabilities for the terminator.
    return torch.stack([whole[:, 0] - whole[:, 1], start[:, 0] - start[:, 1]], 1)


def batch(model, inputs, candidates):
    x = [torch.tensor(z, device=model.device) for z in zip(*inputs)]
    s, t, a, b, n, q = x
    p = s.size(1) + t.size(1)
    end = p + a.size(1) + b.size(1)
    pos = torch.arange(end + N, device=model.device)
    pref = advance(model, torch.cat([s, t, a, b], 1), pos[:end])
    full = advance(model, n, pos[end:], pref)
    early = advance(model, n, pos[end:], without(pref, p, p + a.size(1)))
    rebuilt = advance(model, torch.cat([s, t, b, n], 1), torch.cat([pos[:p], pos[p + a.size(1) :]]))
    scores = torch.stack(
        [
            read(model, kv, len(pos), q, candidates)
            for kv in [full, early, without(full, p, p + a.size(1)), rebuilt]
        ],
        1,
    )
    assert torch.isfinite(scores).all()
    assert torch.equal(scores[::2, -1], scores[1::2, -1])
    return scores.cpu().tolist()


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", choices=MODEL_NAMES, required=True)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    tok, model, candidates = init(args.model, args.check)
    groups = defaultdict(list)
    for r in cases():
        pair = [layout(tok, r["task"], f"{r['field']}: {v}", r["query"]) for v in r["values"]]
        assert [i for i, (a, b) in enumerate(zip(*pair)) if a != b] == [2]
        sizes = tuple(map(len, pair[0]))
        assert sizes == tuple(map(len, pair[1])) and sizes[-2] == N
        groups[sizes].append((r, pair))
    print(
        args.model,
        "candidate IDs",
        candidates,
        "pairs",
        sum(map(len, groups.values())),
        "shapes",
        len(groups),
    )
    if args.check:
        return
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / (args.model + ".jsonl")
    tmp = dest.with_suffix(".partial")
    count = 0
    with tmp.open("w") as f:
        for bucket in groups.values():
            for i in range(0, len(bucket), 8):
                chunk = bucket[i : i + 8]
                z = batch(model, [x for _, pair in chunk for x in pair], candidates)
                for j, (r, _) in enumerate(chunk):
                    f.write(
                        json.dumps(
                            dict(
                                **r, scores={k: [z[2 * j][a], z[2 * j + 1][a]] for a, k in enumerate(ARMS)}
                            )
                        )
                        + "\n"
                    )
                f.flush()
                count += len(chunk)
            print(count, "/ 320")
    assert count == 320
    tmp.replace(dest)
    print("peak GB", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
