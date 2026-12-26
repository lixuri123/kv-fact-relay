"""1C task x attribute factorial. One batch is a complete table block."""

import argparse
import json
import random

import torch

from granularity import MODEL_NAMES, ROOT, N, advance, init, layout, read, without

ATTR = ["price", "location", "service", "comfort"]
OUT = ROOT / "results/selectivity_1c"
ARMS = ["full", "early", "strip", "recompute", "read_only", "patch_fixed", "patch_rebuilt", "patch_value"]


def tables():
    for j in range(32):
        rng = random.Random(f"1c-v1-{j}")
        limit = rng.randrange(401, 700)
        lows = rng.sample(range(100, 400), 4)
        highs = rng.sample(range(701, 1000), 4)
        order = ATTR[j % 4 :] + ATTR[: j % 4]
        shift = (j // 4) % 4
        values = [[lows[(i + shift) % 4], highs[(i + shift) % 4]] for i in range(4)]
        # Two repetitions of all 16 possible high/low vectors, with balanced rotations.
        pattern = (j % 16) ^ (15 if j >= 16 else 0)
        base = [v[(pattern >> i) & 1] for i, v in enumerate(values)]
        block = []
        for target in range(4):
            query = f"Is the {ATTR[target]} score below {limit}? Reply with only YES or NO."
            for task in range(4):
                t = f"Check whether the {ATTR[task]} score is strictly below {limit}."
                donor = target if task != target else (target + 1 + (j % 3)) % 4
                for k in range(2):
                    facts = base.copy()
                    facts[target] = values[target][k]
                    record = "\n".join(f"{field} score: {facts[ATTR.index(field)]}" for field in order)
                    block.append(
                        {
                            "block": j,
                            "task": task,
                            "target": target,
                            "donor": donor,
                            "yes": k == 0,
                            "limit": limit,
                            "record": record,
                            "instruction": t,
                            "query": query,
                            "base": facts == base,
                        }
                    )
        yield block


def splice(source, donor, i, j, perm):
    def merge(x, y):
        return torch.cat((x[:, :, :i], y[perm, :, i:j], x[:, :, j:]), 2)

    return tuple((merge(a, c), merge(b, d)) for (a, b), (c, d) in zip(source, donor))


def encode(tok, block):
    rows = [layout(tok, r["instruction"], r["record"], r["query"]) for r in block]
    assert len({tuple(map(len, r)) for r in rows}) == 1
    for i, row in enumerate(rows):
        assert [k for k, (x, y) in enumerate(zip(row, rows[i ^ 1])) if x != y] == [2]
        d = block[i]
        ix = d["target"] * 8 + d["donor"] * 2 + i % 2
        assert [k for k, (x, y) in enumerate(zip(row, rows[ix])) if x != y] == [1]
    return rows


def run(model, rows, block, yn):
    dev = model.device
    S, T, A, B, neutral, Q = (torch.tensor(part, device=dev) for part in zip(*rows))
    s, t, a, b, n, _ = map(len, rows[0])
    p = s + t
    end = p + a + b
    pos = torch.arange(end + n, device=dev)
    idx = torch.arange(len(rows), device=dev)
    donor = torch.tensor(
        [r["target"] * 8 + r["donor"] * 2 + i % 2 for i, r in enumerate(block)], device=dev
    )

    def forward(kv):
        return advance(model, neutral, pos[end:], kv)

    def answer(kv):
        return read(model, kv, end + n, Q, yn)

    orig = advance(model, torch.cat([S, T, A, B], 1), pos[:end])
    result = [answer(forward(orig))]
    prefix = without(orig, p, p + a)
    early = forward(prefix)
    result.append(answer(early))
    result.append(answer(forward(without(orig, s, p + a))))
    rec = advance(model, torch.cat([S, T, B, neutral], 1), torch.cat((pos[:p], pos[p + a :])))
    result.append(answer(rec))
    del rec
    no_t = advance(model, torch.cat([S, A, B], 1), torch.cat([pos[:s], pos[p:end]]))
    blank = forward(without(no_t, s, s + a))

    def insert(z, w):
        return torch.cat((z[:, :, :s], w[:, :, s:p], z[:, :, s:]), 2)

    ro = tuple((insert(x, l), insert(y, h)) for (x, y), (l, h) in zip(blank, orig))
    result.append(answer(ro))
    del blank, ro, no_t
    result.append(answer(splice(early, early, p, p + b, donor)))
    result.append(answer(forward(splice(prefix, prefix, p, p + b, donor))))
    result.append(answer(splice(early, early, p, p + b, idx ^ 1)))
    # Four identical histories per task with distinct future questions. B must be identical.
    repeats = torch.tensor(
        [i for task in range(4) for i, r in enumerate(block) if r["base"] and r["task"] == task], device=dev
    )
    assert repeats.numel() == 16
    same = True
    for pair in prefix:
        for z in pair:
            z = z[repeats, :, p : p + b]
            same = same & (z == z[::4].repeat_interleave(4, 0)).all()
    assert same
    scores = torch.stack(result, 1)
    assert torch.equal(scores[::2, 3], scores[1::2, 3])
    assert torch.isfinite(scores).all()
    return scores.cpu().tolist()


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", choices=MODEL_NAMES, required=True)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    assert json.loads((ROOT / "results/granularity_1b/gate.json").read_text())["advance"]
    tok, model, yn = init(args.model, args.check)
    assert N == 64
    if args.check:
        for block in tables():
            encode(tok, block)
        print("checked all inputs")
        return
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / (args.model + ".jsonl")
    tmp = dest.with_suffix(".partial")
    with tmp.open("w") as f:
        for block in tables():
            scores = run(model, encode(tok, block), block, yn)
            for r, z in zip(block, scores):
                f.write(json.dumps(dict(**r, scores=dict(zip(ARMS, z)))) + "\n")
            f.flush()
            print(block[0]["block"] + 1, "/32", torch.cuda.max_memory_allocated() / 1e9)
    tmp.replace(dest)


if __name__ == "__main__":
    main()
