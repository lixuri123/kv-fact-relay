"""Experiment 1. Parallel, causally isolated KV readouts with original RoPE indices."""

import argparse
import json
import time
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from data import ARMS, MODELS, ROOT, encode


def packed(e):
    x, a, b, q, v, r = (e[k] for k in ["x", "a", "b", "q", "v", "rand"])
    n = len(x)
    # One prefill for the original prefix, one rebuilt assistant turn, then five isolated
    # question branches. Only the final two tokens of each candidate are extra readouts.
    pos = list(range(q)) + list(range(b, q))
    select = []
    for i in range(5):
        z = len(pos) + n - q - 1
        select.append([z, z + 1, z + 2, z + 3, z + 4])
        pos.extend(list(range(q, n)) + [n, n + 1] * 2)
    p = torch.tensor(pos)
    mask = torch.zeros(len(pos), len(pos), dtype=torch.bool)
    mask[:q, :q] = True
    end = 2 * q - b
    mask[q:end, :a] = True
    mask[q:end, q:end] = True
    tokens = x[:q] + x[b:q]
    for arm, idx in zip(ARMS, select):
        start = len(tokens)
        tokens += x[q:] + e["val"][:2] + e["foil"][:2]
        stop = len(tokens)
        block = mask[start:stop]
        block[:, :q] = True
        if arm in ["delete", "recompute"]:
            block[:, a:b] = False
        if arm == "recompute":
            block[:, b:q] = False
            block[:, q:end] = True
        if arm == "random":
            block[:, r : r + b - a] = False
        if arm == "value":
            block[:, v : v + 3] = False
        block[:, start:stop] = True
        mask[stop - 2 : stop, stop - 4 : stop - 2] = False
    mask.tril_()
    assert len(tokens) == len(p) and mask.any(1).all()
    return torch.tensor(tokens), p, mask, torch.tensor(select)


def batch(records):
    data = [packed(r) for r in records]
    L = max(len(x[0]) for x in data)
    X = torch.zeros(len(data), L, dtype=torch.long)
    P = torch.zeros_like(X)
    M = torch.zeros(len(data), 1, L, L, dtype=torch.bool)
    for i, (x, p, m, _) in enumerate(data):
        X[i, : len(x)] = x
        P[i, : len(x)] = p
        M[i, 0, : len(x), : len(x)] = m
        M[i, 0, len(x) :, 0] = True
    attn = torch.zeros(M.shape, dtype=model.dtype, device="cuda").masked_fill_(
        ~M.cuda(), torch.finfo(model.dtype).min
    )
    sel = torch.stack([x[3] for x in data]).cuda()
    z = model.model(
        input_ids=X.cuda(), position_ids=P.cuda(), attention_mask=attn, use_cache=False
    ).last_hidden_state
    return model.lm_head(z[torch.arange(len(data), device="cuda")[:, None, None], sel]).float()


def score(logits, e):
    ans = logits.argmax(-1).tolist()
    s = logits.log_softmax(-1)
    gold = s[[0, 1, 2], e["val"]].tolist()
    alt = s[[0, 3, 4], e["foil"]].tolist()
    return {
        "correct": int(ans[:3] == e["val"]),
        "lp": sum(gold),
        "foil_lp": sum(alt),
        "margin": sum(gold) - sum(alt),
        "top_ids": ans[:3],
        "per_token": gold,
    }


def check_physical(e, logits):
    # Independent reference path with physically sliced DynamicCache and no custom mask.
    x = torch.tensor([e["x"] + e["val"][:2]], device="cuda")
    a, b, q, v, r = (e[k] for k in ["a", "b", "q", "v", "rand"])
    for i, arm in enumerate(ARMS):
        pre = list(range(q))
        remove = []
        if arm == "recompute":
            pre = pre[:a] + pre[b:]
        if arm == "delete":
            remove = range(a, b)
        if arm == "random":
            remove = range(r, r + b - a)
        if arm == "value":
            remove = range(v, v + 3)
        cache = model.model(
            input_ids=x[:, pre], position_ids=torch.tensor([pre], device="cuda"), use_cache=True
        ).past_key_values
        if remove:
            keep = [k for k in pre if k not in remove]
            cache = DynamicCache.from_legacy_cache(
                tuple((k[:, :, keep, :], w[:, :, keep, :]) for k, w in cache.to_legacy_cache())
            )
        diffs = []
        for branch, cols in [("val", [0, 1, 2]), ("foil", [0, 3, 4])]:
            y = x[:, q:].clone()
            y[0, -2:] = torch.tensor(e[branch][:2], device="cuda")
            c = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
            ref = (
                model(
                    input_ids=y,
                    past_key_values=c,
                    position_ids=torch.arange(q, x.shape[1], device="cuda")[None],
                    use_cache=True,
                    logits_to_keep=3,
                )
                .logits[0]
                .float()
            )
            other = logits[i, cols]
            diff = (ref.log_softmax(-1) - other.log_softmax(-1))[[0, 1, 2], e[branch]].abs().max().item()
            diffs.append(diff)
            assert diff < 0.02, (arm, branch, diff)
            if branch == "val":
                correct = ref.argmax(-1).tolist() == e[branch]
                assert correct == (other.argmax(-1).tolist() == e[branch])
        print("physical reference", arm, "max token logp deltas", diffs, flush=True)


def physical(rows):
    """Slice each layer's cache physically. Keep absolute positions and never expose future tokens."""
    batch_size = len(rows)
    q = rows[0]["q"]
    n = len(rows[0]["x"])
    X = torch.tensor([e["x"] for e in rows], device="cuda")

    def prefill(ix):
        return model.model(
            input_ids=X.gather(1, ix), position_ids=ix, use_cache=True
        ).past_key_values.to_legacy_cache()

    def inds(arm, e):
        a, b, v, r = (e[k] for k in ["a", "b", "v", "rand"])
        cut = {
            "full": (q, q),
            "delete": (a, b),
            "recompute": (a, b),
            "random": (r, r + b - a),
            "value": (v, v + 3),
        }[arm]
        return list(range(cut[0])) + list(range(cut[1], q))

    orig = prefill(torch.arange(q, device="cuda")[None].expand(batch_size, -1))
    suffix = torch.tensor([e[k][:2] for e in rows for k in ["val", "foil"]], device="cuda")
    y = torch.cat((X[:, q:].repeat_interleave(2, 0), suffix), 1)
    answers = []
    for arm in ARMS:
        keep = torch.tensor([inds(arm, e) for e in rows], device="cuda")
        if arm == "recompute":
            kv = prefill(keep)
        elif arm == "full":
            kv = orig
        else:

            def pick(z, keep=keep):
                return z.gather(2, keep[:, None, :, None].expand(-1, z.size(1), -1, z.size(3)))

            kv = tuple((pick(k), pick(v)) for k, v in orig)
        cache = DynamicCache.from_legacy_cache(
            tuple((k.repeat_interleave(2, 0), v.repeat_interleave(2, 0)) for k, v in kv)
        )
        out = model(
            input_ids=y,
            position_ids=torch.arange(q, n + 2, device="cuda")[None],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=3,
        )
        z = out.logits.float()
        assert torch.equal(z[::2, 0].argmax(-1), z[1::2, 0].argmax(-1))
        answers.append(torch.cat((z[::2], z[1::2, 1:]), dim=1))
        del cache, kv, out, z
    return torch.stack(answers, dim=1)


@torch.inference_mode()
def main():
    global model
    cfg = argparse.ArgumentParser()
    cfg.add_argument("--model", default="Qwen3-4B", choices=["Qwen3-4B", "Qwen3-8B"])
    cfg.add_argument("--batch", type=int, default=12)
    cfg.add_argument("--length", type=int, default=512)
    cfg.add_argument("--resume", action="store_true")
    cfg.add_argument("--spell-limit", action="store_true")
    args = cfg.parse_args()
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(MODELS / args.model, local_files_only=True)
    rows = [json.loads(s) for s in (ROOT / "data/pilot.jsonl").read_text().splitlines()]
    suffix = "-spelled" if args.spell_limit else ""
    if args.spell_limit:
        for row in rows:
            assert "550" in row["user"]
            row["user"] = row["user"].replace("550", "five hundred and fifty")
    reps = [encode(tok, r, args.length) for r in rows]
    path = ROOT / f"results/{args.model}-{args.length}{suffix}.jsonl"
    assert len(rows) == 500
    done = set()
    if args.resume and path.exists():
        for line in path.read_text().splitlines():
            s = json.loads(line)
            done.add((s["pair"], s["target"], s["group"]))
    assert torch.cuda.mem_get_info()[0] > 44 * 1024**3
    print(args, torch.cuda.get_device_name(), len(done), "done")
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODELS / args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .eval()
        .cuda()
    )
    print("loaded")
    # In low precision, different GEMM shapes can affect logits. Test mask equivalence in FP32.
    torch.backends.cuda.matmul.allow_tf32 = False
    model.float()
    check_physical(reps[2], batch(reps[:3])[2])
    model.bfloat16()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("validated. main scoring physically slices K/V in BF16")
    start = time.monotonic()
    with path.open("a" if args.resume else "w") as f:
        queue = [i for i, r in enumerate(rows) if (r["pair"], r["target"], r["group"]) not in done]
        buckets = defaultdict(list)
        for i in queue:
            e = reps[i]
            buckets[e["q"], e["b"] - e["a"]].append(i)
        batches = [
            bucket[s : s + args.batch]
            for bucket in buckets.values()
            for s in range(0, len(bucket), args.batch)
        ]
        j = 0
        for ix in batches:
            z = physical([reps[i] for i in ix])
            for idx, logits in zip(ix, z):
                e = reps[idx]
                out = {k: rows[idx][k] for k in ("pair", "target", "foil", "scene", "group")}
                out["spans"] = {k: e[k] for k in ("a", "b", "q", "v", "rand")}
                out["arms"] = {k: score(v, e) for k, v in zip(ARMS, logits)}
                f.write(json.dumps(out) + "\n")
            f.flush()
            del z, logits
            j += len(ix)
            print(
                j,
                "/",
                len(queue),
                "elapsed",
                round(time.monotonic() - start, 2),
                "peak GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
            )


if __name__ == "__main__":
    main()
