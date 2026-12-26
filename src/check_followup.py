"""Independent attention-mask check against physical cache slicing on toy models."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

import granularity as g
import selectivity as c


def reference(model, rows, i, kinds):
    # Positions 0:2 system, 2:4 task, 4:7 source, 7:10 B. A separate PAB supplies the donor.
    s, t, a, b, n, q = rows[i]
    stop = 10 + len(n)
    pos = list(range(stop)) + list(range(10)) + list(range(stop, stop + len(q) + 1))
    ids = []
    masks = []
    for kind in kinds:
        donor = i
        if kind == "patch_value":
            donor = i ^ 1
        if kind in ["patch_fixed", "patch_rebuilt"]:
            donor = i // 8 * 8 + ((i // 8 + 1) % 4 if i // 2 % 4 == i // 8 else i // 8) * 2 + i % 2
        donor_tokens = [v for part in rows[donor][:4] for v in part]
        for answer in (5, 6):
            ids.append(s + t + a + b + n + donor_tokens + q + [answer])
            m = torch.ones(len(pos), len(pos), dtype=torch.bool).tril()
            m[stop : stop + 10, :stop] = False
            m[stop + 10 :, stop : stop + 10] = False
            if kind != "full":
                m[stop + 10 :, 4:7] = False
            if kind not in ["full", "late"]:
                m[10:stop, 4:7] = False
            if kind == "strip":
                m[10:stop, 2:4] = False
                m[stop + 10 :, 2:4] = False
            if kind == "read_only":
                m[4:stop, 2:4] = False
            if kind == "recompute":
                m[7:10, 4:7] = False
            if donor != i:
                m[stop + 10 :, 7:10] = False
                m[stop + 10 :, stop + 7 : stop + 10] = True
                if kind == "patch_rebuilt":
                    m[10:stop, 7:10] = False
                    # Move donor before N in the actual sequence (absolute positions stay fixed).
                    m[10:stop, stop + 7 : stop + 10] = True
            masks.append(m)
    # Donor block must precede N for the rebuilt branch. Permute all branches together.
    ix = (
        list(range(10))
        + list(range(stop, stop + 10))
        + list(range(10, stop))
        + list(range(stop + 10, len(pos)))
    )
    m = torch.stack(masks)[:, None][:, :, ix, :][:, :, :, ix]
    assert not m.triu(1).any()
    mask = torch.zeros_like(m, dtype=torch.float32).masked_fill(~m, torch.finfo(torch.float32).min)
    z = model(
        input_ids=torch.tensor(ids)[:, ix],
        position_ids=torch.tensor([pos])[:, ix],
        attention_mask=mask,
        use_cache=False,
        logits_to_keep=2,
    ).logits.log_softmax(-1)
    v = z[::2, 0, 5] - z[1::2, 0, 6]
    return torch.stack([v + z[::2, 1, 7] - z[1::2, 1, 7], v], dim=1)


@torch.inference_mode()
def validate(cls, config):
    torch.manual_seed(42)
    model = cls(
        config(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attn_implementation="eager",
        )
    ).eval()
    block = next(c.tables())
    rows = []
    for r in block:
        a = 25 if r["base"] else 26 + r["target"]
        rows.append(
            (
                [1, 2],
                [10 + r["task"], 11],
                [31, a, 33],
                [34, 35, 36],
                [37, 38] * 32,
                [40 + r["target"], 41, 42],
            )
        )
    # The task token must be independent of the *future* question. Obtain the donor from the schedule.
    scores = torch.tensor(c.run(model, rows, block, ([5, 6], 7)))
    worst = 0
    for i in [0, 1, 2, 3, 13, 20, 31]:
        expected = reference(model, rows, i, c.ARMS)
        torch.testing.assert_close(scores[i], expected, rtol=1e-5, atol=1e-5)
        worst = max(worst, (scores[i] - expected).abs().max().item())
    z = g.batch(model, rows[:2], ([5, 6], 7))[0]
    expected = reference(model, rows, 0, g.ARMS)
    torch.testing.assert_close(torch.tensor(z), expected, rtol=1e-5, atol=1e-5)
    print(
        cls.__name__,
        "all 1B/1C arms OK, max error",
        max(worst, (torch.tensor(z) - expected).abs().max().item()),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    validate(Qwen3ForCausalLM, Qwen3Config)
    validate(LlamaForCausalLM, LlamaConfig)
