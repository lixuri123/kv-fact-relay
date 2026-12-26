"""CPU regression: compare K/V interventions with independent token-level attention graphs."""

import argparse

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from distance import ARMS, DISTANCES, run_batch


@torch.inference_mode()
def check(llama=False):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    config_cls, model_cls = (LlamaConfig, LlamaForCausalLM) if llama else (Qwen3Config, Qwen3ForCausalLM)
    cfg = config_cls(
        vocab_size=80,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        attn_implementation="eager",
    )
    model = model_cls(cfg).eval()
    yn = [5, 6]
    rows = [([1, 2], [7, v, 8], [9, 10, 11], [12, 13] * 128, [14, 15, 16, 17]) for v in range(20, 24)]
    out = run_batch(model, rows, yn)
    worst = 0.0
    for d, results in zip(DISTANCES, out):
        # Append a separate, position-aligned donor PAB to the graph before Q.
        p, a, b, n, q = rows[0]
        stop = 8 + d
        pos = list(range(stop)) + list(range(8)) + list(range(stop, stop + 4))
        x = []
        masks = []
        for arm in ARMS:
            donor = 2 if "patch" in arm else 1 if "sham" in arm else 0
            x.append(p + a + b + n[:d] + p + rows[donor][1] + b + q)
            mask = torch.ones(len(pos), len(pos), dtype=torch.bool).tril()
            mask[stop : stop + 8, :stop] = False
            mask[-4:, stop : stop + 8] = False
            if arm != "full":
                mask[-4:, 2:5] = False
            if "early" in arm or arm == "recompute":
                mask[8:stop, 2:5] = False
            if arm == "recompute":
                mask[5:8, 2:5] = False
            if donor:
                mask[-4:, 5:8] = False
                mask[-4:, stop + 5 : stop + 8] = True
            masks.append(mask)
        mask = torch.stack(masks)[:, None]
        attn = torch.zeros_like(mask, dtype=torch.float32).masked_fill_(
            ~mask, torch.finfo(torch.float32).min
        )
        z = model(
            input_ids=torch.tensor(x),
            position_ids=torch.tensor([pos]),
            attention_mask=attn,
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, 0, :]
        wanted = z[:, yn[0]] - z[:, yn[1]]
        actual = torch.tensor(results[0])[:, 0]
        worst = max(worst, (actual - wanted).abs().max().item())
        torch.testing.assert_close(actual, wanted, rtol=1e-5, atol=1e-5)
    print(model_cls.__name__, "random, CPU FP32, 4 distances x 8 arms, max absolute score error", worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama", action="store_true")
    check(parser.parse_args().llama)
