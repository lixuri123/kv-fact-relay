"""Post-hoc 1A diagnosis only. Never changes the raw decisions or 1A gates."""

import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[1] / "results" / "decision_1a"


def analyze(model):
    rows = [
        json.loads(line) for line in (OUT / f"{model}.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 200 and len({r["block"] for r in rows}) == 50
    for block in {r["block"] for r in rows}:
        assert Counter(r["yes"] for r in rows if r["block"] == block) == {
            True: 2,
            False: 2,
        }

    @lru_cache(None)
    def center(limit, scene, distance, ref):
        # Exclude ALL records with the held-out numeric limit, even in another block.
        return mean(
            r["arms"][distance][ref]["score"]
            for r in rows
            if r["limit"] != limit and (not scene or r["scene"] == scene)
        )

    def accuracy(distance, group, arm="early", mode="scene", ref_distance=None):
        values = []
        for r in rows:
            if group != "both" and group != r["scene"]:
                continue
            ref = "recompute" if arm == "recompute" else "early"
            threshold = (
                0
                if mode == "zero"
                else center(
                    r["limit"],
                    r["scene"] if mode == "scene" else None,
                    ref_distance or distance,
                    ref,
                )
            )
            delta = (r["arms"][distance][arm]["score"] - threshold) * (
                1 if r["yes"] else -1
            )
            values.append(1 if delta > 0 else 0 if delta < 0 else 0.5)
        return mean(values)

    for d in ("0", "16", "64", "256"):
        for group in ("both", "hotel", "order"):
            yield [
                model,
                group,
                d,
                accuracy(d, group, mode="zero"),
                accuracy(d, group, mode="global"),
                accuracy(d, group),
                accuracy(d, group, ref_distance="64"),
                accuracy(d, group, arm="recompute"),
                accuracy(d, group, arm="patch_early"),
                accuracy(d, group, arm="sham_early"),
            ]


if __name__ == "__main__":
    with (OUT / "offset_diagnostic.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "scene",
                "distance",
                "raw",
                "global_center",
                "scene_center",
                "scene_center_at_64",
                "recompute_centered",
                "opposite_original_label_acc",
                "same_original_label_acc",
            ]
        )
        for name in ("Qwen3-4B", "Qwen3-8B", "Meta-Llama-3.1-8B-Instruct"):
            writer.writerows(analyze(name))
