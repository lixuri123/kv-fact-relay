"""Paired, scene-stratified analysis. Never pool reruns as independent samples."""

import csv
import json
from collections import defaultdict

import numpy as np

from data import ARMS, GROUPS, ROOT

R = ROOT / "results"
models = ["Qwen3-4B", "Qwen3-8B"]
labels = ["显式数字", "英文数词", "隐式判断", "相关未用", "无关记录"]
files = [(m, t) for t in ["", "-spelled"] for m in models]
scenes = ["hotel", "order"]


def ci(x):
    x = np.asarray(x)
    if len(x) == 100:
        x = x.reshape(50, 2).mean(1)
    assert len(x) == 50
    rng = np.random.default_rng(2026)
    sample = np.hstack([rng.integers(i, i + 25, (10000, 25)) for i in (0, 25)])
    return [x.mean(), *np.percentile(x[sample].mean(1), [2.5, 97.5])]


def save(name, rows):
    with (R / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(r):
    return (r["pair"], r["target"], r["group"])


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fmt(v):
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def analyze():
    samples = rows(ROOT / "data/pilot.jsonl")
    lookup = {key(r): r for r in samples}
    assert len(lookup) == 500
    scores = []
    contrasts = []
    checks = []
    text = [
        "# Experiment 1 观测表",
        "",
        "每格为 100 条轨迹中贪心前三位全部命中的条数。主实验和阈值改写共用同一批样本。配对胜率是在原值与同侧干扰值之间按三位序列概率选择原值的比例，平局计一半。",
        "",
        "|模型|阈值|记录|完整|整段删除|重算|无关删除|仅删值|整段删除配对胜率|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    tests = []
    for model, suffix in files:
        fn = f"{model}-512{suffix}"
        name = "英文" if suffix else "数字"
        rr = rows(R / (fn + ".jsonl"))
        assert len(rr) == 500 and {key(r) for r in rr} == set(lookup)
        groups = defaultdict(list)
        for r in sorted(rr, key=key):
            assert r["foil"] == lookup[key(r)]["foil"] and list(r["arms"]) == ARMS
            groups[r["group"]].append(r)
        metrics = {}
        for g, label in zip(GROUPS, labels):
            group = groups[g]
            assert len(group) == 100
            for left, right in zip(group[::2], group[1::2]):
                assert left["pair"] == right["pair"] and left["target"] == right["foil"]
                if g in GROUPS[2:]:
                    assert left["spans"] == right["spans"]
                    assert lookup[key(left)]["b"] == lookup[key(right)]["b"]
                    a, b = [x["arms"]["recompute"] for x in [left, right]]
                    assert abs(a["margin"] + b["margin"]) < 0.001, (fn, g, left["pair"], a, b)
            totals = []
            for arm in ARMS:
                records = [r["arms"][arm] for r in group]
                acc = np.array([r["correct"] for r in records])
                margin = np.array([r["margin"] for r in records])
                win = (1 + np.sign(margin)) / 2
                head = np.array([r["top_ids"][0] == 20 for r in records])
                assert np.isfinite(margin).all()
                metrics[g, arm] = (acc, margin, win)
                totals.append(acc.sum())
                for scene in ["all"] + scenes:
                    ix = np.array([scene in ("all", r["scene"]) for r in group])
                    scores.append(
                        {
                            "model": model,
                            "limit": name,
                            "scene": scene,
                            "group": g,
                            "arm": arm,
                            "n": ix.sum(),
                            "correct": acc[ix].sum(),
                            "accuracy": acc[ix].mean(),
                            "mean_margin": margin[ix].mean(),
                            "paired_win": win[ix].mean(),
                            "starts_5": head[ix].mean(),
                        }
                    )
            text.append(
                "|"
                + "|".join(
                    map(
                        str,
                        [model, name, label] + totals + [f"{100 * metrics[g, 'delete'][2].mean():.1f}%"],
                    )
                )
                + "|"
            )

        def difference(g, k, metrics=metrics):
            return metrics[g, "delete"][k] - metrics[g, "recompute"][k]

        for k, title in enumerate(["精确命中率差", "原值与干扰值对数概率差的变化（nat）", "配对胜率差"]):
            d = {g: difference(g, k) for g in GROUPS}
            d["implicit-related"] = d["implicit"] - d["related"]
            d["implicit-unrelated"] = d["implicit"] - d["unrelated"]
            for comparison, x in d.items():
                avg, low, high = ci(x)
                contrasts.append(
                    {
                        "model": model,
                        "limit": name,
                        "metric": title,
                        "contrast": comparison,
                        "mean": avg,
                        "low": low,
                        "high": high,
                        "hotel": x[:50].mean(),
                        "order": x[50:].mean(),
                    }
                )
            tests.append(
                "|"
                + "|".join(
                    [model, name, title]
                    + [fmt(ci(d[g])) for g in ["implicit", "implicit-related", "implicit-unrelated"]]
                )
                + "|"
            )
        baseline = (
            all(metrics[g, a][0].mean() >= 0.9 for g in GROUPS[2:] for a in ["full", "random"])
            and metrics["explicit", "delete"][0].mean() >= 0.8
        )
        checks.append((fn, baseline, ci(difference("implicit", 0))[1] > 0))
        print(
            fn,
            "baseline",
            baseline,
            "implicit exact",
            ci(difference("implicit", 0)),
            "margin",
            ci(difference("implicit", 1)),
            "win",
            ci(difference("implicit", 2)),
        )
    text += [
        "",
        "## 成对比较",
        "",
        "每组先取整段删除减原位重算，再算组间差。括号为按场景、按反事实对重采样的 95% 区间。命中率与胜率以 0 到 1 的比例计。概率指标为探索性结果，未校正多重比较。",
        "",
        "|模型|阈值|指标|隐式组|隐式减相关|隐式减无关|",
        "|---|---|---|---|---|---|",
    ] + tests
    text += [
        "",
        "[逐场景指标](summary.csv) · [全部配对区间](contrasts.csv) · [原始输入](../data/pilot.jsonl)",
    ]
    for fn, control, passed in checks:
        text.append(
            f"\n- [{fn}]({fn}.jsonl)　基线对照{'通过' if control else '未通过'}，隐式组精确增益区间下界{'大于' if passed else '未超过'}零。"
        )
    save("summary.csv", scores)
    save("contrasts.csv", contrasts)
    (R / "tables.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    analyze()
