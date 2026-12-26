"""1C. Matched minus mismatched tasks, with bootstrap units at table level."""

import csv
import json
from pathlib import Path

import numpy as np

from analyze_1b import MODELS, add, ci

OUT = Path(__file__).resolve().parents[1] / "results/selectivity_1c"
ATTR = ["price", "location", "service", "comfort"]
ARMS = ["full", "early", "strip", "recompute", "read_only", "patch_fixed", "patch_rebuilt", "patch_value"]
MATCH = np.eye(4, dtype=bool)


def split(x):
    return x[:, MATCH].mean(axis=1), x[:, ~MATCH].mean(axis=1)


def interaction(x):
    on, off = split(x)
    return on - off


def load(m):
    rows = [json.loads(s) for s in (OUT / (m + ".jsonl")).read_text().splitlines()]
    assert len(rows) == 1024
    for j, r in enumerate(rows):
        assert (r["block"], r["target"], r["task"], r["yes"]) == (
            j // 32,
            j // 8 % 4,
            j // 2 % 4,
            j % 2 == 0,
        )
        assert (r["donor"] == r["target"]) == (r["task"] != r["target"])
        assert list(r["scores"]) == ARMS
    return rows


def summarize(m, rows, k):
    meta = {"model": m, "measure": ["sequence", "first"][k]}
    # block x queried field x initial task x label (YES first)
    margins = {
        a: np.array([r["scores"][a][k] for r in rows]).reshape(32, 4, 4, 2) * np.array([1, -1])
        for a in ARMS
    }
    assert (margins["recompute"].mean(-1) == 0).all()
    eff = {a: v.mean(-1) for a, v in margins.items()}
    results = []
    cells = []
    for a, z in eff.items():
        acc = (1 + np.sign(margins[a]).mean(-1)) / 2
        win = (1 + np.sign(z)) / 2
        on, off = split(z)
        row = {**meta, "arm": a, "on": on.mean(), "off": off.mean()}
        for metric, v in [("accuracy", acc), ("win", win)]:
            row[metric + "_on"], row[metric + "_off"] = [s.mean() for s in split(v)]
        add(row, "interaction", on - off)
        results.append(row)
        for t in range(4):
            for u in range(4):
                cells.append(
                    {
                        **meta,
                        "arm": a,
                        "task": ATTR[u],
                        "query": ATTR[t],
                        "gain": z[:, t, u].mean(),
                        "accuracy": acc[:, t, u].mean(),
                        "win": win[:, t, u].mean(),
                    }
                )
    contrast = {**meta}
    early = eff["early"]
    for a in ["early", "strip", "read_only", "full"]:
        add(contrast, a, interaction(eff[a]))
    add(contrast, "write", interaction(early - eff["read_only"]))
    for a in ["patch_fixed", "patch_rebuilt"]:
        on, off = split(eff[a] - early)
        add(contrast, a + "_in", off)
        add(contrast, a + "_out", -on)
    add(contrast, "value_effect", split(early - eff["patch_value"])[0])
    add(contrast, "value_interaction", interaction(early - eff["patch_value"]))
    # Same target under all four initial tasks: both members must be correct in Full.
    eligible = (margins["full"] > 0).all(axis=(2, 3))
    gap = early[:, MATCH] - early[:, ~MATCH].reshape(32, 4, 3).mean(2)
    contrast["matched_cells"] = eligible.sum()
    contrast["matched_gap"] = gap[eligible].mean() if eligible.any() else None
    # Additional descriptive subset: match one non-target task at a time.
    both = (margins["full"] > 0).all(-1)
    selected = both[:, MATCH][:, :, None] & both[:, ~MATCH].reshape(32, 4, 3)
    diffs = early[:, MATCH][:, :, None] - early[:, ~MATCH].reshape(32, 4, 3)
    contrast["pair_count"] = selected.sum()
    contrast["pair_gap"] = diffs[selected].mean() if selected.any() else None
    return results, cells, contrast


def save(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    results = []
    cells = []
    contrasts = []
    manifest = None
    for m in MODELS:
        rr = load(m)
        core = [{k: v for k, v in x.items() if k != "scores"} for x in rr]
        if manifest is None:
            manifest = core
        assert manifest == core
        for k in [0, 1]:
            summary, grid, c = summarize(m, rr, k)
            results.extend(summary)
            cells.extend(grid)
            contrasts.append(c)
    save("summary.csv", results)
    save("cells.csv", cells)
    save("contrasts.csv", contrasts)
    chosen = [r for r in contrasts if r["measure"] == "sequence"]
    text = [
        "# 1C　最初关注的属性会影响后续读取吗？",
        "",
        "[运行前设计](../../docs/next.md) · [各分支统计](summary.csv) · [交互及替换](contrasts.csv) · [四乘四矩阵](cells.csv)",
        "",
        "32 个独立表区组，每表四种关注任务、四种同模板追问和两个目标值。固定问题、其余事实和阈值，只让被问评分跨阈值。最终追问重新给出阈值。每模型 1,024 条历史，八个分支。三模型共用同一批样本。",
        "",
        "## 主要结果",
        "",
        "按初始任务与最终追问是否指向同一字段分组。配对胜率衡量真实 YES 样本的回答分数高于真实 NO 样本的比例，平局记半分。答案准确率使用原始零阈值。",
        "",
        "|模型|分支|匹配胜率|不匹配胜率|匹配准确率|不匹配准确率|匹配减不匹配增益及 95% 区间（nat）|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        if r["measure"] == "sequence" and r["arm"] in ["full", "early", "strip", "read_only"]:
            text.append(
                f"|{r['model']}|{r['arm']}|{r['win_on']:.1%}|{r['win_off']:.1%}|{r['accuracy_on']:.1%}|{r['accuracy_off']:.1%}|{ci(r, 'interaction')}|"
            )
    text += [
        "",
        "Full 为完整缓存。Early 写完助手记录 B 后删除工具 A。Strip 同时删除初始任务和 A。Read-only 在追问时才补回原任务，之前计算的状态看不到任务。重算对照各对得分一致。",
        "",
        "## 替换检验",
        "",
        "正值表示向初始关注属性预期方向变化。换入为非匹配任务接收匹配 B 的提升，换出为匹配任务失去匹配 B 的损失。替换只动 B，分别固定或重算其后的 64 个中性 token。最后一列保持任务不变，换入另一真实值的 B，检查匹配问题的正确方向分数下降幅度。",
        "",
        "|模型|Early 减 Read-only 交互|冻结换入|冻结换出|重算换入|重算换出|换事实值|",
        "|---|---|---|---|---|---|---|",
    ]
    for r in chosen:
        text.append(
            "|"
            + r["model"]
            + "|"
            + "|".join(
                ci(r, a)
                for a in [
                    "write",
                    "patch_fixed_in",
                    "patch_fixed_out",
                    "patch_rebuilt_in",
                    "patch_rebuilt_out",
                    "value_effect",
                ]
            )
            + "|"
        )
    text += [
        "",
        "## 难度与打分控制",
        "",
        "匹配子集只保留完整缓存下四种任务 × 两个真实值全部答对的表与属性组合。总数为 128。两个评分分别为带终止符的序列分数和 YES/NO 首 token 分数。",
        "",
        "|模型|评分|匹配子集|子集交互（nat）|所有样本交互（nat）|",
        "|---|---|---:|---:|---|",
    ]
    for r in contrasts:
        text.append(
            f"|{r['model']}|{r['measure']}|{r['matched_cells']}/128|{r['matched_gap']:.3f}|{ci(r, 'early')}|"
        )
    text += [
        "",
        "以独立事实表为单位重采样 10,000 次，各区间为逐项 95% 区间。模板与阈值关系固定，B 可能同时携带任务线索、数值特征及预先算好的二元关系。即使交互成立，也没有测量 KV 总信息量、自然生成或实际压缩收益。",
    ]
    text += [
        "",
        "## 补充难度匹配（看过部分数据后增加）",
        "",
        "完整缓存本身也偏向初始任务。再逐个比较匹配任务和一个非匹配任务，要求两种任务的正反事实都能在 Full 下答对。只作描述，不能消除按答题结果筛选导致的偏差。",
        "",
        "|模型|入选配对比较数|Early 匹配优势（nat）|",
        "|---|---:|---:|",
    ]
    for r in chosen:
        text.append(f"|{r['model']}|{r['pair_count']}/384|{r['pair_gap']:+.3f}|")
    text[2:2] = ["![配对胜率](matrix.png)", ""]
    (OUT / "report.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
