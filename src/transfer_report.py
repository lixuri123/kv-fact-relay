"""Compare the new 1A run with frozen Qwen outputs without pooling models."""

import csv
import re
from pathlib import Path

import numpy as np

from decision_report import OUT, estimate, load, summarize

LLAMA = "Meta-Llama-3.1-8B-Instruct"
models = ["Qwen3-4B", "Qwen3-8B", LLAMA]


def contrast(rows, scene, d):
    a = [r["arms"][str(d)] for r in rows if scene == "both" or r["scene"] == scene]
    n = len(a) // 4
    rng = np.random.default_rng(2026)
    draws = np.hstack([rng.integers(i, i + 25, (10000, 25)) for i in range(0, n, 25)])
    y = np.tile([1, 1, -1, -1], (n, 1))

    def scores(k):
        return np.array([r[k]["score"] for r in a]).reshape(n, 4)

    changes = y * (scores("early") - scores("patch_early"))
    control = y * (scores("early") - scores("sham_early"))
    value, lo, hi = estimate(changes - control, draws)
    return {
        "direction_count": int((changes > 0).sum()),
        "direction_rate": (changes > 0).mean(),
        "net_score": value,
        "net_score_lo": lo,
        "net_score_hi": hi,
    }


def verdict(rows):
    if any(r["full"] < 0.9 for r in rows):
        return "完整缓存基线未过，行为结论不确定"
    ok = all(
        min(r["early"], r["late"]) > 0.5
        and min(
            r[k + ("_lo" if r["scene"] == "both" else "")] for k in ["early_gain", "late_gain", "early_net"]
        )
        > 0
        for r in rows
        if r["d"] in (64, 256)
    )
    return "通过" if ok else "未通过"


def main():
    ref = load(models[0])
    summary = []
    flags = []
    for m in models:
        rows = load(m)
        assert all(
            x[k] == r[k]
            for x, r in zip(rows, ref)
            for k in ("block", "index", "scene", "field", "query", "task", "limit", "values", "yes")
        )
        group = [
            {**summarize(rows, s, d), **contrast(rows, s, d)}
            for s in ("both", "hotel", "order")
            for d in (0, 16, 64, 256)
        ]
        flags.append(f"- {m}　{verdict(group)}")
        summary.extend(group)
    with (OUT / "transfer.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    log = (Path(__file__).resolve().parents[1] / "logs/decision-1a-llama.log").read_text()
    checks = re.findall(r"changed B across labels (\d+) / (\d+)", log)
    assert sum(int(y) for _, y in checks) == 200
    changed = sum(int(x) for x, _ in checks)
    text = [
        "# 1A 跨模型复测",
        "",
        "[复测设计](../../docs/llama-1a.md) · [完整数据表](transfer.csv) · [Llama 样本](Meta-Llama-3.1-8B-Instruct.jsonl) · [缓存核对日志](../../logs/decision-1a-llama.log)",
        "",
        "![跨模型对照](transfer.png)",
        "",
        "## 行为判据",
        "",
        *flags,
        "",
        f"Llama 的 200 条轨迹均与两份 Qwen 逐条对齐。同一区组内，任务前缀 P 的 K/V 逐元素相同，B 文本和位置相同。跨阈值改变 A 时，有 {changed}/200 条的 B 缓存发生变化。跳过 A 重算 B 后，全部区组内的 B 缓存恢复一致。每区组四条轨迹，方向计数包含双向替换。",
        "",
        "## 主结果",
        "",
        "Full 保留全部缓存。Early 在 B 计算完就删除 A，Late 允许中性段读取 A 后再删除。重算从一开始就移除 A。以下均为 YES/NO 二选一准确率，平局计半分。最后两列分别是相反标签替换和同标签替换后，从正确变为错误的次数。",
        "",
        "|模型|间隔|Full|重算|Early|Late|Early 配对胜率|有效翻转 / 原正确|同侧误翻|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["scene"] == "both":
            text.append(
                f"|{r['model']}|{r['d']}|{r['full']:.2%}|{r['recompute']:.2%}|{r['early']:.2%}|{r['late']:.2%}|{r['early_win']:.2%}|{r['early_flips']}/{r['early_eligible']}|{r['early_sham_flips']}|"
            )
    text += [
        "",
        "## 只交换 B 后，答案分数如何变化？",
        "",
        "先删除 A，再追加中性段，最后固定该段、只交换 B。方向命中指异侧替换使分数向供体移动，包含尚未翻转的样本。净分数偏移为异侧减同侧的有向偏移，单位 nat。区间来自按 50 个区组分场景重采样 10,000 次。各行和模型共享样本，不能当成独立重复。",
        "",
        "|模型|间隔|方向命中|异侧偏移|同侧偏移|净分数偏移及 95% 区间|净翻转百分点及 95% 区间|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["scene"] == "both" and r["d"] >= 64:
            text.append(
                f"|{r['model']}|{r['d']}|{r['direction_count']}/200|{r['early_patch_score_shift']:+.2f}|{r['early_sham_score_shift']:+.2f}|{r['net_score']:+.2f} [{r['net_score_lo']:+.2f}, {r['net_score_hi']:+.2f}]|{100 * r['early_net']:+.2f} [{100 * r['early_net_lo']:+.2f}, {100 * r['early_net_hi']:+.2f}]|"
            )
    text += [
        "",
        "## Llama 按场景核对",
        "",
        "|场景|间隔|Early|Late|Early 全词表首位命中|YES/NO 平均概率之和|净分数偏移|净翻转率|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["scene"] != "both" and r["d"] >= 64 and r["model"] == LLAMA:
            text.append(
                f"|{r['scene']}|{r['d']}|{r['early']:.2%}|{r['late']:.2%}|{r['early_vocab_hit']:.2%}|{r['early_mass']:.2%}|{r['net_score']:+.2f}|{r['early_net']:.2%}|"
            )
    text += [
        "",
        "原实验的停止结论保留。衡量的是预写助手文本在两类合成比较题中的影响，不足以判定 B 存的是精确数字、比较关系还是答案倾向。",
    ]
    text += [
        "",
        "## 为什么配对胜率高而直接回答接近随机？",
        "",
        "同一场景、同一阈值下，真实 YES 样本的分数只需高于配对 NO 样本就能在排序中获胜。实际选择 YES 则要求分数大于零。以下列出 Llama 先删 A 后的 YES 减 NO 平均 logit，两组均值在零的同一侧。",
        "",
        "|场景|间隔|真 YES 平均分|真 NO 平均分|分数低于零的条数|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["scene"] != "both" and r["d"] >= 64 and r["model"] == LLAMA:
            text.append(
                f"|{r['scene']}|{r['d']}|{r['early_pos_mean']:+.3f}|{r['early_neg_mean']:+.3f}|{r['early_no_count']}/100|"
            )
    text += [
        "",
        "跨阈值替换与同侧替换相比，B 对判断分数有方向性影响。三种模型在 64、256 的净分数偏移区间都高于零。这个补充指标说明早期工具值可经 B 的缓存影响后续读出。Llama 两个距离的有效答案翻转均为零，尚不能说这条路径能独立支撑正确行动。两个场景和两种问法绑定，无法据此分离任务和措辞的影响。",
    ]
    (OUT / "transfer.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
