"""Plot matched 1A endpoints without pooling across models."""

import csv

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from transfer_report import OUT, models

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.4))
fig.subplots_adjust(left=0.063, right=0.98, bottom=0.23, top=0.73, wspace=0.33)
with (OUT / "transfer.csv").open() as f:
    data = [r for r in csv.DictReader(f) if r["scene"] == "both"]
titles = ["Early 二选一准确率（%）", "替换 B 后净翻转（百分点）", "替换 B 后净分数偏移（nat）"]
for ax, title, key, factor, ref in zip(
    axes, titles, ["early", "early_net", "net_score"], [100, 100, 1], [50, 0, 0]
):
    ax.axhline(ref, color="#8796a3", ls="--", lw=1)
    for i, (m, c, marker) in enumerate(zip(models, ["#5e7790", "#d58728", "#00756e"], ["o", "s", "D"])):
        group = [r for r in data if r["model"] == m]
        x = [j + 0.095 * (i - 1) for j in range(4)]
        y = [factor * float(r[key]) for r in group]
        ax.plot(x, y, color=c, marker=marker, ms=6, lw=1.8, label=m.replace("Meta-", ""))
        if key != "early":
            ax.vlines(
                x,
                [factor * float(r[key + "_lo"]) for r in group],
                [factor * float(r[key + "_hi"]) for r in group],
                color=c,
                lw=2,
            )
    ax.set_xticks(range(4), [0, 16, 64, 256])
    ax.set_xlabel("中性文本长度（token）")
    if key == "early":
        ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", size=12, pad=10)
fig.text(
    0.034,
    0.923,
    "Experiment 1A    /    删除工具记录后，B 还能影响模型判断吗？",
    fontsize=17,
    weight="bold",
    color="#16384a",
)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper left",
    bbox_to_anchor=(0.028, 0.89),
    frameon=False,
    ncol=3,
)
fig.text(
    0.033,
    0.07,
    "每个距离 200 条样本。先移除 A，再写入中性文本，最后仅替换 B。净效应扣除了同标签替换的影响。竖线为 95% 区组重采样区间。",
    size=10,
)
fig.savefig(OUT / "transfer.png", dpi=140)
