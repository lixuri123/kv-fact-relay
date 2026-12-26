"""Visual summary of matched pairs. State row/column orientation and fixed colour scales."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from analyze_1b import KINDS, MODELS

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
root = Path(__file__).resolve().parents[1] / "results"
attrs = ["price", "location", "service", "comfort"]
fields = ["价格", "位置", "服务", "舒适"]
short = ["Qwen3-4B", "Qwen3-8B", "Llama-3.1-8B"]


def load(p):
    with (root / p).open() as f:
        return list(csv.DictReader(f))


rows = load("granularity_1b/summary.csv")
fig, ax = plt.subplots(figsize=(10, 4.9))
fig.subplots_adjust(left=0.09, right=0.97, bottom=0.27, top=0.76)
fig.text(
    0.045,
    0.9,
    "1B    /    删去原始工具记录后，哪一种判断仍有区分度？",
    fontsize=16,
    weight="bold",
    color="#15374a",
)
fig.text(0.045, 0.82, "真 YES 样本得分超过配对 NO 样本的比例（%）。平局计半分。", size=11)
for i, m in enumerate(MODELS):
    vals = [
        100
        * next(
            float(r["early_win"])
            for r in rows
            if r["measure"] == "sequence" and r["model"] == m and r["scene"] == "all" and r["kind"] == k
        )
        for k in KINDS
    ]
    bars = ax.bar(
        np.arange(5) + (i - 1) * 0.25,
        vals,
        0.23,
        label=short[i],
        color=["#728fa6", "#036863", "#ce7833"][i],
    )
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
ax.axhline(50, color="#283947", ls="--", lw=1)
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(0, 113)
ax.set_xticks(np.arange(5), ["原判断", "新阈值", "核对首位", "核对前两位", "确认原值"])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, ncol=3)
fig.text(
    0.045,
    0.03,
    "每项 64 对，间隔 64 token。Llama 在新阈值题的完整缓存胜率只有 45.3%，该项不能用于归因。",
    size=10,
    color="#375367",
)
fig.savefig(root / "granularity_1b/pairs.png", dpi=145)
plt.close(fig)
cells = load("selectivity_1c/cells.csv")
fig, axes = plt.subplots(2, 3, figsize=(12.7, 8.2))
fig.subplots_adjust(left=0.102, right=0.98, top=0.826, bottom=0.135, wspace=0.23, hspace=0.42)
cmap = LinearSegmentedColormap.from_list("scores", ["#ba5925", "#f2f5f6", "#006562"])
fig.text(
    0.035,
    0.94,
    "1C    /    同一张评分表，最初被要求检查哪一项，后来就更容易区分哪一项吗？",
    size=16,
    weight="bold",
    color="#15374a",
)
fig.text(
    0.035,
    0.886,
    "横轴为最终追问，纵轴为最初任务。格内为配对胜率（%），50 为同分或随机排序的参考水平。",
    size=11,
    color="#375367",
)
for row, arm in enumerate(["full", "early"]):
    for col, m in enumerate(MODELS):
        ax = axes[row, col]
        z = np.array(
            [
                [
                    100
                    * next(
                        float(x["win"])
                        for x in cells
                        if x["task"] == t
                        and x["query"] == q
                        and x["arm"] == arm
                        and x["model"] == m
                        and x["measure"] == "sequence"
                    )
                    for q in attrs
                ]
                for t in attrs
            ]
        )
        ax.imshow(z, aspect="auto", vmin=0, vmax=100, cmap=cmap)
        for (y, x), v in np.ndenumerate(z):
            ax.text(
                x,
                y,
                f"{v:.1f}",
                ha="center",
                va="center",
                color="white" if abs(v - 50) > 29 else "#112f3d",
                size=12,
            )
        ax.set_xticks(range(4), fields)
        ax.set_yticks(range(4), fields)
        ax.tick_params(length=0, pad=6)
        ax.set_title(
            short[col] + "   /   " + ["完整缓存", "写入 B 后删除 A"][row], loc="left", pad=10, size=11.5
        )
        for sp in ax.spines.values():
            sp.set_visible(False)
fig.text(
    0.034,
    0.04,
    "每格 32 对样本。完整缓存下也存在对角线优势，应结合任务句移除、跨任务替换和难度匹配子集解读。",
    size=10,
    color="#375367",
)
fig.savefig(root / "selectivity_1c/matrix.png", dpi=145)
