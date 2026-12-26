"""Render the main results and the same paired histories with a spelled-out threshold."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from data import ARMS, GROUPS, ROOT

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
folder = ROOT / "results"
with (folder / "summary.csv").open() as f:
    data = {
        (r["model"], r["limit"], r["group"], r["arm"]): int(r["correct"])
        for r in csv.DictReader(f)
        if r["scene"] == "all"
    }

fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
fig.subplots_adjust(left=0.105, right=0.99, top=0.848, bottom=0.125, hspace=0.48, wspace=0.33)
cmap = LinearSegmentedColormap.from_list("rate", ["#f2f5f6", "#91d3ce", "#006162"])
for i, limit in enumerate(["数字", "英文"]):
    for j, m in enumerate(["Qwen3-4B", "Qwen3-8B"]):
        ax = axes[i, j]
        z = np.array([[data[m, limit, g, a] for a in ARMS] for g in GROUPS])
        ax.imshow(z, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(5), ["完整", "整段删除", "原位重算", "无关删除", "仅删数值"])
        ax.set_yticks(range(5), ["显式数字", "英文数词", "隐式判断", "相关未用", "无关记录"])
        ax.set_title(
            m + "    /    " + limit + "阈值",
            loc="left",
            fontweight="bold",
            fontsize=12,
            pad=9,
            color="#143748",
        )
        for (y, x), v in np.ndenumerate(z):
            ax.text(
                x, y, str(v), ha="center", va="center", fontsize=12, color="white" if v >= 70 else "#153c4a"
            )
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
fig.text(
    0.024,
    0.953,
    "Experiment 1    /    删去工具返回后，还能恢复原来的数值吗？",
    size=17,
    weight="bold",
    color="#143748",
)
fig.text(
    0.024,
    0.915,
    "每格为 100 条轨迹中正确恢复全部三位数字的条数。上排为原始实验，下排仅将用户阈值改为英文数词。",
    size=11,
    color="#405965",
)
fig.text(
    0.024,
    0.029,
    "整段删除保留已计算的助手记录。原位重算让该记录从未读取工具返回。两者均在追加问题前完成。",
    size=10,
    color="#405965",
)
fig.savefig(folder / "experiment1.png", dpi=155, facecolor="white")
