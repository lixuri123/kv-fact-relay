"""Aggregate paired 1B scores by block, not by response."""

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/granularity_1b"
MODELS = ["Qwen3-4B", "Qwen3-8B", "Meta-Llama-3.1-8B-Instruct"]
KINDS = ["original", "new_limit", "hundreds", "tens", "exact"]
names = ["原判断", "新阈值", "核对首位", "核对前两位", "核对原值"]
ARMS = ["full", "early", "late", "recompute"]


def boot(x):
    n = len(x)
    assert n in (32, 64)
    rng = np.random.default_rng(2026)
    ix = np.hstack([rng.integers(i, i + 32, (10000, 32)) for i in range(0, n, 32)])
    return np.r_[x.mean(), np.quantile(x[ix].mean(1), [0.025, 0.975])]


def ci(r, k):
    return f"{r[k]:+.2f} [{r[k + '_lo']:+.2f}, {r[k + '_hi']:+.2f}]"


def add(r, k, x):
    r[k], r[k + "_lo"], r[k + "_hi"] = boot(x)


def save(file, rows):
    with (OUT / file).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def calc(m, records, scene, col):
    rows = []
    effect = {}
    eligible = []
    for kind in KINDS:
        rr = [r for r in records if r["kind"] == kind and (scene == "all" or scene == r["scene"])]
        r = {
            "model": m,
            "scene": scene,
            "measure": ["sequence", "first"][col],
            "kind": kind,
            "n_pairs": len(rr),
        }
        y = np.array([v["yes"] for v in rr], dtype=int) * 2 - 1
        assert (y.sum(1) == 0).all()

        def margin(a, rr=rr, y=y):
            return np.array([v["scores"][a] for v in rr])[:, :, col] * y

        z0 = margin("recompute")
        assert np.all(z0.sum(1) == 0)
        for a in ARMS:
            z = margin(a)
            r[a + "_acc"] = (1 + np.sign(z)).mean() / 2
            r[a + "_win"] = (1 + np.sign(z.sum(1))).mean() / 2
            add(r, a + "_gain", (z - z0).mean(1))
            r[a + "_bits"] = 1 - np.logaddexp(0, -z).mean() / np.log(2)
            r[a + "_diff_bits"] = (np.logaddexp(0, -z0) - np.logaddexp(0, -z)).mean() / np.log(2)
        rows.append(r)
        effect[kind] = (margin("early") - z0).mean(1)
        if kind in ["original", "exact"]:
            eligible.append((margin("full") > 0).all(1))
    delta = effect["original"] - effect["exact"]
    subset = eligible[0] & eligible[1]
    contrast = {
        "model": m,
        "scene": scene,
        "measure": rows[0]["measure"],
        "matched_blocks": subset.sum(),
        "matched_gap": delta[subset].mean() if subset.any() else None,
    }
    add(contrast, "gap", delta)
    for r in [rows[0], rows[-1]]:
        contrast[r["kind"] + "_fraction"] = (
            r["early_gain"] / r["full_gain"] if r["full_gain"] > 0 else np.nan
        )
    return rows, contrast


def main():
    allr = []
    cont = []
    passed = []
    manifest = None
    for m in MODELS:
        records = sorted(
            [json.loads(x) for x in (OUT / (m + ".jsonl")).read_text().splitlines()],
            key=lambda r: (r["block"], r["kind"]),
        )
        assert len(records) == len({(r["block"], r["kind"]) for r in records}) == 320
        core = [{k: v for k, v in r.items() if k != "scores"} for r in records]
        if manifest is None:
            manifest = core
        assert core == manifest
        for col in [0, 1]:
            checks = []
            for scene in ["hotel", "order", "all"]:
                rs, c = calc(m, records, scene, col)
                allr += rs
                cont.append(c)
                if scene == "all":
                    checks.append(
                        rs[0]["early_gain_lo"] > 0
                        and c["gap_lo"] > 0
                        and c["original_fraction"] > c["exact_fraction"]
                    )
                else:
                    checks.append(
                        min(rs[0]["full_win"], rs[-1]["full_win"]) >= 0.90
                        and rs[0]["early_gain"] > 0
                        and c["gap"] > 0
                    )
            if col == 0 and all(checks):
                passed.append(m)
    save("summary.csv", allr)
    save("contrasts.csv", cont)
    proceed = "Qwen3-8B" in passed and len(passed) >= 2
    print("meet conditions", passed, "advance", proceed)
    (OUT / "gate.json").write_text(json.dumps({"models": passed, "advance": proceed}, indent=2) + "\n")
    text = [
        "# 1B　早期事实能支持多细的判断？",
        "",
        "达到推进条件，进入 1C。" if proceed else "未达到推进条件，暂停 1C。",
        "达到单模型条件的有 " + ("、".join(passed) or "无") + "。",
        "",
        "固定间隔 64 token。每项 64 对，共 128 次二选一。先删除 A 再追加中性段记为 Early，晚删记为 Late。表中胜率比较同一对里正例与负例的 YES 分数高低。重算对照均为 50%。答对率使用原始零阈值，未校正。主评分计入回合结束符。",
        "",
        "|模型|问题|Full 胜率|Early 胜率|Late 胜率|Early 答对率|Early 对重算增益（nat）及 95% 区间|评分增量（bit）|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in allr:
        if r["scene"] == "all" and r["measure"] == "sequence":
            text.append(
                f"|{r['model']}|{names[KINDS.index(r['kind'])]}|{r['full_win']:.1%}|{r['early_win']:.1%}|{r['late_win']:.1%}|{r['early_acc']:.1%}|{ci(r, 'early_gain')}|{r['early_diff_bits']:+.3f}|"
            )
    text += [
        "",
        "## 主对比与敏感性检查",
        "",
        "按场景及来源区组配对。保留比例为 Early 增益除以 Full 增益，不能当作信息保留百分比。最后一列在 Full 对两个问题的四条记录都正确的区组上重新估计差值。",
        "",
        "|模型|评分|原判断减精确辨认（nat）|原判断比例|精确辨认比例|匹配子集数|子集差值|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in cont:
        if c["scene"] == "all":
            text.append(
                f"|{c['model']}|{c['measure']}|{ci(c, 'gap')}|{c['original_fraction']:.2%}|{c['exact_fraction']:.2%}|{c['matched_blocks']}|{c['matched_gap']:.3f}|"
            )
    text += [
        "",
        "[逐场景和对数评分](summary.csv) · [配对差异](contrasts.csv) · [协议与限制](../../docs/next.md)",
        "",
        "候选先验为 1 bit。相对于重算的对数评分可能大于 1 bit 或为负，衡量预测改善，不是真实互信息。原判断跨阈值，精确辨认的候选仅差个位，数值距离与问题格式仍可解释一部分差距。问法改变与取值粒度没有完全解耦，不能据此证明精确信息被永久删除。",
    ]
    text[2:2] = ["![配对胜率](pairs.png)", ""]
    (OUT / "report.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
