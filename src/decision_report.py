"""Stratified block bootstrap; no sample filtering or evaluation on chosen distances."""

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/decision_1a"


def estimate(x, draws):
    z = x.reshape(len(x), -1).mean(axis=1)
    return [z.mean(), *np.quantile(z[draws].mean(axis=1), [0.025, 0.975])]


def fmt(m):
    return f"{m[0]:+.2f} [{m[1]:+.2f}, {m[2]:+.2f}]"


def load(model):
    rr = sorted(
        [json.loads(s) for s in (OUT / (model + ".jsonl")).read_text().splitlines()],
        key=lambda r: (r["block"], r["index"]),
    )
    assert len(rr) == 200
    assert len({r["block"] for r in rr}) == 50
    for i in range(0, 200, 4):
        grp = rr[i : i + 4]
        assert len({r["block"] for r in grp}) == 1
        assert [r["index"] for r in grp] == [0, 1, 2, 3]
        assert [r["yes"] for r in grp] == [True, True, False, False]
        assert all(r["model"] == model and r["scene"] == ("hotel" if i < 100 else "order") for r in grp)
        assert all(r["arms"]["0"]["early"] == r["arms"]["0"]["late"] for r in grp)
    return rr


def summarize(rr, scene, d):
    a = [r["arms"][str(d)] for r in rr if scene == "both" or r["scene"] == scene]
    n = len(a) // 4
    rng = np.random.default_rng(2026)
    draws = np.hstack([rng.integers(i, i + 25, (10000, 25)) for i in range(0, n, 25)])
    y = np.tile([1, 1, -1, -1], (n, 1))

    def get(key, k="score"):
        return np.array([r[key][k] for r in a]).reshape(n, 4)

    def correct(z):
        return (1 + np.sign(z * y)) / 2

    rec = get("recompute")
    assert np.all(rec == rec[:, :1])
    out = {
        "model": rr[0]["model"],
        "scene": scene,
        "d": d,
        "histories": len(a),
        "full": correct(get("full")).mean(),
        "recompute": correct(rec).mean(),
    }
    for arm in ["early", "late"]:
        score = get(arm)
        out[arm] = correct(score).mean()
        out[arm + "_no_count"] = int((score < 0).sum())
        out[arm + "_pos_mean"] = score[y > 0].mean()
        out[arm + "_neg_mean"] = score[y < 0].mean()
        out[arm + "_patch_score_shift"] = float((y * (score - get("patch_" + arm))).mean())
        out[arm + "_sham_score_shift"] = float((y * (score - get("sham_" + arm))).mean())
        out[arm + "_win"] = ((1 + np.sign(score[:, :2] - score[:, 2:])) / 2).mean()
        gain = estimate(y * (score - rec), draws)
        before = score * y > 0
        flips = []
        for kind in ("patch", "sham"):
            flip = before & (get(kind + "_" + arm) * y < 0)
            flips.append(flip)
            out[arm + "_" + kind] = flip.mean()
        out[arm + "_eligible"] = before.sum()
        out[arm + "_flips"] = flips[0].sum()
        out[arm + "_sham_flips"] = flips[1].sum()
        delta = estimate(flips[0].astype(float) - flips[1].astype(float), draws)
        for j, tag in enumerate(["", "_lo", "_hi"]):
            out[arm + "_gain" + tag] = gain[j]
            out[arm + "_net" + tag] = delta[j]
    for arm in a[0]:
        out[arm + "_vocab_hit"] = get(arm, "hit").mean()
        out[arm + "_mass"] = get(arm, "mass").mean()
    return out


def main():
    summary = []
    for model in ["Qwen3-4B", "Qwen3-8B"]:
        rr = load(model)
        for scene in ["both", "hotel", "order"]:
            for d in [0, 16, 64, 256]:
                summary.append(summarize(rr, scene, d))
    with (OUT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    base = all(r["full"] >= 0.9 for r in summary)
    both = [r for r in summary if r["scene"] == "both"]
    passed = all(
        r["early"] > 0.5
        and r["late"] > 0.5
        and min(
            r[k + ("_lo" if r["scene"] == "both" else "")] for k in ["early_gain", "late_gain", "early_net"]
        )
        > 0
        for r in summary
        if r["d"] in [64, 256]
    )
    status = (
        "基线未通过，本轮无法判定，停止。"
        if not base
        else "1A 通过，有资格进入 1B。"
        if passed
        else "基线通过，持久保留联合条件未通过。停止在 1A，不进入 1B 或 1C。"
    )
    doc = [
        "# 1A　判断信息在间隔后还能被利用吗？",
        "",
        status,
        "",
        "每模型 50 个独立区组，每组四个值，阈值两侧各两个。两个模型共享相同数据。每个距离 200 条记录，各自比较 YES 和 NO，平局计半分。用后续新问题读出，未用删除前的预测。",
        "",
        "Early 在 B 后、追加中性文本 N 前移除 A。Late 在 N 后移除 A。重算从开始就不让 B 和 N 读取 A。下表的配对胜率衡量同组 YES 样本的分数能否超过对应 NO 样本，与直接答对率分别报告。",
        "",
        "|模型|额外 token|完整|重算|Early|Late|Early 配对胜率|Late 配对胜率|Early 全词表首位命中|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in both:
        doc.append(
            f"|{r['model']}|{r['d']}|"
            + "|".join(
                f"{r[k]:.2%}"
                for k in ["full", "recompute", "early", "late", "early_win", "late_win", "early_vocab_hit"]
            )
            + "|"
        )
    doc += [
        "",
        "## 配对增益及 B 替换",
        "",
        "增益为有符号 YES/NO 对数概率差减去重算对照，单位 nat。有效翻转只统计原先判断正确且换入异侧 B 后变为相反标签的样本。同侧误翻用相同的原先正确集合。净翻转为两者之差除以全部 200 条，按百分点显示。方括号为按场景分层的区组 Bootstrap 95% 区间。",
        "",
        "|模型|额外 token|Early 增益|Late 增益|Early 有效翻转 / 原先正确|同侧误翻|净翻转（百分点）|",
        "|---|---:|---|---|---:|---:|---|",
    ]
    for r in both:

        def bounds(k, r=r):
            return np.array([r[k + t] for t in ("", "_lo", "_hi")])

        doc.append(
            f"|{r['model']}|{r['d']}|{fmt(bounds('early_gain'))}|{fmt(bounds('late_gain'))}|{r['early_flips']}/{r['early_eligible']}|{r['early_sham_flips']}|{fmt(bounds('early_net') * 100)}|"
        )
    doc += [
        "",
        "[分场景、Late 替换与候选质量](summary.csv) · [4B 逐样本](Qwen3-4B.jsonl) · [8B 逐样本](Qwen3-8B.jsonl) · [判据与限制](../../docs/decision-protocol.md)",
        "",
        "0 距离删除后仅 B 可能携带区组内的事实差异，此时交换整个 B 等价于换入供体的剩余缓存，作为实现检查。非零距离下冻结接收方 N，再替换 B。配对区间只覆盖本轮抽取的阈值和数值，不能外推到不同模型家族或自然生成轨迹。",
    ]
    doc += [
        "",
        "## 诊断　分数能区分两组，是否足以改变答案？",
        "",
        "Early 条件下，分数 s 为 YES 减 NO 的 logit。只有跨过零才会改变二选一答案。两列偏移均为替换前减替换后乘真值方向的均值，单位 nat，仅作诊断，不改变停止标准。",
        "",
        "|模型|间隔|选 NO 的次数|真 YES 平均 s|真 NO 平均 s|异侧 B 对分数的偏移|同侧 B 对分数的偏移|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in both:
        if r["d"] in (64, 256):
            doc.append(
                f"|{r['model']}|{r['d']}|{r['early_no_count']}/200|{r['early_pos_mean']:+.2f}|{r['early_neg_mean']:+.2f}|{r['early_patch_score_shift']:+.2f}|{r['early_sham_score_shift']:+.2f}|"
            )
    doc += [
        "",
        "中性文本来自同一段固定散文的重复与截取，不同距离也改变了内容和重复程度。不能把 256 token 当作普遍失效阈值。助手句是预写的，未考察自主规划。Late 的中性 token 可以直接读 A，单凭 Late 的准确率不能证明 B 持久控制判断。",
    ]
    (OUT / "report.md").write_text("\n".join(doc) + "\n")
    print(status)


if __name__ == "__main__":
    main()
