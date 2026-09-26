"""Export all Nsight Compute kernel durations using their sweep/color NVTX names."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

root = Path("results/nsight-every-sweep")
out = Path("results/nsight-every-sweep-tables")
out.mkdir(exist_ok=True)
labels = {
    "state.reference": "首次 reference 重置",
    "refresh.counter_reset": "接触计数清零",
    "refresh.coverage": "搜索覆盖检查",
    "refresh.commit": "搜索缓存更新",
    "refresh.grow_0": "三角形 BVH 更新",
    "refresh.query_0": "VT 候选搜索",
    "refresh.grow_1": "边 BVH 更新",
    "refresh.query_1": "EE 候选搜索",
    "refresh.narrow": "候选窄相检测",
    "refresh.plane": "平面接触检测",
    "refresh.clear": "接触 CSR 清零",
    "refresh.history": "接触历史匹配",
    "refresh.prefix": "接触 CSR 前缀和",
    "refresh.scatter": "接触 CSR 写入",
    "local": "local：材料/接触装配＋3×3 求解",
    "dat": "DAT",
    "apply": "位置/位移写回",
    "dual_history_reference": "dual＋历史快照＋下一轮 reference",
    "history_index": "历史哈希索引",
}
order = list(labels)
all_results = {}
md = [
    "# 每个 sweep 的 GPU kernel 时间",
    "",
    "来源：Nsight Compute 2025.3.1，gpu__time_duration.sum。原版 split，真实 frame110 状态，h=1/480，50 sweeps，8 colors；每 world 6603 顶点。1/8 worlds 均为整批耗时。",
    "",
    "数值为 profiler 下实际 kernel 执行时间，不含 kernel 间空隙、CPU 等待、启动或 profiler 自身用时；不能把累计值当未插桩整步 latency。未改材料、迭代次数或更新顺序。没有使用 CUDA Event 结果填表。dual/history/reference 本来融合，无法从该 kernel 的时长分别虚构三份时间。最后一轮不重置 reference。",
    "",
]
for w in [1, 8]:
    rows = list(csv.DictReader((root / f"w{w}-raw.csv").open()))
    assert rows[0]["gpu__time_duration.sum"] == "ns"
    calls = []
    sweeps = {s: defaultdict(float) for s in range(1, 51)}
    totals = defaultdict(float)
    for r in rows[1:]:
        m = re.match(
            r"(before_sweeps|sweep|after_sweeps)\.s(\d+)\.c(\d+)\.([^/]+)/",
            r["Kernel Name"],
        )
        assert m, r["Kernel Name"]
        phase, s, c, stage = m.groups()
        s = int(s)
        c = int(c)
        if stage == "refresh.total":
            stage = "refresh.counter_reset"
        us = float(r["gpu__time_duration.sum"]) / 1000
        calls.append(
            dict(
                id=int(r["ID"]),
                phase=phase,
                sweep=s,
                color=c,
                stage=stage,
                kernel=r["Kernel Name"].split("/", 1)[1],
                us=us,
            )
        )
        if phase == "sweep":
            sweeps[s][stage] += us
            totals[stage] += us
    assert all(
        sum(
            x["phase"] == "sweep" and x["sweep"] == s and x["stage"] == stage
            for x in calls
        )
        == 8
        for s in range(1, 51)
        for stage in ["local", "dat", "apply"]
    )
    outrows = []
    for s, r in sweeps.items():
        d = dict(sweep=s, **r)
        d["refresh_total"] = sum(v for k, v in r.items() if k.startswith("refresh."))
        d["sweep_total"] = sum(r.values())
        outrows.append(d)
    for kind, data in [("kernels", calls), ("sweeps", outrows)]:
        with (out / f"w{w}-{kind}.csv").open("w") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in data for k in r))
            )
            writer.writeheader()
            writer.writerows(data)
    summary = dict(
        worlds=w,
        kernel_count=len(calls),
        all_kernel_ms=sum(x["us"] for x in calls) / 1000,
        sweep_kernel_ms=sum(totals.values()) / 1000,
        stages={
            k: dict(total_ms=v / 1000, mean_per_sweep_us=v / 50)
            for k, v in totals.items()
        },
        per_sweep=outrows,
    )
    all_results[w] = summary
    md += [
        f"## {w} world：逐步汇总",
        "",
        "|步骤|50 轮累计 ms|每轮平均 µs|",
        "|---|---:|---:|",
    ]
    for key in order:
        val = totals.get(key, 0)
        md.append(f"|{labels[key]}|{val / 1000:.3f}|{val / 50:.3f}|")
    md += [
        "",
        f"50 轮 kernel 累计 **{summary['sweep_kernel_ms']:.3f} ms**；包含轮前预测/材料准备/搜索及轮后积分/健康检查的所有 kernel 累计 **{summary['all_kernel_ms']:.3f} ms**。",
        "",
        f"## {w} world：每轮明细（µs）",
        "",
        "|sweep|接触刷新合计|local ×8|DAT ×8|apply ×8|dual/历史/reference|历史索引|首次 reference|合计|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in outrows:
        values = [
            r["refresh_total"],
            r["local"],
            r["dat"],
            r["apply"],
            r["dual_history_reference"],
            r["history_index"],
            r.get("state.reference", 0),
            r["sweep_total"],
        ]
        md.append(
            "|" + str(r["sweep"]) + "|" + "|".join(f"{v:.3f}" for v in values) + "|"
        )
    md += [
        "",
        f"[每轮所有步骤 CSV](w{w}-sweeps.csv) · [每个 kernel／每个颜色 CSV](w{w}-kernels.csv) · [Nsight Compute 原始报告](../nsight-every-sweep/w{w}.ncu-rep)",
        "",
    ]
(out / "summary.json").write_text(json.dumps(all_results, indent=2) + "\n")
(out / "report.md").write_text("\n".join(md) + "\n")
print(
    json.dumps(
        {
            w: {
                "all_kernel_ms": v["all_kernel_ms"],
                "sweep_kernel_ms": v["sweep_kernel_ms"],
                "stages": v["stages"],
            }
            for w, v in all_results.items()
        },
        indent=2,
    )
)
