"""Measured Nsight timestamps and separate scheduler-capacity accounting.

No inferred load/compute durations are painted inside a kernel interval.
Run with the Nsight Compute extras/python directory on PYTHONPATH.
"""

import csv
import json
from pathlib import Path
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import ncu_report

root = Path(__file__).resolve().parents[1]
results = root / "results"
output = root / "docs/records/figures"
output.mkdir(exist_ok=True)
baseline = json.loads((results / "small-table-check.json").read_text())
labels = ("global", "table")
names = {"global": "Direct", "table": "小表"}
report = {}
metrics = [
    "smsp__cycles_active.sum",
    "smsp__cycles_elapsed.sum",
    "smsp__issue_active.sum",
    "smsp__inst_issued.sum",
    "smsp__warps_active.avg.per_cycle_active",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "sm__cycles_elapsed.avg.per_second",
    "gpu__time_duration.sum",
    "lts__t_sectors_srcunit_tex_op_read.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
]
for label in labels:
    for tag in ("timeline", "graph-timeline", "locked-audit"):
        inp = json.loads(
            (results / f"small-table-{label}-{tag}-input.json").read_text()
        )
        assert inp["fixture_sha256"] == baseline["fixture_sha256"]
        assert inp["resources"] == baseline["resources"]
        assert inp["metadata"] == baseline["metadata"]
    c = sqlite3.connect(results / f"small-table-{label}-timeline.sqlite")
    c.row_factory = sqlite3.Row
    rows = [
        dict(x)
        for x in c.execute(
            "select start,end,registersPerThread,gridX,blockX,dynamicSharedMemory,graphNodeId "
            "from CUPTI_ACTIVITY_KIND_KERNEL order by start"
        )
    ]
    c.close()
    assert len(rows) == 400 + (label == "table")
    locals_ = rows[int(label == "table") :]
    assert all(
        x["registersPerThread"] == (103 if label == "global" else 133) for x in locals_
    )
    assert all(x["gridX"] == 55 and x["blockX"] == 128 for x in locals_)
    assert all(b["start"] >= a["end"] for a, b in zip(rows, rows[1:]))
    origin = rows[0]["start"]
    for i, row in enumerate(rows):
        j = i - int(label == "table")
        row.update(
            start_us=(row["start"] - origin) / 1000,
            duration_us=(row["end"] - row["start"]) / 1000,
            sweep=j // 8 if j >= 0 else -1,
            color=j % 8 if j >= 0 else -1,
        )
    with sqlite3.connect(results / f"small-table-{label}-graph-timeline.sqlite") as c:
        graphs = c.execute(
            "select start,end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
        ).fetchall()
        assert len(graphs) == 1
    action = (
        ncu_report.load_report(
            str(results / f"small-table-{label}-locked-audit.ncu-rep")
        )
        .range_by_idx(0)
        .action_by_idx(0)
    )
    raw = {n: action.metric_by_name(n).as_double() for n in metrics}
    active, elapsed, issued = (
        raw["smsp__" + x + ".sum"]
        for x in ("cycles_active", "cycles_elapsed", "issue_active")
    )
    assert 0 <= issued <= active <= elapsed
    report[label] = dict(
        kernels=rows,
        raw=raw,
        node_span_ms=(rows[-1]["end"] - origin) / 1e6,
        kernel_busy_ms=sum(x["duration_us"] for x in rows) / 1000,
        inter_kernel_gaps_us=sum(
            (b["start"] - a["end"]) / 1000 for a, b in zip(rows, rows[1:])
        ),
        graph_span_ms=(graphs[0][1] - graphs[0][0]) / 1e6,
        cuda_event_median_ms=baseline["median_50_local_sweeps_ms"][label],
        scheduler_capacity_percent=[
            100 * (elapsed - active) / elapsed,
            100 * (active - issued) / elapsed,
            100 * issued / elapsed,
        ],
        instructions_per_sweep=raw["smsp__inst_issued.sum"] / 50,
        elapsed_scheduler_cycles_per_sweep=elapsed / 50,
    )
g, t = (report[x] for x in labels)
report["accounting"] = dict(
    instruction_ratio=t["instructions_per_sweep"] / g["instructions_per_sweep"],
    issue_fraction_ratio=t["scheduler_capacity_percent"][2]
    / g["scheduler_capacity_percent"][2],
    elapsed_cycle_ratio=t["elapsed_scheduler_cycles_per_sweep"]
    / g["elapsed_scheduler_cycles_per_sweep"],
    limits=[
        "Node tracing can substantially perturb timing (nsys profile --help); spikes are retained, not assigned to material loads.",
        "Scheduler capacity fractions aggregate96concurrent schedulers; they are not consecutive phases of wall time.",
        "Long-scoreboard percentages use active-warp statistics and cannot be added to scheduler-idle percentages.",
        "Compute captures have different GPU clocks; elapsed cycle comparison is frequency-normalized, not measured equal-clock walltime.",
        "Per-block/SM attribution is in small-table-blocktrace-analysis.json, collected separately with explicit timestamp instrumentation.",
    ],
)
(results / "small-table-gantt-analysis.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
with (results / "small-table-kernel-timeline.csv").open("w") as f:
    fields = ["variant", "sweep", "color", "start_us", "duration_us", "graphNodeId"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for label in labels:
        for row in report[label]["kernels"]:
            writer.writerow(dict(variant=label, **{k: row[k] for k in fields[1:]}))

font_manager.fontManager.addfont(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
plt.rcParams.update(
    {"font.family": "Noto Sans CJK JP", "font.size": 10, "axes.unicode_minus": False}
)
fig = plt.figure(figsize=(16, 12), facecolor="#f7f9fc")
gs = fig.add_gridspec(
    4, 3, height_ratios=[1.4, 1.2, 1.35, 0.7], hspace=0.75, wspace=0.35
)
fig.suptitle(
    "Nsight 实测：流量少了，时间为什么只少约 10%？",
    fontsize=21,
    x=0.07,
    ha="left",
    y=0.98,
    weight="bold",
)
fig.text(
    0.07,
    0.937,
    "8 worlds · 50 sweeps · 每轮 8 色 · 相同 FP16 几何 · 内核二进制未修改",
    color="#465569",
    fontsize=11,
)
colors = [
    "#376aa3",
    "#427eba",
    "#4797bf",
    "#4dacae",
    "#60aa83",
    "#98b46e",
    "#cfb968",
    "#d89465",
]


def style(ax):
    ax.set_facecolor("#ffffff")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)


ax = fig.add_subplot(gs[0, :2])
style(ax)
ax.set_title("A  真实甘特图：完整 50 轮，逐节点追踪", loc="left", weight="bold", pad=14)
for y, label in ((1, "global"), (0, "table")):
    for row in report[label]["kernels"]:
        ax.broken_barh(
            [(row["start_us"] / 1000, row["duration_us"] / 1000)],
            (y - 0.23, 0.46),
            facecolors=colors[row["color"]] if row["color"] >= 0 else "#803b8f",
        )
    ax.text(
        report[label]["node_span_ms"] + 0.3,
        y,
        f"{report[label]['node_span_ms']:.3f} ms",
        va="center",
        fontsize=10,
    )
ax.set_yticks([1, 0], ["Direct", "小表"])
ax.set_ylim(-0.7, 1.7)
ax.set_xlim(0, 36)
ax.set_xlabel("距本次首个 kernel 开始的时间 / ms")
ax.text(
    0,
    -0.35,
    "长条尖峰按原始记录保留；逐节点追踪有显著扰动，不能当普通运行耗时。",
    transform=ax.transAxes,
    color="#8c4824",
    fontsize=10,
)

ax = fig.add_subplot(gs[0, 2])
ax.axis("off")
ax.set_title("三种测量分开报告 / ms", loc="left", weight="bold", pad=14)
table = ax.table(
    cellText=[
        [
            "CUDA Event 中位数",
            f"{g['cuda_event_median_ms']:.3f}",
            f"{t['cuda_event_median_ms']:.3f}",
        ],
        ["Nsight 整图追踪", f"{g['graph_span_ms']:.3f}", f"{t['graph_span_ms']:.3f}"],
        ["Nsight 逐节点追踪", f"{g['node_span_ms']:.3f}", f"{t['node_span_ms']:.3f}"],
    ],
    colLabels=["模式", "Direct", "小表"],
    cellLoc="center",
    colWidths=[0.56, 0.22, 0.22],
    bbox=[0, 0.28, 1, 0.72],
)
table.auto_set_font_size(False)
table.set_fontsize(10)
ax.text(
    0,
    0.06,
    "均包含 400 次 local；小表另含一次准备。\n不同 capture 不互相拼接成一条时间线。",
    fontsize=9,
    color="#465569",
)

ax = fig.add_subplot(gs[1, :])
style(ax)
ax.set_title(
    "B  放大固定的第 25 轮：色 0 → 色 7（两行各自从该轮起点对齐）",
    loc="left",
    weight="bold",
    pad=14,
)
for y, label in ((1, "global"), (0, "table")):
    selected = [x for x in report[label]["kernels"] if x["sweep"] == 24]
    first = selected[0]["start_us"]
    for row in selected:
        left = row["start_us"] - first
        width = row["duration_us"]
        ax.broken_barh(
            [(left, width)],
            (y - 0.23, 0.46),
            facecolors=colors[row["color"]],
            edgecolors="white",
            linewidth=0.5,
        )
        ax.text(
            left + width / 2,
            y,
            f"C{row['color']}\n{width:.1f} μs",
            ha="center",
            va="center",
            fontsize=9,
            color="#102330",
        )
    span = selected[-1]["start_us"] + selected[-1]["duration_us"] - first
    ax.text(span + 4, y, f"{span:.2f} μs", va="center")
ax.set_yticks([1, 0], ["Direct", "小表"])
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(0, 505)
ax.set_xlabel("该轮相对时间 / μs")
ax.text(
    0,
    -0.4,
    f"这一轮小表更慢；不能用单轮替代整体。50 轮 kernel 间空隙总和：Direct {g['inter_kernel_gaps_us']:.2f} μs；小表 {t['inter_kernel_gaps_us']:.2f} μs。",
    transform=ax.transAxes,
    fontsize=10,
    color="#465569",
)

ax = fig.add_subplot(gs[2, :2])
style(ax)
ax.set_title(
    "C  调度器时间容量分布（Compute 计数；不是甘特图）",
    loc="left",
    weight="bold",
    pad=16,
)
capacity_colors = ["#c5cdd7", "#e7b059", "#329b8c"]
capacity_labels = ["没有驻留 warp", "有 warp，但未发出指令", "发出一条指令"]
for y, label in ((1, "global"), (0, "table")):
    left = 0
    for k, value in enumerate(report[label]["scheduler_capacity_percent"]):
        ax.barh(
            y,
            value,
            left=left,
            height=0.45,
            color=capacity_colors[k],
            label=capacity_labels[k] if label == "global" else None,
        )
        ax.text(
            left + value / 2, y, f"{value:.2f}%", ha="center", va="center", fontsize=11
        )
        left += value
ax.set_yticks([1, 0], ["Direct", "小表"])
ax.set_xlim(0, 100)
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("96 个调度器的 elapsed cycles 汇总 / %")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=9
)

ax = fig.add_subplot(gs[2, 2])
ax.axis("off")
ax.set_title("指令与调度时隙的账本", loc="left", weight="bold", pad=16)
inst_ratio = report["accounting"]["instruction_ratio"]
cycle_ratio = report["accounting"]["elapsed_cycle_ratio"]
ax.text(
    0,
    0.87,
    f"每轮指令：{g['instructions_per_sweep'] / 1e6:.2f}M → {t['instructions_per_sweep'] / 1e6:.2f}M\n增加 {(inst_ratio - 1) * 100:.1f}%",
    fontsize=12,
)
ax.text(
    0,
    0.55,
    f"能发指令的时隙：\n{g['scheduler_capacity_percent'][2]:.2f}% → {t['scheduler_capacity_percent'][2]:.2f}%",
    fontsize=12,
)
ax.text(
    0,
    0.14,
    f"实测周期比 = 指令比 ÷ 有效时隙比\n= {cycle_ratio:.3f}，只减少 {(1 - cycle_ratio) * 100:.1f}%",
    fontsize=12,
    color="#176c5f",
    weight="bold",
)

ax = fig.add_subplot(gs[3, :])
ax.axis("off")
old_wait = g["raw"]["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"]
new_wait = t["raw"]["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"]
ax.text(
    0,
    1,
    f"关键更正：{old_wait:.2f}% → {new_wait:.2f}% 是活动 warp 的全局读取依赖等待统计，不是整轮墙钟时间占比。",
    fontsize=13,
    weight="bold",
    color="#963f29",
)
ax.text(
    0,
    0.56,
    "C 图三类在不同调度器上同时发生，不能拼成串行的“加载 → 计算”时间线；具体 block / SM 长尾见配套 block 甘特图（独立时间戳诊断）。",
    fontsize=10,
    color="#465569",
)
ax.text(
    0,
    0.18,
    f"Compute 时钟：{g['raw']['sm__cycles_elapsed.avg.per_second'] / 1e9:.3f} / {t['raw']['sm__cycles_elapsed.avg.per_second'] / 1e9:.3f} GHz，因此账本比较周期数。\n来源：本次 .nsys-rep → SQLite 原始时间戳；本次 .ncu-rep；既有五组交错 CUDA Event 计时。",
    fontsize=9,
    color="#465569",
)
fig.subplots_adjust(left=0.075, right=0.96, top=0.885, bottom=0.035)
for ext in ("png", "svg"):
    fig.savefig(
        output / f"small-table-nsight-gantt.{ext}",
        dpi=160,
        facecolor=fig.get_facecolor(),
    )
plt.close(fig)
print(
    json.dumps(
        {
            k: {f: v for f, v in report[k].items() if f not in ("kernels", "raw")}
            for k in labels
        },
        indent=2,
    )
)
print(output / "small-table-nsight-gantt.png")
