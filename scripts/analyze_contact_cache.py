"""Measured timeline, warp stage attribution and separate Nsight counters."""

import csv
import json
import sqlite3
from pathlib import Path
import numpy as np
import ncu_report
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from vertex_lab.packing import incidence

root = Path(__file__).resolve().parents[1]
results = root / "results"
figs = root / "docs/records/figures"
font_manager.fontManager.addfont(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False
p = dict(np.load(root / "data/native-probes/probe_110/sweep.npz"))
z = np.load(results / "contact-cache-stage-trace.npz")
n = len(p["reference"])
counts = np.stack(
    [
        np.diff(incidence(p[k], n)[0])
        for k in ["tri_indices", "edge_indices", "tet_indices", "contact_ids"]
    ],
    axis=1,
)
metrics = [
    "gpu__time_duration.sum",
    "smsp__cycles_active.sum",
    "smsp__cycles_elapsed.sum",
    "smsp__issue_active.sum",
    "smsp__inst_issued.sum",
    "smsp__inst_executed.sum",
    "smsp__thread_inst_executed.sum",
    "sm__cycles_elapsed.avg.per_second",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__warps_active.avg.per_cycle_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "lts__t_sectors_srcunit_tex_op_read.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
]
report = {
    "timing": json.loads((results / "contact-cache-check.json").read_text()),
    "oracle": json.loads((results / "contact-cache-oracle.json").read_text()),
    "nsys": {},
    "ncu": {},
    "warp": {},
}
for label in ["global", "table"]:
    c = sqlite3.connect(results / f"contact-cache-{label}-timeline.sqlite")
    rows = c.execute(
        "select start,end,registersPerThread,gridX from CUPTI_ACTIVITY_KIND_KERNEL order by start"
    ).fetchall()
    c.close()
    assert len(rows) == (401 if label == "global" else 802)
    kernels = []
    for idx, (start, end, regs, grid) in enumerate(rows):
        if idx == 0:
            kind = "table_prepare"
            sweep = color = -1
        elif label == "table" and idx == 1:
            kind = "contact_prepare"
            sweep = color = -1
        else:
            offset = idx - (1 if label == "global" else 2)
            if label == "global":
                kind = "local"
                sweep = offset // 8
                color = offset % 8
            else:
                kind = "response" if offset % 2 == 0 else "local"
                sweep = offset // 16
                color = (offset // 2) % 8
        kernels.append(
            dict(
                kind=kind,
                sweep=sweep,
                color=color,
                start_us=(start - rows[0][0]) / 1000,
                duration_us=(end - start) / 1000,
                registers=regs,
                grid=grid,
            )
        )
    report["nsys"][label] = dict(
        kernels=kernels,
        span_ms=(rows[-1][1] - rows[0][0]) / 1e6,
        gaps_us=sum((b[0] - a[1]) / 1000 for a, b in zip(rows, rows[1:])),
        totals_us={
            k: sum(r["duration_us"] for r in kernels if r["kind"] == k)
            for k in ["table_prepare", "contact_prepare", "response", "local"]
        },
    )
    nr = ncu_report.load_report(
        str(results / f"contact-cache-{label}-counters.ncu-rep")
    ).range_by_idx(0)
    actions = []
    assert nr.num_actions() == (8 if label == "global" else 16)
    for idx in range(nr.num_actions()):
        a = nr.action_by_idx(idx)
        raw = {name: a.metric_by_name(name).as_double() for name in metrics}
        actions.append(
            dict(
                kind="local" if label == "global" or idx % 2 else "response",
                color=idx if label == "global" else idx // 2,
                raw=raw,
            )
        )
    groups = {}
    for kind in ["all", "local", "response"]:
        selected = [r["raw"] for r in actions if kind == "all" or r["kind"] == kind]
        if not selected:
            continue

        def total(name):
            return sum(r[name] for r in selected)

        elapsed = total("smsp__cycles_elapsed.sum")
        active = total("smsp__cycles_active.sum")
        issued = total("smsp__issue_active.sum")
        wa = sum(
            r["smsp__cycles_active.sum"] * r["smsp__warps_active.avg.per_cycle_active"]
            for r in selected
        )

        def warp_weighted(name):
            return (
                sum(
                    r[name]
                    * r["smsp__cycles_active.sum"]
                    * r["smsp__warps_active.avg.per_cycle_active"]
                    for r in selected
                )
                / wa
            )

        groups[kind] = dict(
            time_us=total("gpu__time_duration.sum") / 1000,
            empty_scheduler_pct=100 * (elapsed - active) / elapsed,
            resident_no_issue_pct=100 * (active - issued) / elapsed,
            issuing_pct=100 * issued / elapsed,
            long_scoreboard_pct=warp_weighted(
                "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
            ),
            short_scoreboard_pct=warp_weighted(
                "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"
            ),
            barrier_pct=warp_weighted(
                "smsp__warp_issue_stalled_barrier_per_warp_active.pct"
            ),
            active_threads_per_warp_inst=total("smsp__thread_inst_executed.sum")
            / total("smsp__inst_executed.sum"),
            issued_instructions=total("smsp__inst_issued.sum"),
            global_read_sector_MB=32
            * total("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
            / 1e6,
            L2_read_sector_MB=32
            * total("lts__t_sectors_srcunit_tex_op_read.sum")
            / 1e6,
            dram_read_MB=total("dram__bytes_read.sum") / 1e6,
        )
    report["ncu"][label] = dict(actions=actions, groups=groups)
warp_rows = []
for label in ["reference", "cached", "response"]:
    runs = []
    for rep, arr in enumerate(z[label]):
        colors = []
        for c, raw in enumerate(arr.astype(np.int64)):
            origin = int(raw[..., 0].min())
            start = (raw[..., 0] - origin) / 1000
            end = (raw[..., 6] - origin) / 1000
            sm = raw[:, 0, 7]
            bs = start.min(1)
            be = end.max(1)
            span = be.max()
            b, w = np.unravel_index(end.argmax(), end.shape)
            points = np.unique(np.r_[bs, be])
            empty = 0.0
            half = 0.0
            for left, right in zip(points[:-1], points[1:]):
                active = len(np.unique(sm[(bs <= left) & (be > left)]))
                empty += (24 - active) * (right - left)
                if active <= 12:
                    half += right - left
            stage_ids = [0, 1, 2, 6] if label == "response" else list(range(7))
            t = raw[b, w, stage_ids]
            durations = [
                None if a == 0 or b == 0 else float(b - a) / 1000
                for a, b in zip(t[:-1], t[1:])
            ]
            color = dict(
                color=c,
                span_us=float(span),
                last_block=int(b),
                last_warp=int(w),
                last_sm=int(sm[b]),
                critical_stage_us=durations,
                sm_empty_capacity_pct=float(100 * empty / (24 * span)),
                half_or_fewer_sms_us=float(half),
                warp_lifetime_capacity_pct=float(
                    100 * np.sum(end - start) / (24 * 48 * span)
                ),
            )
            colors.append(color)
            for bi in range(raw.shape[0]):
                for wi in range(4):
                    rr = raw[bi, wi]
                    ids = stage_ids
                    tt = rr[ids]
                    row = dict(
                        variant=label,
                        repeat=rep,
                        color=c,
                        block=bi,
                        warp=wi,
                        sm=int(rr[7]),
                        start_us=float(start[bi, wi]),
                        end_us=float(end[bi, wi]),
                        marks_us=[
                            None if v == 0 else (int(v) - origin) / 1000 for v in tt
                        ],
                        phase_us=[
                            None if a == 0 or b == 0 else (int(b) - int(a)) / 1000
                            for a, b in zip(tt[:-1], tt[1:])
                        ],
                    )
                    if label != "response":
                        vs = z["jobs"][c, bi, wi * 4 : (wi + 1) * 4]
                        vs = vs[vs >= 0]
                        row.update(
                            vertices=vs.tolist(), incidence_counts=counts[vs].tolist()
                        )
                    warp_rows.append(row)
        runs.append(colors)
    report["warp"][label] = runs
report["limits"] = [
    "Nsight kernel-replay counters and node-trace timings are separate captures; not ordinary CUDA Event timing.",
    "Timestamps have observed1.024us quantization. Instrumented register counts130/129/48 vs originals133/133/39. No added barrier; outputs match original GPU binaries.",
    "Stage intervals include computation and reads/waits. Contact RHS gather and incremental LHS share one loop; they cannot be split by an honest whole-stage timestamp.",
    "Warp lifetime capacity is not instruction utilization. Missing internal timestamps remain missing. No artificial conversion of warp stalls to wall-time phases.",
    "Same-state contact oracle passed; evolved50-sweep maxpositiondifference30.4um, not validated full dynamics/grasp.",
]
(results / "contact-cache-analysis.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
(results / "contact-cache-warps.json").write_text(
    json.dumps(warp_rows, indent=2) + "\n"
)
with (results / "contact-cache-critical-stages.csv").open("w") as f:
    wr = csv.writer(f)
    wr.writerow(
        [
            "variant",
            "repeat",
            "color",
            "block",
            "warp",
            "span_us",
            "stage_us",
            "sm_empty_capacity_pct",
        ]
    )
    for label, runs in report["warp"].items():
        for rep, run in enumerate(runs):
            for r in run:
                wr.writerow(
                    [
                        label,
                        rep,
                        r["color"],
                        r["last_block"],
                        r["last_warp"],
                        r["span_us"],
                        r["critical_stage_us"],
                        r["sm_empty_capacity_pct"],
                    ]
                )

colors = plt.cm.tab10(np.arange(8))
phase_colors = ["#bcc5ce", "#4197ba", "#e7a847", "#9367a1", "#d45c42", "#6d9b74"]
phase_names = [
    "初始化",
    "膜装配",
    "弯曲装配",
    "四面体装配",
    "接触归并 / 原接触装配",
    "惯性＋3×3求解",
]
fig, axes = plt.subplots(
    3,
    1,
    figsize=(15, 11),
    layout="constrained",
    gridspec_kw={"height_ratios": [1, 2.4, 1]},
)
fig.suptitle(
    "接触 LHS 缓存与响应并行化：实测时间线与 warp 状态\n8 worlds；材料和颜色顺序保持一致",
    fontsize=17,
)
ax = axes[0]
for y, label in [(1, "global"), (0, "table")]:
    rows = [r for r in report["nsys"][label]["kernels"] if r["sweep"] == 24]
    first = rows[0]["start_us"]
    for r in rows:
        left = r["start_us"] - first
        width = r["duration_us"]
        ax.broken_barh(
            [(left, width)],
            (y - 0.23, 0.46),
            facecolors="#333b48" if r["kind"] == "response" else colors[r["color"]],
            edgecolors="white",
            linewidth=0.3,
        )
        if r["kind"] == "local":
            ax.text(
                left + width / 2,
                y,
                f"C{r['color']}\n{width:.1f}",
                ha="center",
                va="center",
                fontsize=9,
            )
    ax.text(
        rows[-1]["start_us"] - first + rows[-1]["duration_us"] + 4,
        y,
        f"{rows[-1]['start_us'] - first + rows[-1]['duration_us']:.1f} μs",
        va="center",
    )
ax.set_yticks([1, 0], ["原小表", "接触缓存"])
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(0, 650)
ax.set_xlabel("第25轮相对时间 / μs；深灰短条为新增接触响应 kernel")
ax.set_title("A  Nsight Systems 原始时间戳（追踪有扰动，不替代普通计时）", loc="left")
ax = axes[1]
for c in range(8):
    for label, dy in [("reference", 0.18), ("cached", -0.18)]:
        r = report["warp"][label][0][c]
        left = 0.0
        for k, dt in enumerate(r["critical_stage_us"]):
            if dt is None:
                continue
            ax.barh(
                7 - c + dy,
                dt,
                left=left,
                height=0.31,
                color=phase_colors[k],
                label=phase_names[k] if c == 0 and label == "reference" else None,
            )
            left += dt
        ax.text(
            left + 0.5,
            7 - c + dy,
            f"B{r['last_block']}/W{r['last_warp']} {r['span_us']:.1f}",
            va="center",
            fontsize=8,
        )
ax.set_yticks(range(8), [f"C{c}  上：原版 / 下：缓存" for c in range(7, -1, -1)])
ax.set_xlim(0, 90)
ax.set_xlabel(
    "每色最后完成 warp 的阶段时间 / μs；独立插桩第1组，未加新增响应kernel时间"
)
ax.set_title("B  材料与接触细分：长尾开始转移到四面体与弯曲装配", loc="left")
ax.legend(loc="upper right", fontsize=8, ncol=2)
ax.grid(axis="x", alpha=0.2)
ax = axes[2]
for y, (label, kind, title) in enumerate(
    [
        ("global", "local", "原小表 local"),
        ("table", "local", "缓存 local"),
        ("table", "response", "并行接触响应"),
    ]
):
    r = report["ncu"][label]["groups"][kind]
    left = 0
    for value, col, textlabel in zip(
        [r["empty_scheduler_pct"], r["resident_no_issue_pct"], r["issuing_pct"]],
        ["#c3cbd4", "#e7b059", "#329b8c"],
        ["无驻留warp", "有warp但未出指令", "发出指令"],
    ):
        ax.barh(
            y,
            value,
            left=left,
            height=0.55,
            color=col,
            label=textlabel if y == 0 else None,
        )
        ax.text(
            left + value / 2, y, f"{value:.1f}%", ha="center", va="center", fontsize=10
        )
        left += value
ax.set_yticks(range(3), ["原小表 local", "缓存 local", "并行接触响应"])
ax.set_xlim(0, 100)
ax.set_xlabel("Nsight Compute 调度器周期容量 / %（并发统计，不是时间线）")
ax.set_title("C  单 kernel replay 的 warp 状态：区分无驻留任务与驻留停顿", loc="left")
ax.legend(loc="upper right", fontsize=9, ncol=3, bbox_to_anchor=(1, 1.4))
fig.supxlabel(
    "B 的条段同时包含读取与算术；不能将 long-scoreboard 百分比乘耗时伪造“纯加载时间”。\n新增响应、缓存初始化和所有 dispatch 均计入普通50轮配对计时；C 的 replay 缓存行为不同于连续运行。",
    fontsize=10,
)
for ext in ["png", "svg"]:
    fig.savefig(figs / f"contact-cache-gantt.{ext}", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(16, 8), layout="constrained")
fig.suptitle(
    "色4：接触缓存前后每个 SM 的 block 生命周期\n独立插桩第1组；图内数字为 block ID，橙色为 block37",
    fontsize=17,
)
for ax, label in zip(axes, ["reference", "cached"]):
    rows = [
        r
        for r in warp_rows
        if r["variant"] == label and r["repeat"] == 0 and r["color"] == 4
    ]
    sms = sorted({r["sm"] for r in rows})
    free = {s: [] for s in sms}
    for b in range(55):
        br = [r for r in rows if r["block"] == b]
        s = br[0]["sm"]
        st = min(r["start_us"] for r in br)
        en = max(r["end_us"] for r in br)
        lane = next((k for k, t in enumerate(free[s]) if t <= st), len(free[s]))
        if lane == len(free[s]):
            free[s].append(en)
        else:
            free[s][lane] = en
        y = sms.index(s) + lane * 0.23
        ax.broken_barh(
            [(st, en - st)], (y, 0.2), facecolors="#d45c42" if b == 37 else "#5c96ad"
        )
        if en - st > 5:
            ax.text(
                (st + en) / 2,
                y + 0.1,
                str(b),
                fontsize=7,
                color="white",
                ha="center",
                va="center",
            )
    r = report["warp"][label][0][4]
    ax.set_title(
        f"{'原小表' if label == 'reference' else '接触缓存 local'}：{r['span_us']:.1f}μs，SM空置容量 {r['sm_empty_capacity_pct']:.1f}%",
        loc="left",
    )
    ax.set_yticks(np.arange(24) + 0.2, sms)
    ax.set_ylim(-0.5, 24)
    ax.set_xlim(0, 80)
    ax.set_xlabel("距本kernel首个时间戳 / μs")
    ax.set_ylabel("SM编号；分行表示并发block")
    ax.grid(axis="x", alpha=0.2)
fig.supxlabel(
    "缓存版另有接触响应kernel，其阶段起止跨度约1–2μs（时间戳粒度1.024μs）；完整开销见Nsight与CUDA Event。\n全部55blocks几乎同时起跑；尾部空闲不是排队任务未调度。",
    fontsize=10,
)
for ext in ["png", "svg"]:
    fig.savefig(figs / f"contact-cache-sm-gantt.{ext}", dpi=150)
print(
    json.dumps({k: report["ncu"][k]["groups"] for k in ["global", "table"]}, indent=2)
)
