"""Map measured warp intervals to original vertex jobs; no physics computation."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from vertex_lab.packing import incidence

root = Path(__file__).resolve().parents[1]
p = dict(np.load(root / "data/native-probes/probe_110/sweep.npz"))
z = np.load(root / "results/small-table-blocktrace.npz")
jobs = z["jobs"]
ranges = z["ranges"]
n = len(p["reference"])
counts = np.stack(
    [
        np.diff(incidence(p[name], n)[0])
        for name in ["tri_indices", "edge_indices", "tet_indices", "contact_ids"]
    ],
    axis=1,
)
font_manager.fontManager.addfont(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False
rows = []
summary = {}
for label in ["global", "table"]:
    runs = []
    for rep, a in enumerate(z[label]):
        colors = []
        for c in range(8):
            raw = a[c].astype(np.int64)
            origin = raw[:, :, 0].min()
            starts = (raw[:, :, 0] - origin) / 1000
            ends = (raw[:, :, 1] - origin) / 1000
            mid = (raw[:, :, 3] - origin) / 1000
            assert np.all(mid >= starts) and np.all(ends >= mid)
            bs = starts.min(1)
            be = ends.max(1)
            sm = raw[:, 0, 2]
            span = float(be.max())
            sms = np.unique(sm)
            assert len(sms) == 24
            points = np.unique(np.r_[bs, be])
            empty_area = 0.0
            low = 0.0
            for left, right in zip(points[:-1], points[1:]):
                active = np.unique(sm[(bs <= left) & (be > left)]).size
                empty_area += (24 - active) * (right - left)
                if active <= 12:
                    low += right - left
            last = int(be.argmax())
            warp = int(ends[last].argmax())
            vs = jobs[c, last]
            valid = vs[vs >= 0]
            item = dict(
                color=c,
                span_us=span,
                last_block=last,
                last_sm=int(sm[last]),
                last_warp=warp,
                last_vertices=valid.tolist(),
                max_contact_entries=int(counts[valid, 3].max(initial=0)),
                packet_counts=(ranges[c, last, :, 1] - ranges[c, last, :, 0]).tolist(),
                last_warp_material_us=float(mid[last, warp] - starts[last, warp]),
                last_warp_contact_solve_us=float(ends[last, warp] - mid[last, warp]),
                median_block_us=float(np.median(be - bs)),
                start_spread_us=float(bs.max()),
                sm_empty_capacity_percent=empty_area / (24 * span) * 100,
                time_at_most_half_sms_us=low,
            )
            colors.append(item)
            for b in range(55):
                for w in range(4):
                    verts = jobs[c, b, w * 4 : (w + 1) * 4]
                    valid = verts[verts >= 0]
                    rows.append(
                        dict(
                            variant=label,
                            repeat=rep,
                            color=c,
                            block=b,
                            warp=w,
                            sm=int(sm[b]),
                            start_us=float(starts[b, w]),
                            material_end_us=float(mid[b, w]),
                            end_us=float(ends[b, w]),
                            vertices=valid.tolist(),
                            contact_entries=counts[valid, 3].tolist(),
                            tet_incidence=counts[valid, 2].tolist(),
                        )
                    )
        runs.append(colors)
    summary[label] = runs
out = root / "results/small-table-blocktrace-analysis.json"
out.write_text(
    json.dumps(
        dict(
            samples=summary,
            notes=[
                "Three instrumented fixed-Q eight-color samples, all preserved. No material/contact arithmetic changes.",
                "globaltimer quantization observed at1024ns. Boundaries contain measurement instructions; register/resource and parity results in small-table-blocktrace.json.",
                "SM-empty capacity is union of measured block/warp lifetimes, not exact hardware residency or warp stall; separate from NCU scheduler counters.",
            ],
        ),
        indent=2,
    )
    + "\n"
)
with (root / "results/small-table-blocktrace-vertices.csv").open("w") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)

# Select first sample and color4 in both variants; selection exposed, no trimming.
fig, axes = plt.subplots(
    2,
    2,
    figsize=(15, 11),
    gridspec_kw={"width_ratios": [2.15, 1]},
    layout="constrained",
)
fig.suptitle(
    "定位 local 长尾：每个 SM 的真实 block 时间线\n8 worlds · 色 4 · 第 1 次诊断样本 · 55 blocks / 24 SM",
    fontsize=17,
)
for ir, label in enumerate(["global", "table"]):
    ax = axes[ir, 0]
    rr = [
        r
        for r in rows
        if r["variant"] == label and r["repeat"] == 0 and r["color"] == 4
    ]
    sms = sorted({r["sm"] for r in rr})
    mapping = {s: i for i, s in enumerate(sms)}
    starts = {b: min(r["start_us"] for r in rr if r["block"] == b) for b in range(55)}
    lanes = {}
    free = {s: [] for s in sms}
    for b in sorted(range(55), key=lambda b: starts[b]):
        br = [r for r in rr if r["block"] == b]
        s = br[0]["sm"]
        st = starts[b]
        end = max(r["end_us"] for r in br)
        lane = next((i for i, t in enumerate(free[s]) if t <= st), len(free[s]))
        if lane == len(free[s]):
            free[s].append(end)
        else:
            free[s][lane] = end
        lanes[b] = lane
        y = mapping[s] + lane * 0.22
        ax.broken_barh(
            [(st, end - st)], (y, 0.18), facecolors="#cf5a36" if b == 37 else "#5c96ad"
        )
        if end - st > 5:
            ax.text(
                (st + end) / 2,
                y + 0.09,
                str(b),
                va="center",
                ha="center",
                fontsize=7,
                color="white",
            )
    ax.set_yticks([i + 0.18 for i in range(24)], [str(s) for s in sms])
    ax.set_ylabel("SM 编号（同 SM 内分行显示并发 block）")
    ax.set_xlabel("距本色首个 warp 时间戳 / μs")
    ax.set_title(
        ("Direct" if label == "global" else "小表") + "：橙色为最后结束的 block 37",
        loc="left",
    )
    ax.set_ylim(-0.4, 24)
    ax.grid(axis="x", alpha=0.2)
    ax = axes[ir, 1]
    crit = [r for r in rr if r["block"] == 37]
    for r in crit:
        w = r["warp"]
        a = r["start_us"]
        m = r["material_end_us"]
        e = r["end_us"]
        ax.broken_barh(
            [(a, m - a)],
            (w - 0.28, 0.56),
            facecolors="#5c96ad",
            label="初始化＋材料装配" if w == 0 else None,
        )
        ax.broken_barh(
            [(m, e - m)],
            (w - 0.28, 0.56),
            facecolors="#cf5a36",
            label="接触装配＋3×3 求解" if w == 0 else None,
        )
        ax.text(a, w + 0.37, "接触条目 " + str(r["contact_entries"]), fontsize=9)
    ax.set_yticks(range(4), [f"warp {w}" for w in range(4)])
    ax.set_ylim(-0.6, 4.5)
    ax.set_xlabel("与左图使用相同时间原点 / μs")
    ax.set_title("block 37 内部：四个 warp 分开看", loc="left")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
fig.supxlabel(
    "独立时间戳诊断，非 Nsight 原始 kernel 耗时；无新增同步。寄存器数与原版一致，GPU 输出逐项相同。\n条内两个阶段均混合读取与运算，不能再拆成虚构的“等待百分比时间段”。",
    fontsize=10,
)
for ext in ["png", "svg"]:
    fig.savefig(root / f"docs/records/figures/small-table-block-gantt.{ext}", dpi=150)
print(
    json.dumps(
        {
            k: [
                dict(
                    sweep_us=sum(c["span_us"] for c in run),
                    critical=[
                        {
                            f: c[f]
                            for f in [
                                "color",
                                "last_block",
                                "span_us",
                                "last_warp_material_us",
                                "last_warp_contact_solve_us",
                                "sm_empty_capacity_percent",
                            ]
                        }
                        for c in run
                    ],
                )
                for run in v
            ]
            for k, v in summary.items()
        },
        indent=2,
    )
)
