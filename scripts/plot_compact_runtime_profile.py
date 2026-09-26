"""Render actual CUDA-event intervals; nested local stages are not summed."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("docs/records")
report = json.loads((root / "compact-runtime-profile-results.json").read_text())
timeline = report["sweep26_timeline"]
plt.rcParams["svg.fonttype"] = "none"
fig, axes = plt.subplots(2, 1, figsize=(11, 8), layout="constrained")
values = sorted(
    {
        **report["nonoverlapping_stage_ms"],
        "unwrapped intervals": report["unwrapped_gpu_ms"],
    }.items(),
    key=lambda x: -x[1],
)
ax = axes[0]
bars = ax.barh([x[0] for x in values], [x[1] for x in values], color="#357ca5")
ax.invert_yaxis()
ax.bar_label(bars, fmt="%.2f ms", padding=4)
ax.set_xlim(0, max(x[1] for x in values) * 1.22)
ax.set_xlabel("Instrumented GPU time per complete 50-sweep substep (ms)")
ax.set_title("8 worlds x 6603 vertices | compact2 full runtime")
ax.spines[["top", "right"]].set_visible(False)
local = [x for x in timeline if x["stage"] == "solver local"]
apply = [x for x in timeline if x["stage"] == "solver apply"]
start = local[0]["start_us"]
stop = apply[-1]["start_us"] + apply[-1]["duration_us"]
stages = [
    "compact contact_response",
    "compact uniform",
    "compact generic",
    "solver dat",
    "compact apply",
]
labels = [
    "Contact response",
    "Material/local uniform",
    "Material/local generic",
    "DAT",
    "Apply + Q16",
]
colors = ["#6c5b7b", "#277da8", "#56a090", "#f1a340", "#c85252"]
ax = axes[1]
for y, (stage, color) in enumerate(zip(stages, colors)):
    intervals = [
        (x["start_us"] - start, x["duration_us"])
        for x in timeline
        if x["stage"] == stage and start <= x["start_us"] < stop
    ]
    ax.broken_barh(intervals, (y - 0.32, 0.64), facecolors=color)
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
ax.set_xlim(0, stop - start)
ax.set_xlabel("Time from first local call in sweep 26 (microseconds)")
ax.set_title("Observed CUDA-event intervals: uniform/generic overlap")
ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    f"Events add overhead: plotted replay {report['stage_replay_gpu_ms']:.2f} ms; "
    f"paired normal GPU {report['paired_gpu_ms']:.2f} ms\n"
    "Stage spans include memory + arithmetic + scheduling; they are not stall percentages.",
    fontsize=11,
)
(root / "figures").mkdir(exist_ok=True)
for suffix in ("png", "svg"):
    path = root / "figures" / ("compact-runtime-profile." + suffix)
    fig.savefig(path, dpi=160)
    if suffix == "svg":
        path.write_text(
            "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        )
