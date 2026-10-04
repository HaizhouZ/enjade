# ruff: noqa: E402
"""Analyze existing trajectories and read-only Newton sweep traces."""

import sys

sys.path.insert(0, "src")
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vertex_lab.model import Model

root = Path("results/newton-sandwich")
m = Model.load(root / "k1600/model.npz")
n = m.soft_vertex_count
t = m.data["tri_indices"]
e = np.unique(
    np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0
)
rest = np.linalg.norm(m.rest[e[:, 0]] - m.rest[e[:, 1]], axis=1)
labels = {
    "k1600": "k0=1600 original",
    "repeat-k1600": "k0=1600 repeat (no probes)",
    "trace-k1600": "k0=1600 read-only trace",
    "default": "k0=100 original",
    "trace-default": "k0=100 read-only trace",
}
cases = {}
summary = {}
for name, label in labels.items():
    q = np.load(root / name / "trajectory.npz")["q"]
    length = np.linalg.norm(q[:, e[:, 0]] - q[:, e[:, 1]], axis=2) / rest
    cases[name] = (q, length)
    summary[name] = dict(
        label=label,
        frames=len(q) - 1,
        max_length_ratio=float(length.max()),
        final_max_length_ratio=float(length[-1].max()),
        lower_box_min_z_m=float(q[:, n : n + 8, 2].min()),
    )
reference = cases["k1600"][0]
repeat = cases["repeat-k1600"][0]
delta = np.linalg.norm(repeat - reference, axis=2).max(1)
summary["repeat_difference"] = dict(
    frame5_m=float(delta[5]), frame11_m=float(delta[11]), full_max_m=float(delta.max())
)
trace = json.loads((root / "trace-start-default/sweep-trace.json").read_text())
summary["default_ground_starts"] = trace["frame_starts"]
summary["scope"] = (
    "Replays retain same parameters but are not bitwise identical. Post-dual lambda is reported as stored contact multiplier, not an extra force evaluation. No production changes or controlled global/GS/DAT ablation."
)
(root / "research-findings.json").write_text(json.dumps(summary, indent=2) + "\n")
fig, axs = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
for name in ["k1600", "repeat-k1600", "trace-k1600"]:
    q, lengths = cases[name]
    axs[0, 0].semilogy(np.arange(len(q)), lengths.max(1), label=labels[name])
axs[0, 0].set(
    title="Same k0=1600: one good-looking run is not robust",
    ylabel="Maximum edge / rest (log)",
    xlabel="Frame",
)
axs[0, 0].legend(fontsize=8)
for name in ["k1600", "default"]:
    q, _ = cases[name]
    axs[0, 1].plot(
        np.arange(len(q)), q[:, n : n + 8, 2].min(1) * 1000, label=labels[name]
    )
axs[0, 1].axhline(0, color="black", ls=":")
axs[0, 1].set(
    title="Lower box also penetrates the floor",
    ylabel="Lowest lower-box vertex z (mm)",
    xlabel="Frame",
)
axs[0, 1].legend(fontsize=9)
starts = trace["frame_starts"]
f = [r["frame"] for r in starts]
ends = [r for r in trace["rows"] if r["sweep"] == 20]
axs[1, 0].plot(
    f,
    [r["lambda_on_lower_N"][2] for r in starts],
    "o-",
    label="Restored lambda at step start",
)
axs[1, 0].plot(
    [r["frame"] for r in ends],
    [r["ground_lambda_on_lower_N"][2] for r in ends],
    "o-",
    label="Lambda after 20 sweeps",
)
axs[1, 0].axhline(5 * 9.81, color="black", ls="--", label="Lower-box weight = 49.05 N")
axs[1, 0].set(
    title="k0=100: support history repeatedly lost",
    xlabel="Frame",
    ylabel="Ground multiplier on lower box, z (N)",
)
axs[1, 0].legend(fontsize=8)
axs[1, 1].plot(
    f, [r["matched_ground_rows"] for r in starts], "o-", label="Matched ground contacts"
)
axs[1, 1].plot(
    f, [r["ground_rows"] for r in starts], ls="--", label="Existing ground contacts"
)
axs[1, 1].set(
    title="Warmstart enabled does not mean history survives",
    xlabel="Frame",
    ylabel="Contact count",
    ylim=(-0.2, 4.5),
)
axs[1, 1].legend(fontsize=9)
for ax in axs.flat:
    ax.grid(alpha=0.2)
fig.suptitle(
    "Newton local AVBD investigation | same scene, 20 sweeps, dt=0.01 s, beta=1000"
)
fig.savefig(root / "research-findings.png", dpi=170)
plt.close(fig)
print(
    json.dumps(
        {k: v for k, v in summary.items() if k != "default_ground_starts"}, indent=2
    )
)
