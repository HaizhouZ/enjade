"""Plot measured boundary pulses and resulting velocities without modifying them."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser(__doc__)
p.add_argument("trace", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
x = json.loads(a.trace.read_text())
rows = x["rows"]
time = np.array([r["frame"] - 1 + r["substep"] / 4 for r in rows])
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
axes[0].plot(
    time,
    [r["root_displacement_m"] * 1000 for r in rows],
    ".-",
    label="Root displacement per substep",
)
axes[0].set_ylabel("Root step (mm)")
axes[1].plot(
    time,
    [r["solved"]["witness_velocity_m_s"][0][2] for r in rows],
    ".-",
    label="Free vertex 6212, solved vertical velocity",
)
axes[1].plot(
    time,
    np.array([r["root_displacement_m"] for r in rows]) / x["dt"],
    "--",
    label="Root step / substep duration (root stored velocity is zero)",
)
axes[1].set_ylabel("Velocity (m/s)")
axes[2].plot(
    time,
    [r["solved"]["min_J"] for r in rows],
    ".-",
    label="Minimum tet volume ratio after solve",
)
axes[2].axhline(0, color="black", lw=0.8)
axes[2].set_ylabel("Minimum J")
axes[2].set_xlabel("Frame coordinate (four physical substeps per frame)")
for ax in axes:
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="best")
fig.suptitle(
    "Unmodified local-reference runtime: h = 1/480 s, 100 sweeps\nFrame target assigned at first substep, then held; this is a diagnostic trajectory"
)
a.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.output, dpi=160)
