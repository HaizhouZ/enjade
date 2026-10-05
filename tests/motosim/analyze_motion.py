# ruff: noqa: E402
"""Compare accepted cloth motion; acceleration alone is not a correctness test."""

import sys
from pathlib import Path

sys.path.insert(0, "src")
import argparse
import json
import numpy as np
from vertex_lab.model import Model


def measure(directory, start_time):
    model = Model.load(directory / "model.npz")
    saved = np.load(directory / "trajectory.npz")
    if model.soft_vertex_count == 0:
        raise ValueError("A cloth trajectory is required")
    q = saved["q"][:, : model.soft_vertex_count].astype(float) / model.units_per_meter
    dt = float(saved["dt"])
    if len(q) < 3:
        raise ValueError("At least three saved frames are required")
    t = np.arange(len(q)) * dt
    acceleration = np.diff(q, n=2, axis=0) / dt**2
    rms = np.sqrt(np.mean(np.sum(acceleration**2, axis=2), axis=1))
    window = t[2:] >= start_time - 1e-12
    if not window.any():
        raise ValueError("The requested motion window is empty")
    triangles = model.data["tri_indices"]
    edges = np.unique(
        np.sort(
            np.concatenate(
                [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
            ),
            axis=1,
        ),
        axis=0,
    )
    lengths = np.linalg.norm(q[:, edges[:, 0]] - q[:, edges[:, 1]], axis=2)
    ratios = lengths / lengths[:1]
    result = dict(
        directory=str(directory.resolve()),
        units="SI; finite differences of accepted anchor at physical dt",
        caveat="Acceleration includes genuine impact and driven motion; not an acceptance criterion",
        cloth_vertices=model.soft_vertex_count,
        steps=len(q) - 1,
        dt_s=dt,
        window_start_s=start_time,
        window_first_frame=int(np.flatnonzero(window)[0] + 2),
        rms_acceleration_m_s2=float(np.sqrt(np.mean(rms[window] ** 2))),
        peak_rms_acceleration_m_s2=float(rms[window].max()),
        full_peak_rms_acceleration_m_s2=float(rms.max()),
        max_edge_ratio=float(ratios.max()),
        min_edge_ratio=float(ratios.min()),
        max_height_mm=float(q[t >= start_time - 1e-12, :, 2].max() * 1000),
    )
    (directory / "motion.json").write_text(json.dumps(result, indent=2) + "\n")
    return result, (t, q[:, :, 2], rms, ratios)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--start-time", type=float, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    records = []
    for directory in ([args.reference] if args.reference else []) + [args.directory]:
        records.append(measure(directory, args.start_time))
    print(json.dumps([r[0] for r in records], indent=2))
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for record, (time, height, rms, ratios) in records:
            label = Path(record["directory"]).name
            axes[0].plot(time, height.max(axis=1) * 1000, label=label)
            axes[1].plot(time[2:], rms, label=label)
            axes[2].plot(time, ratios.max(axis=1), label=label)
        for ax, label in zip(
            axes, ("Cloth max z (mm)", "RMS acceleration (m/s²)", "Max edge ratio")
        ):
            ax.set_ylabel(label)
            ax.axvline(args.start_time, color="grey", linestyle="--")
            ax.grid(alpha=0.25)
            ax.legend()
        axes[-1].set_xlabel("Physical time (s)")
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=140)


if __name__ == "__main__":
    main()
