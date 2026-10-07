"""Summarize the controlled library PSD comparison and Nsight captures."""

import json
from pathlib import Path
import sqlite3
import subprocess

import numpy as np

from summarize_franka_attribution import summarize

ROOT = Path("results/library-psd-comparison")
METHODS = (
    "analytic",
    "old-normal",
    "motosim-structured",
    "libuipc-analytic",
    "ipc-abs-analytic",
)


def nsight(path, replays):
    database = path.with_suffix(".sqlite")
    subprocess.run(
        [
            "nsys",
            "export",
            "--type",
            "sqlite",
            "--force-overwrite=true",
            "-o",
            str(database),
            str(path.with_suffix(".nsys-rep")),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    db = sqlite3.connect(database)
    kernels = db.execute(
        "select start,end,correlationId from CUPTI_ACTIVITY_KIND_KERNEL where graphNodeId != 0"
    ).fetchall()
    assert kernels
    launches = {}
    for start, end, correlation in kernels:
        launches.setdefault(correlation, []).append((start, end))
    assert len(launches) == replays, (path, len(launches), replays)
    spans = [
        (max(e for s, e in rows) - min(s for s, e in rows)) / 1e6
        for rows in launches.values()
    ]
    result = dict(
        kernel_sum_ms=sum(e - s for s, e, c in kernels) / 1e6 / replays,
        graph_span_ms=float(np.mean(spans)),
        kernels_per_replay=len(kernels) / replays,
        graph_replays=replays,
        database=str(database),
    )
    db.close()
    return result


def main():
    result = {}
    reference = Path("results/franka-fixture-attribution/replay-9b72057")
    original_model = np.load(reference / "model.npz")
    original_trajectory = np.load(reference / "trajectory.npz")
    curves = {}
    early = {}
    for name in METHODS:
        path = ROOT / name
        report = json.loads((path / "run/report.json").read_text())
        pre = json.loads((path / "precontact/report.json").read_text())
        model = np.load(path / "run/model.npz")
        trajectory = np.load(path / "run/trajectory.npz")
        assert set(model.files) == set(original_model.files)
        for key in model.files:
            np.testing.assert_array_equal(model[key], original_model[key])
        np.testing.assert_array_equal(trajectory["q"][0], original_trajectory["q"][0])
        np.testing.assert_array_equal(
            trajectory["control"], original_trajectory["control"]
        )
        np.testing.assert_array_equal(trajectory["dt"], original_trajectory["dt"])
        strain = summarize(path / "run")
        curves[name] = strain
        pq = np.load(path / "precontact/trajectory.npz")["q"]
        pm = np.load(path / "precontact/model.npz")
        pn = int(pm["tri_indices"].max()) + 1
        z = pq[:, :pn, 2].astype(float)
        early[name] = (
            np.sqrt(np.mean((z - z.mean(axis=1, keepdims=True)) ** 2, axis=1)) * 1000
        )
        gravity_energy = float(
            np.sum(pm["particle_mass"][:pn].astype(float) * 9.81 * pm["rest"][:pn, 2])
        )
        row = dict(
            grasp=report["grasp_passed"],
            error=report["error"],
            frames=report["frames"],
            peak_stretch=strain["peak_stretch"],
            peak_frame=strain["peak_frame"],
            max_p99=strain["max_p99"],
            max_area_above10pct=strain["max_area_above10pct"],
            early_z_range_mm=float(np.ptp(z, axis=1).max() * 1000),
            early_centered_z_rms_mm=float(early[name].max()),
            early_membrane_energy_uJ=pre["max_membrane_J"] * 1e6,
            early_initial_gravity_uJ=gravity_energy * 1e6,
            early_energy_guard_passed=pre["max_membrane_J"] <= gravity_energy,
            frame60_nsight=nsight(path / "profile", 1),
            fixed_state_material_nsight=nsight(path / "material-profile", 10),
        )
        benchmark = json.loads((path / "material-profile.json").read_text())
        row["material_inputs_sha256"] = benchmark["inputs_sha256"]
        result[name] = row
    assert len({r["material_inputs_sha256"] for r in result.values()}) == 1
    (ROOT / "comparison.json").write_text(json.dumps(result, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name in METHODS:
        axes[0].plot(curves[name]["maximum"], label=name, linewidth=1)
        axes[1].plot(curves[name]["p99"], label=name, linewidth=1)
        axes[2].plot(early[name], label=name, linewidth=1)
    for ax, title in zip(
        axes,
        (
            "20x5 grasp: max principal stretch",
            "20x5 grasp: P99 principal stretch",
            "Original20x10 startup: centered height RMS (mm)",
        ),
    ):
        ax.set_title(title)
        ax.set_xlabel("Frame")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "comparison.png", dpi=150)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
