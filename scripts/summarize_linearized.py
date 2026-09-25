"""Compact evidence and plots; no plotting included in physics timings."""

import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def run():
    states = read("results/linearized-states.json")
    fields = [
        ("complete_ms_p50", "Complete substep (ms)"),
        ("force_residual_max_N", "Max nonlinear force residual (N)"),
        ("force_residual_rms_N", "RMS nonlinear force residual (N)"),
        ("max_contact_depth_mm", "Cloth-finger penetration (mm)"),
        ("min_tet_volume_ratio", "Min tet volume / rest"),
        ("negative_tets", "Inverted tetrahedra"),
        ("max_speed_m_per_s", "Max speed (m/s)"),
        ("kinetic_energy_J", "Kinetic energy (J)"),
        ("cloth_mean_z_mm", "Cloth mean height (mm)"),
        ("cloth_max_z_mm", "Cloth max height (mm)"),
        ("normal_force_sum_N", "Cloth-finger normal force (N)"),
        ("loaded_contacts", "Minimum bilateral loaded contacts"),
    ]
    for state in states:
        fig, axes = plt.subplots(4, 3, figsize=(13, 12))
        for ax, (key, label) in zip(axes.flat, fields):
            for mode in ("native", "linearized"):
                rows = sorted(
                    [r for r in state["rows"] if r["mode"] == mode],
                    key=lambda r: r["sweeps"],
                )
                ys = [
                    sum(r[key])
                    if key == "normal_force_sum_N"
                    else min(r[key])
                    if key == "loaded_contacts"
                    else r[key]
                    for r in rows
                ]
                ax.plot([r["sweeps"] for r in rows], ys, "o-", label=mode)
            ax.set(xlabel="Sweeps", ylabel=label)
            ax.grid(alpha=0.2)
        axes[0, 0].legend()
        fig.suptitle(
            f"Same incoming state {state['frame']} | dt=1/480 | original nonlinear residual"
        )
        fig.tight_layout()
        fig.savefig(ROOT / f"results/linearized-state-{state['frame']}.png", dpi=140)
        plt.close(fig)
    dynamic = []
    histories = []
    for folder in (
        "linearized-dynamic-native",
        "linearized-dynamic-1",
        "linearized-dynamic-8",
    ):
        summary = read(f"results/{folder}/summary.json")
        rows = read(f"results/{folder}/metrics.json")
        hold = [r for r in rows if r["frame"] >= 156]
        dynamic.append(
            dict(
                folder=folder,
                status=summary["status"],
                frames=summary["frames_completed"],
                worlds=summary["worlds"],
                batch_ms_p50=summary["complete_substep_ms_p50"],
                aggregate_world_substeps_s=summary["world_substeps_per_second"],
                first_inversion_frame=next(
                    (r["frame"] for r in rows if r["negative_tets"]), None
                ),
                worst_volume_ratio=summary["worst_min_tet_volume_ratio"],
                worst_depth_mm=summary["worst_contact_depth_mm"],
                bilateral_loaded_frames=sum(all(r["loaded_contacts"]) for r in hold),
                hold_frames=len(hold),
                world_position_difference_m=summary.get("world_position_difference_m"),
            )
        )
        with np.load(ROOT / f"results/{folder}/trajectory.npz") as a:
            histories.append({k: a[k].copy() for k in a.files})
    ids = [62, 110, 204]
    if all(len(h["q"]) > max(ids) for h in histories):
        points = np.concatenate([h["q"][ids].reshape(-1, 3) for h in histories]) * 1000
        lo, hi = points.min(0) - 10, points.max(0) + 10
        fig = plt.figure(figsize=(13, 11))
        for row, (name, h) in enumerate(
            zip(
                ("Native1world", "Linearized1world", "Linearized8world / world0"),
                histories,
            )
        ):
            for col, frame in enumerate(ids):
                ax = fig.add_subplot(3, 3, row * 3 + col + 1, projection="3d")
                for g, color in enumerate(("#79bcdc", "#dd986e", "#b39ad4")):
                    faces = h["tri"][h["group"][h["tri"][:, 0]] == g]
                    ax.add_collection3d(
                        Poly3DCollection(
                            h["q"][frame][faces] * 1000,
                            facecolor=color,
                            edgecolor="none",
                        )
                    )
                ax.set(
                    xlim=(lo[0], hi[0]),
                    ylim=(lo[1], hi[1]),
                    zlim=(lo[2], hi[2]),
                    title=f"{name} | {frame}",
                    zlabel="mm",
                )
                ax.set_box_aspect(hi - lo)
                ax.view_init(23, -64)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(ROOT / "results/linearized-motion.png", dpi=140)
        plt.close(fig)
    paired = read("results/linearized-paired-quiet.json")
    concise = []
    for r in paired:
        concise.append(
            {
                k: r[k]
                for k in (
                    "worlds",
                    "frame",
                    "sweeps",
                    "repeats",
                    "uncached",
                    "cached",
                    "max_paired_position_difference_m",
                    "median_paired_complete_saving_ms",
                    "extra_bytes",
                    "plan_seconds",
                    "setup_seconds",
                )
            }
        )
        for mode in ("uncached", "cached"):
            concise[-1][mode].pop("counts", None)
    files = [
        "src/vertex_lab/linearized_material.py",
        "src/vertex_lab/tile_linearized.py",
        "src/vertex_lab/tile_sweep.py",
        "src/vertex_lab/runtime.py",
        "scripts/profile_linearized.py",
        "scripts/summarize_linearized.py",
        "tests/check_linearized.py",
        "tests/check_linearized_small.py",
        "tests/check_linearized_lifecycle.py",
        "tests/linearized_reference.py",
        "scripts/evaluate_linearized.py",
        "scripts/compare_material_cache.py",
        "scripts/simulate_grasp.py",
    ]
    result = dict(
        algorithm="Element material force and approximate tangent refreshed every sweep; factored full coupling through colors, only vertex diagonal assembled. Original current contact and per-color DAT. Independent experimental path, not default.",
        sources={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
        validation=dict(
            native=read("results/linearized-check.json"),
            small=read("results/linearized-small.json"),
            lifecycle=read("results/linearized-lifecycle.json"),
        ),
        same_state=states,
        paired=concise,
        stage_diagnostics=read("results/linearized-stages-final.json"),
        dynamic=dynamic,
        limits=[
            "Default remains native;1ms full50-sweep batch target is unmet.",
            "No same-trajectory claim: this is a different iteration; dynamic atomic-order divergence remains.",
            "Paired final timing temporarily suspends the existing Viser example, then resumes it; desktop graphics and unlocked clocks remain. Same-state timing and earlier prototype timings had the viewer live.",
            "Stage events add graph nodes and substantially perturb latency; use only as bottleneck attribution, not complete-performance measurements.",
            "Endpoint force residual uses original nonlinear material plus the last solve contact geometry, not newly detected endpoint contact or a certified KKT solution.",
            "Numerical completion/capture is not successful grasp.",
        ],
        commands=[
            ".venv/bin/python tests/check_linearized.py",
            ".venv/bin/python tests/check_linearized_small.py",
            ".venv/bin/python tests/check_linearized_lifecycle.py",
            ".venv/bin/python scripts/evaluate_linearized.py",
            ".venv/bin/python scripts/compare_material_cache.py --kind linearized --worlds 1 8 --repeats 21 --output results/linearized-paired-quiet.json",
            ".venv/bin/python scripts/profile_linearized.py --output results/linearized-stages-final.json",
            ".venv/bin/python scripts/simulate_grasp.py --pipeline linearized --sweeps 50 --worlds 1 --output results/linearized-dynamic-1",
            ".venv/bin/python scripts/simulate_grasp.py --pipeline linearized --sweeps 50 --worlds 8 --output results/linearized-dynamic-8",
        ],
    )
    (ROOT / "docs/records/linearized-results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        json.dumps(
            dict(
                paired=[
                    (
                        r["worlds"],
                        r["uncached"]["complete_ms"]["p50"],
                        r["cached"]["complete_ms"]["p50"],
                    )
                    for r in paired
                ],
                dynamic=dynamic,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
