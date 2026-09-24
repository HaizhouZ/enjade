"""Physical comparison to the recorded local Newton run; plotting outside timings."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def run(args):
    native_settings = json.loads((args.native / "settings.json").read_text())
    hashes = {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
        for p, h in native_settings["sources"].items()
    }
    assert all(hashes.values()), "Recorded native sources changed"
    ours = json.loads((args.run / "metrics.json").read_text())
    native = [
        json.loads(line)
        for line in (args.native / "steps.jsonl").read_text().splitlines()
    ]
    summaries = {}
    for name, rows in [("TileLang", ours), ("Local Newton", native)]:
        hold = [r for r in rows if r["frame"] >= 156]
        summaries[name] = dict(
            frames=len(rows),
            bilateral_loaded_hold_frames=sum(all(r["loaded_contacts"]) for r in hold),
            hold_frames=len(hold),
            min_hold_max_cloth_z_mm=min(
                (r["cloth_max_z_mm"] for r in hold), default=None
            ),
            min_tet_volume_ratio=min(r["min_tet_volume_ratio"] for r in rows),
            max_contact_depth_mm=max(r["max_contact_depth_mm"] for r in rows),
            final_cloth_mean_z_mm=rows[-1]["cloth_mean_z_mm"],
            final_cloth_max_z_mm=rows[-1]["cloth_max_z_mm"],
            physical_validation="failed: inverted tetrahedra and no bilateral loaded hold",
        )
    result = dict(
        sources_match=hashes,
        summary=summaries,
        scope="Same exported geometry, material arrays, colors, targets and physical budgets. Native is a recorded run with current source hashes. Contact order/roundoff can diverge; numerical completion is not grasp certification. No geometric intersection certificate.",
    )
    (args.run / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    fields = [
        ("cloth_max_z_mm", "Cloth highest point (mm)"),
        ("cloth_mean_z_mm", "Cloth mean height (mm)"),
        ("normal_force_sum_N", "Cloth-finger normal force (N)"),
        ("loaded_contacts", "Smaller bilateral loaded count"),
        ("min_tet_volume_ratio", "Minimum tet volume / rest"),
        ("max_contact_depth_mm", "Maximum cloth-finger depth (mm)"),
    ]
    for ax, (field, label) in zip(axes.flat, fields):
        for name, rows in [("TileLang", ours), ("Local Newton", native)]:
            values = [
                sum(r[field])
                if field == "normal_force_sum_N"
                else min(r[field])
                if field == "loaded_contacts"
                else r[field]
                for r in rows
            ]
            ax.plot([r["frame"] for r in rows], values, label=name, lw=1.2)
        ax.set(xlabel="Frame", ylabel=label)
        ax.grid(alpha=0.2)
        ax.axvline(156, c="gray", ls=":", lw=1)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(args.run / "comparison.png", dpi=150)
    plt.close(fig)
    with np.load(args.run / "trajectory.npz") as a:
        q = a["q"]
        tri = a["tri"]
        group = a["group"]
    with np.load(args.native / "all-particles.npz") as a:
        nq = a["q"]
    ids = [62, 110, 204]
    bounds = np.concatenate([q[ids].reshape(-1, 3), nq[ids].reshape(-1, 3)]) * 1000
    lo, hi = bounds.min(0) - 10, bounds.max(0) + 10
    fig = plt.figure(figsize=(13, 8))
    for row, (name, history) in enumerate([("TileLang", q), ("Local Newton", nq)]):
        for col, frame in enumerate(ids):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            for g, color in enumerate(["#79bcdc", "#dd986e", "#b39ad4"]):
                faces = tri[group[tri[:, 0]] == g]
                ax.add_collection3d(
                    Poly3DCollection(
                        history[frame][faces] * 1000, facecolor=color, edgecolor="none"
                    )
                )
            ax.set(
                xlim=(lo[0], hi[0]),
                ylim=(lo[1], hi[1]),
                zlim=(lo[2], hi[2]),
                title=f"{name} | frame {frame}",
                zlabel="mm",
            )
            ax.set_box_aspect(hi - lo)
            ax.view_init(23, -64)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.run / "motion.png", dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument(
        "--native",
        type=Path,
        default=Path(
            "/home/harper/Documents/moto_sim/build/newton_dat_soft_gripper_2026-09-24/color_0"
        ),
    )
    run(p.parse_args())
