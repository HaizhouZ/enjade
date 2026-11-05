"""Check the saved anchor trajectory, independently of solver completion."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model.scene import Model
from grasp_input import verify_saved_input


def assess(path):
    report = json.loads((path / "report.json").read_text())
    verify_saved_input(path, report)
    model = Model.load(path / "model.npz")
    with np.load(path / "trajectory.npz") as data:
        q = data["q"].astype(np.float64) / model.units_per_meter
    with np.load(path / "motion.npz") as data:
        group = data["group"].copy()
    patch = (
        (group == 0)
        & (abs(q[0, :, 0] - 0.22) <= 0.01)
        & (abs(q[0, :, 1] + 0.175) <= 0.01)
    )
    if not patch.any():
        raise ValueError("This assessment requires the original grasp geometry")
    height = np.median(q[:, patch, 2], axis=1) * 1000
    hold = [r for r in report["rows"] if 156 <= r["frame"] <= 204]
    complete = (
        report["status"] == "complete"
        and report["completed_frames"] >= 204
        and len(q) == report["completed_frames"] + 1
        and [r["frame"] for r in report["rows"]]
        == list(range(1, report["completed_frames"] + 1))
        and bool(np.isfinite(q).all())
    )
    lifted = complete and bool(np.all(height[156:205] >= 50))
    bilateral = len(hold) == 49 and all(all(r["loaded_contacts"]) for r in hold)
    inverted = max((r["negative_tets"] for r in report["rows"]), default=0)
    roots = max((r["max_root_error_m"] for r in report["rows"]), default=0)
    # Rest-edge stretch is descriptive, not a substitute for collision checks.
    tri = model.data["tri_indices"]
    tri = tri[(group[tri] == 0).all(1)]
    edges = np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
    rest = model.rest.astype(np.float64) / model.units_per_meter
    length = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    stretch = np.linalg.norm(q[:, edges[:, 0]] - q[:, edges[:, 1]], axis=2) / length
    result = dict(
        profile_id=report.get("profile_id", "legacy-unidentified"),
        model_physics_sha256=report.get("model_physics_sha256"),
        metrics_world=0,
        complete=complete,
        patch_lifted_through_hold=lifted,
        bilateral_contact_through_hold=bilateral,
        no_inverted_finger_tets=inverted == 0,
        budget=dict(
            outer=report["outer"],
            inner=report["inner"],
            rf=report["rf"],
            dt=report["dt"],
            substeps=report["substeps"],
        ),
        criterion="Original cloth patch median z >= 50 mm and bilateral loaded contact at every frame 156..204; no inverted finger tetrahedra or root error above 10 um. Requires separate visual inspection; not a collision-free certificate.",
        tracked_patch_vertices=int(patch.sum()),
        min_hold_patch_height_mm=float(height[156:205].min())
        if len(height) > 156
        else None,
        final_patch_height_mm=float(height[-1]),
        bilateral_hold_frames=sum(all(r["loaded_contacts"]) for r in hold),
        hold_frames=len(hold),
        max_inverted_tets=inverted,
        max_root_error_m=roots,
        max_cloth_edge_stretch=float(stretch.max()),
        final_cloth_edge_stretch_p99=float(np.quantile(stretch[-1], 0.99)),
        passed=bool(lifted and bilateral and inverted == 0 and roots <= 1e-5),
    )
    (path / "assessment.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = assess(args.directory)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
