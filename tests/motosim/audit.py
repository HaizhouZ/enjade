# ruff: noqa: E402
"""Independent saved-trajectory geometry checks; no solver rerun or parameter edits."""

import sys

sys.path[:0] = ["src"]
import argparse
import json
from pathlib import Path
import numpy as np
from vertex_lab.model.model import Model
from vertex_lab.model.body_model import rotation


def geometry_checks(m, q, poses, case):
    """Evaluate geometry only; this does not certify contact loads or convergence."""
    result = {}
    checks = {}
    n = m.soft_vertex_count
    if n:
        depth = 0.0
        for vertices, pose in zip(q, poses):
            for b, p in zip(m.bodies, pose):
                local = (vertices[:n] - p[:3]) @ rotation(p[3:])
                inside = np.minimum(
                    local - b.points.min(0), b.points.max(0) - local
                ).min(1)
                depth = max(depth, float(inside.max()))
        tri = m.data["tri_indices"]
        edges = np.unique(
            np.sort(
                np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
            ),
            axis=0,
        )
        length = np.linalg.norm(q[:, edges[:, 0]] - q[:, edges[:, 1]], axis=2)
        strain = float(abs(length / length[:1] - 1).max())
        vertices = q[:, tri]
        area = np.linalg.norm(
            np.cross(
                vertices[:, :, 1] - vertices[:, :, 0],
                vertices[:, :, 2] - vertices[:, :, 0],
            ),
            axis=2,
        )
        ratio = area / area[:1]
        result.update(
            max_vertex_inside_box_m=depth,
            max_edge_strain=strain,
            min_area_ratio=float(ratio.min()),
            max_area_ratio=float(ratio.max()),
        )
        checks["no_cloth_vertex_inside_box"] = depth <= 2e-5
        if case in ("two_gripper_grasping", "cloth_sandwich"):
            checks.update(
                source_edge_strain=strain <= 0.25,
                source_min_area=float(ratio.min()) >= 0.6,
                source_max_area=float(ratio.max()) <= 1.5,
            )
    return result, checks


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    path = args.directory
    m = Model.load(path / "model.npz")
    data = np.load(path / "trajectory.npz")
    q = data["q"]
    poses = data["pose"]
    report = json.loads((path / "report.json").read_text())
    result = dict(case=report["case"], solver_checks_passed=report["passed"])
    values, checks = geometry_checks(m, q, poses, report["case"])
    result.update(values)
    result["geometry_checks"] = checks
    result["passed"] = bool(report["passed"] and all(checks.values()))
    result["scope"] = (
        "vertex-inside-box and material distortion; not a complete triangle-intersection proof or MotoSim convergence-statistic equivalence"
    )
    (path / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
