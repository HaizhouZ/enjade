# ruff: noqa: E402
"""Independent saved-trajectory geometry checks; no solver rerun or parameter edits."""

import sys

sys.path[:0] = ["src"]
import argparse
import json
from pathlib import Path

import numpy as np

from vertex_lab.model.body_model import rotation
from vertex_lab.model.scene import Model
from vertex_lab.common.runtime import Tensor


def geometry_checks(m, q, poses, case, impact_windows=(), amplitude_limit_mm=None):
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
        tri = m.data.tri_indices
        if isinstance(tri, Tensor):
            tri = tri.numpy()
        edges, edge_counts = np.unique(
            np.sort(
                np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
            ),
            axis=0,
            return_counts=True,
        )
        if impact_windows:
            boundary = np.unique(edges[edge_counts == 1])
            rest_y = q[0, boundary, 1]
            low, high = float(rest_y.min()), float(rest_y.max())
            tolerance = max((high - low) * 1e-6, 1e-12)
            boundary = boundary[(rest_y <= low + tolerance) | (rest_y >= high - tolerance)]
            if not len(boundary):
                raise ValueError("Impact oscillation requires a cloth boundary")
            amplitude_mm = 0.0
            maximum_swing = None
            for first, last in impact_windows:
                height = q[first : last + 1, :n, 2]
                relative_height = height[:, boundary] - height.mean(axis=1, keepdims=True)
                for vertex, series in zip(boundary, relative_height.T):
                    delta = np.diff(series)
                    moving = np.flatnonzero(delta != 0)
                    if len(moving) < 2:
                        continue
                    sign = np.sign(delta[moving])
                    turns = moving[1:][sign[1:] != sign[:-1]]
                    if len(turns) >= 2:
                        swings = np.abs(np.diff(series[turns]))
                        index = int(np.argmax(swings))
                        value = float(swings[index]) * 1000 / m.units_per_meter
                        if value > amplitude_mm:
                            amplitude_mm = value
                            maximum_swing = [int(vertex), int(first + turns[index]), int(first + turns[index + 1])]
            result["impact_boundary_vertical_peak_to_peak_mm"] = amplitude_mm
            result["impact_frame_windows"] = impact_windows
            result["impact_max_swing_vertex_and_frames"] = maximum_swing
            if amplitude_limit_mm is not None:
                checks["impact_boundary_vertical_oscillation"] = amplitude_mm <= amplitude_limit_mm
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
            min_area_ratio=float(ratio.min()),
            max_area_ratio=float(ratio.max()),
        )
        checks["no_cloth_vertex_inside_box"] = depth <= 2e-5
        if case == "cloth_sandwich":
            checks.update(
                source_min_area=float(ratio.min()) >= 0.6,
                source_max_area=float(ratio.max()) <= 1.5,
            )
    return result, checks


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--impact-frames", type=int, nargs=2, metavar=("FIRST", "LAST"))
    ap.add_argument("--impact-amplitude-limit-mm", type=float)
    args = ap.parse_args()
    path = args.directory
    m = Model.load(path / "model.npz")
    data = np.load(path / "trajectory.npz")
    q = data["q"]
    poses = data["pose"]
    if args.impact_frames is not None:
        first, last = args.impact_frames
        if not 0 <= first < last < len(q):
            ap.error("impact frames must satisfy 0 <= FIRST < LAST < frame count")
    if args.impact_amplitude_limit_mm is not None:
        if args.impact_frames is None or not np.isfinite(args.impact_amplitude_limit_mm) or args.impact_amplitude_limit_mm < 0:
            ap.error("a finite nonnegative amplitude limit requires --impact-frames")
    report = json.loads((path / "report.json").read_text())
    result = dict(case=report["case"], solver_checks_passed=report["passed"])
    impact_windows = []
    amplitude_limit_mm = args.impact_amplitude_limit_mm
    if args.impact_frames is not None:
        impact_windows.append(args.impact_frames)
    elif report["case"] == "two_gripper_grasping":
        run = json.loads((path / "run.json").read_text())
        impact_end = round(run["setup"]["stage_times_s"][4] / run["dt"])
        active = [
            row["frame"]
            for row in report["rows"]
            if row["frame"] <= impact_end and any(row["finger_loaded_contacts"])
        ]
        for frame in active:
            if impact_windows and frame == impact_windows[-1][1] + 1:
                impact_windows[-1][1] = frame
            else:
                impact_windows.append([frame, frame])
        impact_windows = [window for window in impact_windows if window[1] > window[0]]
        amplitude_limit_mm = 2.0
        if not impact_windows:
            raise ValueError("No continuous loaded gripper contact for impact audit")
    values, checks = geometry_checks(
        m, q, poses, report["case"], impact_windows, amplitude_limit_mm
    )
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
