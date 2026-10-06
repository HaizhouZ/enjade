"""Offline physical-quality and Nsight timing evidence for rigid budget trials.

The 20x5 trajectory is a budget reference, not ground truth. SAT and floor tests
are independent of solver contact records; motion differences are diagnostics.
"""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

sys.path[:0] = ["src", "tests/motosim", "tests/body"]
from scenes import build  # noqa: E402
from box_oracle import separating_gap  # noqa: E402
from vertex_lab.body_model import rotation  # noqa: E402


def analyze(path, baseline):
    run = json.loads((path / "run.json").read_text())
    model, _ = build(run["case"])
    data = np.load(path / "trajectory.npz")
    pose = data["pose"]
    mj = run.get("engine") == "newton_mjwarp"
    if mj:
        pose = pose[:, 0][:, :, [0, 1, 2, 6, 3, 4, 5]]
    ground, gaps = [], []
    for state in pose:
        rot = [rotation(p[3:]) for p in state]
        points = [b.points @ r.T + p[:3] for b, r, p in zip(model.bodies, rot, state)]
        ground.append(min(float(p[:, 2].min()) for p in points))
        if len(points) > 1:
            gaps.append(
                min(
                    separating_gap([points[i], points[j]], [rot[i], rot[j]])
                    for i in range(len(points))
                    for j in range(i)
                )
            )
    velocity = np.diff(pose[:, :, :3], axis=0) / run["dt"]
    reference = np.load(baseline / "trajectory.npz")["pose"]
    reference = reference[: len(pose)]
    delta = np.linalg.norm(pose[:, :, :3] - reference[:, :, :3], axis=2)
    dot = np.abs(np.sum(pose[:, :, 3:] * reference[:, :, 3:], axis=2))
    dot /= np.linalg.norm(pose[:, :, 3:], axis=2) * np.linalg.norm(
        reference[:, :, 3:], axis=2
    )
    angle = 2 * np.arccos(np.clip(dot, 0, 1))
    checks = dict(
        complete=run.get("error") is None and len(pose) == run["frames"] + 1,
        finite=bool(np.isfinite(pose).all()),
        no_penetration=min(ground) >= -2e-5 and (not gaps or min(gaps) >= -2e-5),
    )
    if run["case"] == "box_stacking":
        checks["stack_height"] = bool(
            np.allclose(pose[-1, :, 2], [0.0105, 0.031, 0.0515], atol=0.003)
        )
    else:
        checks["landed"] = bool(abs(pose[-1, 0, 2] - 0.1002) < 0.01)
    with sqlite3.connect(path / "profile.sqlite") as c:
        timing = np.asarray(
            c.execute(
                "select (g.end-g.start)/1e6 from CUPTI_ACTIVITY_KIND_GRAPH_TRACE g "
                "join CUPTI_ACTIVITY_KIND_RUNTIME r using(correlationId) "
                "where exists(select 1 from NVTX_EVENTS n where n.text like 'frame/%' "
                "and n.start<=r.start and r.end<=n.end)"
            ).fetchall()
        ).ravel()
    assert len(timing) == run["frames"]
    mean = float(timing.mean()) if checks["complete"] else None
    return dict(
        path=str(path),
        case=run["case"],
        engine=run.get("engine", "vertex_lab"),
        outer=run.get("outer"),
        inner=run.get("inner"),
        dt=run["dt"],
        frames=run["frames"],
        gpu_mean_ms=mean,
        gpu_p95_ms=float(np.percentile(timing, 95)) if mean is not None else None,
        wall_seconds_per_sim_second=mean / (1000 * run["dt"])
        if mean is not None
        else None,
        error=run.get("error"),
        accepted_frames=len(pose) - 1,
        min_floor_mm=1000 * min(ground),
        min_box_gap_mm=1000 * min(gaps) if gaps else None,
        final_heights_mm=(1000 * pose[-1, :, 2]).tolist(),
        max_center_delta_vs_20x5_mm=1000 * float(delta.max()),
        final_center_delta_vs_20x5_mm=1000 * float(delta[-1].max()),
        max_angle_delta_vs_20x5_deg=float(np.rad2deg(angle.max())),
        tail_peak_speed_m_s=float(
            np.linalg.norm(velocity[-max(1, len(velocity) // 5) :], axis=2).max()
        ),
        checks=checks,
        passed=all(checks.values()),
    )


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--mj-root", type=Path)
    a = p.parse_args()
    rows = []
    for file in sorted(a.root.glob("*/run.json")):
        run = json.loads(file.read_text())
        if not (file.parent / "profile.sqlite").exists():
            continue
        rows.append(analyze(file.parent, a.root / f"{run['case']}-o20i5"))
    if a.mj_root:
        for case in ("box_stacking", "free_flyer_drop"):
            rows.append(analyze(a.mj_root / f"mjw-{case}-w1", a.root / f"{case}-o20i5"))
    (a.root / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(
            Path(r["path"]).name,
            r["gpu_mean_ms"],
            r["passed"],
            f"floor={r['min_floor_mm']:.6f}mm",
            r["final_heights_mm"],
            f"max delta={r['max_center_delta_vs_20x5_mm']:.4f}mm",
            f"tail speed={r['tail_peak_speed_m_s']:.5f}m/s",
        )


if __name__ == "__main__":
    main()
