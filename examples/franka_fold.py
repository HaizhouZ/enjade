"""Dynamic Franka corner fold; joint references only, no cloth attachments."""

# ruff: noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(__doc__)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--source", type=Path, default=ROOT / "src")
p.add_argument("--frames", type=int)
p.add_argument("--folds", type=int, choices=(1, 2), default=1)
p.add_argument(
    "--contact-reference-area",
    type=float,
    default=0.0,
    help="Fixed area in m^2; zero retains legacy per-contact response",
)
p.add_argument(
    "--grid", type=int, default=41, help="Resolution only; physical inputs stay fixed"
)
p.add_argument("--coarse-modes", type=int, default=0, help="Cloth topology modes per coordinate for PCG")
p.add_argument("--pd-cloth", action="store_true", help="Use PD membrane and bending assembly")
a = p.parse_args()
if a.frames is None:
    a.frames = 1260 if a.folds == 2 else 600
if a.grid < 2 or a.frames < 1:
    p.error("grid must be >= 2 and frames must be positive")
sys.path[:0] = [str(a.source.resolve()), str(ROOT / "examples")]
import enjade  # noqa: F401
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import franka_cloth as fixture
from franka_fold_plan import fk, second_fold, smooth
from enjade import ShellMaterial, Simulation, SimulationCfg, SolverSettings
from enjade.execution.trajectory import RecordedJointTrajectory


def main():
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / "configs/franka/fold-cloth.json").read_text())
    material = ShellMaterial(**config["material"])
    m, fixture_meta = fixture.build(grid=a.grid, material=material)
    meta: dict[str, object] = dict(fixture_meta)
    m.contact.reference_area = a.contact_reference_area
    m.validate()
    meta["contact_reference_area_m2"] = a.contact_reference_area
    dt = 1 / 120
    r0, t0 = fk(m, fixture.GRASP)
    # Reflect the near corner about the square's opposite diagonal.
    travel = np.array([0.345, 0.345, 0.0])
    radius = np.linalg.norm(travel) / 2
    angles = fixture.GRASP.copy()
    references, hand_targets, errors = [], [], []
    for f in range(a.frames + 1):
        t = f * dt
        if t <= 1.5:
            ref = fixture.targets(t)
            _, target = fk(m, ref[:7])
        else:
            theta = np.pi * smooth((t - 1.5) / 2.0)
            target = t0 + (1 - np.cos(theta)) * travel / 2
            target[2] += 0.8 * radius * np.sin(theta) + 0.02 * smooth((t - 3.0) / 0.5)
            if t > 3.8:
                target[2] += 0.16 * smooth((t - 3.8) / 0.5)

            def residual(q):
                r, v = fk(m, q)
                return np.r_[
                    v - target, 0.1 * Rotation.from_matrix(r0.T @ r).as_rotvec()
                ]

            fit = least_squares(
                residual, angles, gtol=1e-11, ftol=1e-11, xtol=1e-11, max_nfev=80
            )
            angles = fit.x
            errors.append(float(np.linalg.norm(residual(angles))))
            opening = 0.0003 + (0.025 - 0.0003) * smooth((t - 3.5) / 0.3)
            ref = np.r_[angles, opening, opening]
        references.append(ref)
        hand_targets.append(target)
    assert max(errors, default=0) < 1e-6, max(errors, default=0)
    reference = np.array(references)
    meta.update(
        case="franka_cloth_fold",
        dt=dt,
        outer=20,
        inner=5,
        rf=True,
        folds=a.folds,
        frames=a.frames,
        duration=a.frames * dt,
        source=str(a.source.resolve()),
        membrane_variant="old-normal-new-tangent",
        material_source=config["source"],
        material_config=config,
        stiffness_scale=0.5,
        material=material.to_dict(),
        ik_max_error=max(errors, default=0),
        fold_release_s=3.5,
        source_hashes={
            s: hashlib.sha256((a.source / "enjade" / s).read_bytes()).hexdigest()
            for s in (
                "backend/math.py",
                "solver/pcg/pcg.py",
                "solver/dual_state_local_pcg.py",
            )
        },
    )
    m.save(out / "model.npz")
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        out / "motion.npz", joint_targets=reference, hand_targets=hand_targets
    )
    print(
        "Prepared",
        {k: meta[k] for k in ("material", "ik_max_error", "frames")},
        flush=True,
    )
    sim = Simulation(
        m,
        cfg=SimulationCfg(
            dt=dt,
            sweeps=20,
            solver=SolverSettings(
                inner=5, residual_forwarding=True, coarse_modes=a.coarse_modes, pd_cloth=a.pd_cloth
            ),
        ),
        cache_slack=0.001,
    )
    controller = RecordedJointTrajectory(reference, gravity_compensation=True)
    run = sim.capture_run(controller=controller, record=a.frames)
    n = m.soft_vertex_count
    tri = m.data.tri_indices.numpy()
    inv = m.data.tri_poses.numpy()
    rest = m.rest.numpy()
    patch = (abs(rest[:n, 0] - 0.22) < 0.016) & (abs(rest[:n, 1] + 0.17525) < 0.02)
    error = None
    failed_frame = None
    status = {"completed": 0, "error": 0, "failed_frame": 0}
    start = time.monotonic()
    try:
        first = min(a.frames, 600) if a.folds == 2 else a.frames
        run.launch(first)
        status = run.result()
        if status["error"] or status["completed"] != first:
            raise RuntimeError(f"Device run did not complete first segment: {status}")
        if a.folds == 2 and a.frames > 600:
            q600 = sim.worlds[0].positions()
            meta["second_fold"] = second_fold(m, q600, reference, hand_targets, r0)
            (out / "run.json").write_text(json.dumps(meta, indent=2))
            np.savez_compressed(out / "motion.npz", joint_targets=reference,
                                hand_targets=hand_targets)
            controller.targets[601:].copy_(reference[601:].astype(np.float32))
            print("Second fold planned", meta["second_fold"], flush=True)
            run.launch(a.frames - 600)
            status = run.result()
            if status["error"] or status["completed"] != a.frames:
                raise RuntimeError(f"Device run did not complete second segment: {status}")
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
        failed_frame = status.get("failed_frame") or status["completed"] + 1
    record = run.records[0]
    completed = status["completed"]
    positions = record.positions[:completed + 1].numpy()
    poses = record.poses[:completed + 1].numpy()
    controls = record.controls[1:completed + 1].numpy()
    joint_errors = record.joint_errors[:completed + 1].numpy()
    rows = []
    for frame in range(1, completed + 1):
        q, pose = positions[frame], poses[frame]
        F = (
            np.stack((q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]]), -1)
            @ inv
        )
        sv = np.linalg.svd(F, compute_uv=False)[:, 0]
        row = dict(
            frame=frame,
            time=frame * dt,
            patch_center_m=q[:n][patch].mean(0).tolist() if patch.any() else None,
            cloth_min_z_m=float(q[:n, 2].min()),
            cloth_max_z_m=float(q[:n, 2].max()),
            max_stretch=float(sv.max()),
            p99_stretch=float(np.quantile(sv, 0.99)),
            joint_error_mm=float(abs(joint_errors[frame]).max() * 1000),
            hand_error_mm=float(np.linalg.norm(pose[7, :3] - hand_targets[frame]) * 1000),
        )
        rows.append(row)
        if frame % 30 == 0:
            print(dict(row, wall_s=round(time.monotonic() - start, 1)), flush=True)
    np.savez_compressed(
        out / "trajectory.npz", q=positions, pose=poses, control=controls, dt=dt
    )
    report = dict(
        passed=False,
        visual_review_pending=True,
        frames=len(rows),
        error=error,
        failed_frame=failed_frame,
        requested_frames=a.frames,
        coarse_modes=a.coarse_modes, pd_cloth=a.pd_cloth,
        device_status=status,
        rows=rows,
        peak_stretch=max((r["max_stretch"] for r in rows), default=None),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
