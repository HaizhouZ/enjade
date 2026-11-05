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
a = p.parse_args()
if a.frames is None:
    a.frames = 1260 if a.folds == 2 else 600
if a.grid < 2 or a.frames < 1:
    p.error("grid must be >= 2 and frames must be positive")
sys.path[:0] = [str(a.source.resolve()), str(ROOT / "examples")]
import vertex_lab  # noqa: F401
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import franka_cloth as fixture
from vertex_lab.model.body_model import rotation
from vertex_lab.model.materials import ShellMaterial
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def fk(model, angles):
    poses = {0: (rotation(model.bodies[0].quaternion), model.bodies[0].translation)}
    for joint, angle in zip(model.joints[:7], angles):
        rp, tp = poses[joint.parent]
        rc = (
            rp
            @ rotation(joint.parent_quaternion)
            @ Rotation.from_rotvec([0, 0, angle]).as_matrix()
            @ rotation(joint.child_quaternion).T
        )
        tc = tp + rp @ joint.parent_position - rc @ joint.child_position
        poses[joint.child] = (rc, tc)
    return poses[model.joints[6].child]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def grasp_offset(model, hand_rotation, patch):
    """Center the patch between the pads and insert to finger-plane clearance."""
    hand = model.bodies[7]
    pads = []
    fingers = []
    for index in (8, 9):
        body, joint = model.bodies[index], model.joints[index - 1]
        parent = model.bodies[joint.parent]
        closing = -(rotation(parent.quaternion) @ rotation(joint.parent_quaternion))[
            :, 2
        ]
        closing /= np.linalg.norm(closing)
        points = body.points @ rotation(body.quaternion).T + body.translation
        fingers.append((points - hand.translation) @ rotation(hand.quaternion))
        triangles = points[body.triangles]
        normals = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        areas = np.linalg.norm(normals, axis=1)
        centers = triangles.mean(axis=1)
        facing = np.isclose((normals / areas[:, None]) @ closing, 1.0)
        depth = centers @ closing
        pad = facing & np.isclose(depth, depth[facing].max(), atol=1e-7, rtol=0)
        center = np.average(centers[pad], axis=0, weights=areas[pad])
        pads.append((center - hand.translation) @ rotation(hand.quaternion))
    center = patch.mean(axis=0)
    local = (patch - center) @ hand_rotation
    midpoint = (local.min(axis=0) + local.max(axis=0)) / 2
    offset = hand_rotation @ (midpoint - np.mean(pads, axis=0))
    approach = hand_rotation[:, 2]
    depth = float("inf")
    points = np.concatenate(fingers) @ hand_rotation.T + center + offset
    radius = model.contact.plane_radius
    if radius < 0:
        radius = model.contact.radius
    for plane in model.planes.numpy():
        closing = -float(plane[:3] @ approach)
        if closing > 0:
            clearance = np.min(points @ plane[:3]) - plane[3] - radius
            depth = min(depth, clearance / closing)
    if not np.isfinite(depth):
        raise ValueError("Second grasp requires a plane opposing the approach")
    return offset + depth * approach


def second_fold(model, q, reference, hand_targets, r0):
    """Plan from accepted cloth patches; return joint targets, never edited poses."""
    rest = model.rest.numpy()[: model.soft_vertex_count]
    moving = (abs(rest[:, 0] - 0.55) < 0.016) & (abs(rest[:, 1] + 0.17525) < 0.02)
    receiving = (abs(rest[:, 0] - 0.22) < 0.016) & (abs(rest[:, 1] - 0.17525) < 0.02)
    if not all(mask.any() for mask in (moving, receiving)):
        raise ValueError("Cloth resolution must sample both second-fold patches")
    source = q[: len(rest)][moving].mean(0).astype(float)
    destination = q[: len(rest)][receiving].mean(0).astype(float)
    tool_offset = grasp_offset(model, r0, q[: len(rest)][moving].astype(float))
    grab = source + tool_offset
    end = destination + tool_offset
    travel = end - grab
    radius = np.linalg.norm(travel[:2]) / 2
    start = np.array(hand_targets[600])
    hover = grab.copy()
    hover[2] = max(start[2], grab[2] + 0.14)
    angles = reference[600, :7].copy()
    errors = []
    for frame in range(601, len(reference)):
        t = frame / 120
        opening = 0.025
        if t <= 5.6:
            target = start + smooth((t - 5.0) / 0.6) * (hover - start)
        elif t <= 6.2:
            target = hover + smooth((t - 5.6) / 0.6) * (grab - hover)
        elif t <= 7.0:
            target = grab.copy()
            opening = 0.025 + (0.0003 - 0.025) * smooth((t - 6.2) / 0.5)
        else:
            theta = np.pi * smooth((t - 7.0) / 2.0)
            target = grab + (1 - np.cos(theta)) * travel / 2
            target[2] += 0.8 * radius * np.sin(theta) + 0.02 * smooth((t - 8.5) / 0.5)
            target[2] += 0.16 * smooth((t - 9.3) / 0.5)
            opening = 0.0003 + (0.025 - 0.0003) * smooth((t - 9.0) / 0.3)

        def residual(joints):
            r, v = fk(model, joints)
            return np.r_[v - target, 0.1 * Rotation.from_matrix(r0.T @ r).as_rotvec()]

        fit = least_squares(
            residual, angles, gtol=1e-11, ftol=1e-11, xtol=1e-11, max_nfev=80
        )
        angles = fit.x
        errors.append(float(np.linalg.norm(residual(angles))))
        reference[frame] = np.r_[angles, opening, opening]
        hand_targets[frame] = target
    if max(errors, default=0) >= 1e-6:
        raise RuntimeError(f"Second fold IK unreachable: {max(errors)}")
    return dict(
        source_patch_m=source.tolist(),
        destination_patch_m=destination.tolist(),
        grasp_hand_target_m=grab.tolist(),
        release_s=9.0,
        ik_max_error=max(errors, default=0),
        moving_vertex_ids=np.flatnonzero(moving).tolist(),
        receiving_vertex_ids=np.flatnonzero(receiving).tolist(),
    )


def main():
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / "configs/franka/fold-cloth.json").read_text())
    material = ShellMaterial(**config["material"])
    m, meta = fixture.build(grid=a.grid, material=material)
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
            s: hashlib.sha256((a.source / "vertex_lab" / s).read_bytes()).hexdigest()
            for s in (
                "common/math.py",
                "solver/pcg.py",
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
    sim = Simulation([m], dt=dt, sweeps=20, cache_slack=0.001)
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    w = sim.worlds[0]
    n = m.soft_vertex_count
    positions, poses = [w.positions()], [w.body_pose.cpu().numpy().copy()]
    controls, rows = [], []
    tri = m.data["tri_indices"].numpy()
    inv = m.data["tri_poses"].numpy()
    rest = m.rest.numpy()
    patch = (abs(rest[:n, 0] - 0.22) < 0.016) & (abs(rest[:n, 1] + 0.17525) < 0.02)
    error = None
    start = time.monotonic()
    for frame in range(1, a.frames + 1):
        if a.folds == 2 and frame == 601:
            meta["second_fold"] = second_fold(
                m, positions[-1], reference, hand_targets, r0
            )
            (out / "run.json").write_text(json.dumps(meta, indent=2))
            np.savez_compressed(
                out / "motion.npz", joint_targets=reference, hand_targets=hand_targets
            )
            print("Second fold planned", meta["second_fold"], flush=True)
        ff = fixture.gravity_efforts(m, poses[-1])
        for j in range(len(m.joints)):
            w.set_joint_control(
                j,
                target=reference[frame, j],
                velocity=(reference[frame, j] - reference[frame - 1, j]) / dt,
                effort=float(ff[j]),
            )
        controls.append(w.joint_control.cpu().numpy().copy())
        try:
            sim.step()
        except RuntimeError as exc:
            error = str(exc)
            break
        q = w.positions()
        pose = w.body_pose.cpu().numpy().copy()
        positions.append(q)
        poses.append(pose)
        F = (
            np.stack((q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]]), -1)
            @ inv
        )
        sv = np.linalg.svd(F, compute_uv=False)[:, 0]
        row = dict(
            frame=frame,
            time=frame * dt,
            patch_center_m=q[:n][patch].mean(0).tolist(),
            cloth_min_z_m=float(q[:n, 2].min()),
            cloth_max_z_m=float(q[:n, 2].max()),
            max_stretch=float(sv.max()),
            p99_stretch=float(np.quantile(sv, 0.99)),
            joint_error_mm=float(
                abs(w.joint_snapshot()["anchor_residual"]).max() * 1000
            ),
            hand_error_mm=float(
                np.linalg.norm(pose[7, :3] - hand_targets[frame]) * 1000
            ),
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
        failed_frame=len(rows) + 1 if error else None,
        rows=rows,
        peak_stretch=max((r["max_stretch"] for r in rows), default=None),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
