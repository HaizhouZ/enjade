"""Matched arm/prescribed-palm diagnostic; dynamic fingers use unchanged PCG/RF.

See docs/contracts/franka-finger-comparison-experiment.md. No solver changes.
"""

# ruff: noqa: E402
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import numpy as np
import franka_cloth as fixture
from vertex_lab.body_model import rotation
from vertex_lab.joint_model import joint_geometry
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg


def reduce_to_fingers(original):
    n = original.soft_vertex_count
    soft = original.clone()
    soft.bodies, soft.joints = [], []
    soft.rest = soft.rest[:n].copy()
    for key in ("particle_mass", "particle_flags", "particle_colors"):
        soft.data[key] = soft.data[key][:n].copy()
    for key in ("surface_tri_indices", "surface_edge_indices", "vertex_body"):
        del soft.data[key]
    bodies = copy.deepcopy(original.bodies[7:])
    bodies[0].mode = "kinematic"
    joints = copy.deepcopy(original.joints[7:])
    for joint in joints:
        joint.parent -= 7
        joint.child -= 7
    reduced = soft.with_bodies(bodies).with_joints(joints)
    assert np.array_equal(reduced.rest[:n], original.rest[:n])
    for key, value in soft.data.items():
        assert np.array_equal(reduced.data[key][: len(value)], value), key
    for i in (1, 2):
        assert reduced.bodies[i].to_dict() == original.bodies[i + 7].to_dict()
        a, b = reduced.joints[i - 1].to_dict(), original.joints[i + 6].to_dict()
        for key in ("parent", "child"):
            b[key] -= 7
        assert a == b
    assert reduced.contact == original.contact
    return reduced


def verify_baseline(model, reference, baseline, out):
    model.save(out / "full_model.npz")
    with (
        np.load(out / "full_model.npz") as current,
        np.load(baseline / "model.npz") as saved,
    ):
        assert set(current.files) == set(saved.files)
        for key in current.files:
            assert np.array_equal(current[key], saved[key]), key
    assert np.array_equal(reference, np.load(baseline / "motion.npz")["joint_targets"])
    saved = json.loads((baseline / "run.json").read_text())
    assert (saved["outer"], saved["inner"], saved["dt"], saved["rf"]) == (
        20,
        5,
        1 / 120,
        True,
    )
    (out / "input-check.json").write_text(
        json.dumps(
            dict(
                baseline=str(baseline),
                all_serialized_full_model_inputs_equal=True,
                reference_equal=True,
                soft_inputs_equal=True,
                fingers_and_joints_equal=True,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


def run(model, meta, reference, hand, out, condition):
    dt, frames = 1 / 120, len(reference) - 1
    meta = dict(
        meta,
        condition=condition,
        outer=20,
        inner=5,
        rf=True,
        dt=dt,
        frames=frames,
        cache_capacity=262144,
        cache_slack=0.001,
    )
    fingers = [8, 9] if condition == "full" else [1, 2]
    fj = [7, 8] if condition == "full" else [0, 1]
    hand_id = 7 if condition == "full" else 0
    model.save(out / "model.npz")
    meta.update(finger_ids=fingers, joint_names=[j.name for j in model.joints])
    if condition != "full":
        meta["body_ids"] = {
            name: i - 7 for name, i in meta["body_ids"].items() if i >= 7
        }
        meta["control"] = (
            "prescribed Panda hand; unchanged dynamic finger PD and gravity feedforward"
        )
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(out / "motion.npz", joint_targets=reference, hand_targets=hand)
    sim = Simulation(
        [model], dt=dt, sweeps=20, cache_capacity=262144, cache_slack=0.001
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    w = sim.worlds[0]
    n = model.soft_vertex_count
    patch = (abs(model.rest[:n, 0] - 0.22) < 0.016) & (
        abs(model.rest[:n, 1] + 0.17525) < 0.02
    )
    edges = model.data["edge_indices"][:, 2:4]
    lengths = np.linalg.norm(model.rest[edges[:, 0]] - model.rest[edges[:, 1]], axis=1)
    positions, poses = [w.positions()], [w.body_pose.cpu().numpy().copy()]
    rows, controls = [], []
    trial_poses = [w.body_trial.cpu().numpy().copy()]
    error = None
    failed_frame = None
    for frame in range(1, frames + 1):
        if condition != "full":
            w.set_body_target(0, hand[frame, :3], hand[frame, 3:])
        efforts = fixture.gravity_efforts(model, poses[-1])
        for j in range(len(model.joints)):
            column = j if condition == "full" else j + 7
            w.set_joint_control(
                j,
                target=reference[frame, column],
                velocity=(reference[frame, column] - reference[frame - 1, column]) / dt,
                effort=float(efforts[j]),
            )
        control = w.joint_control.cpu().numpy().copy()
        try:
            sim.step()
        except RuntimeError as exc:
            error, failed_frame = str(exc), frame
            break
        q, pose = w.positions(), w.body_pose.cpu().numpy().copy()
        trial_pose = w.body_trial.cpu().numpy().copy()
        snap = w.contact_snapshot()
        mask = snap["keys"][:, 0] < 2
        ids = snap["ids"][mask]
        owners = np.where(ids >= 0, model.data["vertex_body"][np.maximum(ids, 0)], -2)
        loads = np.maximum(
            0, np.einsum("ij,ij->i", snap["lam"][mask], snap["normals"][mask])
        )
        finger_load, clamps, contacts = [], [], []
        for b, ji in zip(fingers, fj):
            hit = np.any(owners == b, axis=1) & np.any(owners == -1, axis=1)
            finger_load.append(float(loads[hit].sum()))
            contacts.append(int(np.sum(hit & (loads > 1e-6))))
            joint = model.joints[ji]
            axis = (
                rotation(pose[joint.parent, 3:]) @ rotation(joint.parent_quaternion)
            )[:, 2]
            weights = np.sum(snap["weights"][mask] * (owners == b), axis=1)
            force = np.sum(
                (weights[hit] * loads[hit])[:, None] * snap["normals"][mask][hit],
                axis=0,
            )
            clamps.append(float(force @ axis))
        plane = (snap["keys"][:, 0] == 2) & (snap["ids"][:, 0] < n)
        plane_load = np.maximum(
            0, np.einsum("ij,ij->i", snap["lam"][plane], snap["normals"][plane])
        )
        other = np.any((owners >= 0) & ~np.isin(owners, fingers), axis=1) & np.any(
            owners == -1, axis=1
        )
        strain = np.linalg.norm(q[edges[:, 0]] - q[edges[:, 1]], axis=1) / lengths - 1
        velocity = (q[:n] - positions[-1][:n]) / dt
        joints = w.joint_snapshot()
        row = dict(
            frame=frame,
            time=frame * dt,
            patch_height_mm=float(q[:n][patch, 2].mean() * 1000),
            cloth_min_z_mm=float(q[:n, 2].min() * 1000),
            cloth_center_z_mm=float(q[:n, 2].mean() * 1000),
            max_edge_strain=float(abs(strain).max()),
            p99_absolute_edge_strain=float(np.quantile(abs(strain), 0.99)),
            max_tensile_strain=float(strain.max()),
            min_edge_strain=float(strain.min()),
            cloth_speed_max_m_s=float(np.linalg.norm(velocity, axis=1).max()),
            cloth_speed_rms_m_s=float(np.sqrt(np.mean(np.sum(velocity**2, axis=1)))),
            finger_load_N=finger_load,
            finger_outward_normal_N=clamps,
            loaded_contacts=contacts,
            plane_cloth_load_N=float(plane_load.sum()),
            nonfinger_cloth_load_N=float(loads[other].sum()),
            finger_center_error_mm=float(
                abs(joints["state"][fj[0], 0] - joints["state"][fj[1], 0]) * 500
            ),
            joint_coordinates=joints["state"][:, 0].tolist(),
            joint_anchor_error_mm=float(abs(joints["anchor_residual"]).max() * 1000),
            hand_position_error_mm=float(
                np.linalg.norm(pose[hand_id, :3] - hand[frame, :3]) * 1000
            ),
            hand_rotation_error_rad=float(
                np.arccos(
                    np.clip(
                        (
                            np.trace(
                                rotation(pose[hand_id, 3:]).T
                                @ rotation(hand[frame, 3:])
                            )
                            - 1
                        )
                        / 2,
                        -1,
                        1,
                    )
                )
            ),
        )
        row["trial_finger_coordinates"] = [
            float(joint_geometry(model.joints[j], trial_pose)[2]) for j in fj
        ]
        trial_poses.append(trial_pose)
        positions.append(q)
        poses.append(pose)
        controls.append(control)
        rows.append(row)
        if frame % 30 == 0:
            print(condition, row, flush=True)
    np.savez_compressed(
        out / "trajectory.npz",
        q=positions,
        pose=poses,
        trial_pose=trial_poses,
        control=controls,
        dt=dt,
    )
    hold = [r for r in rows if r["time"] >= fixture.HOLD_BEGIN]
    checks = dict(
        full_duration=error is None and len(rows) == 300,
        finite=bool(np.isfinite(positions).all() and np.isfinite(poses).all()),
        no_ground_penetration=bool(np.asarray(positions)[:, :, 2].min() >= -2e-5),
        lifted=bool(hold) and all(r["patch_height_mm"] > 50 for r in hold),
        both_fingers_loaded=bool(hold)
        and all(min(r["finger_load_N"]) > 1e-3 for r in hold),
        startup_rest=max(
            (r["cloth_speed_max_m_s"] for r in rows if r["time"] <= 0.2),
            default=float("inf"),
        )
        < 0.001,
        opposed_grip=bool(hold)
        and all(min(r["finger_outward_normal_N"]) > 0.01 for r in hold),
        centered_grip=bool(hold) and all(r["finger_center_error_mm"] < 1 for r in hold),
        joints=max((r["joint_anchor_error_mm"] for r in rows), default=float("inf"))
        < 1,
        cloth_strain=max((r["max_edge_strain"] for r in rows), default=float("inf"))
        < 0.25,
    )
    report = dict(
        passed=all(checks.values()),
        checks=checks,
        error=error,
        failed_frame=failed_frame,
        frames=len(rows),
        rows=rows,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(condition, checks, flush=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--condition", choices=["nominal", "replay", "full"], required=True)
    p.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "results/franka-cloth-20261006/original-motion-20x5",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    full, meta = fixture.build()
    reference = np.array([fixture.targets(f * (1 / 120)) for f in range(301)])
    verify_baseline(full, reference, args.baseline, args.output)
    model = full if args.condition == "full" else reduce_to_fingers(full)
    if args.condition == "replay":
        hand = np.load(args.baseline / "trajectory.npz")["pose"][:, 7].copy()
    else:
        hand = []
        for values in reference:
            robot = fixture.load_urdf(
                fixture.ASSET,
                joint_positions=dict(zip(fixture.JOINT_NAMES, values)),
                stiffness=1e6,
            )
            body = robot.bodies[7]
            hand.append(np.r_[body.translation, body.quaternion])
        hand = np.array(hand)
    assert hand.shape == (301, 7)
    run(model, meta, reference, hand, args.output, args.condition)


if __name__ == "__main__":
    main()
