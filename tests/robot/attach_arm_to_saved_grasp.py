"""Attach a Panda arm to the saved successful grasp, preserving cloth/fingers.

The old base collision surface is preserved in the Panda hand COM frame.
Kinematic-parent and dynamic-arm conditions share identical grasp inputs.
"""

# ruff: noqa: E402
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "examples", "tests/robot"]
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import franka_cloth as fixture
from vertex_lab.model import Model
from vertex_lab.body_model import rotation
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg

OLD = Path("results/test-videos-9b72057/robot_cloth_grasp/scene")


def quat(r):
    return Rotation.from_matrix(r).as_quat(scalar_first=True)


def fk(bodies, joints, angles):
    poses = [(rotation(bodies[0].quaternion), bodies[0].translation.astype(float))]
    for j, angle in zip(joints[:7], angles):
        rp, tp = poses[j.parent]
        rz = Rotation.from_rotvec([0, 0, angle]).as_matrix()
        rc = rp @ rotation(j.parent_quaternion) @ rz @ rotation(j.child_quaternion).T
        tc = tp + rp @ j.parent_position - rc @ j.child_position
        poses.append((rc, tc))
    return poses


def build():
    old = Model.load(OLD / "model.npz").to_length_unit("m")
    motion = np.load(OLD / "motion.npz")
    base_targets = motion["base_targets"][:205].astype(float) * 0.01
    finger_targets = motion["joint_targets"][:205].astype(float) * 0.01
    robot = fixture.load_urdf(
        fixture.ASSET,
        joint_positions=dict(zip(fixture.JOINT_NAMES, np.r_[fixture.GRASP, 0, 0])),
        stiffness=1e6,
    )
    bodies = copy.deepcopy(robot.bodies[:8])
    joints = copy.deepcopy(robot.joints[:7])
    rb, tb = rotation(bodies[7].quaternion), bodies[7].translation.astype(float)
    # Preserve the entire old base collision surface in the new COM frame.
    bodies[7].points = ((old.bodies[0].world_points() - tb) @ rb).astype(np.float32)
    bodies[7].triangles = old.bodies[0].triangles.copy()
    for j in joints:
        j.kp, j.kd = 800.0, 40.0
    for i in (1, 2):
        bodies.append(copy.deepcopy(old.bodies[i]))
        j = copy.deepcopy(old.joints[i - 1])
        j.parent, j.child = 7, 7 + i
        wp = (
            old.bodies[0].translation
            + rotation(old.bodies[0].quaternion) @ j.parent_position
        )
        wr = rotation(old.bodies[0].quaternion) @ rotation(j.parent_quaternion)
        j.parent_position = rb.T @ (wp - tb)
        j.parent_quaternion = quat(rb.T @ wr)
        joints.append(j)
    soft = old.clone()
    n = old.soft_vertex_count
    soft.bodies = []
    soft.joints = []
    soft.rest = soft.rest[:n].copy()
    for k in ("particle_mass", "particle_flags", "particle_colors"):
        soft.data[k] = soft.data[k][:n].copy()
    for k in ("surface_tri_indices", "surface_edge_indices", "vertex_body"):
        del soft.data[k]
    model = soft.with_bodies(bodies).with_joints(joints)
    hand = np.c_[
        tb + base_targets - base_targets[0],
        np.repeat([quat(rb)], len(base_targets), axis=0),
    ]
    angles = (fixture.GRASP + np.pi) % (2 * np.pi) - np.pi
    reference = []
    errors = []
    initial = fk(bodies, joints, angles)[7]
    assert np.linalg.norm(initial[1] - tb) < 1e-6
    for target in hand:

        def residual(a):
            r, t = fk(bodies, joints, a)[7]
            return np.r_[
                (t - target[:3]), 0.1 * Rotation.from_matrix(rb.T @ r).as_rotvec()
            ]

        fit = least_squares(
            residual, angles, gtol=1e-12, ftol=1e-12, xtol=1e-12, max_nfev=100
        )
        angles = fit.x
        reference.append(angles.copy())
        errors.append(np.linalg.norm(residual(angles)))
    assert max(errors) < 1e-7, max(errors)
    # Verify original cloth arrays and finger bodies remain exact after SI conversion.
    for k in soft.data:
        assert np.array_equal(model.data[k][: len(soft.data[k])], soft.data[k]), k
    for i in (1, 2):
        assert model.bodies[7 + i].to_dict() == old.bodies[i].to_dict()
    for i in range(7):
        model.joints[i].target = float(reference[0][i])
    model.validate()
    from vertex_lab.joint_model import joint_geometry

    initial_pose = np.array([np.r_[b.translation, b.quaternion] for b in model.bodies])
    for i in range(7):
        assert (
            abs(joint_geometry(model.joints[i], initial_pose)[2] - reference[0][i])
            < 1e-5
        )
    return (
        model,
        np.c_[reference, finger_targets],
        hand,
        dict(
            ik_max_error=max(errors),
            old_source=str(OLD),
            cloth_and_finger_inputs_equal=True,
            base_collision_geometry_preserved=True,
        ),
    )


def run(model, reference, hand, out, condition, meta):
    if condition == "nominal":
        import compare_franka_fingers

        model = compare_franka_fingers.reduce_to_fingers(model)
    n = model.soft_vertex_count
    model.save(out / "model.npz")
    np.savez_compressed(out / "motion.npz", joint_targets=reference, hand_targets=hand)
    meta.update(condition=condition, outer=20, inner=5, rf=True, dt=1 / 120)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    sim = Simulation(
        [model], dt=1 / 120, sweeps=20, cache_capacity=1048576, cache_slack=None
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    w = sim.worlds[0]
    q = [w.positions()]
    poses = [w.body_pose.cpu().numpy().copy()]
    rows = []
    controls = []
    tri = model.data["tri_indices"]
    p = model.data["tri_poses"]
    scale = model.units_per_meter
    patch = (abs(model.rest[:n, 0] / scale - 0.22) < 0.01) & (
        abs(model.rest[:n, 1] / scale + 0.175) < 0.01
    )
    error = None
    for frame in range(1, len(reference)):
        if condition != "full":
            w.set_body_target(0, hand[frame, :3], hand[frame, 3:])
        ff = fixture.gravity_efforts(model, poses[-1])
        for j in range(len(model.joints)):
            col = j if condition == "full" else j + 7
            w.set_joint_control(
                j,
                target=reference[frame, col],
                velocity=(reference[frame, col] - reference[frame - 1, col]) * 120,
                effort=float(ff[j]) if condition == "full" and j < 7 else 0.0,
            )
        controls.append(w.joint_control.cpu().numpy().copy())
        try:
            sim.step()
        except RuntimeError as e:
            error = str(e)
            break
        x = w.positions()
        pose = w.body_pose.cpu().numpy().copy()
        q.append(x)
        poses.append(pose)
        F = np.stack((x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), -1) @ p
        sv = np.linalg.svd(F, compute_uv=False)[:, 0]
        hid = 7 if condition == "full" else 0
        rows.append(
            dict(
                frame=frame,
                max_stretch=float(sv.max()),
                p99_stretch=float(np.quantile(sv, 0.99)),
                patch_height_mm=float(np.median(x[:n][patch, 2]) * 1000 / scale),
                hand_error_mm=float(
                    np.linalg.norm(pose[hid, :3] - hand[frame, :3]) * 1000 / scale
                ),
                joint_error_mm=float(
                    abs(w.joint_snapshot()["anchor_residual"]).max() * 1000 / scale
                ),
            )
        )
        if frame % 30 == 0:
            print(condition, rows[-1], flush=True)
    np.savez_compressed(
        out / "trajectory.npz", q=q, pose=poses, control=controls, dt=1 / 120
    )
    report = dict(
        error=error,
        frames=len(rows),
        rows=rows,
        peak_stretch=max(r["max_stretch"] for r in rows),
        max_p99_stretch=max(r["p99_stretch"] for r in rows),
        min_hold_height_mm=min(r["patch_height_mm"] for r in rows if r["frame"] >= 156)
        if len(rows) >= 156
        else None,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--condition", choices=["full", "nominal", "saved", "saved_si"], required=True
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-plane-predict", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    if a.no_plane_predict:
        import vertex_lab.dual_state_local_pcg as dual_module

        original_factory = dual_module.make_vertex_complete

        def factory(*args, **kwargs):
            kwargs["plane_predict"] = False
            return original_factory(*args, **kwargs)

        dual_module.make_vertex_complete = factory
    if a.condition in ("saved", "saved_si"):
        model = Model.load(OLD / "model.npz")
        if a.condition == "saved_si":
            model = model.to_length_unit("m")
        motion = np.load(OLD / "motion.npz")
        scale = model.units_per_meter / 100
        reference = np.c_[np.zeros((205, 7)), motion["joint_targets"][:205] * scale]
        hand = np.c_[
            motion["base_targets"][:205] * scale,
            np.tile([1.0, 0.0, 0.0, 0.0], (205, 1)),
        ]
        meta = dict(old_source=str(OLD), exact_saved_input=a.condition == "saved")
    else:
        model, reference, hand, meta = build()
    meta["plane_predict"] = not a.no_plane_predict
    run(model, reference, hand, a.output, a.condition, meta)
