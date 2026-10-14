# ruff: noqa: E402
"""A dynamic lift carriage and two driven slider fingers grasp a free rigid box."""

import sys

sys.path[:0] = ["src", "tests/body"]
import argparse
import json
from pathlib import Path
import numpy as np
from check_rigid import box
from vertex_lab.model.model import Model
from vertex_lab.model.joint_model import JointModel
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def make_box(center, size, mass):
    b = box(center=center)
    b.points *= np.array(size) / 0.04
    b.mass = mass
    x, y, z = size
    b.inertia = np.diag(
        [
            mass * (y * y + z * z) / 12,
            mass * (x * x + z * z) / 12,
            mass * (x * x + y * y) / 12,
        ]
    ).astype(np.float32)
    return b


def model():
    bodies = [
        make_box([0, 0, 0.143], [0.14, 0.04, 0.02], 1),
        make_box([-0.045, 0, 0.043], [0.02, 0.05, 0.08], 0.1),
        make_box([0.045, 0, 0.043], [0.02, 0.05, 0.08], 0.1),
        make_box([0, 0, 0.022], [0.04, 0.04, 0.04], 0.1),
    ]
    xaxis = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    joints = [
        JointModel(
            -1,
            0,
            "prismatic",
            parent_position=[0, 0, 0.143],
            kp=10000,
            kd=100,
            name="lift",
        )
    ]
    for side in [1, 2]:
        joints.append(
            JointModel(
                0,
                side,
                "prismatic",
                parent_position=[(-1 if side == 1 else 1) * 0.045, 0, -0.1],
                parent_quaternion=xaxis,
                child_quaternion=xaxis,
                kp=5000,
                kd=20,
                name=f"finger{side}",
            )
        )
    m = Model.mesh([], bodies=bodies, planes=[[0, 0, 1, 0]]).with_joints(joints)
    m.contact.capacity = 1024
    m.contact.radius = 0.002
    m.contact.margin = 0.005
    m.contact.stiffness = 1600
    m.contact.friction = 1
    m.contact.damping = 0
    m.contact.plane_damping = 0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    m = model()
    sim = Simulation(
        [m.clone() for _ in range(a.worlds)],
        dt=1 / 120,
        sweeps=20,
        cache_capacity=16384,
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    poses = []
    errors = []
    rows = []
    for f in range(151):
        close = 0.014 * min(f / 30, 1)
        lift = 0.15 * np.clip((f - 45) / 60, 0, 1)
        for w in sim.worlds:
            w.set_joint_control(0, target=lift)
            w.set_joint_control(1, target=close)
            w.set_joint_control(2, target=-close)
        sim.step()
        pose = np.array([w.body_pose.cpu().numpy() for w in sim.worlds])
        poses.append(pose)
        snapshots = [w.joint_snapshot() for w in sim.worlds]
        error = max(abs(s["anchor_residual"]).max() for s in snapshots)
        errors.append(error)
        rows.append(
            dict(
                frame=f,
                object_z_m=pose[:, 3, 2].tolist(),
                carriage_z_m=pose[:, 0, 2].tolist(),
                anchor_residual_m=float(error),
            )
        )
        if f % 30 == 0:
            print(rows[-1], flush=True)
    result = dict(
        worlds=a.worlds,
        frames=151,
        rows=rows,
        max_joint_residual_m=float(max(errors)),
        min_hold_object_z_m=float(np.array(poses)[120:, :, 3, 2].min()),
    )
    result["passed"] = bool(
        result["min_hold_object_z_m"] > 0.12 and max(errors) < 0.002
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(a.output.with_suffix(".npz"), pose=poses)
    m.save(a.output.with_name(a.output.stem + "-model.npz"))
    assert result["passed"], result
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
