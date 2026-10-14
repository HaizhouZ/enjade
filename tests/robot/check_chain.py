# ruff: noqa: E402
"""Two dynamic revolute links: gravity, live drives, graph replay and joint drift."""

import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box
from vertex_lab.model.model import Model
from vertex_lab.model.joint_model import JointModel
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def model():
    bodies = []
    for i in range(2):
        b = box(center=(0.1 + 0.2 * i, 0, 0.8))
        b.points[:, 0] *= 5
        b.inertia = np.diag(
            [
                0.1 * (0.04**2 + 0.04**2) / 12,
                0.1 * (0.2**2 + 0.04**2) / 12,
                0.1 * (0.2**2 + 0.04**2) / 12,
            ]
        ).astype(np.float32)
        bodies.append(b)
    frame = [np.sqrt(0.5), -np.sqrt(0.5), 0, 0]
    joints = [
        JointModel(
            -1,
            0,
            parent_position=[0, 0, 0.8],
            child_position=[-0.1, 0, 0],
            parent_quaternion=frame,
            child_quaternion=frame,
            kp=20,
            kd=1,
            name="shoulder",
        ),
        JointModel(
            0,
            1,
            parent_position=[0.1, 0, 0],
            child_position=[-0.1, 0, 0],
            parent_quaternion=frame,
            child_quaternion=frame,
            kp=10,
            kd=0.5,
            name="elbow",
        ),
    ]
    m = Model.mesh([], bodies=bodies).with_joints(joints)
    m.contact.capacity = 256
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    models = [model() for _ in range(a.worlds)]
    sim = Simulation(models, dt=1 / 120, sweeps=20, cache_capacity=4096)
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    for wi, w in enumerate(sim.worlds):
        w.set_joint_control(0, target=0.3 + 0.05 * wi)
        w.set_joint_control(1, target=-0.4)
    sim.enable_graph()
    poses = []
    errors = []
    angles = []
    for f in range(a.frames):
        sim.step()
        poses.append(np.array([w.body_pose.cpu().numpy() for w in sim.worlds]))
        snapshots = [w.joint_snapshot() for w in sim.worlds]
        errors.append(max(abs(s["anchor_residual"]).max() for s in snapshots))
        angles.append([s["state"][:, 0].tolist() for s in snapshots])
        if f % 20 == 19:
            print(f + 1, errors[-1], angles[-1], flush=True)
    assert np.isfinite(poses).all()
    assert max(errors) < 0.002, max(errors)
    for wi in range(a.worlds):
        np.testing.assert_allclose(angles[-1][wi], [0.3 + 0.05 * wi, -0.4], atol=0.035)
    saved = np.array(poses)
    sim.reset()
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    for wi, w in enumerate(sim.worlds):
        w.set_joint_control(0, target=0.3 + 0.05 * wi)
        w.set_joint_control(1, target=-0.4)
    sim.enable_graph()
    for f in range(a.frames):
        sim.step()
        np.testing.assert_array_equal(
            np.array([w.body_pose.cpu().numpy() for w in sim.worlds]), saved[f]
        )
    result = dict(
        status="pass",
        worlds=a.worlds,
        frames=a.frames,
        max_anchor_residual_model_length=float(max(errors)),
        final_angles=angles[-1],
        reset_bitwise=True,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        a.output.with_suffix(".npz"),
        pose=saved,
        angles=angles,
        errors=errors,
        dt=1 / 120,
    )
    print(result)


if __name__ == "__main__":
    main()
