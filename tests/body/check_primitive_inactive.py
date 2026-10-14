"""Distant geometry must preserve the complete native Franka trajectory exactly."""

# ruff: noqa: E402
import argparse
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = ["src", "examples"]
import numpy as np
import franka_cloth as fixture
from vertex_lab.model.body_model import rotation
from vertex_lab.model.primitive import Primitive
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def model_with_capsules(placement):
    original = fixture.load_urdf

    def load(*args, **kwargs):
        robot = original(*args, **kwargs)
        body = robot.bodies[0]
        assert body.mode == "static"
        R = rotation(body.quaternion)
        body.collision_faces = np.arange(len(body.triangles), dtype=np.int32)
        axis = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
        x, z = (10.43, 1.0) if placement == "far" else (0.43, -0.0078)
        body.primitives = tuple(
            Primitive.capsule(
                0.008, 0.025, translation=[x, y, z], rotation=axis
            ).transformed(R.T, -R.T @ body.translation)
            for y in (-0.10, 0.10)
        )
        return robot

    with patch.object(fixture, "load_urdf", load):
        return fixture.build(45)[0]


def run(model, worlds, frames, baseline=None):
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=1 / 120,
        sweeps=20,
        group_size=worlds,
        cache_capacity=262144,
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    trajectory = []
    max_joint_error = 0.0
    for frame in range(1, frames + 1):
        now, previous = fixture.targets(frame / 120), fixture.targets((frame - 1) / 120)
        for world in sim.worlds:
            efforts = fixture.gravity_efforts(model, world.body_pose.numpy())
            for joint in range(len(model.joints)):
                world.set_joint_control(
                    joint,
                    target=now[joint],
                    velocity=(now[joint] - previous[joint]) * 120,
                    effort=float(efforts[joint]),
                )
        sim.step()
        states = []
        for index, world in enumerate(sim.worlds):
            q = world.positions()[: model.soft_vertex_count]
            pose = world.body_pose.numpy().copy()
            assert np.isfinite(q).all() and np.isfinite(pose).all()
            assert q[:, 2].min() >= -20e-6, (frame, index, q[:, 2].min())
            error = float(np.abs(world.joint_snapshot()["anchor_residual"]).max())
            max_joint_error = max(max_joint_error, error)
            assert error < 0.001, (frame, index, error)
            if baseline is not None:
                np.testing.assert_array_equal(q, baseline[frame - 1][index][0])
                np.testing.assert_array_equal(pose, baseline[frame - 1][index][1])
                count = int(world.contact_slot_control[1].item())
                slots = world.contact_slot_rows[:count].numpy().astype(np.int64)
                assert np.all(
                    (
                        np.asarray(world.contact_slot_keys.numpy()[0, slots])
                        < np.asarray(2)
                    )
                )
            states.append((q.copy(), pose))
        trajectory.append(states)
    del sim
    gc.collect()
    pass
    return trajectory, max_joint_error


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--frames", type=int, default=420)
    parser.add_argument("--contacting", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.contacting:
        _, error = run(model_with_capsules("contacting"), args.worlds, args.frames)
    else:
        baseline, _ = run(fixture.build(45)[0], args.worlds, args.frames)
        _, error = run(model_with_capsules("far"), args.worlds, args.frames, baseline)
    report = dict(
        passed=True,
        frames=args.frames,
        worlds=args.worlds,
        placement="contacting" if args.contacting else "far",
        bitwise_native_trajectory=not args.contacting,
        max_joint_error_m=error,
        scope="Finite complete trajectory, ground clearance and joints; not cloth-strain acceptance",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
