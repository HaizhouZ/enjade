"""Whole-pipeline primitive contact, symmetry, separation and graph replay."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body", "tests/grasp"]
import numpy as np
from check_rigid import box
from vertex_lab.model.primitive import Primitive
from vertex_lab.model.primitive import ConvexPolyhedron
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--kind",
        default="sphere",
        choices=["sphere", "box", "capsule", "cylinder", "convex"],
    )
    ap.add_argument("--pair", action="store_true")
    ap.add_argument("--side", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    shapes = dict(
        convex=ConvexPolyhedron(
            [
                [x, y, z]
                for x in (-0.02, 0.02)
                for y in (-0.02, 0.02)
                for z in (-0.02, 0.02)
            ],
            [
                [0, 1, 3, 2],
                [4, 6, 7, 5],
                [0, 4, 5, 1],
                [2, 3, 7, 6],
                [0, 2, 6, 4],
                [1, 5, 7, 3],
            ],
        ),
        sphere=Primitive.sphere(0.02),
        box=Primitive.box([0.02] * 3),
        capsule=Primitive.capsule(0.01, 0.01),
        cylinder=Primitive.cylinder(0.02, 0.02),
    )
    radius = 0.01 if args.side and args.kind == "capsule" else 0.02
    contact_height = radius * (2 if args.pair else 1)
    dynamic = box(center=(0, 0, contact_height + 0.001))
    setattr(
        dynamic,
        "convex_parts" if args.kind == "convex" else "primitives",
        [shapes[args.kind]],
    )
    bodies = [dynamic]
    if args.pair:
        fixed = box("static", center=(0, 0, 0))
        setattr(
            fixed,
            "convex_parts" if args.kind == "convex" else "primitives",
            [shapes[args.kind]],
        )
        bodies.append(fixed)
    if args.side:
        for body in bodies:
            body.quaternion = np.array([np.sqrt(0.5), 0, np.sqrt(0.5), 0], np.float32)
    initial_rotation = bodies[0].quaternion.copy()
    m = Model.mesh([], bodies=bodies)
    m.planes = np.array([[0, 0, 1, -0.1 if args.pair else 0]], np.float32)
    m.contact.capacity = 256
    m.contact.stiffness = 1600
    m.contact.beta = 1000
    sim = Simulation(
        [m.clone() for _ in range(args.worlds)],
        dt=1 / 120,
        sweeps=10,
        cache_capacity=4096,
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    path = []
    for _ in range(args.frames):
        sim.step()
        path.append(np.stack([w.body_pose.numpy() for w in sim.worlds]))
    path = np.asarray(path)
    drift = float(np.abs(path[:, :, 0, :2]).max())
    tilt = float(np.abs(path[:, :, 0, 3:] - initial_rotation).max())
    minimum = float(path[:, :, 0, 2].min() - contact_height)
    assert drift < 2e-6, ("horizontal drift", drift)
    assert tilt < 2e-5, ("spurious torque", tilt)
    assert minimum >= -2e-6, ("penetration", minimum)
    for w in sim.worlds[1:]:
        assert np.array_equal(w.body_pose.numpy(), sim.worlds[0].body_pose.numpy())
    if args.replay:
        from state_snapshot import snapshot, restore

        saved = snapshot(sim)
        for _ in range(5):
            sim.step()
        poses = [w.body_pose.clone() for w in sim.worlds]
        restore(sim, saved)
        for _ in range(5):
            sim.step()
        for w, expected in zip(sim.worlds, poses):
            assert np.array_equal(w.body_pose.numpy(), expected.numpy()), (
                "graph replay changed body state"
            )
        sim.reset()
        install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
        sim.enable_graph()
        for frame in range(args.frames):
            sim.step()
            actual = np.stack([w.body_pose.numpy() for w in sim.worlds])
            np.testing.assert_array_equal(actual, path[frame])
    result = dict(
        status="pass",
        replay_and_reset=args.replay,
        side=args.side,
        kind=args.kind,
        pair=args.pair,
        frames=args.frames,
        worlds=args.worlds,
        drift=drift,
        tilt=tilt,
        minimum_gap=minimum,
        final_pose=path[-1].tolist(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
