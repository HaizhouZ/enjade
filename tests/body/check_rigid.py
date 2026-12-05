"""Rigid model, actual joint LocalPCG and dual-state integration checks."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np

from enjade.model.body_model import BodyModel, rotation
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg


def box(mode="dynamic", center=(0, 0, 0.5), angular=(0, 0, 0)):
    points = np.array(
        [
            [x, y, z]
            for x in (-0.02, 0.02)
            for y in (-0.02, 0.02)
            for z in (-0.02, 0.02)
        ],
        np.float32,
    )
    tri = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ],
        np.int32,
    )
    return BodyModel(
        points,
        tri,
        0.1,
        np.eye(3) * (0.1 * 0.04**2 / 6),
        mode=mode,
        translation=center,
        angular_velocity=angular,
    )


def make_scene(worlds=1, rf=False, planes=False):
    m = cloth(3, height=2.0, ground=planes)
    # A fixed soft sheet keeps the retained material path present while isolating
    # rigid free-flight in the same joint solver.
    m.data.particle_flags[:] = 0
    m.contact.capacity = 256
    m = m.with_bodies(
        [
            box(angular=(0.2, 0.3, 0.1)),
            box("kinematic", center=(0.2, 0, 0.5)),
            box("static", center=(-0.2, 0, 0.5)),
        ]
    )
    models = [m.clone() for _ in range(worlds)]
    for wi, model in enumerate(models):
        model.bodies[0].velocity[0] = wi * 0.01
    sim = Simulation(
        m, num_envs=worlds, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=SolverSettings(inner=5, residual_forwarding=rf)),
    cache_capacity=4096,
        )
    for i, item in enumerate(models[1:], 1):
        sim.replace_world(i, item, None, None)
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--rf", action="store_true")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    sim = make_scene(args.worlds, args.rf)
    initial = [w.model.rest.numpy() for w in sim.worlds]
    for w in sim.worlds:
        w.set_body_target(1, [0.2, 0.02, 0.5], [np.cos(0.2), 0, 0, np.sin(0.2)])
    for _ in range(args.frames):
        sim.step()
    result = {"frames": args.frames, "worlds": args.worlds, "rf": args.rf}
    max_rigid = 0
    for wi, w in enumerate(sim.worlds):
        q = w.position_data.numpy()
        pose = w.body_pose.numpy()
        start = w.model.soft_vertex_count
        for bi, b in enumerate(w.model.bodies):
            expected = b.points @ rotation(pose[bi, 3:]).T + pose[bi, :3]
            max_rigid = max(
                max_rigid,
                float(np.max(np.abs(q[start : start + len(b.points)] - expected))),
            )
            start += len(b.points)
        target_z = 0.5 - 9.81 * (1 / 120) ** 2 * args.frames * (args.frames + 1) / 2
        np.testing.assert_allclose(pose[0, 2], target_z, atol=2e-6)
        np.testing.assert_allclose(pose[0, 0], wi * 0.01 * args.frames / 120, atol=2e-7)
        np.testing.assert_allclose(
            pose[1:, :3], np.array([[0.2, 0.02, 0.5], [-0.2, 0, 0.5]]), atol=1e-7
        )
        np.testing.assert_array_equal(
            q[: w.model.soft_vertex_count], initial[wi][: w.model.soft_vertex_count]
        )
        assert not np.any(w.contact_snapshot()["ids"] >= w.n)
    assert max_rigid < 2e-6, max_rigid
    result["max_rigid_error"] = max_rigid
    result["status"] = "pass"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
