"""Live joint/FEM DAT, candidate coverage, affine publication and graph replay."""

# ruff: noqa: E402

import json
import sys
import time
from pathlib import Path

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.model.joints import JointModel
from vertex_lab.model.scene import cloth
from vertex_lab.solver.runtime import Simulation


def scene(worlds=1, mode=True, passes=8):
    model = cloth(9, size=0.4, height=0.10, pinned=False)
    for index in (0, 8, 72, 80):
        model.data.particle_flags[index] = 0
    bodies = [box(center=(-0.04, 0, 0.16)), box(center=(0.04, 0, 0.16))]
    bodies[1].angular_velocity[:] = [0, 0, 0.2]
    joint = JointModel(
        0, 1, "revolute", parent_position=[0.04, 0, 0], child_position=[-0.04, 0, 0]
    )
    model = model.with_bodies(bodies).with_joints([joint])
    model.contact.capacity = 4096
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=1 / 120,
        sweeps=5,
        cache_capacity=8192,
        solver_options=SolverSettings(
            inner=5, affine_bodies=True, joint_dat=mode, dat_max_passes=passes
        ),
    )
    return sim, joint


def main():
    sim, joint = scene()
    sim.enable_graph()
    owner = sim.solvers[0]
    block = owner.joint_acceptance
    trajectory, work, rows = [], [], []
    start = time.perf_counter()
    for frame in range(120):
        sim.step()
        pose = block.rigid.anchor.numpy()
        q = owner.integration.anchor.numpy()
        trajectory.append((pose.copy(), q.copy()))
        work.append(block.Work.numpy().tolist())
        rows.append(block.Rows.numpy().tolist())
        matrices = pose[0, :, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
        points = pose[0, :, :3] + np.einsum(
            "bij,bj->bi", matrices, [joint.parent_position, joint.child_position]
        )
        error = points[0] - points[1]
        assert np.max(abs(error)) <= 1e-4 / np.sqrt(3) + 8e-7, (frame, error)
        assert np.isfinite(q).all()
        if frame % 10 == 0:
            print(frame, rows[-1], work[-1], float(q[0, :81, 2].min()), flush=True)
    elapsed = (time.perf_counter() - start) * 1000 / len(trajectory)
    assert max(r[0] for r in rows) > 0, "No constrained contact exercised"
    sim.reset()
    sim.enable_graph()
    owner = sim.solvers[0]
    for frame, (pose, q) in enumerate(trajectory):
        sim.step()
        # Atomic candidate publication need not preserve row order. Compare actual states.
        np.testing.assert_allclose(owner.integration.anchor.numpy(), q, atol=2e-6, rtol=0)
        np.testing.assert_allclose(owner.rigid_data.anchor.numpy(), pose, atol=2e-6, rtol=0)
    report = dict(frames=120, diagnostic_ms=elapsed, rows=rows, work=work)
    output = Path("build/joint-block-dat/live.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print("live contact, affine endpoints, reset passed", flush=True)


if __name__ == "__main__":
    main()
