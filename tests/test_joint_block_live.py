"""Live joint/FEM DAT, candidate coverage, affine publication and graph replay."""

# ruff: noqa: E402

import time

import numpy as np
from solver_helpers import joint_scene



def test_joint_block_live():
    sim, joint = joint_scene()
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
    print("live contact, affine endpoints, reset passed", flush=True)
