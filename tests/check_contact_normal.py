# ruff: noqa: E402
"""Zero-force plane curvature is absent for both rigid and soft increments."""

import sys

sys.path[:0] = ["src", "tests"]
import numpy as np
from check_contact_area import plane_probe
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.common import runtime as gpu


def main():
    normal = np.array([0.6, 0, 0.8], np.float32)
    heights = np.array([-0.04, 0.001, 0.005, 0.005, -0.04], np.float32)
    loads = np.array([0, 4, 0, 10, 0], np.float32)
    n = len(heights)
    q = heights[:, None] * normal
    state = np.zeros((1, n, 4, 1), np.float32)
    state[0, :, :3, 0] = loads[:, None] * normal
    state[0, :, 3, 0] = 1000
    active = np.ones((1, n, 1), np.int32)
    active[0, -1, 0] = 0
    prior_depth = np.full((1, n, 1), 0.02, np.float32)
    table = np.zeros((1, 1, 22), np.float32)
    table[0, 0, :3] = normal
    table[0, 0, 3] = 0.002
    table[0, 0, 16:] = np.outer(normal, normal)[np.triu_indices(3)]
    f = np.r_[q.ravel(), np.zeros(n)].astype(np.float32)
    for mu in (0, 0.5):
        for alpha in (0, 0.95):
            table[0, 0, 8] = mu
            table[0, 0, 10] = alpha
            out = gpu.zeros((n, 12))
            plane_probe(n, (0,) * 65,
                gpu.tensor(f),
                gpu.tensor(q),
                gpu.tensor(state),
                gpu.tensor(active),
                gpu.tensor(prior_depth),
                gpu.tensor(table),
                out,
            )
            result = out.numpy()
            depth = 0.002 - heights
            effective = np.where(depth < 0, depth, depth - alpha * 0.02)
            fn = np.maximum(0, loads + 1000 * effective)
            for i in range(n):
                expected_force = normal * fn[i]
                h = 1000 * (np.eye(3) if mu > 0 else np.outer(normal, normal)) if fn[i] > 0 else np.zeros((3, 3))
                live = active[0, i, 0]
                np.testing.assert_allclose(
                    result[i, :3], live * expected_force, atol=5e-6
                )
                np.testing.assert_allclose(
                    result[i, 3:].reshape(3, 3), live * h, atol=1e-4
                )
    print(
        "PASS force-gated rigid plane curvature; inactive rows; friction branches; prior-depth stabilization preserved"
    )


def check_bsr():
    from vertex_lab.model.scene import cloth
    from vertex_lab.solver.runtime import Simulation

    model = cloth(3, height=0.005, ground=True)
    model.contact.self_contact = False
    simulation = Simulation(
        [model],
        dt=0.01,
        sweeps=1,
        gravity=(0, 0, 0),
        solver_options=SolverSettings(inner=5, residual_forwarding=True),
    )
    simulation.step()
    solve = simulation.solvers[0]
    plane = solve.plane
    solve.pcg.initialize()
    solve.assembly()
    active_matrix = (
        solve.assembly.data.coefficients.numpy().copy(),
        solve.assembly.data.inverse.numpy().copy(),
    )
    state = plane.data.state.numpy()
    active = plane.data.active.numpy()
    assert active.sum() > 0
    np.testing.assert_array_equal(state[:, :, :3], 0)
    plane.data.active.zero_()
    solve.pcg.initialize()
    solve.assembly()
    inactive_matrix = (
        solve.assembly.data.coefficients.numpy(),
        solve.assembly.data.inverse.numpy(),
    )
    for actual, expected in zip(active_matrix, inactive_matrix):
        np.testing.assert_allclose(actual, expected, atol=1e-4)
    print("PASS soft BSR: zero-force plane has no curvature; history remains live")


if __name__ == "__main__":
    main()
    check_bsr()
