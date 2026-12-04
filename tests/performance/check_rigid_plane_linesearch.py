"""Frozen rigid/plane work across inactive and active contact transitions."""

import sys

sys.path[:0] = ["src", "tests/performance", "tests/body"]

import numpy as np

from check_mixed_linesearch import simulation
from vertex_lab.common.fields import Field


def main():
    sim = simulation(False)
    batch = sim.runtime_batches[0]
    solver = sim.solvers[0]
    assembly = solver.pcg.assembly
    plane = batch.plane_data
    vertex = assembly.soft
    z = solver.integration.trial.numpy()[0, vertex, 2]

    offset = int(solver.integration.integers[0, Field.collision_thickness])
    z -= float(solver.integration.scalars[0, offset + vertex])
    plane.compliance.fill_(0.001)
    plane.tangent_compliance.fill_(0.001)
    plane.active.zero_()
    plane.state.zero_()
    plane.depth.zero_()
    assembly.rhs.zero_()
    assembly.residual.zero_()
    batch.integration.status[0, 1] = 0
    active = np.zeros(plane.active.shape, np.int32)
    active[0, vertex, 0] = 1
    plane.active.copy_(active)
    state = np.zeros(plane.state.shape, np.float32)
    state[0, vertex, 3, 0] = 1000.0
    plane.state.copy_(state)
    steps = 2.0 ** (-np.arange(9))
    reports = []
    for depth, direction, transition in (
        (-0.0005, -0.001, "activation"),
        (-0.002, -0.001, "inactive"),
        (0.0005, -0.001, "loaded"),
        (0.00025, 0.001, "release"),
    ):
        displacement = np.zeros(assembly.displacement.shape, np.float32)
        displacement[assembly.soft, 2, 0] = direction
        assembly.displacement.copy_(displacement)
        table = np.zeros(plane.table.shape, np.float32)
        table[0, 0, 2] = 1
        table[0, 0, 3] = z + depth
        plane.table.copy_(table)
        solver.linesearch()
        actual = solver.linesearch.work.numpy().sum(0)[:9]
        # FB with zero history has F = 2 depth / (1.05 s) on the loaded side.
        stiffness = 2 / (1.05 * 0.001)
        initial = stiffness * max(0., depth)
        tangent = stiffness if depth > 0 else 0.
        endpoint = stiffness * np.maximum(0., depth - steps * direction)
        expected = (initial - endpoint) * direction - 0.5 * steps * tangent * direction**2
        error = float(np.max(np.abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
        reports.append((transition, error))
    print("rigid plane frozen-work transitions:", reports)


if __name__ == "__main__":
    main()
