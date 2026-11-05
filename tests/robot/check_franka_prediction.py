# ruff: noqa: E402
"""Target initial iterate preserves inertia/prior and rigid proxies."""

import sys

sys.path[:0] = ["src", "examples"]
import numpy as np
from franka_cloth import build

from vertex_lab.common.fields import Field
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def main():
    model, _ = build()
    sim = Simulation(
        [model],
        dt=1 / 120,
        sweeps=10,
        cache_capacity=262144,
        cache_slack=0.001,
        solver_options=SolverSettings(inner=5, residual_forwarding=True),
    )
    batch = sim.runtime_batches[0]
    complete = sim.solvers[0].complete
    n, ns = len(model.rest), model.soft_vertex_count
    q0 = batch.integration.positions.view(1, n, 3).clone()
    # Cover penetrating/free predictions in both tangential and normal directions.
    batch.integration.velocity.view(1, n, 3)[0, :ns, 0] = 0.01
    batch.integration.velocity.view(1, n, 3)[0, :ns:2, 2] = 0.2
    for stage in complete.prediction:
        stage()
    floats = batch.integration.scalars.view(1, -1)
    layout = batch.local_data.layout

    def field(which):
        start = layout[which]
        return floats[0, start : start + 3 * n].view(n, 3).numpy().copy()

    inertia, prior = field(Field.inertia), field(Field.old_q)
    predicted = q0.numpy()[0] + batch.integration.displacement.view(n, 3).numpy()
    complete.prediction_complete()
    actual = batch.integration.positions.view(n, 3).numpy()
    expected = predicted.copy()
    np.testing.assert_allclose(actual, expected, atol=4e-8)
    np.testing.assert_array_equal(field(Field.inertia), inertia)
    np.testing.assert_array_equal(field(Field.old_q), prior)
    np.testing.assert_array_equal(actual[ns:], predicted[ns:])
    np.testing.assert_allclose(actual[:ns], inertia[:ns], atol=4e-8)
    print("PASS target initial; unchanged inertia, prior, rigid proxies")


if __name__ == "__main__":
    main()
