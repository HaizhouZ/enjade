# ruff: noqa: E402
"""Plane-aware initial iterate preserves inertia/prior and native VBD prediction."""

import sys

sys.path[:0] = ["src", "examples"]
import numpy as np
from franka_cloth import build
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.common.fields import Field


def main():
    model, _ = build()
    sim = Simulation(
        [model], dt=1 / 120, sweeps=10, cache_capacity=262144, cache_slack=0.001
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    batch = sim.runtime_batches[0]
    dual, complete = batch.nonlocal_step, batch.nonlocal_step.complete
    n, ns = len(model.rest), model.soft_vertex_count
    q0 = batch.args[2].view(1, n, 3).clone()
    # Cover penetrating/free predictions in both tangential and normal directions.
    batch.velocity.view(1, n, 3)[0, :ns, 0] = 0.01
    batch.velocity.view(1, n, 3)[0, :ns:2, 2] = 0.2
    complete.predict()
    floats = batch.args[1].view(1, -1)
    layout = batch.compact_local.layout

    def field(which):
        start = layout[which]
        return floats[0, start : start + 3 * n].view(n, 3).cpu().numpy().copy()

    inertia, prior = field(Field.inertia), field(Field.old_q)
    predicted = q0.cpu().numpy()[0] + batch.args[3].view(n, 3).cpu().numpy()
    original_args = tuple(
        t.clone() if hasattr(t, "clone") else t for t in complete.args
    )
    # Native VBD kernel keeps its original uncorrected initial guess.
    complete.kernels["prediction"](*original_args, 0)
    np.testing.assert_allclose(original_args[2].cpu().numpy()[0], predicted, atol=4e-8)
    dual.completion["prediction"](*complete.args, 0)
    actual = batch.args[2].view(n, 3).cpu().numpy()
    expected = predicted.copy()
    invmass = model.data["particle_mass"][:ns] * 120**2
    kn, radius = model.contact.stiffness, model.contact.radius
    expected[:ns, 2] += np.maximum(radius - expected[:ns, 2], 0) * kn / (invmass + kn)
    np.testing.assert_allclose(actual, expected, atol=4e-8)
    np.testing.assert_array_equal(field(Field.inertia), inertia)
    np.testing.assert_array_equal(field(Field.old_q), prior)
    np.testing.assert_array_equal(actual[ns:], predicted[ns:])
    selected = inertia[:ns, 2] < radius
    # Stationarity of the independent normal mass+penalty minimizer, FP64 oracle.
    solution = (invmass * inertia[:ns, 2] + kn * radius) / (invmass + kn)
    np.testing.assert_allclose(actual[:ns, 2][selected], solution[selected], atol=4e-8)
    print(
        "PASS analytic plane seed; unchanged inertia, prior, rigid proxies and VBD prediction"
    )


if __name__ == "__main__":
    main()
