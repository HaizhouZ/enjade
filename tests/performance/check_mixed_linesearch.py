"""Coupled search ownership and full BSR directional identity, including bodies."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/performance", "tests/body"]
import numpy as np
from check_bsr_only import NoCompiler, matrix
from check_rigid import box

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.model.scene import cloth
from vertex_lab.model.primitive import Primitive
from vertex_lab.solver.runtime import Simulation


def simulation(analytic, capacity=1024):
    model = cloth(5, height=0.022, pinned=False)
    body = box(center=(0, 0, 0), angular=(0.1, 0.2, 0))
    if analytic:
        body.primitives = [Primitive.sphere(0.02)]
    model = model.with_bodies([body])
    model.contact.capacity = capacity
    return Simulation(
        [model],
        dt=1 / 120,
        sweeps=3,
        solver_options=SolverSettings(linesearch=True),
    )


def audit(analytic):
    sim = simulation(analytic)
    batch = sim.runtime_batches[0]
    owner = sim.solvers[0]
    pcg = owner.pcg
    data = pcg.assembly
    search, owner.linesearch = owner.linesearch, None
    finish = owner.finish_outer
    checks = []

    def checked():
        d = data.displacement.numpy().reshape(-1).astype(float)
        a, _, _ = matrix(pcg)
        b = data.rhs.numpy().reshape(-1).astype(float)
        r = data.residual.numpy().reshape(-1).astype(float)
        exact, reused = d @ a @ d, d @ (b - r)
        assert abs(exact - reused) < 2e-5 * max(abs(exact), 1e-10), (exact, reused)
        tensors = [
            owner.integration.trial,
            owner.integration.anchor,
            owner.rigid_data.trial,
            owner.rigid_data.anchor,
            pcg.history,
            data.residual,
            batch.contact_history.state,
            batch.plane_data.state,
        ]
        before = [x.numpy() for x in tensors]
        search()
        for x, expected in zip(tensors, before):
            np.testing.assert_array_equal(x.numpy(), expected)
        stats = search.stats.numpy()[0]
        np.testing.assert_array_equal(
            data.displacement.numpy().reshape(-1),
            d.astype(np.float32) * np.float32(stats[0]),
        )
        np.testing.assert_array_equal(
            pcg.soft_result.numpy().reshape(-1, 3)[: data.soft],
            data.displacement.numpy().reshape(-1, 3)[: data.soft],
        )
        terms = search.work.numpy().sum(0)
        np.testing.assert_allclose(terms[9], -b @ d, rtol=1e-12, atol=1e-14)
        assert np.isfinite(stats).all()
        checks.append((batch.integration.status.numpy()[0, 1], stats[0]))
        finish()

    owner.finish_outer = checked
    for _ in range(4):
        sim.step()
    sim = simulation(analytic)
    run = sim.capture_run()
    run.launch(4)
    status = run.result()
    assert status["error"] == 0 and status["completed"] == 4, status
    print(
        "mixed search",
        analytic,
        "full BSR, shared alpha, state ownership, graph:",
        checks,
    )


def contact_oracle():
    """Independent quadrature of mixed rows, including zero-force transitions."""
    from scipy.integrate import quad

    sim = simulation(False, capacity=32768)
    batch = sim.runtime_batches[0]
    owner = sim.solvers[0]
    pcg = owner.pcg
    data = pcg.assembly
    search = owner.linesearch
    slots = batch.contact_history
    cap = data.cap
    q = owner.integration.trial.numpy()[0]
    pose = owner.rigid_data.trial.numpy()[0]
    ids = np.array([0, data.soft, data.soft + 1, data.soft + 2])
    weights = np.array([1, -0.2, -0.3, -0.5], np.float32)
    rng = np.random.default_rng(216)
    batch.plane_data.active.zero_()
    data.rhs.zero_()
    data.residual.zero_()
    slots.rows.zero_()
    batch.integration.status[0, 1] = 1
    slots.ids[0, :, 0] = ids.astype(np.int32)
    slots.weights[0, :, 0] = weights
    maximum = 0
    for zero in (True, False):
        for sample in range(12):
            weights = np.array(
                ((1, -0.2, -0.3, -0.5), (1, -1, 0, 0), (1, 0, -0.3, -0.7))[sample % 3],
                np.float32,
            )
            slots.weights[0, :, 0] = weights
            direction = rng.normal(size=(pcg.nodes, 3)).astype(np.float32) * 0.0007
            data.displacement.copy_(direction[:, :, None])
            pcg.soft_result[: data.soft].copy_(direction[: data.soft])
            point_direction = []
            for vertex in ids:
                if vertex < data.soft:
                    point_direction.append(direction[vertex].astype(float))
                else:
                    point_direction.append(
                        direction[data.soft].astype(float)
                        + np.cross(
                            direction[data.soft + 1].astype(float),
                            q[vertex].astype(float) - pose[0, :3],
                        )
                    )
            point_direction = np.array(point_direction)
            x = np.sum(weights[:, None] * q[ids].astype(float), axis=0)
            d = np.sum(weights[:, None] * point_direction, axis=0)
            normal = np.array([0, 0, 1.0])
            prior = (x - np.array([0.00012, -0.00008, 0.00004])).astype(np.float32)
            kn, mu, eta, episode = 1000.0, 0.7, 3.0, np.float32(0.8)
            bias = np.float32(x[2] + (-0.0005 if zero else 0.0001))
            lam = np.array([0.05, -0.03, 0.2], np.float32)

            def force(t):
                at = x + t * d
                slip = at - prior
                fn = max(0.0, lam[2] + kn * (bias - at[2]))
                ft = (
                    lam.astype(float) - normal * lam[2] - kn * (slip - normal * slip[2])
                )
                ft *= min(1.0, mu * fn / max(np.linalg.norm(ft), 1e-30))
                return (
                    normal * (fn - (eta * slip[2] if fn > 0 and slip[2] < 0 else 0.0))
                    + ft
                )

            f = force(0)
            h = kn * np.eye(3) if not zero else np.zeros((3, 3))
            if not zero:
                h += eta * np.outer(normal, normal)
            packed = np.zeros((cap, 20), np.float32)
            packed[0, :4] = ids.astype(np.int32).view(np.float32)
            packed[0, 4:8] = weights
            packed[0, 8:11] = episode * f
            packed[0, 11:17] = episode * h[np.triu_indices(3)]
            batch.contact_inputs[0].copy_(packed)
            sample_data = np.zeros(slots.data.shape, np.float32)
            sample_data[0, :3, 0] = prior
            sample_data[0, 12:16, 0] = [mu, eta, 0, bias]
            slots.data.copy_(sample_data)
            state = np.zeros(slots.state.shape, np.float32)
            state[0, 0] = [*lam, kn, *normal, episode]
            slots.state.copy_(state)
            program = search.call_terms
            program()
            actual = search.work.numpy().sum(0)[:9]
            quadratic = episode * d @ h @ d
            expected = []
            for choice in range(9):
                alpha = 2.0 ** (-choice)
                crossing = (bias - x[2] + lam[2] / kn) / d[2] if d[2] else -1
                points = [crossing] if 0 < crossing < alpha else []
                work = quad(
                    lambda t: -episode * force(t) @ d,
                    0,
                    alpha,
                    points=points,
                    epsabs=1e-11,
                    limit=100,
                )[0]
                expected.append(
                    work
                    + alpha * (packed[0, 8:11].astype(float) @ d)
                    - 0.5 * alpha**2 * quadratic
                )
            difference = float(np.max(np.abs(actual - expected)))
            maximum = max(maximum, difference)
            assert difference < 3e-7, (zero, sample, actual, expected, difference)
    print("mixed contact independent directional work max error J:", maximum)
    # Repeating a valid published row isolates partition coverage from geometry.
    # Include partial warps, partial blocks, and more rows than the worker grid.
    one = search.work.numpy().sum(0)
    assert np.max(np.abs(one)) > 1e-12
    counts = (
        0,
        1,
        31,
        32,
        33,
        127,
        128,
        129,
        4096,
        4097,
        8192,
        8193,
        16384,
        16385,
        16511,
        16512,
        16513,
        32768,
        1,
        0,
    )
    for count in counts:
        batch.integration.status[0, 1] = count
        search.work.fill_(float("nan"))
        program()
        np.testing.assert_allclose(
            search.work.numpy().sum(0), count * one, rtol=1e-11, atol=1e-13
        )
    print("mixed contact partition coverage through 32768 rows and empty outputs: pass")


if __name__ == "__main__":
    sys.meta_path.insert(0, NoCompiler())
    audit(False)
    audit(True)
    contact_oracle()
