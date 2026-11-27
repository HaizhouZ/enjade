"""Independent cloth eigenspace, Galerkin, and full BSR residual checks."""

# ruff: noqa: E402
import sys
from dataclasses import replace

import numpy as np

sys.path[:0] = ["src", "tests/body"]
from check_rigid import box
from check_bsr_only import matrix
from vertex_lab.model.scene import cloth
from vertex_lab.solver.runtime import Simulation, SolverSettings
from vertex_lab.model.primitive import Primitive


def check(pd, affine):
    model = cloth(7, height=0.022, pinned=True)
    obstacle = box(center=(0, 0, 0))
    obstacle.primitives = [Primitive.sphere(0.02)]
    model = model.with_bodies([obstacle])
    model.contact.capacity = 1024
    options = SolverSettings(
        inner=10, coarse_modes=7, pd_cloth=pd, affine_bodies=affine
    )
    sim = Simulation([model], dt=1 / 240, sweeps=2, solver_options=options)
    owner = sim.solvers[0]
    pcg = owner.pcg
    coarse = pcg.coarse
    q = coarse.basis.numpy().astype(float)
    n = q.shape[1]
    tri = model.data.tri_indices.numpy()
    edges = np.unique(
        np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    lap = np.zeros((n, n))
    a, b = edges.T
    lap[a, b] = lap[b, a] = -1
    lap[np.diag_indices(n)] = -lap.sum(axis=1)
    free = (model.data.particle_flags.numpy()[:n] & 1).astype(bool)
    assert not q[:, ~free].any()
    reduced = lap[free][:, free]
    values = np.linalg.eigvalsh(reduced)[: len(q)]
    assert np.linalg.norm(q @ q.T - np.eye(len(q))) < 2e-5
    np.testing.assert_allclose(
        q[:, free] @ reduced, values[:, None] * q[:, free], atol=3e-5
    )
    mapping = np.zeros((coarse.dofs, 3 * len(q)))
    mapping[: 3 * n] = (
        np.kron(q.T, np.eye(3))
        .reshape(n * 3, len(q), 3)
        .transpose(0, 2, 1)
        .reshape(n * 3, -1)
    )
    coupling = []

    def checked():
        system = pcg.assembly
        A, _, mask = matrix(pcg)
        rhs = system.rhs.numpy().astype(float)
        coarse.prepare()
        az = A @ mapping
        az[~mask] = 0
        image = coarse.image.numpy().transpose(2, 0, 1).reshape(coarse.dofs, -1)
        np.testing.assert_allclose(image, az, atol=1e-3, rtol=5e-5)
        coupling.append(np.linalg.norm(az[3 * n :]))
        expected = np.linalg.solve(mapping.T @ az, mapping.T @ rhs)
        x0 = mapping @ expected
        x = coarse.correction.numpy()[: 3 * n]
        assert np.linalg.norm(x - x0[: 3 * n]) < 1e-4 * max(1e-8, np.linalg.norm(x))
        assert coarse.info.item() == 0
        # A reduced rigid solver can replace its inertia load on the remaining
        # RHS. The published full RHS and residual must include that update.
        if affine:
            rigid = slice(3 * n, None)
            delta = np.linspace(-0.05, 0.05, coarse.dofs - 3 * n).astype(np.float32)
            system.rhs[rigid].copy_(system.rhs[rigid].numpy() + delta)
            rhs[rigid] += delta
        pcg._solve()
        if affine:
            coarse.preserve_rigid_load()
        coarse.publish()
        if affine:
            np.testing.assert_array_equal(system.rhs.numpy()[:3*n], rhs[:3*n])
            np.testing.assert_allclose(system.rhs.numpy()[rigid], rhs[rigid], rtol=1e-5, atol=2e-6)
        else:
            np.testing.assert_array_equal(system.rhs.numpy(), rhs)
        sol = system.solution.numpy().ravel()
        r = system.residual.numpy().ravel()
        assert not np.any(sol[~mask])
        residual_error = np.linalg.norm((rhs - A @ sol - r)[mask])
        assert residual_error < 2e-4 * max(np.linalg.norm(rhs), 1e-7), residual_error
        np.testing.assert_array_equal(pcg.soft_result.numpy()[:n].ravel(), sol[: 3 * n])

    pcg.solve = checked
    sim.step()
    assert max(coupling) > 0
    print(f"PD={pd} affine={affine} coupled outer solves={len(coupling)}")


def check_graph():
    model = cloth(7)
    defaults = SolverSettings()

    def trajectory(opts):
        sim = Simulation([model], sweeps=3, solver_options=opts)
        run = sim.capture_run(record=4)
        run.launch(4)
        assert run.result()["error"] == 0
        return run.records[0].positions.numpy()

    native = trajectory(defaults)
    np.testing.assert_array_equal(
        native, trajectory(replace(defaults, coarse_modes=0, pd_cloth=False))
    )
    for pd in (False, True):
        opts = replace(defaults, coarse_modes=7, pd_cloth=pd)
        first = trajectory(opts)
        np.testing.assert_allclose(first, trajectory(opts), atol=5e-7, rtol=0)
    sim = Simulation([model], solver_options=replace(defaults, coarse_modes=8))
    basis = sim.solvers[0].pcg.coarse.basis
    sim.install_pcg(replace(defaults, pd_cloth=True, coarse_modes=5))
    assert sim.solvers[0].pcg.coarse.basis.data_ptr() == basis.data_ptr()
    sim.reset()
    assert sim.solvers[0].pcg.coarse.basis.data_ptr() == basis.data_ptr()
    sim.install_pcg(defaults)
    assert not np.any(sim.solvers[0].local.data.plan.elements.numpy()[:, 6] & 4)


def check_failure():
    model = cloth(4)
    try:
        Simulation([model], solver_options=SolverSettings(coarse_modes=16))
    except ValueError as error:
        assert "free cloth" in str(error)
    else:
        raise AssertionError("Accepted more modes than free cloth vertices")
    sim = Simulation([model], solver_options=SolverSettings(coarse_modes=3))
    coarse = sim.solvers[0].pcg.coarse

    def zero_action():
        coarse.image.zero_()

    coarse.action = zero_action
    run = sim.capture_run()
    run.launch(1)
    status = run.result()
    assert status["error"] and status["completed"] == 0
    assert coarse.info.item() > 0
    sim.reset()
    sim.step()


if __name__ == "__main__":
    for pd in (False, True):
        for affine in (False, True):
            check(pd, affine)
    check_graph()
    check_failure()
