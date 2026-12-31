from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from solver_helpers import box, cloth, matrix, reference

from enjade.api import _compile
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu
from enjade.core.budget import MeshBudget
from enjade.core.fields.spec import Field
from enjade.core.layout.primitive import Primitive
from enjade.solver.pcg.pcg_step import PCGAlgo

if TYPE_CHECKING:
    from enjade.execution.dual_state_step import LinearSolve
    from enjade.solver.preconditioner.galerkin_step import ClothGalerkin


def _require_pcg(pcg: LinearSolve) -> PCGAlgo:
    if not isinstance(pcg, PCGAlgo):
        raise TypeError("Expected mesh PCG")
    return pcg


def _require_coarse(pcg: LinearSolve) -> ClothGalerkin:
    if pcg.coarse is None:
        raise ValueError("Expected Galerkin correction")
    return pcg.coarse


def _check_pinned_pcg(modes: int):
    model = cloth(11, pinned=False, ground=False)
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            sweeps=5,
            solver=SolverSettings(
                inner=10, coarse_modes=modes, residual_forwarding=True
            ),
        ),
    )
    w = sim.world
    pcg = _require_pcg(sim.execution.solvers[0].pcg)
    solve = pcg.solve
    pins = [59, 60, 61]
    locked = np.repeat(np.isin(np.arange(121), pins), 3)
    flags = [w.integers[w.header[Field.particle_flags] + j] for j in pins]
    old = [v.numpy() for v in flags]
    sim.step()
    for j, flag, value in zip(pins, flags, old):
        flag.copy_(np.asarray(int(value) & ~1, np.int32))
        w.target[j].copy_(w.positions()[j] + np.array([0, 0, 0.001], np.float32))

    calls: list[int] = []

    def probe() -> None:
        if pcg.history is None:
            raise ValueError("Expected forwarded residual")
        A, M, free = matrix(pcg, raw=True)
        np.testing.assert_array_equal(~free, locked)
        assert not A[locked].any() and not A[:, locked].any()
        b = pcg.assembly.rhs.numpy().astype(np.float64)
        assert not b[locked].any()
        history = pcg.history.numpy().reshape(-1)
        history[locked] = 10
        pcg.history.copy_(history.reshape(pcg.history.shape))
        solve()
        x = pcg.soft_result.numpy(expected=np.float32).ravel()
        assert not x[locked].any() and not pcg.history.numpy().ravel()[locked].any()
        if not modes and not calls:
            ix = np.ix_(free, free)
            expected, _ = reference(
                A[ix], M[ix], b[free], history[free].astype(np.float64), 9, False
            )
            np.testing.assert_allclose(x[free], expected, atol=2e-7, rtol=2e-4)
            # Pinned rows in the middle of the partition must not shift
            # subsequent rows' metadata when the shared cache runs out.
            cache = pcg.assembly.cache_control
            saved_cache = cache.numpy()
            saved_history = pcg.history.numpy()
            saved_residual = pcg.assembly.residual.numpy()
            try:
                for limit in (0, 17):
                    cache.fill_(limit)
                    pcg.history.copy_(history.reshape(pcg.history.shape))
                    solve()
                    np.testing.assert_array_equal(
                        pcg.soft_result.numpy(expected=np.float32).ravel(), x
                    )
                    np.testing.assert_array_equal(pcg.history.numpy(), saved_history)
                    np.testing.assert_array_equal(
                        pcg.assembly.residual.numpy(), saved_residual
                    )
            finally:
                cache.copy_(saved_cache)
        calls.append(1)

    pcg.solve = probe
    sim.step()
    assert len(calls) == 5
    pcg.solve = solve
    for flag, value in zip(flags, old):
        flag.copy_(value)
    sim.step()
    A, _, free = matrix(pcg, raw=True)
    assert free.all() and A[locked][:, ~locked].any()


def test_pinned_pcg():
    for modes in (0, 7):
        _check_pinned_pcg(modes)


def _check_cloth_galerkin(pd: bool, affine: bool):
    model = cloth(7, height=0.022, pinned=True)
    obstacle = box(center=(0, 0, 0))
    obstacle.primitives = (Primitive.sphere(0.02),)
    model = _compile.attach_bodies(model, [obstacle])
    model.contact.capacity = 1024
    options = SolverSettings(
        inner=10, coarse_modes=7, pd_cloth=pd, affine_bodies=affine
    )
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 240, sweeps=2, solver=options))
    owner = sim.execution.solvers[0]
    pcg = _require_pcg(owner.pcg)
    coarse = _require_coarse(pcg)
    q = coarse.basis.numpy().astype(np.float64)
    n = q.shape[1]
    from copy import copy

    from enjade.solver.preconditioner.galerkin_step import prepare_pd

    local = copy(owner.local.data)
    if not pd:
        prepare_pd(local, sim.worlds[0])
    # Build the independent weighted strain/curvature map on coordinate probes.
    probes = np.eye(n, dtype=np.float64)
    rows: list[npt.NDArray[np.float64]] = []
    for i, element in enumerate(local.plan.elements.numpy(expected=np.uint32)):
        data = element.view(np.float32).astype(np.float64)
        if i < local.plan.tri_count:
            a, b, c = (
                probes[int(element[0])],
                probes[int(element[1])],
                probes[int(element[2])],
            )
            strain = data[7:11].reshape(2, 2).T @ np.stack((b - a, c - a))
            rows.extend(np.sqrt(data[14] * data[16]) * strain)
        else:
            rows.append(
                np.sqrt(data[11])
                * np.matmul(data[7:11], np.take(probes, element[:4], axis=0))
            )
    lap = np.asarray(rows).T @ np.asarray(rows)
    flags = model.data.particle_flags
    masses = model.data.particle_mass
    if not isinstance(flags, gpu.Tensor) or not isinstance(masses, gpu.Tensor):
        raise TypeError("Expected device material data")
    free = (flags.numpy(expected=np.int32)[:n] & 1).astype(bool)
    assert not q[:, ~free].any()
    mass = masses.numpy(expected=np.float32)[:n][free].astype(np.float64)
    mass /= mass.mean()
    reduced = lap[free][:, free] / np.sqrt(np.outer(mass, mass))
    values = np.linalg.eigvalsh(reduced)[: len(q)]
    u = q[:, free] * np.sqrt(mass)
    assert np.linalg.norm(u @ u.T - np.eye(len(q))) < 2e-5
    assert np.linalg.norm(u @ reduced - values[:, None] * u) < 1e-5 * np.linalg.norm(
        reduced
    )
    mapping = np.zeros((coarse.dofs, 3 * len(q)))
    mapping[: 3 * n] = (
        np.kron(q.T, np.eye(3))
        .reshape(n * 3, len(q), 3)
        .transpose(0, 2, 1)
        .reshape(n * 3, -1)
    )
    coupling: list[float] = []

    def checked() -> None:
        system = pcg.assembly
        A, _, mask = matrix(pcg)
        rhs = system.rhs.numpy().astype(np.float64)
        coarse.prepare()
        az: npt.NDArray[np.float64] = A @ mapping
        az[~mask] = 0
        image = (
            coarse.image.numpy(expected=np.float32)
            .transpose(2, 0, 1)
            .reshape(coarse.dofs, -1)
        )
        np.testing.assert_allclose(image, az, atol=1e-3, rtol=5e-5)
        coupling.append(np.linalg.norm(az[3 * n :]))
        expected: npt.NDArray[np.float64] = np.linalg.solve(
            np.matmul(mapping.T, az), np.matmul(mapping.T, rhs)
        )
        x0: npt.NDArray[np.float64] = mapping @ expected
        x = coarse.correction.numpy(expected=np.float32)[: 3 * n]
        assert np.linalg.norm(x - x0[: 3 * n]) < 1e-4 * max(1e-8, np.linalg.norm(x))
        assert coarse.info.item() == 0
        # A reduced rigid solver can replace its inertia load on the remaining
        # RHS. The published full RHS and residual must include that update.
        rigid = slice(3 * n, None)
        if affine:
            delta = np.linspace(-0.05, 0.05, coarse.dofs - 3 * n).astype(np.float32)
            system.rhs[rigid].copy_(system.rhs[rigid].numpy() + delta)
            rhs[rigid] += delta
        pcg.solve_inner()
        if affine:
            coarse.preserve_rigid_load()
        coarse.publish()
        if affine:
            np.testing.assert_array_equal(system.rhs.numpy()[: 3 * n], rhs[: 3 * n])
            np.testing.assert_allclose(
                system.rhs.numpy(expected=np.float32)[rigid],
                rhs[rigid],
                rtol=1e-5,
                atol=2e-6,
            )
        else:
            np.testing.assert_array_equal(system.rhs.numpy(), rhs)
        sol = system.solution.numpy(expected=np.float32).ravel()
        r = system.residual.numpy(expected=np.float32).ravel()
        assert not np.any(sol[~mask])
        difference: npt.NDArray[np.float64] = rhs - A @ sol - r
        residual_error = np.linalg.norm(difference[mask])
        assert residual_error < 2e-4 * max(np.linalg.norm(rhs), 1e-7), residual_error
        np.testing.assert_array_equal(pcg.soft_result.numpy()[:n].ravel(), sol[: 3 * n])

    pcg.solve = checked
    sim.step()
    assert max(coupling) > 0


def test_graph():
    model = cloth(7)
    defaults = SolverSettings()

    def trajectory(opts: SolverSettings) -> npt.NDArray[np.float32]:
        sim = Simulation(model, cfg=SimulationCfg(sweeps=3, solver=opts))
        run = sim.capture_run(record=4)
        run.launch(4)
        assert run.result()["error"] == 0
        return run.records[0].positions.numpy(expected=np.float32)

    native = trajectory(defaults)
    np.testing.assert_array_equal(
        native,
        trajectory(replace(defaults, coarse_modes=0, pd_cloth=False, pdas=False)),
    )
    for pd in (False, True):
        opts = replace(defaults, coarse_modes=7, pd_cloth=pd)
        first = trajectory(opts)
        np.testing.assert_allclose(first, trajectory(opts), atol=5e-7, rtol=0)
    sim = Simulation(model, cfg=SimulationCfg(solver=replace(defaults, coarse_modes=8)))
    basis = _require_coarse(sim.execution.solvers[0].pcg).basis
    sim.solver_options = replace(defaults, pd_cloth=True, coarse_modes=5)
    assert (
        _require_coarse(sim.execution.solvers[0].pcg).basis.data_ptr()
        == basis.data_ptr()
    )
    sim.reset()
    assert (
        _require_coarse(sim.execution.solvers[0].pcg).basis.data_ptr()
        == basis.data_ptr()
    )
    sim.solver_options = defaults
    assert not np.any(
        sim.execution.solvers[0].local.data.plan.elements.numpy(expected=np.uint32)[
            :, 6
        ]
        & 4
    )


def test_predictor():
    model = cloth(9, height=0.0005, pinned=False)
    cfg = SimulationCfg(
        sweeps=5, solver=SolverSettings(inner=10, pdas=True, coarse_modes=64)
    )
    sim = Simulation(model, cfg=cfg, num_envs=2)
    for enabled in (False, True):
        sim.solver_options = replace(sim.solver_options, pdas=enabled)
        for world in sim.worlds:
            if world.plane_history is None:
                raise ValueError("Expected plane history")
            assert world.plane_history.state.shape[-1] == (12 if enabled else 4)
    run = sim.capture_run()
    run.launch(1)
    assert not run.result()["error"]
    for world in sim.worlds:
        if world.plane_history is None:
            raise ValueError("Expected plane history")
        assert np.isfinite(np.asarray(world.positions(), dtype=np.float32)).all()
        assert world.plane_history.active.numpy().any()
        assert world.plane_history.state.numpy()[..., 11].all()
    np.testing.assert_allclose(
        np.asarray(sim.worlds[0].positions(), dtype=np.float32),
        np.asarray(sim.worlds[1].positions(), dtype=np.float32),
        atol=1e-6,
    )


def test_failure():
    model = cloth(4)
    try:
        Simulation(model, cfg=SimulationCfg(solver=SolverSettings(coarse_modes=16)))
    except ValueError as error:
        assert "free cloth" in str(error)
    else:
        raise AssertionError("Accepted more modes than free cloth vertices")
    sim = Simulation(model, cfg=SimulationCfg(solver=SolverSettings(coarse_modes=3)))
    coarse = _require_coarse(sim.execution.solvers[0].pcg)

    def zero_action() -> None:
        coarse.image.zero_()

    action = coarse.action
    coarse.action = zero_action
    run = sim.capture_run()
    run.launch(1)
    status = run.result()
    assert status["error"] and status["completed"] == 0
    assert int(coarse.info.item()) > 0
    coarse.action = action
    sim.reset()
    sim.step()


def test_cloth_galerkin():
    for pd in (False, True):
        for affine in (False, True):
            _check_cloth_galerkin(pd, affine)


def test_mesh_work_plan_keeps_units_intact():
    from enjade.backend import runtime as gpu
    from enjade.core.data import AssemblyData, PcgWorkspaceData
    from enjade.solver.pcg.pcg_step import PCGAlgo

    # Cross a full block at both ends of the soft/rigid interface. Extra
    # static work can request more partitions than the scalar minimum.
    for width in (6, 9, 12):
        for soft, bodies in ((97, 0), (0, 49), (95, 1), (1, 49), (288, 33), (1025, 15)):
            n = 3 * soft + width * bodies
            for work in (0, 16384):
                data = AssemblyData[gpu.Tensor](
                    soft=soft,
                    solver_soft=soft,
                    bodies=bodies,
                    body_dofs=width,
                    static_work=work,
                    support_bound=n,
                )
                data.rhs = gpu.empty(n)
                data.residual = gpu.empty((n // 3, 3, 1))
                data.soft_result = gpu.empty((soft, 3))
                pcg = PCGAlgo(
                    data, budget=MeshBudget.device(gpu.device_properties(), 2)
                )
                if not isinstance(pcg.workspace, PcgWorkspaceData):
                    raise TypeError("Expected mesh PCG workspace")
                assert data.partition_prefix.shape == (soft + bodies + 1,)
                assert (
                    data.partition_prefix.data_ptr()
                    == pcg.workspace.exchange.data_ptr()
                )
                bounds = data.bounds.numpy(expected=np.int32)
                assert len(bounds) == pcg.blocks + 1
                assert bounds[0] == 0 and bounds[-1] == n
                spans = np.diff(bounds)
                assert np.all((0 < spans) & (spans <= 288))
                starts = data.unit_start.numpy(expected=np.int32)
                np.testing.assert_array_equal(starts[bounds[:-1]], bounds[:-1])
                expected = np.where(np.arange(n) < 3 * soft, 3, width)
                np.testing.assert_array_equal(data.unit_size.numpy(), expected)


def test_fixed_pcg_preserves_forwarded_residual_orthogonality():
    """A long FP32 solve must not undo convergence along the history vector."""
    from enjade.backend import runtime as gpu
    from enjade.core.data import AssemblyData
    from enjade.solver.pcg.pcg_step import PCGAlgo

    # SPD with spectrum in [0.5, 1.5]. A nonzero history removes one
    # dimension from the Krylov search, but roundoff can repopulate it.
    n = 32
    a = AssemblyData[gpu.Tensor](
        soft=n,
        solver_soft=n,
        body_dofs=6,
        geometry_n=n,
        static_work=2 * n,
        support_bound=2 * n,
    )
    diag = np.eye(3, dtype=np.float32)
    off = np.eye(n, k=1) + np.eye(n, k=-1)
    src, dst = np.nonzero(off)
    rows = np.zeros((n, 4), dtype=np.int32)
    rows[:, 2] = np.bincount(src)
    rows[:, 1] = np.cumsum(rows[:, 2])
    rows[1:, 0] = rows[:-1, 1]
    a.rows = gpu.tensor(rows.ravel())
    a.metadata = gpu.tensor(np.column_stack((dst, np.zeros_like(dst))).astype(np.int32))
    a.coefficients = gpu.tensor((-0.25 * diag).ravel())
    a.inverse = gpu.tensor(np.tile(np.hstack([diag, diag]), (n, 1)))
    rng = np.random.default_rng(42)
    samples = rng.standard_normal((2, 3 * n)).astype(np.float32)
    b, history = samples[0], samples[1]
    a.rhs = gpu.tensor(b)
    a.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32)
    a.solution = gpu.empty((n, 3, 1))
    a.residual = gpu.empty_like(a.solution)
    a.soft_result = gpu.empty((n, 3))
    solver = PCGAlgo(a, inner=50)
    if solver.history is None:
        raise ValueError("Expected forwarded residual")
    solver.history.copy_(history.reshape(n, 3, 1))
    solver.solve()

    assert not a.diagnostic.numpy().any()
    x = a.solution.numpy().reshape(n, 3).astype(np.float64)
    residual = b.reshape(n, 3) - (np.eye(n) - 0.25 * off) @ x
    assert np.linalg.norm(residual) < 1e-6 * np.linalg.norm(b)
    assert np.linalg.norm(
        a.residual.numpy(expected=np.float32)
    ) < 1e-6 * np.linalg.norm(b)


def test_adaptive_three_resident_blocks():
    """Cross the two-block cooperative grid limit for both preconditioners."""
    from enjade.backend import runtime as gpu
    from enjade.core.data import AssemblyData
    from enjade.solver.pcg.pcg_step import PCGAlgo

    sms = gpu.device_properties().multi_processor_count
    n = 2 * sms * 96 + 1
    a = AssemblyData[gpu.Tensor](soft=n, solver_soft=n, geometry_n=n, support_bound=512)
    a.rhs = gpu.ones(n * 3)
    a.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32)
    a.residual = gpu.empty((n, 3, 1))
    a.solution = gpu.empty_like(a.residual)
    a.soft_result = gpu.empty((n, 3))
    a.rows = gpu.zeros(4 * n + 1, dtype=gpu.int32)
    a.metadata = gpu.zeros((1, 2), dtype=gpu.int32)
    a.coefficients = gpu.zeros(9)
    identity = np.eye(3, dtype=np.float32)
    a.inverse = gpu.tensor(np.tile(np.hstack((identity, identity)), (n, 1)))
    for radius in (0, 3):
        pcg = PCGAlgo(a, inner=5, pcg_radius=radius)
        assert pcg.blocks == 2 * sms + 1
        counts = gpu.zeros(3, dtype=gpu.int32)
        pcg.configure_exit(1e-4, counts)
        pcg.solve()
        np.testing.assert_allclose(
            a.solution.numpy(expected=np.float32), 1.0, atol=1e-6
        )
        assert not a.diagnostic.numpy().any()
        np.testing.assert_array_equal(counts.numpy(), [1, 1, 1])
        if radius:
            if pcg.multihop is None:
                raise ValueError("Expected multihop preconditioner")
            assert pcg.multihop.index.numpy()[0] == 0


def test_multihop_two_block_cache_matches_streaming():
    """Star centers exceed the five cached transpose entries on a two-block grid."""
    from enjade.backend import runtime as gpu
    from enjade.backend.aot.dispatch import programs
    from enjade.core.data import AssemblyData
    from enjade.solver.pcg.pcg_step import PCGAlgo
    from enjade.solver.preconditioner.multihop_step import PAIRED_FACTOR_SLOTS

    sms = gpu.device_properties().multi_processor_count
    n = 96 * sms + 16
    a = AssemblyData[gpu.Tensor](
        soft=n, solver_soft=n, geometry_n=n, support_bound=1024
    )
    a.rhs = gpu.tensor(np.linspace(-1, 2, 3 * n, dtype=np.float32))
    a.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32)
    a.residual = gpu.empty((n, 3, 1))
    a.solution = gpu.empty_like(a.residual)
    a.soft_result = gpu.empty((n, 3))
    eye = np.eye(3, dtype=np.float32)
    a.inverse = gpu.tensor(np.tile(np.hstack((eye, eye)), (n, 1)))
    a.coefficients = gpu.tensor((-0.04 * eye).ravel())
    centers = np.arange(0, n, 16, dtype=np.int32)
    edges = centers[:, None] + np.r_[1:16, np.zeros(15, dtype=np.int32)].astype(
        np.int32
    )
    cols = edges.ravel()
    a.metadata = gpu.tensor(np.column_stack((cols, np.zeros_like(cols))))
    rows = np.zeros((n, 4), dtype=np.int32)
    rows[:, 2] = 1
    rows[centers, 2] = 15
    rows[:, 1] = np.cumsum(rows[:, 2])
    rows[:, 0] = rows[:, 1] - rows[:, 2]
    a.rows = gpu.tensor(rows.ravel())

    for adaptive in (False, True):
        pcg = PCGAlgo(a, inner=4, pcg_radius=3)
        assert pcg.blocks == sms + 1
        if pcg.multihop is None or pcg.history is None:
            raise ValueError("Expected multihop preconditioner and residual")
        assert pcg.multihop.cache_slots(pcg.blocks, sms) == PAIRED_FACTOR_SLOTS
        counters = gpu.zeros(3, dtype=gpu.int32)
        if adaptive:
            pcg.configure_exit(1e-4, counters)
        pcg.solve()
        index = pcg.multihop.index.numpy()
        assert index[0] == 0 and index[2] == 16
        expected = (
            a.solution.numpy(expected=np.float32),
            pcg.history.numpy(expected=np.float32),
            counters.numpy(expected=np.int32),
        )
        pcg.history.zero_()
        counters.zero_()
        kernels = programs().solver.pcg.sparse_solver.kernel
        stream = (kernels.solver_pcg_adaptive if adaptive else kernels.solver_pcg_pcg)(
            6, 0, 7, 0, False
        )
        gpu.BoundLaunch.from_arguments(stream, pcg.solve_arguments)()
        for x, y in zip(expected, (a.solution, pcg.history, counters), strict=True):
            np.testing.assert_array_equal(x, y.numpy())
        assert not a.diagnostic.numpy().any()
