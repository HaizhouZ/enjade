"""Packed reductions must agree with the general cooperative grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from solver_helpers import box, cloth

from enjade.api import _compile
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu
from enjade.core.budget import MeshBudget
from enjade.core.data import AssemblyData
from enjade.solver.pcg.pcg_step import PCGAlgo, mesh_launch

if TYPE_CHECKING:
    from enjade.execution.dual_state_step import LinearSolve


def _pcg(solver: LinearSolve) -> PCGAlgo:
    if not isinstance(solver, PCGAlgo):
        raise TypeError("Expected mesh PCG")
    return solver


def _history(pcg: PCGAlgo) -> gpu.Tensor:
    if pcg.history is None:
        raise ValueError("Expected PCG history")
    return pcg.history


def _general(pcg: PCGAlgo, adaptive: bool) -> None:
    from enjade.backend.aot.dispatch import programs

    kernels = programs().solver.pcg.sparse_solver.kernel
    sms = gpu.device_properties(pcg.assembly.residual.device).multi_processor_count
    if adaptive:
        solve = (
            kernels.solver_pcg_adaptive_large
            if pcg.blocks > 2 * sms
            else kernels.solver_pcg_adaptive
        )
    else:
        solve = kernels.solver_pcg_pcg
    args = pcg.solve_arguments()
    general_args = (*args[:21], pcg.cache_blocks, *args[22:])
    gpu.BoundLaunch.from_arguments(
        solve(pcg.assembly.body_dofs), lambda: general_args
    )()


@pytest.mark.parametrize("edge", [8, 10])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_packed_solve(edge: int, adaptive: bool, mixed: bool):
    model = cloth(edge, pinned=True, ground=False)
    if mixed:
        model = _compile.attach_bodies(model, [box(center=(0.2, 0.2, 0.3))])
    model.contact.self_contact = False
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=1 / 300, sweeps=5, solver=SolverSettings(inner=10, affine_bodies=mixed)
        ),
    )
    rng = np.random.default_rng(724)
    sim.worlds[0].force[: edge * edge].copy_(
        gpu.tensor(rng.normal(size=(edge * edge, 3)).astype(np.float32))
    )
    sim.step()
    pcg = _pcg(sim.execution.solvers[0].pcg)
    a = pcg.assembly
    assert a.body_dofs == (12 if mixed else 6)
    counters = gpu.zeros(3, dtype=gpu.int32)
    if adaptive:
        pcg.configure_exit(1e-4, counters)
    assert pcg.packed_cache, "Packed PCG coverage requires a resident packed launch"
    initial = _history(pcg).numpy(expected=np.float32)

    def solve(*, general: bool = False) -> list[npt.NDArray[np.generic]]:
        _history(pcg).copy_(gpu.tensor(initial))
        counters.zero_()
        if general:
            _general(pcg, adaptive)
        else:
            pcg.solve()
        assert not a.diagnostic.numpy().any()
        return [x.numpy() for x in (a.solution, a.residual, _history(pcg), counters)]

    result = solve()
    for x, y in zip(result, solve(general=True), strict=True):
        np.testing.assert_array_equal(x, y)


def test_packing_depends_on_support_not_batch():

    n = 120
    data = AssemblyData[gpu.Tensor](
        soft=n, solver_soft=n, geometry_n=n, support_bound=4 * n
    )
    data.rhs = gpu.zeros(n * 3)
    data.residual = gpu.zeros((n, 3, 1))
    blocks, _, packed = mesh_launch(data, n, 1)
    assert blocks == 2
    assert mesh_launch(data, n, 128)[2] == packed
    data.support_bound = n * n
    assert mesh_launch(data, n, 1)[2] == 0
    assert mesh_launch(data, n, 128)[2] == 0


@pytest.mark.parametrize("adaptive", [False, True])
def test_rigid_contact_packing_matches_grid(adaptive: bool):
    """Exercise full, empty and partial partitions with a dense contact reserve."""

    bodies, n = 30, 120
    data = AssemblyData[gpu.Tensor](
        soft=0,
        solver_soft=0,
        bodies=bodies,
        body_dofs=12,
        geometry_n=64,
        static_work=1408,
        support_bound=n * n,
    )
    # Symmetric positive-definite dense matrix with one BSR row per 3 DOFs.
    # Even the shortest nonempty partitions can exhaust the cache.
    rows = np.zeros((n, 4), dtype=np.int32)
    rows[:, 0] = np.arange(n) * n
    rows[:, 1] = rows[:, 0] + n
    rows[:, 2] = n
    data.rows = gpu.tensor(rows.ravel())
    src, dst = np.indices((n, n), dtype=np.int32)
    meta = np.stack((dst, 36 * (src != dst)), axis=-1).astype(np.int32)
    data.metadata = gpu.tensor(meta.reshape(-1, 2))
    eye = np.eye(3, dtype=np.float32)
    data.coefficients = gpu.tensor(np.stack((eye, -0.002 * eye)).ravel())
    identity = np.eye(12, dtype=np.float32)
    data.inverse = gpu.tensor(np.tile(identity, (bodies, 1)))
    data.body_basis = gpu.tensor(np.tile(identity, (1, bodies, 1, 1)))
    data.body_direction = gpu.empty((1, bodies, 12))
    rng = np.random.default_rng(832)
    data.rhs = gpu.tensor(rng.standard_normal(3 * n).astype(np.float32))
    data.residual = gpu.empty((n, 3, 1))
    data.solution = gpu.empty_like(data.residual)
    data.soft_result = gpu.empty((64, 3))
    data.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32)
    sms = gpu.device_properties(data.residual.device).multi_processor_count
    batches = max(3, sms // 4)
    pcg = PCGAlgo(
        data, inner=10, budget=MeshBudget.device(gpu.device_properties(), batches)
    )
    assert mesh_launch(data, n, 1)[2] == 0
    assert mesh_launch(data, n, sms)[2] == 0
    data.support_bound = data.static_work
    reference = mesh_launch(data, n, batches)[2]
    data.support_bound = n * n
    assert batches * pcg.blocks <= sms and reference, (
        "Rigid packing must fit the resident grid"
    )
    assert pcg.packed_cache >= reference
    counters = gpu.zeros(3, dtype=gpu.int32)
    if adaptive:
        pcg.configure_exit(1e-4, counters)
    initial = gpu.tensor(rng.standard_normal((n, 3, 1)).astype(np.float32))
    packed = pcg.packed_cache

    def solve(cache: int) -> list[npt.NDArray[np.float32] | npt.NDArray[np.int32]]:
        _history(pcg).copy_(initial)
        counters.zero_()
        if cache:
            pcg.solve()
        else:
            _general(pcg, adaptive)
        assert not data.diagnostic.numpy().any()
        return [
            data.solution.numpy(expected=np.float32).copy(),
            data.residual.numpy(expected=np.float32).copy(),
            data.body_direction.numpy(expected=np.float32).copy(),
            _history(pcg).numpy(expected=np.float32).copy(),
            counters.numpy(expected=np.int32).copy(),
        ]

    cuts = {
        2: [[0, 72, 360], [0, 288, 360]],
        3: [
            [0, 120, 240, 360],
            [0, 12, 72, 360],
            [0, 288, 288, 360],
            [0, 72, 360, 360],
        ],
    }
    for bounds in cuts[pcg.blocks]:
        data.bounds.copy_(np.array(bounds, np.int32))
        for x, y in zip(solve(packed), solve(0), strict=True):
            assert np.isfinite(x).all()
            np.testing.assert_array_equal(x, y)


def test_packing_uses_expanded_resident_grid(monkeypatch: pytest.MonkeyPatch):
    # Two SMs, two resident blocks per SM for a concurrent batch.
    device = gpu.DevicePropertiesData(
        major=0,
        minor=0,
        max_threads_per_block=1024,
        shared_memory_per_block=98304,
        multi_processor_count=2,
        max_threads_per_sm=1536,
        shared_memory_per_sm=98304,
        shared_memory_per_block_optin=98304,
    )

    def properties(_: gpu.Device | None = None) -> gpu.DevicePropertiesData:
        return device

    monkeypatch.setattr(gpu, "device_properties", properties)
    data = AssemblyData[gpu.Tensor](
        soft=160,
        tetrahedral=True,
        bodies=0,
        body_dofs=12,
        static_work=2500,
        support_bound=3000,
    )
    data.rhs = gpu.empty(1, device="cpu")
    data.residual = gpu.empty(1, device="cpu")
    # A two-block grid overflows the cache. A third block fits in the same
    # wave, but packing would leave too little room for the full support.
    blocks, cache, packed = mesh_launch(data, 160, 2)
    assert blocks == 3 and 2 * cache < data.static_work <= blocks * cache
    assert packed == 0


def test_surface_partition_boundaries_do_not_follow_volume_cache(
    monkeypatch: pytest.MonkeyPatch,
):
    device = gpu.DevicePropertiesData(
        major=0,
        minor=0,
        max_threads_per_block=1024,
        shared_memory_per_block=101376,
        multi_processor_count=128,
        max_threads_per_sm=1536,
        shared_memory_per_sm=102400,
        shared_memory_per_block_optin=101376,
    )

    def properties(_: gpu.Device | None = None) -> gpu.DevicePropertiesData:
        return device

    monkeypatch.setattr(gpu, "device_properties", properties)
    data = AssemblyData[gpu.Tensor](
        soft=160, solver_soft=160, static_work=1200, support_bound=3000
    )
    data.rhs = gpu.empty(1, device="cpu")
    data.residual = gpu.empty(1, device="cpu")
    # At maximum residency, 512 entries per partition require three
    # partitions. Volumetric rows fit in two larger partitions.
    assert mesh_launch(data, 160, 2) == (3, 1024, 0)
    data.tetrahedral = True
    assert mesh_launch(data, 160, 2) == (2, 1152, 0)
