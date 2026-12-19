"""Runtime solver state and scheduling."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.solver.data import PcgWorkspaceData


if TYPE_CHECKING:
    from enjade.solver.data import AssemblyData
    from enjade.solver.galerkin_step import ClothGalerkin


# The cooperative kernel assigns one scalar DOF to each thread.
_THREADS = 288
_MAX_CACHE = 2048


def _mesh_launch(data, nodes, concurrent_batches):
    """Choose a resident grid and the per-block BSR cache before allocating scratch."""
    device = gpu.device_properties(data.residual.device)
    sms = device.multi_processor_count
    resident_limit = min(3, device.max_threads_per_sm // _THREADS)
    if not resident_limit:
        raise ValueError("PCGAlgo partition exceeds the compiled cooperative residency")
    scalar_bytes = data.rhs.element_size()
    base = 512 * scalar_bytes
    entry = 9 * scalar_bytes + 4

    def cache_size(resident, limit):
        shared = min(device.shared_memory_per_block_optin, device.shared_memory_per_sm // resident)
        while limit and base + entry * limit > shared:
            limit //= 2
        return limit

    # Size the grid at maximum residency, then recover cache space for smaller grids.
    target = max(1, cache_size(resident_limit, _MAX_CACHE))
    units = data.soft + data.bodies
    dofs = 3 * nodes
    # work_plan evenly divides units, then reserves 288 DOFs per remaining block.
    # If the mean units per block exceeds 288 / body_dofs, every boundary in
    # the rigid tail hits that reserve. Otherwise even all-rigid blocks fit.
    # Both the soft and rigid widths divide 288, so no unit needs splitting.
    blocks = max(
        (dofs + _THREADS - 1) // _THREADS,
        min(sms, units, (data.static_work + target - 1) // target),
    )
    if blocks > sms * resident_limit:
        raise ValueError("PCGAlgo partition exceeds the compiled cooperative residency")
    resident = (blocks + sms - 1) // sms
    if concurrent_batches > 1:
        resident = max(resident, min(2, resident_limit))
    if min(device.shared_memory_per_block_optin, device.shared_memory_per_sm // resident) < base:
        raise ValueError("Insufficient shared memory for cooperative PCGAlgo")
    limit = min(_MAX_CACHE, min(_THREADS // 3, nodes) * nodes, data.support_bound)
    return blocks, cache_size(resident, limit)


class PCGAlgo:
    coarse: ClothGalerkin
    assembly: AssemblyData[gpu.Tensor]
    solve: Callable[[], None]
    _submit_solve: Callable[[], None] | None = None
    history: gpu.Tensor
    soft_result: gpu.Tensor
    workspace: PcgWorkspaceData[gpu.Tensor]
    geometry_n: int
    nodes: int
    cache_blocks: int
    inner: int
    residual_forwarding: bool
    blocks: int

    def __init__(self, assembly, inner=0, *, residual_forwarding=True, concurrent_batches=1, pcg_radius=0, pcg_neighbors=6):
        data = self.assembly = assembly
        self.inner = int(inner)
        self._exit = None
        self.residual_forwarding = bool(residual_forwarding)
        self.geometry_n = data.geometry_n
        self.nodes = data.soft + (data.body_dofs // 3) * data.bodies
        if not self.nodes:
            raise ValueError("PCGAlgo requires at least one solver node")
        self._width = 6 if data.is_mpm else data.body_dofs
        if data.is_mpm:
            # MPM owns the packed grid layout, which differs from the geometry.
            nodes = data.solution.shape[0]
            self.blocks, self.cache_blocks = data.blocks, data.cache_blocks
            residual = gpu.empty((nodes, 3, 1))
            self.soft_result = gpu.empty((nodes, 3))
        else:
            nodes = self.nodes
            self.blocks, self.cache_blocks = _mesh_launch(data, nodes, concurrent_batches)
            self._prepare_mesh()
            residual = data.residual
            self.soft_result = data.soft_result

        self.history = gpu.zeros_like(residual)
        self.workspace = PcgWorkspaceData(
            exchange=gpu.empty(3 * nodes, dtype=data.rhs.dtype),
            work=gpu.empty((2, 5, self.blocks), dtype=data.rhs.dtype),
            residual=residual,
        )
        self.multihop = None
        if pcg_radius:
            from enjade.solver.multihop_step import Multihop

            self.multihop = Multihop(self, pcg_radius, pcg_neighbors)
        self.solve = self._solve

    def _prepare_mesh(self):
        data = self.assembly
        data.bounds = gpu.empty(self.blocks + 1, dtype=gpu.int32)
        data.partition_prefix = gpu.empty(data.soft + data.bodies + 1, dtype=gpu.int32)
        data.unit_start = gpu.empty(3 * self.nodes, dtype=gpu.int32)
        data.unit_size = gpu.empty_like(data.unit_start)
        data.cache_control = gpu.full(1, self.cache_blocks, dtype=gpu.int32)
        programs().assembly.bsr.runtime.work_plan(
            data.bounds.as_cute(0),
            data.unit_start.as_cute(0),
            data.unit_size.as_cute(0),
            data.body_dofs,
            data.solver_soft,
            gpu.current_stream().native_handle,
        )

    def configure_exit(self, rtol, counters):
        import cutlass

        self._exit = counters, cutlass.Float32(rtol * rtol)
        self._submit_solve = None

    def _solve(self):
        if self._submit_solve is None:
            kernels = programs().solver.pcg
            sms = gpu.device_properties(self.workspace.residual.device).multi_processor_count
            large = self.blocks > 2 * sms
            if self.multihop is not None:
                slots = self.multihop.cache_slots(self.blocks, sms)
                solve = kernels.multihop
                if self._exit is not None:
                    solve = kernels.adaptive_hop_large if large else kernels.adaptive_hop
                kernel = solve(self._width, slots, self.multihop.width)
            else:
                solve = kernels.pcg
                if self._exit is not None:
                    solve = kernels.adaptive_large if large else kernels.adaptive
                kernel = solve(self._width)
            self._submit_solve = gpu.BoundLaunch.from_arguments(kernel, self._solve_arguments)
        if self.multihop is not None:
            self.multihop.build()
        self._submit_solve()

    def _solve_arguments(self):
        basis = self.assembly.body_basis if self._width == 12 else None
        direction = self.assembly.body_direction if self._width == 12 else None
        args = (
            self.assembly.bounds.as_cute(0),
            self.assembly.rhs.as_cute(0),
            self.history.as_cute(2),
            self.assembly.solution.as_cute(2),
            self.workspace.residual.as_cute(2),
            self.workspace.work.as_cute(2),
            self.assembly.diagnostic.as_cute(1),
            self.assembly.cache_control.as_cute(0),
            self.assembly.rows.as_cute(0),
            self.assembly.unit_start.as_cute(0),
            self.assembly.unit_size.as_cute(0),
            self.assembly.metadata.as_cute(1),
            self.assembly.coefficients.as_cute(0),
            self.assembly.inverse.as_cute(1),
            self.workspace.exchange.as_cute(0),
            self.soft_result.as_cute(1),
            basis.as_cute(3) if basis is not None else None,
            direction.as_cute(2) if direction is not None else None,
            self.inner,
            self.residual_forwarding,
            self.assembly.solver_soft,
            self.cache_blocks,
        )

        if self.multihop is not None:
            args = (*args, self.multihop.index.as_cute(0), self.multihop.values.as_cute(0))
        if self._exit is None:
            return args
        counters, tolerance = self._exit
        return (*args, counters.as_cute(0), tolerance)

    def initialize(self):
        self.assembly.diagnostic.zero_()
        if not self.residual_forwarding:
            self.history.zero_()
