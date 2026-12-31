"""Runtime solver state and scheduling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from weakref import proxy

from typing_extensions import disjoint_base

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import solver_kernels
from enjade.core.budget import MeshBudget, packing_work
from enjade.core.data import MatrixFreeWorkspace, PcgWorkspaceData
from enjade.core.state import BindingOwner
from enjade.solver.pcg.sparse_solver.spec import (
    PACKED_COUNTS,
    PACKED_WORDS,
    PARTITION_THREADS,
)

if TYPE_CHECKING:
    from cutlass.cute import Float32

    from enjade.core.data import AssemblyData
    from enjade.solver.preconditioner.galerkin_step import ClothGalerkin
    from enjade.solver.preconditioner.multihop_step import Multihop


_MAX_CACHE = 2048
_MAX_TET_CACHE = 2432


def mesh_launch(
    data: AssemblyData[gpu.Tensor], nodes: int, concurrent_batches: int
) -> tuple[int, int, int]:
    """Choose a resident grid and the per-block BSR cache before allocating scratch."""
    device = gpu.device_properties(data.residual.device)
    sms = device.multi_processor_count
    resident_limit = MeshBudget.device(device, concurrent_batches).mesh_partitions(
        PARTITION_THREADS
    )
    if not resident_limit:
        raise ValueError("PCGAlgo partition exceeds the compiled cooperative residency")
    scalar_bytes = data.rhs.element_size()
    # Dynamic smem starts with 512 scalars, and _pcg also allocates ~350 scalars + 97 ints
    # of static smem; reserve 2 * base total so cooperative launch always fits the target wave.
    base = 512 * scalar_bytes
    static_reserve = 512 * scalar_bytes
    entry = 9 * scalar_bytes + 4

    def cache_size(resident: int, limit: int, required: int) -> int:
        shared = min(
            device.shared_memory_per_block_optin,
            device.shared_memory_per_sm // resident,
        )
        if data.tetrahedral:
            slots = max(0, shared - base - static_reserve) // entry
            return min(limit, slots // 32 * 32)
        # Preserve surface and rigid reduction boundaries, including the
        # switch from cached to streamed entries. Batch concurrency requests
        # extra residency, but only the cooperative grid requires it.
        hard_limit = min(
            device.shared_memory_per_block_optin,
            device.shared_memory_per_sm // required,
        )
        budget = min(shared, hard_limit - static_reserve)
        while limit and base + entry * limit > budget:
            limit //= 2
        return limit

    maximum = _MAX_TET_CACHE if data.tetrahedral else _MAX_CACHE
    target = max(1, cache_size(resident_limit, maximum, resident_limit))
    units = data.soft + data.bodies
    dofs = 3 * nodes
    # work_plan evenly divides units, then reserves 288 DOFs per remaining block.
    # If the mean units per block exceeds 288 / body_dofs, every boundary in
    # the rigid tail hits that reserve. Otherwise even all-rigid blocks fit.
    # Both the soft and rigid widths divide 288, so no unit needs splitting.
    blocks = max(
        (dofs + PARTITION_THREADS - 1) // PARTITION_THREADS,
        min(sms, units, (data.static_work + target - 1) // target),
    )
    if blocks > sms * resident_limit:
        raise ValueError("PCGAlgo partition exceeds the compiled cooperative residency")
    required = (blocks + sms - 1) // sms
    resident = required
    if concurrent_batches > 1:
        resident = max(resident, min(2, resident_limit))
    if (
        min(
            device.shared_memory_per_block_optin,
            device.shared_memory_per_sm // resident,
        )
        < base + static_reserve
    ):
        raise ValueError("Insufficient shared memory for cooperative PCGAlgo")
    limit = min(maximum, min(PARTITION_THREADS // 3, nodes) * nodes, data.support_bound)
    per_block = cache_size(resident, limit, required)
    # If static BSR blocks spill past the per-block shared cache, fill unused SMs
    # in the same residency wave (resident * sms) so cache hit rate improves at zero
    # occupancy cost.
    if data.tetrahedral and per_block > 0 and data.static_work > blocks * per_block:
        needed = (data.static_work + per_block - 1) // per_block
        blocks = max(blocks, min(resident * sms, units, needed))
    # Evaluate packing on the final grid. Rigid batches can stream an
    # uncached suffix in order, but the cache limit still uses full support.
    work = packing_work(data, blocks, concurrent_batches, sms)
    packed = 0
    if (
        blocks in PACKED_COUNTS
        and scalar_bytes == 4
        and data.body_dofs in (6, 12)
        and blocks * PARTITION_THREADS <= device.max_threads_per_block
        and work <= blocks * target
    ):
        budget = (
            device.shared_memory_per_block_optin // blocks - PACKED_WORDS * scalar_bytes
        )
        slots = budget // entry // 32 * 32
        if slots >= target:
            packed = min(limit, slots)
    return blocks, per_block, packed


@dataclass(frozen=True, slots=True)
class ResidentOperands:
    """Bound kernel arguments. No material, assembly or scheduler handles."""

    chain: tuple[gpu.Tensor | None, ...] = (None,) * 4
    sections: tuple[int, ...] = (0,) * 4
    precision: int = 0
    fields: tuple[gpu.Tensor | None, ...] = (None,) * 7
    settings: tuple[int, ...] = (0,) * 5
    dt: float = 0.0


@disjoint_base
class PCGAlgo(BindingOwner):
    jacobi_workers = 0
    split = 0

    def _bind_operator(
        self,
        budget: MeshBudget | None = None,
        sections: tuple[int, int, gpu.Tensor, int] | None = None,
        scratch: Callable[[str, gpu.Shape], gpu.Tensor] | None = None,
    ) -> None:
        """Compact rows may exceed one cooperative wave. Every pass is grid-stride."""
        import numpy as np

        d = self.assembly
        sums = gpu.empty(2 * self.inner + 1, dtype=d.rhs.dtype)
        if not hasattr(self, "workspace"):
            assert budget is not None and scratch is not None
            self.history = None
            self.soft_result = d.displacement.view(-1, 3) if d.is_mpm else d.soft_result
            vectors = scratch("vectors", (3, len(d.solution), 3))
            self.workspace = MatrixFreeWorkspace(
                residual=scratch("residual", d.solution.shape)
                if d.is_mpm
                else d.residual,
                direction=vectors[0],
                product=vectors[1],
                preconditioned=vectors[2],
                sums=sums,
            )
            grid_nodes = 0
            if d.is_mpm:
                self.mesh_layout = d.mpm_grid.layout
                grid_nodes = len(d.mpm_grid.grid_ids)
            else:
                self.mesh_layout = gpu.tensor(
                    np.array([0, d.soft, self.nodes], np.int32)
                )
            self.row_lanes, workers = budget.resident_rows(
                self.nodes, grid_nodes, 0 if d.is_mpm else d.static_work
            )
            if sections is not None:
                pcr = budget.warp_grid(sections[0])
                workers = max(workers, pcr + int(bool(self.jacobi_workers)))
                if self.jacobi_workers and pcr < budget.resident_workers(workers):
                    self.split = pcr
            self.blocks = budget.resident_workers(workers)
        else:
            assert isinstance(self.workspace, MatrixFreeWorkspace)
            self.workspace = replace(self.workspace, sums=sums)
        # Space after forwarding/exit statistics for the three translational
        # grid modes and their projected residuals, including iteration zero.
        self.stats = gpu.empty(
            2 * self.inner + 6 + (3 * (self.inner + 3) if d.is_mpm else 0)
        )
        if self.forwarding and self.history is None:
            self.history = gpu.zeros_like(d.solution)
            self.history_image = gpu.empty_like(self.history)
        self._submit_solve = None

    def bound_argument(self, value: object) -> bool:
        """Check whether the resident launch retains the exact argument object."""
        launch = self._submit_solve
        return isinstance(launch, gpu.BoundLaunch) and launch.has_argument(value)

    @property
    def packed_cache(self) -> int:
        """Return the cache size selected for the packed resident kernel."""
        return self._packed_cache

    @property
    def forwarding(self) -> bool:
        return self.residual_forwarding and self.inner > 1

    def bind_resident(self, operands: ResidentOperands) -> None:
        self._operands = operands
        self._submit_solve = self._resident_launch(self.inner)

    def _resident_launch(self, inner: int) -> gpu.BoundLaunch:
        import cutlass

        d, w = self.assembly, self.workspace
        assert isinstance(w, MatrixFreeWorkspace)
        op = self._operands
        lanes = 32 if d.is_mpm and not op.settings[2] else self.row_lanes
        kernel = solver_kernels().pcg.resident_ops.kernel.solver_resident(
            d.is_mpm, lanes, d.body_dofs, op.precision
        )
        forward = self.residual_forwarding and inner > 1
        layout = self.mesh_layout
        # Inactive operands are never dereferenced by the corresponding specialization.
        f, i = d.solution, layout
        counters, tolerance = self._exit or (i, cutlass.Float32(0))
        affine = d.body_dofs == 12
        tensors = (
            layout,
            d.diagnostic,
            d.rows,
            d.metadata,
            d.coefficients,
            d.inverse,
            d.rhs,
            d.solution,
            w.residual,
            w.direction,
            w.product,
            w.preconditioned,
            w.sums,
            self.stats,
            self.history if forward else f,
            self.history_image if forward else f,
            counters,
            None if d.is_mpm else self.soft_result,
            d.body_basis if affine else None,
            d.body_direction if affine else None,
            *op.chain,
            *op.fields,
        )
        return gpu.BoundLaunch(
            kernel,
            *(t.cute_flat if t is not None else None for t in tensors),
            *map(cutlass.Int32, (*op.sections, self.split, *op.settings)),
            cutlass.Float32(op.dt),
            cutlass.Int32(inner),
            cutlass.Int32(forward),
            cutlass.Int32(self._exit is not None),
            tolerance,
            cutlass.Int32(self.blocks),
        )

    def set_inner(self, inner: int) -> None:
        if inner == self.inner:
            return
        self.inner = inner
        self._submit_solve = None
        if isinstance(self.workspace, MatrixFreeWorkspace):
            self._bind_operator()
            self._submit_solve = self._resident_launch(inner)

    multihop: Multihop | None
    coarse: ClothGalerkin | None = None
    assembly: AssemblyData[gpu.Tensor]
    correction: ClothGalerkin | None = None
    _submit_solve: Callable[[], None] | None = None
    history: gpu.Tensor | None
    soft_result: gpu.Tensor
    workspace: PcgWorkspaceData[gpu.Tensor] | MatrixFreeWorkspace[gpu.Tensor]
    nodes: int
    cache_blocks: int
    inner: int
    residual_forwarding: bool
    blocks: int

    def validate_bindings(self) -> None:
        if self.inner < 1 or not callable(self.solve):
            raise RuntimeError("Invalid PCG binding")
        if isinstance(self.workspace, MatrixFreeWorkspace):
            if len(self.workspace.sums) != 2 * self.inner + 1:
                raise RuntimeError("Invalid matrix-free PCG binding")
        elif any(
            not hasattr(self.assembly, name)
            for name in ("bounds", "unit_start", "unit_size", "cache_control")
        ):
            raise RuntimeError("Missing mesh PCG partition")

    def __init__(
        self,
        assembly: AssemblyData[gpu.Tensor],
        inner: int = 0,
        *,
        residual_forwarding: bool = True,
        budget: MeshBudget | None = None,
        pcg_radius: int = 0,
        pcg_neighbors: int = 6,
        sections: tuple[int, int, gpu.Tensor, int] | None = None,
        scratch: Callable[[str, gpu.Shape], gpu.Tensor] | None = None,
    ) -> None:
        if scratch is None:
            scratch = lambda name, shape: gpu.empty(shape, dtype=assembly.rhs.dtype)
        data = self.assembly = assembly
        self.inner = int(inner)
        self._exit: tuple[gpu.Tensor, Float32] | None = None
        self._packed_cache = 0
        self.residual_forwarding = bool(residual_forwarding)
        self.nodes = data.solver_soft + (data.body_dofs // 3) * data.bodies
        if not self.nodes:
            raise ValueError("PCGAlgo requires at least one solver node")
        self.multihop = None
        if budget is None:
            budget = MeshBudget.device(gpu.device_properties(data.residual.device), 1)
        self.preconditioners: tuple[str, ...] = (
            "multihop" if pcg_radius else "block_jacobi",
        )
        if sections is not None:
            n, k = sections[:2]
            if self.nodes > n * k:
                self.jacobi_workers = budget.parallel_jacobi(budget.warp_grid(n))
                self.preconditioners = ("block_jacobi", "pcr")
            else:
                self.preconditioners = ("pcr",)
        if data.is_mpm or sections is not None:
            if pcg_radius:
                raise ValueError("Unsupported compact PCG configuration")
            if not data.is_mpm:
                # A single partition skips BSR balancing. Section products
                # consume rows directly without cooperative PCG caches.
                data.bounds = gpu.zeros(2, dtype=gpu.int32)
                data.partition_prefix = data.bounds
            self._bind_operator(budget, sections, scratch)
            return

        self.blocks, self.cache_blocks, packed = mesh_launch(
            data, self.nodes, budget.concurrent
        )
        if not pcg_radius:
            self._packed_cache = packed
        self.soft_result = data.soft_result
        self.history = gpu.zeros_like(data.residual)
        self.workspace = PcgWorkspaceData(
            exchange=scratch("exchange", (3 * self.nodes,)),
            work=scratch("pcg_work", (2, 5, self.blocks)),
            residual=data.residual,
        )
        self._prepare_mesh()
        if pcg_radius:
            from enjade.solver.preconditioner.multihop_step import Multihop

            self.multihop = Multihop(self, pcg_radius, pcg_neighbors, budget)

    def solve(self) -> None:
        # Galerkin changes the RHS once per sweep. Per-iteration applications
        # stay inside the selected device kernel, including the PCR branch.
        if self.correction is not None:
            self.correction.prepare()
        if self.multihop is not None:
            self.multihop.build()
        self.solve_inner()
        if self.correction is not None:
            self.correction.publish()

    def _prepare_mesh(self) -> None:
        assert isinstance(self.workspace, PcgWorkspaceData)
        data = self.assembly
        data.bounds = gpu.empty(self.blocks + 1, dtype=gpu.int32)
        # Assembly publishes the balanced bounds before PCG writes exchange.
        # Each partition unit owns at least three scalar DOFs, so the prefix
        # including its end marker fits even for a single unit.
        units = data.soft + data.bodies
        data.partition_prefix = self.workspace.exchange.view(gpu.int32)[: units + 1]
        data.unit_start = gpu.empty(3 * self.nodes, dtype=gpu.int32)
        data.unit_size = gpu.empty_like(data.unit_start)
        data.cache_control = gpu.full(1, self.cache_blocks, dtype=gpu.int32)
        solver_kernels().assembly.bsr.initialization.kernel.assembly_bsr_runtime_work_plan(
            data.bounds.as_cute(0),
            data.unit_start.as_cute(0),
            data.unit_size.as_cute(0),
            data.body_dofs,
            data.solver_soft,
            gpu.current_stream().native_handle,
        )

    def configure_exit(self, rtol: float, counters: gpu.Tensor) -> None:
        import cutlass

        self._exit = counters, cutlass.Float32(rtol * rtol)
        self._submit_solve = None

    def solve_inner(self) -> None:
        if isinstance(self.workspace, MatrixFreeWorkspace):
            assert self._submit_solve is not None
            self._submit_solve()
            return
        if self._submit_solve is None:
            kernels = solver_kernels().pcg.sparse_solver.kernel
            sms = gpu.device_properties(
                self.workspace.residual.device
            ).multi_processor_count
            large = self.blocks > 2 * sms
            kernel: Callable[..., None]
            if self.multihop is not None:
                slots = self.multihop.cache_slots(self.blocks, sms)
                hop = (
                    kernels.solver_pcg_multihop
                    if self._exit is None
                    else kernels.solver_pcg_adaptive_hop_large
                    if large
                    else kernels.solver_pcg_adaptive_hop
                )
                kernel = hop(self.assembly.body_dofs, slots, self.multihop.width)
            elif self._packed_cache:
                packed = (
                    kernels.solver_pcg_adaptive_packed
                    if self._exit is not None
                    else kernels.solver_pcg_packed
                )
                kernel = packed(self.assembly.body_dofs, self.blocks)
            else:
                solve = (
                    kernels.solver_pcg_pcg
                    if self._exit is None
                    else kernels.solver_pcg_adaptive_large
                    if large
                    else kernels.solver_pcg_adaptive
                )
                kernel = solve(self.assembly.body_dofs)
            owner = proxy(self)
            self._submit_solve = gpu.BoundLaunch.from_arguments(
                kernel, lambda: owner.solve_arguments()
            )
        self._submit_solve()

    def solve_arguments(self) -> tuple[object, ...]:
        assert isinstance(self.workspace, PcgWorkspaceData) and self.history is not None
        basis = self.assembly.body_basis if self.assembly.body_dofs == 12 else None
        direction = (
            self.assembly.body_direction if self.assembly.body_dofs == 12 else None
        )
        args: tuple[object, ...] = (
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
            self._packed_cache or self.cache_blocks,
        )

        if self.multihop is not None:
            args = (
                *args,
                self.multihop.index.as_cute(0),
                self.multihop.values.as_cute(0),
            )
        if self._exit is None:
            return args
        counters, tolerance = self._exit
        return (*args, counters.as_cute(0), tolerance)

    def initialize(self) -> None:
        self.assembly.diagnostic.zero_()
        if not self.residual_forwarding and self.history is not None:
            self.history.zero_()
