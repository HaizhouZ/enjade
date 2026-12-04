"""Runtime solver state and scheduling."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.solver.data import PcgWorkspaceData


if TYPE_CHECKING:
    from vertex_lab.solver.data import AssemblyData
    from vertex_lab.solver.galerkin_step import ClothGalerkin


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

    def __init__(self, assembly, inner=0, *, residual_forwarding=True, concurrent_batches=1):
        self.assembly = assembly
        data = self.assembly
        self.inner = int(inner)
        self.residual_forwarding = bool(residual_forwarding)
        body_parts = self.assembly.body_dofs // 3
        soft = self.assembly.soft
        self.nodes = nodes = soft + body_parts * self.assembly.bodies
        n = nodes * 3
        self.geometry_n = self.assembly.geometry_n
        if nodes == 0:
            raise ValueError("PCGAlgo requires at least one solver node")
        if self.assembly.is_mpm:
            nodes = data.solution.shape[0]
            self.blocks = self.assembly.blocks
            self.cache_blocks = self.assembly.cache_blocks
            self.workspace = PcgWorkspaceData(
                exchange=gpu.empty(3 * nodes),
                work=gpu.empty((2, 5, self.blocks)),
                residual=gpu.empty((nodes, 3, 1)),
            )
            self.history = gpu.zeros((nodes, 3, 1))
            self.soft_result = gpu.empty((nodes, 3))
            self.solve = self._solve

            return
        self.history = gpu.zeros_like(data.residual)
        self.soft_result = self.assembly.soft_result
        scalar_bytes = data.rhs.element_size()
        shared_base = 512 * scalar_bytes
        entry_bytes = 9 * scalar_bytes + 4
        exchange = gpu.empty((n,), dtype=data.rhs.dtype, device="cuda")
        device = gpu.device_properties(data.residual.device)
        support_bound = self.assembly.support_bound
        static_work = self.assembly.static_work
        resident_limit = min(3, device.max_threads_per_sm // 288)
        shared_budget = min(
            device.shared_memory_per_block_optin,
            device.shared_memory_per_sm // resident_limit,
        )
        cache_budget = 2048
        while shared_base + entry_bytes * cache_budget > shared_budget and cache_budget:
            cache_budget //= 2
        block_limit = device.multi_processor_count * resident_limit
        self.blocks = max(
            (n + 287) // 288,
            min(
                device.multi_processor_count,
                soft + self.assembly.bodies,
                (static_work + max(1, cache_budget) - 1) // max(1, cache_budget),
            ),
        )
        while self.blocks <= block_limit:
            units = [
                i * (soft + self.assembly.bodies) // self.blocks
                for i in range(self.blocks + 1)
            ]
            proposal = [
                max(
                    min(unit, soft) * 3 + max(unit - soft, 0) * self.assembly.body_dofs,
                    n - 288 * (self.blocks - part),
                )
                for part, unit in enumerate(units)
            ]
            maximum = max(last - first for first, last in zip(proposal, proposal[1:]))
            if maximum <= 288:
                break
            self.blocks += 1
        else:
            raise ValueError(
                "PCGAlgo partition exceeds the compiled cooperative residency"
            )
        data.bounds = gpu.empty((self.blocks + 1,), dtype=gpu.int32, device="cuda")
        data.partition_prefix = gpu.empty(
            (soft + self.assembly.bodies + 1,), dtype=gpu.int32, device="cuda"
        )
        resident = (
            self.blocks + device.multi_processor_count - 1
        ) // device.multi_processor_count
        # Leave room for another independent world on the same SM.
        if concurrent_batches > 1:
            resident = max(resident, min(2, resident_limit))
        shared_limit = min(
            device.shared_memory_per_block_optin,
            device.shared_memory_per_sm // resident,
        )
        self.cache_blocks = min(2048, min(96, nodes) * nodes, support_bound)
        while shared_base + entry_bytes * self.cache_blocks > shared_limit:
            if self.cache_blocks == 0:
                raise ValueError("Insufficient shared memory for cooperative PCGAlgo")
            self.cache_blocks //= 2
        work = gpu.empty((2, 5, self.blocks), dtype=data.rhs.dtype, device="cuda")
        data.unit_start = gpu.empty((n,), dtype=gpu.int32, device="cuda")
        data.unit_size = gpu.empty((n,), dtype=gpu.int32, device="cuda")
        data.cache_control = gpu.empty((1,), dtype=gpu.int32, device="cuda")
        data.cache_control.fill_(self.cache_blocks)
        self.workspace = PcgWorkspaceData(
            exchange=exchange,
            work=work,
            residual=data.residual,
        )
        self.solve = self._solve

    def _solve(self):
        if self._submit_solve is None:
            width = 6 if self.assembly.is_mpm else self.assembly.body_dofs
            self._submit_solve = gpu.BoundLaunch.from_arguments(
                programs().solver.pcg.pcg(width), self._solve_arguments
            )
        self._submit_solve()

    def _solve_arguments(self):
        width = 6 if self.assembly.is_mpm else self.assembly.body_dofs
        basis = self.assembly.body_basis if width == 12 else None
        direction = self.assembly.body_direction if width == 12 else None
        return (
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
            self.inner, self.residual_forwarding, self.assembly.solver_soft, self.cache_blocks,
        )

    def initialize(self):
        self.assembly.diagnostic.zero_()
        if not self.residual_forwarding:
            self.history.zero_()
