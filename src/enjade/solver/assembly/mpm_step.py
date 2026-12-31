"""MPM assembly runtime and scheduling."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Unpack

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import mpm_kernels
from enjade.core import prepare as device
from enjade.core.data import MPMGridData
from enjade.core.layout.plan import material_ranges
from enjade.solver.assembly.bsr.step import AssemblyAlgo

if TYPE_CHECKING:
    from enjade.core.data import IntegrationData
    from enjade.solver.assembly.bsr.step import (
        AssemblyOptions,
        AssemblyParticles,
        GridWorld,
    )
    from enjade.solver.hybrid_dat.grid import SolidGrid


class MPMAssemblyAlgo(AssemblyAlgo):
    transfer_in: tuple[Callable[[], None | gpu.Tensor], ...]
    transfer_out: tuple[Callable[[], None | gpu.Tensor], ...]
    call_grid_contact: Callable[[], None]
    call_plane_blocks: Callable[[], None] | None
    mpm: AssemblyParticles
    solid_grid: SolidGrid
    grid: MPMGridData[gpu.Tensor]
    surface_positions: gpu.Tensor
    numeric_workers: int
    _fem_diagonal: Callable[[], None]

    def __init__(
        self,
        integration: IntegrationData[gpu.Tensor],
        *,
        world: GridWorld,
        **kwargs: Unpack[AssemblyOptions],
    ) -> None:
        assert world.model.mpm is not None and world.mesh_budget is not None
        super().__init__(integration, world=world, **kwargs)
        self.mpm = m = world.model.mpm
        self.surface_positions = world.position_data[world.model.material_slice("mpm")]
        cfg = m.settings
        size = m.nodes
        scratch = world.scratch
        fem_count = world.model.soft_vertex_count - m.fem_offset
        self.data.solver_soft = size + fem_count
        width = self.data.body_dofs
        parts = width // 3
        nodes = self.data.solver_soft + parts * self.data.bodies
        grid_only = nodes == size and not (len(world.model.planes) and m.split_grid)
        capacity, bits_shape, self.grid_words = world.mesh_budget.grid_storage(
            m,
            fem_count,
            self.data.bodies,
            len(self.material.columns),
            self.local.cap,
            self.plane is not None and self.plane.table.shape[1],
            parts,
        )
        self._allocate_bsr(scratch, nodes, capacity, 9 * capacity)
        self.data.solution = scratch(
            "grid_solution", (nodes, 3, 1), preserve=True
        ).zero_()
        self._initialize_contacts(scratch)
        degrees = scratch("grid_degrees", (nodes + 1,), gpu.int32)
        self.row_scan = device.ScanAlgo(degrees)
        self.grid = MPMGridData(
            grid_ids=m.grid_ids,
            grid_map=m.grid_map,
            mapped=scratch("grid_mapped", m.embedding_state.ids.shape, gpu.int32),
            layout=gpu.zeros(3, dtype=gpu.int32),
            bits=scratch("grid_bits", bits_shape, gpu.uint32),
            degrees=degrees,
        )
        self.data.mpm_grid = self.grid
        self.data.mpm_weights = m.embedding_state.weights
        budget = world.mesh_budget
        self.numeric_workers = 0 if grid_only else budget.workers(nodes, 16)
        if not grid_only:
            assert world.contact_grid is not None
            history, contact_inputs = self.contact_history, self.contact_inputs
            assert history is not None and contact_inputs is not None
            self.call_grid_contact = gpu.BoundLaunch(
                mpm_kernels().mpm_contact.kernel.contact(width),
                self.body.basis.as_cute(3) if width == 12 else None,
                self.body.points.as_cute(2) if width == 12 else None,
                self.body.trial.as_cute(2),
                history.control.as_cute(1),
                history.data.as_cute(2),
                history.rows.as_cute(1),
                contact_inputs.as_cute(2),
                self.data.diagnostic.as_cute(1),
                self.data.metadata.as_cute(1),
                self.data.rows.as_cute(0),
                self.grid.grid_ids.as_cute(0),
                self.grid.layout.as_cute(0),
                self.grid.mapped.as_cute(1),
                self.integration.integers.as_cute(1),
                self.integration.positions.as_cute(2),
                self.mpm.embedding_state.ids.as_cute(1),
                self.mpm.embedding_state.weights.as_cute(1),
                self.analytic_collision,
                self.data.soft,
                world.contact_grid,
                self.data.coefficients.as_cute(0),
                self.data.inverse.as_cute(1),
                self.data.rhs.as_cute(0),
                self.mpm.status.as_cute(0),
            )
        self.call_plane_blocks = None
        if self.plane is not None and self.plane.table.shape[1]:
            plane = self.plane
            assert plane.tangent_compliance is not None and plane.compliance is not None
            self.call_plane_blocks = gpu.BoundLaunch(
                mpm_kernels().mpm_state.kernel.plane_blocks,
                self.integration.integers.as_cute(1),
                self.integration.scalars.as_cute(1),
                self.integration.positions.as_cute(2),
                plane.table.as_cute(2),
                plane.active.as_cute(2),
                plane.state.as_cute(3),
                plane.tangent_compliance.as_cute(3),
                plane.compliance.as_cute(2),
                self.grid.grid_ids.as_cute(0),
                self.grid.layout.as_cute(0),
                self.grid.mapped.as_cute(1),
                self.mpm.embedding_state.weights.as_cute(1),
                self.data.rows.as_cute(0),
                self.data.metadata.as_cute(1),
                self.data.soft,
                budget.workers(self.data.soft - size, 3),
                self.data.coefficients.as_cute(0),
                self.data.inverse.as_cute(1),
                self.data.rhs.as_cute(0),
                self.data.diagnostic.as_cute(1),
            )

        grid_status = gpu.BoundLaunch(
            mpm_kernels().mpm_state.kernel.grid_status,
            m.status.as_cute(0),
            self.integration.status.as_cute(1),
        )
        self.finish_solve: Callable[[], None] = gpu.BoundLaunch(
            mpm_kernels().mpm_state.kernel.grid_lift,
            self.data.displacement.as_cute(2),
            self.grid.layout.as_cute(0),
            self.data.solution.as_cute(2),
            self.grid.grid_ids.as_cute(0),
            self.grid.mapped.as_cute(1),
            m.embedding_state.weights.as_cute(1),
            world.displacement.as_cute(1),
            budget.workers(len(self.data.displacement)),
        )
        # A particle receives its accepted velocity from this same four-node
        # map. Reproduce all three coordinates to avoid a spurious moment arm.
        state = m.embedding_state
        embedding = gpu.BoundLaunch(
            mpm_kernels().mpm_state.kernel.embedding,
            self.surface_positions.as_cute(1),
            state.ids.as_cute(1),
            state.weights.as_cute(1),
            cfg.nodes,
            cfg.spacing,
            budget.workers(m.surface),
            m.status.cute_flat,
        )
        from enjade.solver.hybrid_dat.grid import SolidGrid, SparseTransfer

        self.solid_grid = SolidGrid(self, grid_only, world)
        self.bind_material()
        transfer = SparseTransfer(self, world)
        prepare = m.bulk.bind(budget, prepare=True) if m.bulk is not None else ()
        finish = m.bulk.bind(budget, prepare=False) if m.bulk is not None else ()
        grid = self.solid_grid
        self.transfer_in = (
            *prepare,
            *grid.predict,
            embedding,
            transfer.begin,
            *grid.begin,
        )
        self.transfer_out = (
            transfer.finish,
            grid.load,
            *grid.commit,
            transfer.gather,
            *finish,
            grid_status,
        )

    def bind_material(self) -> None:
        m = self.mpm
        cfg, budget = m.settings, self.budget
        assert budget is not None
        fem_count = self.data.soft - m.fem_offset
        width = self.data.body_dofs
        if not self.solid_grid.grid_only:
            self.call_numeric = gpu.BoundLaunch(
                mpm_kernels().mpm_numeric.kernel.numeric(
                    width, self.material.reinforced
                ),
                *self._body_inputs(contacts=False),
                self.body.diagonal.as_cute(5) if width == 12 else None,
                self.body.rhs.as_cute(2) if width == 12 else None,
                self.body.basis.as_cute(3) if width == 12 else None,
                *self._joint_inputs(),
                self.grid.grid_ids.as_cute(0),
                self.grid.layout.as_cute(0),
                self.material.pairs.as_cute(1),
                material_ranges(self.material.pair_rows),
                material_ranges(self.material.contributions),
                self.material.sources.as_cute(0),
                self.mpm.embedding_state.ids.as_cute(1),
                self.mpm.status.as_cute(0),
                self.data.soft,
                self.local.plan.tri_count,
                self.numeric_workers,
                self.data.factors.as_cute(1),
            )
        if m.fem_count:
            self._fem_diagonal = gpu.BoundLaunch(
                mpm_kernels().mpm_state.kernel.bulk_diagonal(self.material.reinforced),
                self.data.forces.as_cute(1),
                self.data.inverse.as_cute(1),
                self.data.rhs.as_cute(0),
                self.grid.grid_ids.as_cute(0),
                self.grid.layout.as_cute(0),
                self.integration.integers.as_cute(1),
                self.integration.positions.as_cute(2),
                self.integration.scalars.as_cute(1),
                self.material.incidence.as_cute(0),
                material_ranges(self.material.offsets),
                m.embedding_state.ids.as_cute(1),
                self.data.bulk_diagonal.as_cute(1),
                cfg.dt,
                self.local.plan.tri_count,
                budget.workers(fem_count, threads=64),
                self.data.factors.as_cute(1),
                self.data.diagnostic.as_cute(1),
            )

    def call_bulk(self) -> None:
        if self.mpm.fem_count:
            self._fem_diagonal()
        self.solid_grid.prepare()

    def compact_body_bulk(self) -> None:
        mpm_kernels().mpm_state.kernel.compact_body_bulk(
            self.data.bulk_diagonal.as_cute(1),
            self.grid.layout.as_cute(0),
            self.data.soft,
            self.data.body_dofs * self.data.bodies,
            gpu.current_stream().native_handle,
        )
