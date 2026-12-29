"""MPM assembly runtime and scheduling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

from enjade.assembly.plan import material_ranges
from enjade.common.state import Lifetime, StateRecord
from enjade.aot.dispatch import programs
from enjade.assembly.bsr.step import AssemblyAlgo
from enjade.common import prepare as device
from enjade.common import runtime as gpu

import cuda.bindings.driver as cuda


GridTensor = TypeVar("GridTensor")

@dataclass
class MPMGridData(StateRecord, Generic[GridTensor], lifetime=Lifetime.SOLVER):
    grid_ids: GridTensor
    grid_map: GridTensor
    mapped: GridTensor
    bits: GridTensor
    degrees: GridTensor
    layout: GridTensor


class MPMAssemblyAlgo(AssemblyAlgo):
    call_grid_contact: Callable[[], None]
    finish_solve: Callable[[], None]

    def __init__(self, integration, *, world, **kwargs):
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
        grid_only = nodes == size
        capacity, bits_shape, self.grid_words = world.mesh_budget.grid_storage(
            m, fem_count, self.data.bodies, len(self.material.columns), self.local.cap,
            self.plane is not None and self.plane.table.shape[1], parts,
        )
        self._allocate_bsr(nodes, capacity, 9 * capacity)
        self.data.solution = scratch("grid_solution", (nodes, 3, 1), preserve=True).zero_()
        self._initialize_contacts()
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
        budget = m.budget = world.mesh_budget
        kernels = programs().model.mpm_solver
        self.numeric_workers = 0 if grid_only else budget.workers(nodes, 16)
        if not grid_only:
            history, contact_inputs = self.contact_history, self.contact_inputs
            assert history is not None and contact_inputs is not None
            self.call_grid_contact = gpu.BoundLaunch(
                kernels.contact(width),
                self.body.basis.as_cute(3) if width == 12 else None,
                self.body.points.as_cute(2) if width == 12 else None,
                self.body.trial.as_cute(2),
                history.control.as_cute(1),
                history.data.as_cute(2),
                history.rows.as_cute(1),
                contact_inputs.as_cute(2),
                self.data.coefficients.as_cute(0),
                self.data.diagnostic.as_cute(1),
                self.data.inverse.as_cute(1),
                self.data.metadata.as_cute(1),
                self.data.rhs.as_cute(0),
                self.data.rows.as_cute(0),
                self.grid.grid_ids.as_cute(0),
                self.grid.layout.as_cute(0),
                self.grid.mapped.as_cute(1),
                self.integration.integers.as_cute(1),
                self.integration.positions.as_cute(2),
                self.mpm.embedding_state.ids.as_cute(1),
                self.mpm.embedding_state.weights.as_cute(1),
                self.mpm.status.as_cute(0),
                self.analytic_collision, self.data.soft, world.contact_grid,
            )
        self.call_plane_blocks = None
        if self.plane is not None and self.plane.table.shape[1]:
            plane = self.plane
            assert plane.tangent_compliance is not None and plane.compliance is not None
            self.call_plane_blocks = gpu.BoundLaunch(
                kernels.plane_blocks,
                self.integration.integers.as_cute(1), self.integration.scalars.as_cute(1),
                self.integration.positions.as_cute(2), plane.table.as_cute(2), plane.active.as_cute(2),
                plane.state.as_cute(3), plane.tangent_compliance.as_cute(3), plane.compliance.as_cute(2),
                self.grid.grid_ids.as_cute(0), self.grid.layout.as_cute(0), self.grid.mapped.as_cute(1),
                self.mpm.embedding_state.weights.as_cute(1), self.data.rows.as_cute(0),
                self.data.metadata.as_cute(1), self.data.coefficients.as_cute(0), self.data.inverse.as_cute(1),
                self.data.rhs.as_cute(0), self.data.diagnostic.as_cute(1), self.data.soft,
                budget.workers(self.data.soft - size, 3))

        grid_status = gpu.BoundLaunch(kernels.grid_status, m.status.as_cute(0), self.integration.status.as_cute(1))
        self.finish_solve = gpu.BoundLaunch(
            kernels.grid_lift,
            self.data.displacement.as_cute(2), self.grid.layout.as_cute(0),
            self.data.solution.as_cute(2), self.grid.grid_ids.as_cute(0),
            self.grid.mapped.as_cute(1), m.embedding_state.weights.as_cute(1),
            world.displacement.as_cute(1), budget.workers(len(self.data.displacement)),
        )
        # A particle receives its accepted velocity from this same four-node
        # map. Reproduce all three coordinates to avoid a spurious moment arm.
        continuous = m.continuous_embedding
        self.continuous_embedding = continuous

        def embedding():
            state = m.embedding_state
            positions, ids, weights, status = state.positions, state.ids, state.weights, state.status
            kernels.embedding(continuous)(
                positions.as_cute(1), ids.as_cute(1), weights.as_cute(1), status.as_cute(0),
                cfg.nodes, cfg.spacing, budget.workers(len(positions)),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        from enjade.solver.mpm_grid import SolidGrid, SparseTransfer

        self.solid_grid = SolidGrid(self, grid_only)
        self.call_columns = self.solid_grid.columns
        self.bind_material()
        m.relax.bind(world.mesh_budget)
        transfer = SparseTransfer(self)
        self.transfer_in = (m.relax.prepare, embedding, transfer.begin, self.solid_grid.begin)
        self.transfer_out = (transfer.finish, self.solid_grid.load, transfer.gather,
                             m.relax, grid_status)

    def bind_material(self):
        m = self.mpm
        cfg, budget = m.settings, self.world.mesh_budget
        fem_count = self.data.soft - m.fem_offset
        kernels = programs().model.mpm_solver
        width = self.data.body_dofs
        if not self.solid_grid.grid_only:
            self.call_numeric = gpu.BoundLaunch(
                kernels.numeric(width, self.material.reinforced),
                *self._body_inputs(contacts=False),
                self.body.diagonal.as_cute(5) if width == 12 else None,
                self.body.rhs.as_cute(2) if width == 12 else None,
                self.body.basis.as_cute(3) if width == 12 else None,
                *self._joint_inputs(),
                self.data.factors.as_cute(1),
                self.grid.grid_ids.as_cute(0),
                self.grid.layout.as_cute(0),
                self.material.pairs.as_cute(1),
                material_ranges(self.material.pair_rows),
                material_ranges(self.material.contributions),
                self.material.sources.as_cute(0),
                self.mpm.embedding_state.ids.as_cute(1),
                self.mpm.status.as_cute(0),
                self.data.soft, self.local.plan.tri_count,
                self.numeric_workers,
            )
        if m.fem_count:
            self._fem_diagonal = gpu.BoundLaunch(
                kernels.bulk_diagonal(self.material.reinforced),
                self.data.forces.as_cute(1), self.data.factors.as_cute(1),
                self.data.inverse.as_cute(1), self.data.rhs.as_cute(0),
                self.grid.grid_ids.as_cute(0), self.grid.layout.as_cute(0),
                self.integration.integers.as_cute(1), self.integration.positions.as_cute(2),
                self.integration.scalars.as_cute(1),
                self.material.incidence.as_cute(0), material_ranges(self.material.offsets),
                m.embedding_state.ids.as_cute(1),
                self.data.bulk_diagonal.as_cute(1),
                self.data.diagnostic.as_cute(1), cfg.dt,
                self.local.plan.tri_count, budget.workers(fem_count, threads=64),
            )

    def call_bulk(self):
        if self.mpm.fem_count:
            self._fem_diagonal()
        self.solid_grid.prepare()

    def compact_body_bulk(self):
        programs().model.mpm_solver.compact_body_bulk(
            self.data.bulk_diagonal.as_cute(1), self.grid.layout.as_cute(0),
            self.data.soft, self.data.body_dofs * self.data.bodies, cuda.CUstream(gpu.current_stream().cuda_stream))
