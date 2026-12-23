"""MPM assembly runtime and scheduling."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, Generic, TypeVar

from enjade.common.state import Lifetime, StateRecord
from enjade.aot.dispatch import programs
from enjade.assembly.bsr.step import AssemblyAlgo
from enjade.common import prepare as device
from enjade.common import runtime as gpu

import cuda.bindings.driver as cuda


GridTensor = TypeVar("GridTensor")

@dataclass
class MPMGridData(StateRecord, Generic[GridTensor], lifetime=Lifetime.SOLVER):
    full_positions: GridTensor
    full_displacement: GridTensor
    flags: GridTensor
    grid_ids: GridTensor
    grid_map: GridTensor
    mapped: GridTensor
    keys: GridTensor
    embedding_counts: GridTensor
    bits: GridTensor
    degrees: GridTensor
    layout: GridTensor


class MPMAssemblyAlgo(AssemblyAlgo):
    call_grid_contact: Callable[[], None]
    call_grid_status: Callable[[], None]
    call_grid_state: Callable[..., None]
    call_grid_flags: Callable[[], None]
    call_work: Callable[[], None]
    call_grid_embedding: Callable[[], None]
    call_finish: Callable[[], None]
    call_grid_lift: Callable[[], None]
    call_scale_step: Callable[[], None]

    def __init__(self, integration, *, world, **kwargs):
        super().__init__(integration, world=world, **kwargs)
        mpm = world.model.mpm
        self.mpm = mpm
        w, m = self.world, mpm
        self.surface_positions = w.position_data[m.nodes : m.nodes + m.surface]
        if len(w.model.data.tet_indices):
            raise ValueError("MPM coupling with tetrahedral FEM is not supported")
        cfg = m.settings
        size, surface = m.nodes, m.surface
        grid_n = cfg.nodes**3
        nodes = size + m.fem_count + 2 * self.data.bodies
        properties = gpu.device_properties(m.x.device)
        blocks = max(properties.multi_processor_count, (3 * nodes + 281) // 282)
        resident = (
            blocks + properties.multi_processor_count - 1
        ) // properties.multi_processor_count
        if resident > min(3, properties.max_threads_per_sm // 288):
            raise ValueError("MPM active DOF capacity exceeds cooperative residency")
        shared = min(
            properties.shared_memory_per_block_optin,
            properties.shared_memory_per_sm // resident,
        )
        self.data.blocks = blocks
        self.data.cache_blocks = 2048
        while 2048 + 40 * self.data.cache_blocks > shared:
            self.data.cache_blocks //= 2
        capacity = nodes * nodes
        if 9 * capacity >= 1 << 29:
            raise ValueError("Grid BSR references exceed the encoded range")
        self.data.rows = gpu.zeros(4 * nodes + 1, dtype=gpu.int32)
        self.data.metadata = gpu.empty((capacity, 2), dtype=gpu.int32)
        self.data.coefficients = gpu.empty(9 * capacity)
        self.data.inverse = gpu.empty((3 * nodes, 6))
        self.data.bounds = gpu.empty(blocks + 1, dtype=gpu.int32)
        self.data.unit_start = gpu.empty(3 * nodes, dtype=gpu.int32)
        self.data.unit_size = gpu.empty(3 * nodes, dtype=gpu.int32)
        self.data.cache_control = gpu.full(1, self.data.cache_blocks, dtype=gpu.int32)
        self.data.bulk_diagonal = gpu.empty((1, 3 * (self.data.soft + 2 * self.data.bodies)))
        self.data.rhs = gpu.empty(3 * nodes)
        self.data.solution = gpu.zeros((nodes, 3, 1))
        self.data.solver_soft = size + m.fem_count
        # Geometry incidence is independent of the packed solve numbering.
        n = self.local.n
        self.data.row_pool = 0
        cap = self.local.cap
        self.data.contact_pool = 1 << ((8 * cap).bit_length() - 1)
        reserve = self.data.contact_pool // (2 * n) if n else 0
        reserve = 1 << (reserve.bit_length() - 1) if reserve >= 8 else 0
        self.data.contact_sources = gpu.empty((1, 8 * cap), dtype=gpu.int32)
        self.data.contact_ends = gpu.empty((1, n), dtype=gpu.int32)
        self.data.reserve = gpu.empty(4 * n, dtype=gpu.int32)
        self.data.arena = gpu.empty(2 * self.data.contact_pool // 8, dtype=gpu.int8)
        self.data.factors = gpu.empty((self.data.nt, 32))
        self.data.forces = gpu.empty((12, self.data.nt))
        preparation = programs().assembly.bsr.runtime
        preparation.arena(self.data.arena.as_cute(0), False, n * reserve, self.data.contact_pool, cuda.CUstream(gpu.current_stream().cuda_stream))
        preparation.intervals(self.data.rows.as_cute(0), self.data.contact_ends.as_cute(1), self.data.reserve.as_cute(0), self.local.contact_offsets.as_cute(1), reserve, 0, cuda.CUstream(gpu.current_stream().cuda_stream))
        self.bind(indices_only=True)
        flags = gpu.empty(grid_n + 1, dtype=gpu.int32)
        keys = gpu.empty((4 * surface, 1), dtype=gpu.uint32)
        embedding_counts = gpu.zeros(size + 1, dtype=gpu.int32)
        degrees = gpu.empty(nodes + 1, dtype=gpu.int32)
        self.grid_scan = device.ScanAlgo(flags)
        self.embedding_order = device.OrderAlgo(keys)
        self.embedding_scan = device.ScanAlgo(embedding_counts)
        self.row_scan = device.ScanAlgo(degrees)
        self.grid_scan_result = self.grid_scan.result
        self.row_scan_result = self.row_scan.result
        self.embedding_scan_result = self.embedding_scan.result
        self.embedding_order_result = self.embedding_order.result
        self.grid = MPMGridData(
            full_positions=gpu.empty((grid_n, 3)),
            full_displacement=gpu.empty((grid_n, 3)),
            flags=flags,
            grid_ids=gpu.full(size, -1, dtype=gpu.int32),
            grid_map=gpu.full(grid_n, -1, dtype=gpu.int32),
            mapped=gpu.empty_like(m.embedding_state.ids),
            keys=keys,
            embedding_counts=embedding_counts,
            layout=gpu.zeros(3, dtype=gpu.int32),
            bits=gpu.empty((nodes, (nodes + 31) // 32), dtype=gpu.uint32),
            degrees=degrees,
        )
        self.data.mpm_grid = self.grid
        self.data.mpm_weights = m.embedding_state.weights
        if not self.data.bodies:
            self.body.mode = gpu.zeros((0,), dtype="int32")
            self.body.mass_matrix = gpu.zeros((0, 10, 1), dtype="float32")
            self.body.inverse = gpu.zeros((0, 6, 6, 1), dtype="float32")
            self.body.ranges = gpu.zeros((1,), dtype="int32")
            self.body.partial = gpu.zeros((1, 0, 27), dtype="float32")
            self.joints.cross = gpu.zeros((1, 0, 6, 6), dtype="float32")
            self.joints.partial = gpu.zeros((1, 0, 27), dtype="float32")
        self.factor_call = None
        if self.data.nt:
            self.factor_call = gpu.BoundLaunch(
                programs().assembly.bsr.runtime.factors,
                self.data.factors.as_cute(1), self.data.forces.as_cute(1),
                self.local.plan.elements.as_cute(1), self.integration.aligned.as_cute(2),
                self.local.prior0.as_cute(2), self.local.prior1.as_cute(2),
                self.integration.integers.as_cute(1), self.integration.scalars.as_cute(1),
                self.local.plan.tri_count, self.tetrahedral)
        self.allocate_fraction()
        history = self.contact_history
        if history is None:
            raise ValueError("MPM assembly requires contact history")
        contact_inputs = self.contact_inputs
        if contact_inputs is None:
            raise ValueError("MPM assembly requires contact inputs")
        def numeric():
            programs().model.mpm_solver.numeric(
                self.body.inverse.as_cute(3),
                self.body.mass_matrix.as_cute(2),
                self.body.mode.as_cute(0),
                self.body.partial.as_cute(2),
                self.body.ranges.as_cute(0),
                self.body.trial.as_cute(2),
                history.data.as_cute(2),
                history.ids.as_cute(2),
                history.weights.as_cute(2),
                contact_inputs.as_cute(2),
                self.data.coefficients.as_cute(0),
                self.data.contact_ends.as_cute(1),
                self.data.contact_sources.as_cute(1),
                self.data.diagnostic.as_cute(1),
                self.data.forces.as_cute(1),
                self.data.factors.as_cute(1),
                self.data.inverse.as_cute(1),
                self.data.metadata.as_cute(1),
                self.data.residual.as_cute(2),
                self.data.rhs.as_cute(0),
                self.data.rows.as_cute(0),
                self.grid.grid_ids.as_cute(0),
                self.grid.layout.as_cute(0),
                self.integration.integers.as_cute(1),
                self.integration.positions.as_cute(2),
                self.integration.scalars.as_cute(1),
                self.joints.cross.as_cute(3),
                self.joints.entries.as_cute(0),
                self.joints.ids.as_cute(1),
                self.joints.offsets.as_cute(0),
                self.joints.partial.as_cute(2),
                self.local.contact_offsets.as_cute(1),
                self.local.plan.elements.as_cute(1),
                self.material.incidence.as_cute(0),
                self.material.offsets.as_cute(0),
                self.mpm.cache.as_cute(1),
                self.mpm.embedding_state.ids.as_cute(1),
                self.mpm.status.as_cute(0),
                self.mpm.stretch.as_cute(1),
                w.model.analytic_collision, cfg.nodes, cfg.dt, self.data.soft, cfg.spacing, self.local.plan.tri_count,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_numeric = numeric
        def contact():
            programs().model.mpm_solver.contact(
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
                w.model.analytic_collision, self.data.soft, cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_grid_contact = contact
        self.call_plane_blocks = None
        if self.plane is not None and self.plane.table.shape[1]:
            plane = self.plane
            assert plane.tangent_compliance is not None and plane.compliance is not None
            self.call_plane_blocks = gpu.BoundLaunch(
                programs().model.mpm_solver.plane_blocks,
                self.integration.integers.as_cute(1), self.integration.scalars.as_cute(1),
                self.integration.positions.as_cute(2), plane.table.as_cute(2), plane.active.as_cute(2),
                plane.state.as_cute(3), plane.tangent_compliance.as_cute(3), plane.compliance.as_cute(2),
                self.grid.grid_ids.as_cute(0), self.grid.layout.as_cute(0), self.grid.mapped.as_cute(1),
                self.mpm.embedding_state.weights.as_cute(1), self.data.rows.as_cute(0),
                self.data.metadata.as_cute(1), self.data.coefficients.as_cute(0), self.data.inverse.as_cute(1),
                self.data.rhs.as_cute(0), self.data.diagnostic.as_cute(1), self.data.soft)

        def support():
            programs().model.mpm_solver.support(
                self.grid.grid_ids.as_cute(0),
                self.mpm.embedding_state.ids.as_cute(1),
                self.grid.mapped.as_cute(1),
                self.world.integers.as_cute(0),
                self.grid.layout.as_cute(0),
                history.ids.as_cute(2),
                self.local.contact_offsets.as_cute(1),
                self.data.contact_ends.as_cute(1),
                self.data.contact_sources.as_cute(1),
                self.grid.bits.as_cute(1),
                self.grid.grid_map.as_cute(0),
                self.embedding_scan_result.as_cute(0),
                self.embedding_order_result.as_cute(0),
                self.material.rows.as_cute(0),
                self.material.columns.as_cute(0),
                self.body.ranges.as_cute(0),
                self.grid.degrees.as_cute(0),
                cfg.nodes, self.data.soft, cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_support = support
        def columns():
            programs().model.mpm_solver.columns(
                self.grid.layout.as_cute(0),
                self.row_scan_result.as_cute(0),
                self.grid.bits.as_cute(1),
                self.data.metadata.as_cute(1),
                self.data.rows.as_cute(0),
                self.data.diagnostic.as_cute(1),
                self.mpm.status.as_cute(0),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_columns = columns
        def hex_tangent():
            programs().model.mpm_solver.hex_tangent(
                self.mpm.parameters.as_cute(0),
                self.mpm.centers.as_cute(1),
                self.grid.full_positions.as_cute(1),
                self.grid.full_displacement.as_cute(1),
                self.mpm.stretch.as_cute(1),
                self.mpm.status.as_cute(0),
                self.mpm.cache.as_cute(1),
                cfg.nodes, cfg.spacing, cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_hex_tangent = hex_tangent
        def hex_step_bound():
            programs().model.mpm_solver.hex_step_bound(
                self.mpm.centers.as_cute(1),
                self.grid.full_positions.as_cute(1),
                self.grid.full_displacement.as_cute(1),
                self.fraction.as_cute(0),
                cfg.nodes, cfg.spacing, cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_hex_step_bound = hex_step_bound
        def scale_step():
            programs().model.mpm_solver.scale_step(
                self.integration.displacement.as_cute(2),
                self.data.displacement.as_cute(2),
                self.fraction.as_cute(0),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_scale_step = scale_step
        def work():
            programs().model.mpm_solver.work(
                self.grid.degrees.as_cute(0),
                self.grid.layout.as_cute(0),
                self.data.bounds.as_cute(0),
                self.data.unit_start.as_cute(0),
                self.data.unit_size.as_cute(0),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_work = work
        def finish():
            programs().model.mpm_solver.finish(
                self.grid.layout.as_cute(0),
                self.data.bounds.as_cute(0),
                self.row_scan_result.as_cute(0),
                self.grid.grid_ids.as_cute(0),
                self.mpm.embedding_state.ids.as_cute(1),
                self.world.integers.as_cute(0),
                self.data.inverse.as_cute(1),
                self.data.rhs.as_cute(0),
                self.data.diagnostic.as_cute(1),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_finish = finish
        def grid_expand():
            programs().model.mpm_solver.grid_expand(
                self.grid.grid_map.as_cute(0),
                self.grid.full_positions.as_cute(1),
                self.world.position_data.as_cute(1),
                self.grid.full_displacement.as_cute(1),
                self.world.displacement.as_cute(1),
                cfg.spacing,
                cfg.nodes,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_grid_expand = grid_expand
        def grid_state(finish, mpm_spacing, mpm_dt, mpm_nodes, mpm_boundary, mpm_gravity_x, mpm_gravity_y, mpm_gravity_z):
            programs().model.mpm_solver.grid_state(
                self.mpm.grid_v.as_cute(1),
                self.mpm.grid_mass.as_cute(0),
                self.grid.grid_map.as_cute(0),
                self.world.position_data.as_cute(1),
                self.mpm.embedding_state.ids.as_cute(1),
                self.mpm.embedding_state.weights.as_cute(1),
                self.grid.grid_ids.as_cute(0),
                self.mpm.surface_initial.as_cute(1),
                self.mpm.status.as_cute(0),
                self.integration.status.as_cute(1),
                self.world.integers.as_cute(0),
                self.world.scalars.as_cute(0),
                self.world.target.as_cute(1),
                self.world.velocity.as_cute(1),
                self.mpm.target.as_cute(1),
                finish,
                mpm_spacing,
                mpm_dt,
                mpm_nodes,
                mpm_boundary,
                mpm_gravity_x,
                mpm_gravity_y,
                mpm_gravity_z,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_grid_state = grid_state
        def grid_flags():
            programs().model.mpm_solver.grid_flags(
                self.mpm.grid_mass.as_cute(0),
                self.grid.flags.as_cute(0),
                self.grid.grid_ids.as_cute(0),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_grid_flags = grid_flags
        def grid_status():
            programs().model.mpm_solver.grid_status(
                self.mpm.status.as_cute(0),
                self.integration.status.as_cute(1),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_grid_status = grid_status
        def grid_embedding():
            programs().model.mpm_solver.grid_embedding(
                self.grid.keys.as_cute(1),
                self.grid.grid_map.as_cute(0),
                self.mpm.embedding_state.ids.as_cute(1),
                self.mpm.embedding_state.weights.as_cute(1),
                self.grid.mapped.as_cute(1),
                self.grid.embedding_counts.as_cute(0),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_grid_embedding = grid_embedding
        def grid_compact():
            programs().model.mpm_solver.grid_compact(
                self.mpm.grid_mass.as_cute(0),
                self.grid.grid_ids.as_cute(0),
                self.grid_scan_result.as_cute(0),
                self.grid.grid_map.as_cute(0),
                self.grid.layout.as_cute(0),
                self.mpm.status.as_cute(0),
                self.integration.status.as_cute(1),
                self.data.bodies,
                m.fem_count,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_grid_compact = grid_compact
        def grid_lift():
            programs().model.mpm_solver.grid_lift(
                self.data.displacement.as_cute(2),
                self.grid.layout.as_cute(0),
                self.data.solution.as_cute(2),
                self.grid.grid_ids.as_cute(0),
                self.grid.mapped.as_cute(1),
                self.mpm.embedding_state.weights.as_cute(1),
                self.world.displacement.as_cute(1),
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.call_grid_lift = grid_lift
        grid_args = (cfg.spacing, cfg.dt, cfg.nodes, cfg.boundary, *cfg.gravity)
        self.call_grid_state_false = partial(self.call_grid_state, False, *grid_args)
        self.call_grid_state_true = partial(self.call_grid_state, True, *grid_args)

        load = partial(m.load, m.particle_contacts)
        def embedding():
            state = m.embedding_state
            positions, ids, weights, status = state.positions, state.ids, state.weights, state.status
            programs().model.mpm_lite.embedding(
                positions.as_cute(1), ids.as_cute(1), weights.as_cute(1), status.as_cute(0), cfg.nodes, cfg.spacing, cuda.CUstream(gpu.current_stream().cuda_stream))
        self.transfer_in = (*m.unload, embedding, self.begin)
        self.transfer_out = (
            self.call_grid_state_true,
            m.load_centers,
            load,
            *m.relax,
            self.call_grid_status,
        )

    def begin(self):
        self.call_grid_flags()
        self.grid_scan()
        self.call_grid_compact()
        self.call_work()
        self.grid.embedding_counts.zero_()
        self.call_grid_embedding()
        self.embedding_order()
        self.embedding_scan()
        self.call_grid_state_false()

    def prepare_bulk(self):
        self.call_grid_expand()
        self.call_hex_tangent()
        if self.factor_call is not None:
            self.factor_call()
        cfg = self.mpm.settings
        programs().model.mpm_solver.bulk_diagonal(
            self.data.forces.as_cute(1), self.data.factors.as_cute(1),
            self.data.inverse.as_cute(1), self.data.rhs.as_cute(0),
            self.grid.grid_ids.as_cute(0), self.grid.layout.as_cute(0),
            self.integration.integers.as_cute(1), self.integration.positions.as_cute(2),
            self.integration.scalars.as_cute(1), self.local.plan.elements.as_cute(1),
            self.material.incidence.as_cute(0), self.material.offsets.as_cute(0),
            self.mpm.cache.as_cute(1), self.mpm.embedding_state.ids.as_cute(1),
            self.mpm.stretch.as_cute(1), self.data.bulk_diagonal.as_cute(1),
            self.data.diagnostic.as_cute(1), cfg.nodes, cfg.dt, cfg.spacing,
            self.local.plan.tri_count, cuda.CUstream(gpu.current_stream().cuda_stream))

    def compact_body_bulk(self):
        programs().model.mpm_solver.compact_body_bulk(
            self.data.bulk_diagonal.as_cute(1), self.grid.layout.as_cute(0),
            self.data.soft, self.data.bodies, cuda.CUstream(gpu.current_stream().cuda_stream))

    def __call__(self):
        self.call_support()
        self.row_scan()
        self.call_columns()
        self.call_numeric()
        self.call_grid_contact()
        if self.call_plane_blocks is not None:
            self.call_plane_blocks()
        self.call_finish()

    def finish_solve(self):
        self.call_grid_lift()
        self.call_grid_expand()
        self.fraction.fill_(1)
        self.call_hex_step_bound()
        self.call_scale_step()

    def allocate_fraction(self):
        self.fraction = gpu.ones((1,), dtype="float32")
