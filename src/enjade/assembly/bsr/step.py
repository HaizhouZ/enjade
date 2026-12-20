"""Runtime assembly data and scheduling."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.solver.data import AssemblyData

if TYPE_CHECKING:
    from enjade.assembly.data import PlaneStateData
    from enjade.assembly.local_step import CompactLocalData
    from enjade.assembly.plan import CompactMaterialData, MaterialConnectivityData
    from enjade.contact.data import ContactHistoryData
    from enjade.model.joint_state import JointData
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.solver.data import IntegrationData
    from enjade.solver.runtime import World


class AssemblyAlgo:
    data: AssemblyData[gpu.Tensor]
    world: World[gpu.Tensor]
    body: RigidBodyStateData
    material: MaterialConnectivityData[gpu.Tensor]
    joints: JointData
    integration: IntegrationData[gpu.Tensor]
    contact_history: ContactHistoryData[gpu.Tensor] | None
    contact_inputs: gpu.Tensor | None
    local: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
    plane: PlaneStateData[gpu.Tensor] | None
    cursor: gpu.Tensor | None
    vertex_degrees: gpu.Tensor | None
    initial_dt: float
    tetrahedral: bool
    analytic_collision: bool
    call_retire: Callable[..., None]
    call_reset: Callable[..., None]
    call_counts: Callable[..., None]
    call_emit: Callable[..., None]
    call_order: Callable[..., None]
    call_prefix: Callable[..., None]
    call_columns: Callable[..., None]
    pattern: gpu.Tensor
    pair_rows: gpu.Tensor
    call_references: Callable[..., None]
    call_factors: Callable[..., None]
    call_bulk: Callable[..., None]
    call_material: Callable[..., None]
    call_publish: Callable[..., None]
    refresh: tuple[Callable[..., None], ...]
    indices_only: bool
    dynamic_pattern: bool = True

    def __init__(
        self,
        integration,
        *,
        contact_history=None,
        contact_inputs=None,
        local=None,
        plane=None,
        cursor=None,
        degrees=None,
        world=None,
        body=None,
        joints=None,
        body_dofs=6,
    ):
        if world is None or local is None:
            raise ValueError("world and local are required")
        self.world = world
        self.data = AssemblyData()
        self.integration = integration
        self.contact_history = contact_history
        self.contact_inputs = contact_inputs
        self.local = local
        self.plane = plane
        self.cursor = cursor
        self.vertex_degrees = degrees
        self.initial_dt = world.initial_dt
        self.tetrahedral = bool(len(world.model.data.tet_indices))
        self.analytic_collision = world.model.analytic_collision
        self.data.is_mpm = world.model.mpm is not None
        self.data.geometry_n = local.n
        self.data.cap = local.cap
        self.data.bodies = len(world.model.bodies)
        self.data.body_dofs = body_dofs
        self.data.soft = world.model.soft_vertex_count
        self.data.solver_soft = self.data.soft
        self.data.nt = len(local.plan.elements)
        self.material = plan = world.preparation.material_plan(local, world)
        self.data.tasks = len(plan.pairs)
        if body is None:
            from enjade.model.rigid_data import RigidBodyStateData

            self.body = RigidBodyStateData.__new__(RigidBodyStateData)
            self.body.trial = gpu.empty((1, 0, 7), dtype="float32", device="cuda")
        else:
            self.body = body
        if joints is None:
            from enjade.model.joint_state import JointData

            rows = int(body is not None and self.data.body_dofs == 6)
            joints = JointData.empty_topology(self.data.bodies, rows, plan.rows)
            if body is not None:
                joints.cross = gpu.zeros((1, rows, self.data.body_dofs, self.data.body_dofs))
                joints.partial = gpu.zeros((1, rows, self.data.body_dofs * (self.data.body_dofs + 3) // 2))
        self.joints = joints
        if body is not None and self.data.body_dofs == 12:
            self.data.body_basis = body.basis
            self.data.body_direction = body.direction

        nodes = self.data.soft + (self.data.body_dofs // 3) * self.data.bodies
        if nodes == 0:
            raise ValueError("PCGAlgo requires at least one solver node")
        self.data.residual = gpu.zeros((nodes, 3, 1), device="cuda")
        self.data.displacement = gpu.zeros_like(self.data.residual)
        self.data.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32, device="cuda")
        if world.model.mpm is None:
            self.data.solution = self.data.displacement
            self._initialize_matrix(world, nodes)

    def _initialize_matrix(self, world, nodes):
        local = self.local
        soft, nt, cap, geometry_n = self.data.soft, self.data.nt, local.cap, local.n
        body_parts = self.data.body_dofs // 3
        n = nodes * 3
        plan = self.material
        self.data.contact_pool = 1 << ((8 * cap).bit_length() - 1)
        reserve = self.data.contact_pool // (2 * geometry_n) if geometry_n else 0
        reserve = 1 << (reserve.bit_length() - 1) if reserve >= 8 else 0
        # A mesh contact touches at most four corners. Each soft corner
        # contributes a single 3-vector, regardless of the rigid launch ABI.
        # Keep the full generalized bound for mixed and rigid scenes.
        contact_nodes = 4 * (body_parts if self.data.bodies or self.data.is_mpm else 1)
        capacity = min(
            nodes * nodes,
            len(plan.columns) + contact_nodes**2 * cap + (body_parts * self.data.bodies) ** 2,
        )
        if capacity < nodes * nodes:
            static = plan.static_capacity
            required = (
                static
                + 2 * contact_nodes**2 * cap
                + body_parts
                * self.data.bodies
                * (1 << (max(8, body_parts * self.data.bodies) - 1).bit_length())
            )
            capacity = min(nodes * nodes, 1 << (required - 1).bit_length())
        words = (nodes + 31) // 32
        # For rows with 2-32 warp tiles, append one occupancy mask.
        self.data.bits = gpu.empty((nodes, words + int(32 < words <= 1024)), dtype=gpu.uint32, device="cuda")
        self.data.degrees = gpu.empty((nodes,), dtype=gpu.int32, device="cuda")
        self.data.rows = gpu.empty((4 * nodes + 1,), dtype=gpu.int32, device="cuda")
        # The arena reserves worst-case fill. Back only touched pages for
        # large matrices, without reducing the addressable row capacity.
        sparse_arena = capacity >= 1 << 20
        self.data.metadata = gpu.empty((capacity, 2), dtype=gpu.int32, sparse=sparse_arena)
        self.data.active = gpu.empty((soft + 1,), dtype=gpu.int32, device="cuda")
        self.data.contact_sources = gpu.empty((1, 8 * cap), dtype=gpu.int32, sparse=cap >= 1 << 18)
        self.data.reserve = gpu.empty((4 * geometry_n,), dtype=gpu.int32, device="cuda")
        self.data.contact_ends = gpu.empty((1, geometry_n), dtype=gpu.int32, device="cuda")
        native = programs().assembly.bsr.runtime
        stream = gpu.current_stream().native_handle
        bits = self.data.bits.as_cute(1)
        self.pair_rows = gpu.empty((soft + 1,), dtype=gpu.int32)
        native.support_bits(body_parts)(
            bits,
            self.material.pairs.as_cute(1),
            self.pair_rows.as_cute(0),
            self.material.rows.as_cute(0),
            self.material.columns.as_cute(0),
            self.joints.offsets.as_cute(0),
            self.joints.entries.as_cute(0),
            self.joints.ids.as_cute(1),
            stream,
        )
        # Joint connectivity is fixed for the lifetime of this assembly.
        self.pattern = self.data.bits[soft:].clone()
        native.support_degrees(bits, self.data.degrees.as_cute(0), stream)
        self.data.row_pool = capacity if capacity == nodes * nodes else 1 << (capacity.bit_length() - 1)
        self.data.arena = gpu.empty((2 * self.data.contact_pool // 8,), dtype=gpu.int8, device="cuda")
        unit = min(8, self.data.row_pool)
        arena_size = 2 if capacity == nodes * nodes else 2 * self.data.row_pool // unit
        self.data.row_arena = gpu.empty((arena_size,), dtype=gpu.int8, device="cuda")
        native.arena(self.data.arena.as_cute(0), False, geometry_n * reserve, self.data.contact_pool, stream)
        native.arena(self.data.row_arena.as_cute(0), True, 0, self.data.row_pool, stream)
        native.intervals(
            self.data.rows.as_cute(0),
            self.data.contact_ends.as_cute(1),
            self.data.reserve.as_cute(0),
            self.local.contact_offsets.as_cute(1),
            reserve,
            int(capacity == nodes * nodes),
            stream,
        )
        coefficient_count = 6 * capacity + ((9 * (self.data.tasks + nodes * (nodes - soft)) + 1) & ~1)
        if coefficient_count > (1 << 29):
            raise ValueError("BSR coefficient addresses exceed the encoded reference range")
        self.data.coefficients = gpu.empty((coefficient_count,), sparse=sparse_arena)
        self.data.inverse = gpu.empty((n, self.data.body_dofs), device="cuda")
        self.data.bulk_diagonal = gpu.empty((1, n), device="cuda")
        self.data.rhs = gpu.empty((n,), device="cuda")
        self.data.factors = gpu.empty((32, nt), device="cuda")
        self.data.forces = gpu.empty((12, nt), device="cuda")
        self.data.capacity = capacity
        self.data.static_work = min(
            capacity,
            len(plan.columns)
            + body_parts**2 * self.data.bodies
            + 2 * body_parts**2 * len(world.model.joints),
        )
        self.data.support_bound = capacity
        if not world.model.contact.self_contact or not any(
            len(rows) for rows in world.model.collision_surfaces()
        ):
            self.data.support_bound = self.data.static_work
        assert self.integration.displacement is not None
        self.data.soft_result = self.integration.displacement.view(geometry_n, 3)

    def bind(self, indices_only=False, *, dynamic_pattern=True):
        cursor, vertex_degrees = self.cursor, self.vertex_degrees
        if cursor is None or vertex_degrees is None:
            raise ValueError("Assembly binding requires cursor and vertex degrees")
        self.indices_only = indices_only
        native = programs().assembly.bsr.runtime
        history = self.contact_history
        plane = self.plane
        assert history is not None and plane is not None
        self.call_retire = gpu.BoundLaunch(
            native.retire,
            self.data.contact_sources.as_cute(1),
            self.integration.status.as_cute(1),
            history.control.as_cute(1),
            history.order_rank.as_cute(1),
            history.previous.as_cute(1),
            history.seen.as_cute(1),
            history.free.as_cute(1),
            history.free_count.as_cute(0),
            history.ids.as_cute(2),
        )
        self.call_counts = gpu.BoundLaunch(
            native.counts,
            self.integration.integers.as_cute(1),
            self.integration.status.as_cute(1),
            self.data.contact_ends.as_cute(1),
            self.data.reserve.as_cute(0),
            self.data.arena.as_cute(0),
            history.control.as_cute(1),
            history.ids.as_cute(2),
            history.order_work.as_cute(1),
            plane.counts.as_cute(0),
            cursor.as_cute(1),
            vertex_degrees.as_cute(1),
            self.local.contact_offsets.as_cute(1),
        )
        # The index-only AOT variant always uses two parts and no support bits.
        body_parts = 2 if indices_only else self.data.body_dofs // 3
        bits = None if indices_only else self.data.bits.as_cute(1)
        self.call_reset = gpu.BoundLaunch(
            native.reset(indices_only, body_parts),
            history.control.as_cute(1),
            history.order_offsets.as_cute(1),
            self.data.contact_ends.as_cute(1),
            self.local.contact_offsets.as_cute(1),
            self.integration.integers.as_cute(1),
            cursor.as_cute(1),
            bits,
            None if indices_only else self.pattern.as_cute(1),
        )
        emit_args = (
            native.emit(indices_only, body_parts),
            self.integration.status.as_cute(1),
            self.integration.integers.as_cute(1),
            history.control.as_cute(1),
            history.rows.as_cute(1),
            history.ids.as_cute(2),
            history.order_rank.as_cute(1),
            self.data.reserve.as_cute(0),
            cursor.as_cute(1),
            self.local.births.as_cute(1),
            bits,
        )
        schedule = self.world.contact_schedule
        self.call_emit = gpu.by_contact_count(
            self.integration.status,
            lambda jobs: gpu.BoundLaunch(*emit_args, jobs),
            schedule.response_grid if schedule else 128,
            grid=self.world.contact_grid,
        )
        self.call_order = gpu.BoundLaunch(
            native.order(indices_only, body_parts),
            self.integration.status.as_cute(1),
            self.integration.integers.as_cute(1),
            history.control.as_cute(1),
            history.ids.as_cute(2),
            history.order_rank.as_cute(1),
            history.keys.as_cute(2),
            history.order_work.as_cute(1),
            history.order_offsets.as_cute(1),
            self.data.contact_ends.as_cute(1),
            self.data.reserve.as_cute(0),
            self.data.contact_sources.as_cute(1),
            cursor.as_cute(1),
            self.local.contact_offsets.as_cute(1),
            self.local.births.as_cute(1),
            None if indices_only else self.material.rows.as_cute(0),
            None if indices_only else self.material.columns.as_cute(0),
            bits,
            None if indices_only else self.data.degrees.as_cute(0),
        )
        self.refresh = (
            self.call_reset,
            self.call_counts,
            self.call_emit,
            self.call_order,
        )
        if not indices_only:
            self._bind_numeric(native, history, plane, cursor, bits, body_parts)
            self.dynamic_pattern = dynamic_pattern
            if not dynamic_pattern:
                # With no incidence updates, every solve has the same
                # columns and transpose references. Retain the per-outer
                # status check and active-list reset in call_prefix.
                self.call_prefix()
                self.call_columns()
                self.call_references()

    def _bind_numeric(self, native, history, plane, cursor, bits, body_parts):
        self.call_prefix = gpu.BoundLaunch(
            native.prefix(body_parts),
            self.data.rows.as_cute(0),
            self.data.degrees.as_cute(0),
            self.data.row_arena.as_cute(0),
            self.data.active.as_cute(0),
            self.data.bounds.as_cute(0),
            self.data.partition_prefix.as_cute(0),
            self.data.diagnostic.as_cute(1),
            self.integration.status.as_cute(1),
            self.integration.integers.as_cute(1),
            history.control.as_cute(1),
            self.data.row_pool,
        )
        self.call_columns = gpu.BoundLaunch(
            native.columns,
            self.data.rows.as_cute(0),
            self.data.metadata.as_cute(1),
            bits,
            self.data.diagnostic.as_cute(1),
            history.control.as_cute(1),
            self.integration.integers.as_cute(1),
            self.material.pairs.as_cute(1),
            self.pair_rows.as_cute(0),
            body_parts,
            self.data.tasks,
        )
        self.call_references = gpu.BoundLaunch(
            native.references,
            self.data.contact_ends.as_cute(1),
            self.data.metadata.as_cute(1),
            self.data.coefficients.as_cute(0),
            history.control.as_cute(1),
            history.numeric_counts.as_cute(1),
            self.data.contact_sources.as_cute(1),
            history.corner_masks.as_cute(1),
            self.data.reserve.as_cute(0),
            self.data.rows.as_cute(0),
            self.data.diagnostic.as_cute(1),
            self.integration.integers.as_cute(1),
            cursor.as_cute(1),
            self.local.births.as_cute(1),
            self.local.contact_offsets.as_cute(1),
        )
        if self.data.nt:
            self.call_factors = gpu.BoundLaunch(
                native.factors,
                self.data.factors.as_cute(1),
                self.data.forces.as_cute(1),
                self.local.plan.elements.as_cute(1),
                self.integration.aligned.as_cute(2),
                self.local.prior0.as_cute(2),
                self.local.prior1.as_cute(2),
                self.integration.integers.as_cute(1),
                self.integration.scalars.as_cute(1),
                self.local.plan.tri_count,
                self.tetrahedral,
            )
        if self.data.tasks:
            self.call_material = gpu.BoundLaunch(
                native.material(self.tetrahedral),
                self.data.diagnostic.as_cute(1),
                self.material.tiles.as_cute(1),
                self.data.factors.as_cute(1),
                self.data.contact_ends.as_cute(1),
                self.data.active.as_cute(0),
                self.data.coefficients.as_cute(0),
                self.data.inverse.as_cute(1),
                self.data.rhs.as_cute(0),
                self.data.forces.as_cute(1),
                self.material.contributions.as_cute(0),
                self.material.sources.as_cute(0),
                self.material.offsets.as_cute(0),
                self.material.incidence.as_cute(0),
                self.local.contact_offsets.as_cute(1),
                self.integration.integers.as_cute(1),
                self.integration.scalars.as_cute(1),
                self.integration.positions.as_cute(2),
                plane.table.as_cute(2),
                plane.active.as_cute(2),
                plane.state.as_cute(3),
                plane.depth.as_cute(2),
                plane.tangent_compliance.as_cute(3) if plane.tangent_compliance is not None else None,
                plane.compliance.as_cute(2) if plane.compliance is not None else None,
                self.local.plan.tri_count,
                self.initial_dt,
            )
        self.call_publish = gpu.BoundLaunch(
            native.publish,
            self.data.inverse.as_cute(1),
            self.data.diagnostic.as_cute(1),
            self.data.residual.as_cute(2),
            self.data.rhs.as_cute(0),
            self.integration.integers.as_cute(1),
            self.integration.scalars.as_cute(1),
            self.data.rows.as_cute(0),
            self.data.metadata.as_cute(1),
            self.data.coefficients.as_cute(0),
        )
        if self.data.bodies:
            self._body_kernel = native.body(self.data.body_dofs)
            self._body_calls: dict[bool, Callable[[], None]] = {}
        if self.data.soft:
            self._contact_kernel = native.contact(self.data.body_dofs)
            self.call_bulk = gpu.BoundLaunch(
                native.soft_bulk(self.tetrahedral),
                self.integration.integers.as_cute(1),
                self.integration.scalars.as_cute(1),
                self.material.offsets.as_cute(0),
                self.material.incidence.as_cute(0),
                self.data.factors.as_cute(1),
                self.data.diagnostic.as_cute(1),
                self.data.bulk_diagonal.as_cute(1),
                self.local.plan.tri_count,
            )

    def call_contact(self, analytic, initial_dt):
        data = self.data
        integration = self.integration
        history = self.contact_history
        contact_inputs = self.contact_inputs
        plane = self.plane
        rigid = self.body
        if contact_inputs is None:
            raise ValueError("Contact assembly requires contact inputs")
        assert history is not None
        assert plane is not None
        self._contact_kernel(
            data.diagnostic.as_cute(1),
            data.active.as_cute(0),
            data.inverse.as_cute(1),
            data.rows.as_cute(0),
            data.metadata.as_cute(1),
            data.coefficients.as_cute(0),
            data.forces.as_cute(1),
            data.reserve.as_cute(0),
            data.rhs.as_cute(0),
            integration.integers.as_cute(1),
            integration.scalars.as_cute(1),
            integration.positions.as_cute(2),
            history.numeric_counts.as_cute(1),
            history.data.as_cute(2),
            contact_inputs.as_cute(2),
            self.material.offsets.as_cute(0),
            self.material.incidence.as_cute(0),
            self.local.births.as_cute(1),
            rigid.basis.as_cute(3) if data.body_dofs == 12 else None,
            rigid.points.as_cute(2) if data.body_dofs == 12 else None,
            rigid.trial.as_cute(2) if data.body_dofs == 6 else None,
            plane.table.as_cute(2),
            plane.active.as_cute(2),
            plane.state.as_cute(3),
            plane.depth.as_cute(2),
            plane.tangent_compliance.as_cute(3) if plane.tangent_compliance is not None else None,
            plane.compliance.as_cute(2) if plane.compliance is not None else None,
            analytic,
            initial_dt,
            gpu.current_stream().native_handle,
        )

    def call_body(self, analytic):
        if analytic not in self._body_calls:
            self._body_calls[analytic] = gpu.BoundLaunch.from_arguments(
                self._body_kernel, lambda: self._body_arguments(analytic)
            )
        self._body_calls[analytic]()

    def _body_arguments(self, analytic):
        data = self.data
        integration = self.integration
        history = self.contact_history
        contact_inputs = self.contact_inputs
        rigid = self.body
        if contact_inputs is None:
            raise ValueError("Body assembly requires contact inputs")
        assert history is not None
        return (
            data.diagnostic.as_cute(1),
            data.inverse.as_cute(1),
            data.rows.as_cute(0),
            data.metadata.as_cute(1),
            data.coefficients.as_cute(0),
            data.contact_ends.as_cute(1),
            data.contact_sources.as_cute(1),
            data.rhs.as_cute(0),
            data.residual.as_cute(2),
            integration.integers.as_cute(1),
            integration.positions.as_cute(2),
            history.data.as_cute(2),
            history.ids.as_cute(2),
            history.weights.as_cute(2),
            contact_inputs.as_cute(2),
            self.local.contact_offsets.as_cute(1),
            rigid.mode.as_cute(0),
            rigid.ranges.as_cute(0),
            rigid.inverse.as_cute(3),
            rigid.mass_matrix.as_cute(2) if data.body_dofs == 6 else None,
            rigid.partial.as_cute(2) if data.body_dofs == 6 else None,
            rigid.basis.as_cute(3) if data.body_dofs == 12 else None,
            rigid.points.as_cute(2) if data.body_dofs == 12 else None,
            rigid.trial.as_cute(2) if data.body_dofs == 6 else None,
            rigid.diagonal.as_cute(5) if data.body_dofs == 12 else None,
            rigid.rhs.as_cute(2) if data.body_dofs == 12 else None,
            self.joints.offsets.as_cute(0),
            self.joints.entries.as_cute(0),
            self.joints.ids.as_cute(1),
            self.joints.partial.as_cute(2),
            self.joints.cross.as_cute(3),
            analytic,
        )

    def prepare_bulk(self):
        if self.data.nt:
            self.call_factors()
        if self.data.soft:
            self.call_bulk()

    def _references(self):
        self.call_columns()
        self.call_references()

    def _layout(self):
        self.call_prefix()
        if self.dynamic_pattern:
            self._references()

    def __call__(self, parallel_body=None, response_calls=()):
        if self.indices_only:
            return
        # Allocation reads degrees and contact count. The subsequent
        # reference pass needs the corner masks written by the response.
        if response_calls:
            def evaluate():
                for response in response_calls:
                    response()
            gpu.independent(self.call_prefix, evaluate)
        elif parallel_body is None:
            self.call_prefix()

        if parallel_body is None:
            pending = self._references if self.dynamic_pattern else None
        else:
            if not response_calls:
                gpu.independent(parallel_body.assemble_contact, self._layout)
            elif self.dynamic_pattern:
                gpu.independent(parallel_body.assemble_contact, self._references)
            else:
                parallel_body.assemble_contact()
            pending = parallel_body.reduce
        if pending is None:
            if self.data.tasks:
                self.call_material()
        elif self.data.tasks:
            gpu.independent(pending, self.call_material)
        else:
            pending()

        # Each kernel owns the upper triangle of its rows. The soft rows
        # include the cross terms. Publication must wait for both writers.
        if self.data.soft and self.data.bodies:
            gpu.independent(
                lambda: self.call_contact(self.analytic_collision, self.initial_dt),
                lambda: self.call_body(self.analytic_collision),
            )
        elif self.data.soft:
            self.call_contact(self.analytic_collision, self.initial_dt)
        elif self.data.bodies:
            self.call_body(self.analytic_collision)
        self.call_publish()
