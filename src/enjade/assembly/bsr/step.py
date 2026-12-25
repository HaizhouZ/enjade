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
        self.data.tetrahedral = self.tetrahedral
        self.data.nt = len(local.plan.elements)
        self.material = plan = world.preparation.material_plan(local, world)
        self.data.tasks = len(plan.pairs)
        mpm = world.model.mpm
        mixed_fem = mpm is not None and mpm.fem_count > 0
        if body is None:
            from enjade.model.rigid_data import RigidBodyStateData

            self.body = RigidBodyStateData()
            self.body.trial = gpu.empty((1, 0, 7), dtype="float32", device="cuda")
            if mixed_fem:
                self.body.mode = gpu.zeros((0,), dtype="int32")
                self.body.mass_matrix = gpu.zeros((0, 10, 1), dtype="float32")
                self.body.inverse = gpu.zeros((0, 6, 6, 1), dtype="float32")
                self.body.ranges = gpu.zeros((1,), dtype="int32")
                self.body.partial = gpu.zeros((1, 0, 27), dtype="float32")
        else:
            self.body = body
        if joints is None:
            from enjade.model.joint_state import JointData

            rows = int(body is not None and self.data.body_dofs == 6)
            joints = JointData.empty_topology(self.data.bodies, rows, plan.rows)
            # The mixed numeric kernel has the same joint inputs even
            # when the FEM tail contains no rigid rows.
            if body is not None or mixed_fem:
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
        self.data.factors = gpu.empty((self.data.nt, 32), device="cuda")
        self.data.forces = gpu.empty((12, self.data.nt), device="cuda")
        if world.model.mpm is None:
            self.data.solution = self.data.displacement
            self._initialize_matrix(world, nodes)

    def _initialize_contacts(self, *, dense=False):
        """Contact incidence uses geometric vertices even with compact solve rows."""
        geometry_n, cap = self.local.n, self.local.cap
        self.data.contact_pool = 1 << ((8 * cap).bit_length() - 1)
        reserve = self.data.contact_pool // (2 * geometry_n) if geometry_n else 0
        reserve = 1 << (reserve.bit_length() - 1) if reserve >= 8 else 0
        self.data.contact_sources = gpu.empty((1, 8 * cap), dtype=gpu.int32, sparse=cap >= 1 << 18)
        self.data.reserve = gpu.empty((4 * geometry_n,), dtype=gpu.int32, device="cuda")
        self.data.contact_ends = gpu.empty((1, geometry_n), dtype=gpu.int32, device="cuda")
        self.data.arena = gpu.empty((2 * self.data.contact_pool // 8,), dtype=gpu.int8, device="cuda")
        native = programs().assembly.bsr.runtime
        stream = gpu.current_stream().native_handle
        native.arena(self.data.arena.as_cute(0), False, geometry_n * reserve, self.data.contact_pool, stream)
        native.intervals(
            self.data.rows.as_cute(0),
            self.data.contact_ends.as_cute(1),
            self.data.reserve.as_cute(0),
            self.local.contact_offsets.as_cute(1),
            reserve,
            int(dense),
            stream,
        )

    def _allocate_bsr(self, nodes, capacity, coefficients, *, sparse=False):
        if coefficients > (1 << 29):
            raise ValueError("BSR coefficient addresses exceed the encoded reference range")
        data = self.data
        data.capacity = capacity
        data.rows = gpu.empty(4 * nodes + 1, dtype=gpu.int32)
        data.metadata = gpu.empty((capacity, 2), dtype=gpu.int32, sparse=sparse)
        data.coefficients = gpu.empty(coefficients, sparse=sparse)
        data.inverse = gpu.empty((3 * nodes, data.body_dofs))
        data.rhs = gpu.empty(3 * nodes)
        # Compliance uses the geometric layout before any grid compaction.
        data.bulk_diagonal = gpu.empty((1, data.displacement.numel()))

    def _initialize_matrix(self, world, nodes):
        local = self.local
        soft, cap, geometry_n = self.data.soft, local.cap, local.n
        body_parts = self.data.body_dofs // 3
        plan = self.material
        # A mesh contact touches at most four corners. Each soft corner
        # contributes a single 3-vector, regardless of the rigid launch ABI.
        # Keep the full generalized bound for mixed and rigid scenes.
        contact_nodes = 4 * (body_parts if self.data.bodies else 1)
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
        # The arena reserves worst-case fill. Back only touched pages for
        # large matrices, without reducing the addressable row capacity.
        sparse_arena = capacity >= 1 << 20
        coefficient_count = 6 * capacity + ((9 * (self.data.tasks + nodes * (nodes - soft)) + 1) & ~1)
        self._allocate_bsr(nodes, capacity, coefficient_count, sparse=sparse_arena)
        self.data.active = gpu.empty((soft + 1,), dtype=gpu.int32, device="cuda")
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
        unit = min(8, self.data.row_pool)
        arena_size = 2 if capacity == nodes * nodes else 2 * self.data.row_pool // unit
        self.data.row_arena = gpu.empty((arena_size,), dtype=gpu.int8, device="cuda")
        native.arena(self.data.row_arena.as_cute(0), True, 0, self.data.row_pool, stream)
        # Dense row strides touch pages across the entire managed arena even
        # for a sparse pattern. Let prefix grow rows together from offset zero;
        # the full pool remains available for a tight repack on overflow.
        self._initialize_contacts(dense=capacity == nodes * nodes and not sparse_arena)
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
        self.call_emit = gpu.by_contact_count(
            self.integration.status,
            lambda jobs: gpu.BoundLaunch(*emit_args, jobs),
            self.world.response_grid or 128,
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
                # Compact assembly consumes element-major factors for shells too.
                self.tetrahedral or self.data.is_mpm,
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
                *self._plane_arguments(plane),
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

    @staticmethod
    def _plane_arguments(plane):
        return (
            plane.table.as_cute(2),
            plane.active.as_cute(2),
            plane.state.as_cute(3),
            plane.depth.as_cute(2),
            plane.tangent_compliance.as_cute(3) if plane.tangent_compliance is not None else None,
            plane.compliance.as_cute(2) if plane.compliance is not None else None,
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
            *self._plane_arguments(plane),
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

    def _body_inputs(self):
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
        )

    def _joint_inputs(self):
        return (
            self.joints.offsets.as_cute(0),
            self.joints.entries.as_cute(0),
            self.joints.ids.as_cute(1),
            self.joints.partial.as_cute(2),
            self.joints.cross.as_cute(3),
        )

    def _body_arguments(self, analytic):
        rigid = self.body
        data = self.data
        return (
            *self._body_inputs(),
            rigid.basis.as_cute(3) if data.body_dofs == 12 else None,
            rigid.points.as_cute(2) if data.body_dofs == 12 else None,
            rigid.trial.as_cute(2) if data.body_dofs == 6 else None,
            rigid.diagonal.as_cute(5) if data.body_dofs == 12 else None,
            rigid.rhs.as_cute(2) if data.body_dofs == 12 else None,
            *self._joint_inputs(),
            analytic,
        )

    def prepare_bulk(self):
        if self.data.nt:
            self.call_factors()
        if self.data.soft:
            self.call_bulk()
