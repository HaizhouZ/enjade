"""Runtime assembly data and scheduling."""
from __future__ import annotations

from typing import TYPE_CHECKING

from collections.abc import Callable

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.solver.data import AssemblyData


if TYPE_CHECKING:
    from vertex_lab.assembly.data import PlaneStateData
    from vertex_lab.assembly.local_step import CompactLocalData
    from vertex_lab.assembly.plan import MaterialConnectivityData
    from vertex_lab.contact.data import ContactHistoryData
    from vertex_lab.model.joint_state import JointData
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.solver.data import IntegrationData


class AssemblyAlgo:
    data: AssemblyData
    body: RigidBodyStateData
    material: MaterialConnectivityData
    joints: JointData
    integration: IntegrationData
    contact_history: ContactHistoryData
    contact_inputs: gpu.Tensor
    local: CompactLocalData
    plane: PlaneStateData
    cursor: gpu.Tensor
    vertex_degrees: gpu.Tensor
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
    call_destinations: Callable[..., None]
    call_references: Callable[..., None]
    call_factors: Callable[..., None]
    call_bulk: Callable[..., None]
    call_material: Callable[..., None]
    call_contact: Callable[..., None]
    call_body: Callable[..., None]
    call_publish: Callable[..., None]
    refresh: tuple[Callable[..., None], ...]
    indices_only: bool
    numeric_enabled: bool
    tasks_enabled: bool
    factors_enabled: bool
    contact_enabled: bool
    body_enabled: bool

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
        self.data = AssemblyData()
        self.data.normal_form = int(world.header[Field.contact_normal_form])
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
            from vertex_lab.model.rigid_data import RigidBodyStateData

            self.body = RigidBodyStateData.__new__(RigidBodyStateData)
            self.body.trial = gpu.empty((1, 0, 7), dtype="float32", device="cuda")
        else:
            self.body = body
        if joints is None:
            from vertex_lab.model.joint_state import JointData

            rows = int(body is not None and self.data.body_dofs == 6)
            joints = JointData.empty_topology(self.data.bodies, rows, plan.rows)
            if body is not None:
                joints.cross = gpu.zeros((1, rows, self.data.body_dofs, self.data.body_dofs))
                joints.partial = gpu.zeros(
                    (1, rows, self.data.body_dofs * (self.data.body_dofs + 3) // 2)
                )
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
            self._initialize_matrix(world)

    def _initialize_matrix(self, world):
        local = self.local
        soft, nt, cap, geometry_n = self.data.soft, self.data.nt, local.cap, local.n
        body_parts = self.data.body_dofs // 3
        nodes = soft + body_parts * self.data.bodies
        n = nodes * 3
        if nodes == 0:
            raise ValueError("PCGAlgo requires at least one solver node")
        plan = self.material
        self.data.contact_pool = 1 << ((8 * cap).bit_length() - 1)
        reserve = self.data.contact_pool // (2 * geometry_n) if geometry_n else 0
        reserve = 1 << (reserve.bit_length() - 1) if reserve >= 8 else 0
        # An all-to-all bound is finite and covers every legal current contact.
        # The tighter contact bound counts up to eight generalized corner nodes.
        capacity = min(
            nodes * nodes,
            len(plan.columns)
            + (4 * body_parts) ** 2 * cap
            + (body_parts * self.data.bodies) ** 2,
        )
        if capacity < nodes * nodes:
            static = plan.static_capacity
            required = (
                static
                + 2 * (4 * body_parts) ** 2 * cap
                + body_parts
                * self.data.bodies
                * (1 << (max(8, body_parts * self.data.bodies) - 1).bit_length())
            )
            capacity = min(nodes * nodes, 1 << (required - 1).bit_length())
        words = (nodes + 31) // 32
        self.data.bits = gpu.empty((nodes, words), dtype=gpu.uint32, device="cuda")
        self.data.degrees = gpu.empty((nodes,), dtype=gpu.int32, device="cuda")
        self.data.rows = gpu.empty((4 * nodes + 1,), dtype=gpu.int32, device="cuda")
        self.data.metadata = gpu.empty((capacity, 2), dtype=gpu.int32, device="cuda")
        self.data.destinations = gpu.empty((self.data.tasks, 6), dtype=gpu.int32, device="cuda")
        self.data.active = gpu.empty((soft + 1,), dtype=gpu.int32, device="cuda")
        self.data.contact_sources = gpu.empty((1, 8 * cap), dtype=gpu.int32, device="cuda")
        self.data.reserve = gpu.empty((4 * geometry_n,), dtype=gpu.int32, device="cuda")
        self.data.contact_ends = gpu.empty((1, geometry_n), dtype=gpu.int32, device="cuda")
        support = programs().assembly.bsr.runtime
        support.bind_kernel_support_bits(self, body_parts)()
        support.bind_kernel_support_degrees(self, body_parts)()
        self.data.row_pool = (
            capacity if capacity == nodes * nodes else 1 << (capacity.bit_length() - 1)
        )
        self.data.arena = gpu.empty(
            (2 * self.data.contact_pool // 8,), dtype=gpu.int8, device="cuda"
        )
        unit = min(8, self.data.row_pool)
        arena_size = 2 if capacity == nodes * nodes else 2 * self.data.row_pool // unit
        self.data.row_arena = gpu.empty((arena_size,), dtype=gpu.int8, device="cuda")
        preparation = programs().assembly.bsr.runtime
        preparation.bind_kernel_arena(self, False)(geometry_n * reserve)
        preparation.bind_kernel_arena(self, True)(0)
        preparation.bind_kernel_intervals(self)(reserve, int(capacity == nodes * nodes))
        coefficient_count = 6 * capacity + (
            (9 * (self.data.tasks + nodes * (nodes - soft)) + 1) & ~1
        )
        if coefficient_count > (1 << 29):
            raise ValueError(
                "BSR coefficient addresses exceed the encoded reference range"
            )
        self.data.coefficients = gpu.empty((coefficient_count,), device="cuda")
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
        self.data.soft_result = self.integration.displacement.view(geometry_n, 3)

    def bind(self, indices_only=False):
        self.indices_only = indices_only
        self.numeric_enabled = not indices_only
        self.tasks_enabled = self.numeric_enabled and bool(self.data.tasks)
        self.factors_enabled = self.numeric_enabled and bool(self.data.nt)
        self.contact_enabled = self.numeric_enabled and bool(self.data.soft)
        self.body_enabled = self.numeric_enabled and bool(self.data.bodies)
        programs().assembly.bsr.runtime.bind_assemblyalgo(
            self,
            indices_only,
            6 if indices_only else self.data.body_dofs,
            self.tetrahedral,
            self.analytic_collision,
        )
        self.refresh = (
            self.call_reset,
            self.call_counts,
            self.call_emit,
            self.call_order,
        )
        if self.data.normal_form and self.data.soft:
            self.call_bulk = programs().assembly.bsr.runtime.bind_kernel_soft_bulk(self, self.tetrahedral)

    def prepare_bulk(self):
        if self.data.nt:
            self.call_factors()
        if self.data.soft:
            self.call_bulk()

    def __call__(self):
        if self.indices_only:
            return
        self.call_prefix()
        self.call_columns()
        if self.data.tasks:
            self.call_destinations()
        self.call_references()
        if self.data.nt and not self.data.normal_form:
            self.call_factors()
        if self.data.tasks:
            self.call_material()
        if self.data.soft:
            self.call_contact()
        if self.data.bodies:
            self.call_body()
        self.call_publish()
