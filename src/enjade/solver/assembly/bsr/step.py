"""Runtime assembly data and scheduling."""

from __future__ import annotations

from collections.abc import Callable, Sequence, Sized
from typing import TYPE_CHECKING, Protocol, TypedDict
from weakref import proxy

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import solver_kernels
from enjade.core.data import AssemblyData
from enjade.core.layout.plan import material_ranges

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    from cutlass import cute
    from numpy.typing import DTypeLike

    from enjade.core.budget import MeshBudget
    from enjade.core.capabilities import (
        SectionEmbedding,
        SectionParticles,
        SectionSettings,
    )
    from enjade.core.data import IntegrationData, MPMGridData
    from enjade.core.geometry.contact import ContactModel
    from enjade.core.layout.assembly_data import PlaneStateData
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.contact_data import ContactHistoryData
    from enjade.core.layout.joint_data import JointData
    from enjade.core.layout.plan import CompactMaterialData, MaterialConnectivityData
    from enjade.core.layout.rigid_data import RigidBodyStateData
    from enjade.solver.assembly.local_step import CompactLocalData

    class MPMSettingsView(SectionSettings, Protocol):
        @property
        def boundary(self) -> int: ...
        @property
        def gravity(self) -> tuple[float, float, float]: ...
        @property
        def nodes(self) -> int: ...
        @property
        def spacing(self) -> float: ...
        @property
        def dt(self) -> float: ...

    class MPMEmbeddingView(SectionEmbedding, Protocol):
        @property
        def ids(self) -> gpu.Tensor: ...
        @property
        def weights(self) -> gpu.Tensor: ...

    class MPMBulkView(Protocol):
        def bind(
            self, budget: MeshBudget, *, prepare: bool
        ) -> tuple[gpu.BoundLaunch, ...]: ...

    class SectionView(Protocol):
        @property
        def span(self) -> slice: ...
        @property
        def rod(self) -> bool: ...
        @property
        def strain(self) -> gpu.Tensor: ...
        @property
        def arclength(self) -> npt.NDArray[np.float64]: ...
        @property
        def contact_width(self) -> float: ...
        @property
        def wave_speed(self) -> float: ...
        def bind(
            self,
            m: SectionParticles,
            g: MPMGridData[gpu.Tensor],
            d: AssemblyData[gpu.Tensor],
            budget: MeshBudget,
            scratch: ScratchAllocator,
            positions: gpu.Tensor,
            cells: gpu.Tensor,
            tangent: gpu.Tensor,
        ) -> tuple[
            gpu.BoundLaunch,
            tuple[Callable[[], gpu.Tensor | None], ...],
            gpu.BoundLaunch,
            gpu.BoundLaunch,
        ]: ...

    class AssemblyParticles(SectionParticles, Protocol):
        @property
        def sections(self) -> tuple[SectionView, ...]: ...
        @property
        def field_count(self) -> int: ...
        @property
        def material_hardening(self) -> float: ...
        @property
        def implicit_boundary(self) -> bool: ...

        @property
        def centers(self) -> gpu.Tensor: ...
        @property
        def parameters(self) -> gpu.Tensor: ...
        @property
        def grid_v(self) -> gpu.Tensor: ...
        @property
        def offsets(self) -> gpu.Tensor: ...
        @property
        def initial_x(self) -> gpu.Tensor: ...
        @property
        def surface_initial(self) -> gpu.Tensor: ...
        @property
        def coefficients(self) -> gpu.Tensor | None: ...
        @property
        def occupied_bins(self) -> int: ...
        @property
        def nodes(self) -> int: ...
        @property
        def fem_offset(self) -> int: ...
        @property
        def fem_count(self) -> int | cute.SymInt: ...
        @property
        def surface(self) -> int: ...
        @property
        def split_grid(self) -> bool: ...
        @property
        def settings(self) -> MPMSettingsView: ...
        @property
        def embedding_state(self) -> MPMEmbeddingView: ...
        @property
        def grid_ids(self) -> gpu.Tensor: ...
        @property
        def grid_map(self) -> gpu.Tensor: ...
        @property
        def status(self) -> gpu.Tensor: ...
        @property
        def bulk(self) -> MPMBulkView | None: ...

    class AssemblyGeometryData(Protocol):
        @property
        def tet_indices(self) -> Sized: ...

    class AssemblyContact(Protocol):
        @property
        def self_contact(self) -> bool: ...

    class AssemblyModel(Protocol):
        @property
        def mpm(self) -> AssemblyParticles | None: ...
        @property
        def soft_vertex_count(self) -> int: ...
        @property
        def planes(self) -> Sized: ...
        @property
        def bodies(self) -> Sequence[object]: ...
        @property
        def data(self) -> AssemblyGeometryData: ...
        @property
        def analytic_collision(self) -> bool: ...
        @property
        def joints(self) -> Sized: ...
        @property
        def contact(self) -> AssemblyContact: ...
        def collision_surfaces(self) -> tuple[Sized, Sized]: ...
        def material_slice(self, material: str) -> slice: ...

    class AssemblyPreparation(Protocol):
        def material_plan(
            self,
            local: CompactLocalData[
                gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]
            ],
            world: AssemblyWorld,
        ) -> MaterialConnectivityData[gpu.Tensor]: ...

    class AssemblyWorld(Protocol):
        @property
        def input_key(self) -> int | None: ...
        @property
        def material_revision(self) -> int: ...
        @property
        def model(self) -> AssemblyModel: ...
        @property
        def mesh_budget(self) -> MeshBudget | None: ...
        @property
        def contact_grid(self) -> int | None: ...
        @property
        def response_grid(self) -> int | None: ...
        @property
        def initial_dt(self) -> float: ...
        @property
        def position_data(self) -> gpu.Tensor: ...
        @property
        def displacement(self) -> gpu.Tensor: ...
        @property
        def preparation(self) -> AssemblyPreparation: ...
        def scratch(
            self,
            name: str,
            shape: gpu.Shape,
            dtype: DTypeLike = gpu.float32,
            *,
            sparse: bool = False,
            preserve: bool = False,
        ) -> gpu.Tensor: ...

    class GridGeometryData(AssemblyGeometryData, Protocol):
        @property
        def collision_thickness(self) -> npt.NDArray[np.generic] | gpu.Tensor: ...

    class GridContactSettings(AssemblyContact, Protocol):
        @property
        def capacity(self) -> int: ...
        @property
        def dat_gamma(self) -> float: ...

    class GridModel(AssemblyModel, Protocol):
        @property
        def data(self) -> GridGeometryData: ...
        @property
        def bodies(self) -> Sequence[BodyModel]: ...
        @property
        def contact(self) -> GridContactSettings: ...
        def collision_triangles(self) -> npt.NDArray[np.generic] | gpu.Tensor: ...

    class GridWorld(AssemblyWorld, Protocol):
        @property
        def model(self) -> GridModel: ...
        @property
        def contact_models(self) -> frozenset[ContactModel]: ...
        @property
        def integers(self) -> gpu.Tensor: ...
        @property
        def scalars(self) -> gpu.Tensor: ...
        @property
        def settings(self) -> gpu.Tensor: ...
        @property
        def velocity(self) -> gpu.Tensor: ...
        @property
        def target(self) -> gpu.Tensor: ...
        @property
        def force(self) -> gpu.Tensor: ...

    class ScratchAllocator(Protocol):
        def __call__(
            self,
            name: str,
            shape: gpu.Shape,
            dtype: DTypeLike = gpu.float32,
            *,
            sparse: bool = False,
            preserve: bool = False,
        ) -> gpu.Tensor: ...

    class AssemblyOptions(TypedDict, total=False):
        contact_history: ContactHistoryData[gpu.Tensor] | None
        contact_inputs: gpu.Tensor | None
        local: (
            CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
            | None
        )
        plane: PlaneStateData[gpu.Tensor] | None
        cursor: gpu.Tensor | None
        degrees: gpu.Tensor | None
        body: RigidBodyStateData[gpu.Tensor] | None
        joints: JointData[gpu.Tensor] | None
        body_dofs: int


class AssemblyAlgo:
    data: AssemblyData[gpu.Tensor]
    body: RigidBodyStateData[gpu.Tensor]
    material: MaterialConnectivityData[gpu.Tensor]
    joints: JointData[gpu.Tensor]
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
    call_references: Callable[..., None]
    call_factors: Callable[..., None]
    call_bulk: Callable[..., None]
    call_material: Callable[..., None]
    call_publish: Callable[..., None]
    refresh: tuple[Callable[..., None], ...]
    budget: MeshBudget | None
    contact_grid: int | None
    dynamic_pattern: bool = True
    initial_bounds: gpu.Tensor | None = None

    def __init__(
        self,
        integration: IntegrationData[gpu.Tensor],
        *,
        contact_history: ContactHistoryData[gpu.Tensor] | None = None,
        contact_inputs: gpu.Tensor | None = None,
        local: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
        | None = None,
        plane: PlaneStateData[gpu.Tensor] | None = None,
        cursor: gpu.Tensor | None = None,
        degrees: gpu.Tensor | None = None,
        world: AssemblyWorld | None = None,
        body: RigidBodyStateData[gpu.Tensor] | None = None,
        joints: JointData[gpu.Tensor] | None = None,
        body_dofs: int = 6,
    ) -> None:
        if world is None or local is None:
            raise ValueError("world and local are required")
        self.budget = world.mesh_budget
        self.contact_grid = world.contact_grid
        self.response_grid = world.response_grid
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
        mixed_grid = mpm is not None and (
            mpm.fem_count != 0 or (mpm.split_grid and bool(len(world.model.planes)))
        )
        if body is None:
            from enjade.core.layout.rigid_data import RigidBodyStateData

            self.body = RigidBodyStateData()
            self.body.trial = gpu.empty((1, 0, 7), dtype="float32", device="cuda")
            if mixed_grid:
                self.body.mode = gpu.zeros((0,), dtype="int32")
                self.body.mass_matrix = gpu.zeros((0, 10, 1), dtype="float32")
                self.body.inverse = gpu.zeros((0, 6, 6, 1), dtype="float32")
                self.body.ranges = gpu.zeros((1,), dtype="int32")
                self.body.partial = gpu.zeros((1, 0, 27), dtype="float32")
        else:
            self.body = body
        if joints is None:
            from enjade.core.layout.joint_data import JointData

            rows = int(body is not None and self.data.body_dofs == 6)
            joints = JointData.empty_topology(
                self.data.bodies, rows, plan.rows.view(-1)
            )
            # The mixed numeric kernel has the same joint inputs even
            # when the FEM tail contains no rigid rows.
            if body is not None or mixed_grid:
                joints.cross = gpu.zeros(
                    (1, rows, self.data.body_dofs, self.data.body_dofs)
                )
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
        self.data.residual = world.scratch(
            "assembly_residual", (nodes, 3, 1), preserve=True
        ).zero_()
        self.data.displacement = world.scratch(
            "assembly_displacement", (nodes, 3, 1), preserve=True
        ).zero_()
        self.data.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32, device="cuda")
        self.data.factors = world.scratch("material_factors", (self.data.nt, 32))
        self.data.forces = world.scratch("material_forces", (12, self.data.nt))
        if world.model.mpm is None:
            self.data.solution = self.data.displacement
            self._initialize_matrix(world, nodes)

    def _initialize_contacts(
        self, scratch: ScratchAllocator, *, dense: bool = False
    ) -> None:
        """Contact incidence uses geometric vertices even with compact solve rows."""
        geometry_n, cap = self.local.n, self.local.cap
        self.data.contact_pool = 1 << ((8 * cap).bit_length() - 1)
        reserve = self.data.contact_pool // (2 * geometry_n) if geometry_n else 0
        reserve = 1 << (reserve.bit_length() - 1) if reserve >= 8 else 0
        self.data.contact_sources = scratch(
            "contact_sources", (1, 8 * cap), gpu.int32, sparse=cap >= 1 << 18
        )
        self.data.reserve = scratch(
            "contact_reserve", (4 * geometry_n,), gpu.int32, preserve=True
        )
        self.data.contact_ends = scratch(
            "contact_ends", (1, geometry_n), gpu.int32, preserve=True
        )
        # Reset segments use whole words even for a one-contact pool.
        size = 2 * self.data.contact_pool // 8
        arena = scratch("contact_arena", (max(4, size),), gpu.int8, preserve=True)
        self.data.arena = arena[:size]
        stream = gpu.current_stream().native_handle
        solver_kernels().assembly.bsr.initialization.kernel.assembly_bsr_runtime_arena(
            self.data.arena.as_cute(0),
            False,
            geometry_n * reserve,
            self.data.contact_pool,
            stream,
        )
        self.initial_arena = arena, arena.clone()
        self.initial_reserve, self.dense_rows = reserve, dense
        solver_kernels().assembly.bsr.initialization.kernel.assembly_bsr_runtime_intervals(
            self.data.rows.as_cute(0),
            self.data.contact_ends.as_cute(1),
            self.data.reserve.as_cute(0),
            self.local.contact_offsets.as_cute(1),
            reserve,
            int(dense),
            stream,
        )

    def _allocate_bsr(
        self,
        scratch: ScratchAllocator,
        nodes: int,
        capacity: int,
        coefficients: int,
        *,
        sparse: bool = False,
    ) -> None:
        if coefficients > (1 << 29):
            raise ValueError(
                "BSR coefficient addresses exceed the encoded reference range"
            )
        data = self.data
        data.capacity = capacity
        data.rows = scratch("matrix_rows", (4 * nodes + 1,), gpu.int32, preserve=True)
        # Metadata and coefficients are filled by the solve, never by a
        # speculative rebind. Keep sparse tails demand-paged during rollback.
        data.metadata = scratch(
            "matrix_metadata", (capacity, 2), gpu.int32, sparse=sparse
        )
        data.coefficients = scratch("coefficients", (coefficients,), sparse=sparse)
        data.inverse = scratch("inverse", (3 * nodes, data.body_dofs))
        data.rhs = scratch("rhs", (3 * nodes,))
        # Compliance uses the geometric layout before any grid compaction.
        data.bulk_diagonal = scratch("bulk_diagonal", (1, data.displacement.numel()))

    def _initialize_matrix(self, world: AssemblyWorld, nodes: int) -> None:
        local = self.local
        soft, cap, geometry_n = self.data.soft, local.cap, local.n
        body_parts = self.data.body_dofs // 3
        plan = self.material
        # Four soft corners give at most 4x4 soft blocks. Mixed blocks
        # also fit the two off-diagonal rectangles, regardless of how many
        # times a rigid endpoint appears in the contact queue.
        rigid = nodes - soft
        links = min((4 * body_parts) ** 2 * cap, 16 * cap + 2 * soft * rigid)
        capacity = min(nodes * nodes, len(plan.columns) + links + rigid**2)
        if capacity < nodes * nodes:
            required = (
                plan.static_capacity
                + 2 * links
                + rigid * (1 << (max(8, rigid) - 1).bit_length())
            )
            capacity = min(nodes * nodes, 1 << (required - 1).bit_length())
        words = (nodes + 31) // 32
        # For rows with 2-32 warp tiles, append one occupancy mask.
        scratch = world.scratch
        self.data.bits = scratch(
            "matrix_bits",
            (nodes, words + int(32 < words <= 1024)),
            gpu.uint32,
            preserve=True,
        )
        self.data.degrees = scratch(
            "matrix_degrees", (nodes,), gpu.int32, preserve=True
        )
        # The arena reserves worst-case fill. Back only touched pages for
        # large matrices, without reducing the addressable row capacity.
        sparse_arena = capacity >= 1 << 20
        coefficient_count = 6 * capacity + (
            (9 * (self.data.tasks + nodes * (nodes - soft)) + 1) & ~1
        )
        self._allocate_bsr(
            scratch, nodes, capacity, coefficient_count, sparse=sparse_arena
        )
        self.data.active = scratch("matrix_active", (soft + 1,), gpu.int32)
        stream = gpu.current_stream().native_handle
        bits = self.data.bits.as_cute(1)

        def support():
            stream = gpu.current_stream().native_handle
            solver_kernels().assembly.bsr.support.kernel.assembly_bsr_runtime_support_bits(
                body_parts
            )(
                bits,
                material_ranges(plan.rows),
                plan.columns.as_cute(0),
                self.joints.offsets.as_cute(0),
                self.joints.entries.as_cute(0),
                self.joints.ids.as_cute(1),
                stream,
            )
            solver_kernels().assembly.bsr.support.kernel.assembly_bsr_runtime_support_degrees(
                bits, self.data.degrees.as_cute(0), stream
            )

        support()
        self.pattern = self.data.bits[soft:].clone()
        self.data.row_pool = (
            capacity if capacity == nodes * nodes else 1 << (capacity.bit_length() - 1)
        )
        unit = min(8, self.data.row_pool)
        arena_size = 2 if capacity == nodes * nodes else 2 * self.data.row_pool // unit
        self.data.row_arena = scratch(
            "matrix_arena", (arena_size,), gpu.int8, preserve=True
        )
        solver_kernels().assembly.bsr.initialization.kernel.assembly_bsr_runtime_arena(
            self.data.row_arena.as_cute(0), True, 0, self.data.row_pool, stream
        )
        # Dense row strides touch pages across the entire managed arena even
        # for a sparse pattern. Let prefix grow rows together from offset zero;
        # the full pool remains available for a tight repack on overflow.
        self._initialize_contacts(
            scratch, dense=capacity == nodes * nodes and not sparse_arena
        )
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

    def bind(self, indices_only: bool = False, *, dynamic_pattern: bool = True) -> None:
        cursor, vertex_degrees = self.cursor, self.vertex_degrees
        if cursor is None or vertex_degrees is None:
            raise ValueError("Assembly binding requires cursor and vertex degrees")
        native = solver_kernels().assembly.bsr.numeric.kernel
        history = self.contact_history
        plane = self.plane
        assert history is not None and plane is not None
        self.call_retire = gpu.BoundLaunch(
            solver_kernels().assembly.bsr.retirement.kernel.assembly_bsr_runtime_retire,
            self.data.contact_sources.as_cute(1),
            history.control.as_cute(1),
            history.order_rank.as_cute(1),
            history.previous.as_cute(1),
            history.seen.as_cute(1),
            history.free.as_cute(1),
            history.ids.as_cute(2),
            self.integration.status.as_cute(1),
            history.free_count.as_cute(0),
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
            solver_kernels().assembly.bsr.initialization.kernel.assembly_bsr_runtime_reset(
                indices_only
            ),
            history.control.as_cute(1),
            history.order_offsets.as_cute(1),
            self.data.contact_ends.as_cute(1),
            self.local.contact_offsets.as_cute(1),
            self.integration.integers.as_cute(1),
            cursor.as_cute(1),
            None if indices_only else bits,
            None if indices_only else self.pattern.as_cute(1),
        )
        emit_args = (
            solver_kernels().assembly.bsr.contact_emit.kernel.assembly_bsr_runtime_emit(
                indices_only, body_parts
            ),
            self.integration.status.as_cute(1),
            self.integration.integers.as_cute(1),
            history.control.as_cute(1),
            history.rows.as_cute(1),
            history.ids.as_cute(2),
            history.order_rank.as_cute(1),
            self.data.reserve.as_cute(0),
            cursor.as_cute(1),
            self.local.births.as_cute(1),
            None if indices_only else bits,
        )
        dispatch_emit = gpu.by_contact_count(
            self.integration.status,
            lambda jobs: gpu.BoundLaunch(*emit_args, jobs),
            self.response_grid or 128,
            grid=self.contact_grid,
        )

        def emit() -> None:
            dispatch_emit()

        self.call_emit = emit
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
            None if indices_only else material_ranges(self.material.rows),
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
        self.bind_factors()
        if not indices_only:
            self._bind_numeric(history, cursor, bits, body_parts)
            self.dynamic_pattern = dynamic_pattern
            if dynamic_pattern and self.data.bounds.numel() > 2:
                # Rebalancing changes the order of PCG reductions across blocks.
                self.initial_bounds = self.data.bounds.clone()
            if not dynamic_pattern:
                # With no incidence updates, every solve has the same
                # columns and transpose references. Retain the per-outer
                # status check and active-list reset in call_prefix.
                self.call_prefix()
                self.call_columns()
                self.call_references()

    def _bind_numeric(
        self,
        history: ContactHistoryData[gpu.Tensor],
        cursor: gpu.Tensor,
        bits: cute.Tensor | None,
        body_parts: int,
    ) -> None:
        native = solver_kernels().assembly.bsr.numeric.kernel
        self.call_prefix = gpu.BoundLaunch(
            native.prefix(body_parts),
            self.data.rows.as_cute(0),
            self.data.degrees.as_cute(0),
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
            solver_kernels().assembly.bsr.columns.kernel.assembly_bsr_runtime_columns,
            self.data.rows.as_cute(0),
            self.data.metadata.as_cute(1),
            bits,
            self.data.diagnostic.as_cute(1),
            history.control.as_cute(1),
            self.integration.integers.as_cute(1),
            self.material.pairs.as_cute(1),
            material_ranges(self.material.pair_rows),
            body_parts,
            self.data.tasks,
        )
        self.call_references = gpu.BoundLaunch(
            solver_kernels().assembly.bsr.columns.kernel.assembly_bsr_runtime_references,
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
        self.bind_material()

    def bind_factors(self) -> None:
        if self.data.nt:
            self.call_factors = gpu.BoundLaunch(
                solver_kernels().assembly.element_material.kernel.assembly_bsr_runtime_factors(
                    self.material.reinforced
                ),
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

    def bind_material(self) -> None:
        native = solver_kernels().assembly.bsr.numeric.kernel
        plane = self.plane
        assert plane is not None
        if self.data.tasks:
            self.call_material = gpu.BoundLaunch(
                native.material(self.tetrahedral, self.material.reinforced),
                self.data.diagnostic.as_cute(1),
                self.material.tiles.as_cute(1),
                self.data.contact_ends.as_cute(1),
                self.data.active.as_cute(0),
                self.data.coefficients.as_cute(0),
                self.data.inverse.as_cute(1),
                self.data.rhs.as_cute(0),
                self.data.forces.as_cute(1),
                material_ranges(self.material.contributions),
                self.material.sources.as_cute(0),
                material_ranges(self.material.offsets),
                self.material.incidence.as_cute(0),
                self.local.contact_offsets.as_cute(1),
                self.integration.integers.as_cute(1),
                self.integration.scalars.as_cute(1),
                self.integration.positions.as_cute(2),
                *self._plane_arguments(plane),
                self.data.factors.as_cute(1),
                self.local.plan.tri_count,
                self.initial_dt,
            )
        if self.data.soft:
            self.call_bulk = gpu.BoundLaunch(
                native.soft_bulk(self.tetrahedral, self.material.reinforced),
                self.integration.integers.as_cute(1),
                self.integration.scalars.as_cute(1),
                material_ranges(self.material.offsets),
                self.material.incidence.as_cute(0),
                self.data.diagnostic.as_cute(1),
                self.data.bulk_diagonal.as_cute(1),
                self.data.factors.as_cute(1),
                self.local.plan.tri_count,
            )

    @staticmethod
    def _plane_arguments(
        plane: PlaneStateData[gpu.Tensor],
    ) -> tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor]:
        assert plane.tangent_compliance is not None and plane.compliance is not None
        return (
            plane.table.as_cute(2),
            plane.active.as_cute(2),
            plane.state.as_cute(3),
            plane.tangent_compliance.as_cute(3),
            plane.compliance.as_cute(2),
        )

    def call_contact(self, analytic: bool, initial_dt: float) -> None:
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
            material_ranges(self.material.offsets),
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

    def call_body(self, analytic: bool) -> None:
        if analytic not in self._body_calls:
            owner = proxy(self)
            self._body_calls[analytic] = gpu.BoundLaunch.from_arguments(
                self._body_kernel, lambda: owner._body_arguments(analytic)
            )
        self._body_calls[analytic]()

    def _body_inputs(self, *, contacts: bool = True) -> tuple[cute.Tensor | None, ...]:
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
            *(
                (data.contact_ends.as_cute(1), data.contact_sources.as_cute(1))
                if contacts
                else ()
            ),
            data.rhs.as_cute(0),
            data.residual.as_cute(2),
            *(
                (
                    integration.integers.as_cute(1),
                    integration.positions.as_cute(2),
                    history.data.as_cute(2),
                    history.ids.as_cute(2),
                    history.weights.as_cute(2),
                    contact_inputs.as_cute(2),
                    self.local.contact_offsets.as_cute(1),
                )
                if contacts
                else ()
            ),
            rigid.mode.as_cute(0),
            rigid.ranges.as_cute(0),
            rigid.inverse.as_cute(3),
            rigid.mass_matrix.as_cute(2) if data.body_dofs == 6 else None,
            rigid.partial.as_cute(2) if data.body_dofs == 6 else None,
        )

    def _joint_inputs(self) -> tuple[cute.Tensor, ...]:
        return (
            self.joints.offsets.as_cute(0),
            self.joints.entries.as_cute(0),
            self.joints.ids.as_cute(1),
            self.joints.partial.as_cute(2),
            self.joints.cross.as_cute(3),
        )

    def _body_arguments(self, analytic: bool) -> tuple[object, ...]:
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

    def prepare_bulk(self) -> None:
        if self.data.nt:
            self.call_factors()
        if self.data.soft:
            self.call_bulk()
