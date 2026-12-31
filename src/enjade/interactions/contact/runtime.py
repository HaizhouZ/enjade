"""Runtime contact data and scheduling for native AOT kernels."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING
from weakref import proxy

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import contact_kernels
from enjade.core.fields.spec import Field
from enjade.core.geometry.contact import ContactModel
from enjade.core.layout.contact_data import ContactHistoryData, SearchData
from enjade.core.layout.mesh import arange, gather

if TYPE_CHECKING:
    from enjade.core.budget import RigidSchedule
    from enjade.core.capabilities import GlobalCCDSolve, SearchLayout
    from enjade.core.contracts import DATReport
    from enjade.core.data import AssemblyData, IntegrationData
    from enjade.core.layout.assembly_data import PlaneStateData
    from enjade.core.layout.rigid_data import RigidBodyStateData


from enjade.core.layout.bind import bind_fields


class ContactRecoveryAlgo:
    def __init__(
        self,
        contact: ContactAlgo,
        assembly: AssemblyData[gpu.Tensor],
        body: RigidBodyStateData[gpu.Tensor],
    ) -> None:
        self.body, self.assembly, self.inputs = body, assembly, contact.inputs
        state, history, plane = contact.integration, contact.history, contact.plane_data
        dofs = assembly.body_dofs if assembly.bodies else 0
        analytic = bool(dofs and contact.search_pages.world.model.analytic_collision)
        native = contact_kernels().recovery_ops.kernel
        if dofs not in (0, 6, 12):
            raise ValueError("Unsupported rigid degrees of freedom")

        def body_args():
            if not dofs:
                return None, None, None, None
            assert body.points is not None
            return (
                body.mode.as_cute(0),
                body.trial.as_cute(2),
                body.points.as_cute(2),
                body.basis.as_cute(3) if dofs == 12 else None,
            )

        def mesh_args():
            return (
                state.integers.as_cute(1),
                state.trial.as_cute(2),
                assembly.displacement.as_cute(2),
                state.status.as_cute(1),
                history.rows.as_cute(1),
                history.state.as_cute(2),
                history.data.as_cute(2),
                contact.inputs.as_cute(2),
                contact.predictor.as_cute(2),
                contact.area_weight.as_cute(1),
                *body_args(),
                recovery_jobs,
            )

        def plane_args():
            assert plane.compliance is not None and plane.tangent_compliance is not None
            assert not analytic or body.prior is not None
            return (
                state.integers.as_cute(1),
                state.trial.as_cute(2),
                assembly.displacement.as_cute(2),
                state.scalars.as_cute(1),
                plane.table.as_cute(2),
                plane.active.as_cute(2),
                plane.state.as_cute(3),
                plane.compliance.as_cute(2),
                plane.tangent_compliance.as_cute(3),
                plane.recovered.as_cute(3),
                contact.plane_vertices.as_cute(0),
                *body_args(),
                body.prior.as_cute(2) if analytic else None,
            )

        calls: list[Callable[[], None]] = []
        if contact.mesh_contacts:
            world = contact.search_pages.world
            limit = world.response_grid or max(8, 128 // state.status.shape[0])
            recovery_jobs = min((history.rows.shape[1] + 127) // 128, limit)
            calls.append(
                gpu.BoundLaunch.from_arguments(native.mesh(dofs, analytic), mesh_args)
            )
        self.mesh_calls = tuple(calls)
        if contact.plane_count:
            planes = native.planes(dofs, analytic, contact.search_pages.world.cloth_fb)
            calls.append(gpu.BoundLaunch.from_arguments(planes, plane_args))
        self.calls = tuple(calls)
        self.plane_calls = self.calls[len(self.mesh_calls) :]


from enjade.core.contracts import Interaction


class ContactAlgo(Interaction):
    @property
    def history(self) -> ContactHistoryData[gpu.Tensor]:
        return self._history

    channels = frozenset(("body", "fem", "rod", "mpm", "plane"))

    def bind_recovery(self, assembly: AssemblyData[gpu.Tensor]) -> ContactRecoveryAlgo:
        return ContactRecoveryAlgo(self, assembly, self.body)

    def bind_ccd(
        self, solve: GlobalCCDSolve, record_stats: bool
    ) -> tuple[Callable[[bool], None], Callable[[], DATReport]]:
        from enjade.interactions.contact.global_ccd import bind

        return bind(solve, self.search_pages.world.model, record_stats)

    integration: IntegrationData[gpu.Tensor]
    search_pages: SearchData[gpu.Tensor]
    body: RigidBodyStateData[gpu.Tensor]
    inputs: gpu.Tensor
    predictor: gpu.Tensor
    area_weight: gpu.Tensor
    plane_vertices: gpu.Tensor
    plane_count: int
    assembly_data: AssemblyData[gpu.Tensor]
    _history: ContactHistoryData[gpu.Tensor]
    plane_data: PlaneStateData[gpu.Tensor]
    mesh_contacts: bool
    area_enabled: bool
    finish: Callable[..., object]
    geometry_calls: list[tuple[Callable[..., object], ...]]
    publication_calls: list[tuple[Callable[..., object], ...]]
    area_call: Callable[..., object]
    compliance: gpu.Tensor
    tangent_compliance: gpu.Tensor
    response_calls: list[tuple[Callable[..., object], ...]]
    plane_calls: tuple[Callable[..., object], ...]

    def __init__(
        self,
        w: SearchLayout,
        integration: IntegrationData[gpu.Tensor],
        plane_data: PlaneStateData[gpu.Tensor],
        *,
        pdas: bool = False,
        cache_slack: float = 0.001,
    ) -> None:
        active = {field for domain in w.domains for field in domain.fields}
        if w.model.rod_sections is not None:
            active.add("rod")
        if w.model.bodies:
            active.add("body")
        if len(w.model.planes):
            active.add("plane")
        super().__init__(frozenset(active - {"fluid"}))
        self.integration = integration
        from enjade.core.layout.contact_data import SearchData

        self.search_pages = SearchData()
        data = self.search_pages
        # The schedule also retains SearchData, so its back-reference is weak.
        data.world = proxy(w)
        data.worlds = 1
        data.rest = w.rest.view(1, w.n, 3)
        data.trees = w.trees
        data.bounds = []
        data.slack, data.capacity = float(cache_slack), w.candidate_capacity
        self.mesh_contacts = w.has_mesh_contact_pairs()
        self.plane_data = plane_data
        self.plane_count = plane_data.table.shape[1]
        self.local_n, self.local_capacity = w.n, w.cap
        self.degrees = w.degrees.view(1, w.n + 1)
        self.cursor = w.cursor.view(1, w.n)
        if w.contact_history is None:
            w.contact_history = ContactHistoryData.allocate(
                w.cap,
                32 if w.model.analytic_collision else 16,
                vertices=w.n,
                outputs=24 if w.model.analytic_collision else 12,
            )
            w.contact_history.initialize()
        self._history = w.contact_history.batch_view()
        # SoA: three force components, four feature IDs, one validity plane.
        self.predictor = gpu.empty(
            (data.worlds, 8, w.cap) if pdas and self.mesh_contacts else (1, 1, 1)
        )
        self.predictor_flags = (
            self.predictor[:, 7, :] if self.predictor.shape[1] == 8 else None
        )
        self.plane_flags = (
            plane_data.state[:, :, 11, 0] if pdas and self.plane_count else None
        )
        self.inputs = w.scratch(
            "contact_inputs", (data.worlds, w.cap, 20), sparse=w.cap >= 1 << 18
        )
        self.compliance = gpu.zeros((self.search_pages.worlds, w.cap), device="cuda")
        self.tangent_compliance = gpu.zeros(
            (self.search_pages.worlds, w.cap, 2), device="cuda"
        )

    def bind(
        self, retire: Callable[[], object], *, rigid_schedule: RigidSchedule
    ) -> None:
        w, worlds = self.search_pages.world, self.search_pages.worlds
        operators = contact_kernels()

        analytic = w.model.analytic_collision
        geometry = w.model.contact_geometry
        sites = w.contact_sites
        self.plane_vertices = (
            sites.vertices if sites is not None else gpu.empty((0,), dtype=gpu.int32)
        )
        assembly = self.assembly_data
        dofs = assembly.body_dofs if w.model.bodies else 0
        disabled: set[str] = set()
        if not analytic:
            disabled.add("body.prior")
        if dofs != 12:
            disabled.update(("body.basis", "body.points"))
        if not dofs:
            disabled.add("body.trial")

        def bind(kernel: gpu.NativeKernel, *scalars: object) -> Callable[[], None]:
            return bind_fields(proxy(self), kernel, scalars, disabled=disabled)

        grid = w.contact_grid
        self.area_enabled = bool(w.header[Field.contact_area_enabled])
        if self.area_enabled:
            self.area_weight = w.contact_slot_area_weight.view(1, w.cap)
            self.area_jobs = max(1, min((w.cap + 127) // 128, (w.n + 127) // 128))

            self.area_call = bind_fields(
                proxy(self),
                contact_kernels().area_weights.kernel.contact_area,
                (self.area_jobs,),
                disabled=disabled,
            )
        else:
            self.area_weight = gpu.ones((1, 1))
        self.trial_pose = self.body.trial if w.model.bodies else self.body.anchor
        # Cached rigid and mesh worlds share the device budget. Grid-stride
        # loops still cover every row, including queues larger than the grid.
        limit = w.response_grid or max(1, 128 // worlds)
        history_jobs = max(1, min((w.cap + 127) // 128, limit))
        vertex_jobs = (w.n + 127) // 128
        if grid:
            # Four vertex contributions per contact. Clearing touches vertices.
            publish_jobs = birth_jobs = min((grid + 3) // 4, history_jobs)
            clear_jobs = min(grid, vertex_jobs)
        else:
            publish_jobs = history_jobs
            clear_jobs = birth_jobs = max(vertex_jobs, history_jobs)
        clear: Callable[[], None] | None = None
        if self.mesh_contacts:
            clear = bind_fields(
                proxy(self),
                contact_kernels().reset.kernel.clear_reset,
                (clear_jobs,),
                disabled=disabled,
            )

        self.finish = bind_fields(
            proxy(self),
            contact_kernels().reset.kernel.finish,
            (birth_jobs,),
            disabled=disabled,
        )
        if (
            self.plane_data.compliance is None
            or self.plane_data.tangent_compliance is None
        ):
            raise ValueError("Plane response requires compliance buffers")
        if assembly.is_mpm:
            mpm_grid = assembly.mpm_grid
            self.mpm_mapped, self.mpm_weights = mpm_grid.mapped, assembly.mpm_weights
            self.mpm_grid_ids, self.mpm_layout = mpm_grid.grid_ids, mpm_grid.layout
        response = operators.evaluation_ops.kernel
        calls: tuple[Callable[[], object], ...] = ()
        if ContactModel.PLANE in w.contact_models:
            calls += (
                bind(
                    (
                        response.evaluate_mpm_planes
                        if assembly.is_mpm
                        else response.evaluate_planes
                    )(dofs, analytic)
                ),
            )
        self.plane_calls = calls
        if self.mesh_contacts:

            def mesh(jobs: int) -> Callable[[], None]:
                return bind(
                    (
                        response.evaluate_mpm_mesh
                        if assembly.is_mpm
                        else response.evaluate_mesh
                    )(dofs, analytic),
                    jobs,
                )

            calls += (
                gpu.by_contact_count(self.integration.status, mesh, limit, grid=grid),
            )
        # Keep per-phase lookup for callers that replace the first response.
        self.response_calls = [calls, calls]
        if not self.mesh_contacts:
            self.geometry_calls = [(), ()]
            self.publication_calls = [(), ()]
            return

        if rigid_schedule.flat_pairs and not w.cloth_fb:
            self.geometry_calls = [
                (
                    bind(
                        operators.response_ops.kernel.round_history(
                            analytic, geometry[2]
                        ),
                        first,
                    ),
                    bind(
                        operators.response_ops.kernel.response_geometry(*geometry),
                        limit,
                        first,
                    ),
                )
                for first in (0, 1)
            ]
            self.publication_calls = [
                (bind(operators.publication_ops.kernel.round_publish(analytic), first),)
                for first in (0, 1)
            ]
            return
        assert clear is not None
        self.geometry_calls = [
            (
                clear,
                gpu.by_contact_count(
                    self.history.control,
                    lambda jobs, first=first: bind(
                        operators.response_ops.kernel.persistent_geometry(*geometry),
                        jobs,
                        first,
                    ),
                    history_jobs,
                    grid=grid,
                ),
                bind(
                    operators.response_ops.kernel.response_geometry(*geometry),
                    limit,
                    first,
                ),
            )
            for first in (0, 1)
        ]
        self.publication_calls = [
            (
                bind(
                    operators.publication_ops.kernel.response_publish_fused(
                        analytic, w.cloth_fb
                    ),
                    publish_jobs,
                    first,
                ),
                retire,
                bind(
                    operators.publication_ops.kernel.response_birth(
                        analytic, w.cloth_fb
                    ),
                    birth_jobs,
                    first,
                ),
            )
            for first in (0, 1)
        ]


class TreeBuildAlgo:
    """Build the tree and expose its bottom-up refit levels."""

    levels: list[gpu.Tensor]

    def __init__(self, rest: gpu.Tensor, primitives: gpu.Tensor) -> None:
        from enjade.core.prepare import order

        primitives = primitives.contiguous()
        leaves = len(primitives)
        if not leaves:
            self.Tree = gpu.tensor([[-1, -1, 1, -1]], dtype=gpu.int32)
            self.levels = [gpu.empty(0, dtype=gpu.int32)]
            return
        height = (leaves - 1).bit_length()
        nodes = 2 * leaves - 1
        self.Tree = gpu.empty((nodes, 4), dtype=gpu.int32)
        queue = gpu.full(((1 << height + 1) - 1, 3), -1, dtype=gpu.int32)
        centers = gpu.empty((leaves, 3))
        kernels = contact_kernels().bvh.kernel
        stream = gpu.current_stream().native_handle
        kernels.centers(rest.as_cute(), primitives.as_cute(), centers.as_cute(), stream)
        current = arange(leaves)
        keys = gpu.empty((leaves, 2), dtype=gpu.uint32)
        # Keep the binary preorder for splitting and escape indices. Only
        # the leaves and every third internal depth participate in BVH8 refit.
        shapes = [(-1, leaves)] + [
            (d, leaves - (1 << d) if d == height - 1 else 1 << d)
            for d in reversed(range(0, height, 3))
        ]
        size = sum(count for _, count in shapes)
        level_map = gpu.empty(size, dtype=gpu.int32)
        self.levels = []
        offsets: dict[int, int] = {}
        cursor = 0
        for level, count in shapes:
            self.levels.append(level_map[cursor : cursor + count])
            offsets[level] = cursor
            cursor += count
        for level in range(height + 1):
            local = leaves <= 128 * (1 << level)
            kernels.bvh_level(
                centers.as_cute(),
                current.as_cute(),
                queue.as_cute(),
                self.Tree.as_cute(),
                level_map.as_cute(),
                keys.as_cute(),
                level,
                int(local),
                offsets.get(level, -1),
                height - 1,
                stream,
            )
            if not local:
                current = gather(current, order(keys))


class QueryPlanAlgo:
    def __init__(
        self,
        data: SearchData[gpu.Tensor],
        index: int,
        *,
        integration: IntegrationData[gpu.Tensor],
    ) -> None:
        from enjade.core.prepare import order

        world = data.world
        kind, nodes, lengths = world.tree_specs[index]
        count = world.n if kind == 0 else len(world.model.collision_surfaces()[1])
        self.result = gpu.empty(
            (data.worlds, count + (8 if kind == 0 else 2), 2), dtype=gpu.int32
        )
        trees = data.trees[index][0].view(data.worlds, nodes, 4)
        leaves = data.trees[index][1][0].view(data.worlds, lengths[0])
        kernels = contact_kernels().bvh.kernel
        stream = gpu.current_stream().native_handle
        indices = gpu.empty(count, dtype=gpu.int32)
        for w in range(data.worlds):
            integers = integration.integers[w]
            if kind == 0 and count:
                rest = data.rest.view(data.worlds, world.n, 3)[w]
                rank = gpu.full(world.n, lengths[0], dtype=gpu.int32)
                extent = gpu.empty(4, dtype="float32")
                keys = gpu.empty((count, 4), dtype=gpu.uint32)
                kernels.leaf_ranks(
                    integers.as_cute(),
                    trees[w].as_cute(),
                    leaves[w].as_cute(),
                    rank.as_cute(),
                    stream,
                )
                kernels.query_extent(
                    integers.as_cute(), rest.as_cute(), extent.as_cute(), stream
                )
                kernels.query_keys(
                    integers.as_cute(),
                    rest.as_cute(),
                    rank.as_cute(),
                    extent.as_cute(),
                    keys.as_cute(),
                    lengths[0],
                    stream,
                )
                indices = order(keys)
            plan = kernels.query_plan_0 if kind == 0 else kernels.query_plan_1
            plan(
                integers.as_cute(),
                trees[w].as_cute(),
                leaves[w].as_cute(),
                indices.as_cute(),
                self.result[w].as_cute(),
                stream,
            )
