"""Runtime scheduling and storage for DAT."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache, partial
import cuda.bindings.driver as cuda
from typing import TYPE_CHECKING

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.data import ContactCandidatesData, DATIterationData, DATRefinementData

if TYPE_CHECKING:
    from vertex_lab.assembly.data import PlaneStateData
    from vertex_lab.contact.data import ContactHistoryData, SearchData
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.solver.data import AssemblyData, IntegrationData


class DATRefinementAlgo(DATRefinementData[gpu.Tensor]):
    predict: int = 0
    integration: IntegrationData[gpu.Tensor]
    search_data: SearchData[gpu.Tensor]
    body: RigidBodyStateData
    plane_data: PlaneStateData[gpu.Tensor]
    plane_count: int
    local_n: int
    local_capacity: int
    assembly_data: AssemblyData[gpu.Tensor]
    history: ContactHistoryData[gpu.Tensor]
    def __init__(self, contact, passes=2, *, joint=False, point_dat=False):
        self.integration = contact.integration
        batch_worlds, world = (contact.search_pages.worlds, contact.search_pages.world)
        if world.model.bodies:
            self.body = contact.body
        else:
            from vertex_lab.model.rigid_data import RigidBodyStateData

            self.body = RigidBodyStateData()
            self.body.anchor = gpu.empty((batch_worlds, 1, 7))
            self.body.motion = gpu.empty((batch_worlds, 1, 6))
            self.body.factor = gpu.ones((batch_worlds, 1))
            self.body.curve = gpu.zeros((batch_worlds, 1, 5))
            contact.body = self.body
        self.search_data = contact.search_pages
        if not self.search_data.capacity:
            from vertex_lab.model.scene import contact_capacity

            if world.contact_dofs is None:
                world.contact_dofs = world.model.contact_dofs
            self.search_data.capacity = contact_capacity(world.contact_dofs, 32768, 32)
        if not world.model.bodies:
            self.search_data.coverage = gpu.zeros((batch_worlds, world.n, 5) if point_dat else (1, 1, 1))
        else:
            curve = self.body.curve
            if curve is None:
                raise ValueError("Body contact search requires curve state")
            self.search_data.coverage = gpu.zeros_like(curve) if joint else curve
        search: SearchPagesAlgo | None = None
        if contact.mesh_contacts and self.search_data.trees:
            search = SearchPagesAlgo(
                data=self.search_data,
                integration=self.integration,
                history=contact.history,
                body=self.body, point_dat=point_dat,
            )
        else:
            self.search_data.Queue = gpu.empty(
                (batch_worlds, self.search_data.capacity, 2), dtype="int32"
            )
            self.search_data.Sizes = gpu.zeros((batch_worlds, 2), dtype="int32")
        self.candidates = ContactCandidatesData.allocate(
            batch_worlds, self.integration.integers, self.search_data.capacity
        )
        self.iteration = DATIterationData()
        self.iteration.Previous = gpu.zeros(
            (batch_worlds, world.n + len(world.model.bodies))
        )
        self.iteration.Next = gpu.ones_like(self.iteration.Previous)
        self.iteration.Caps = gpu.ones_like(self.iteration.Previous)
        self.jobs = min(
            (self.search_data.capacity + 127) // 128, max(8, 128 // batch_worlds)
        )
        kernels = programs().contact.dat_refine
        analytic = world.model.analytic_collision
        self.plane_data = contact.plane_data
        self.plane_count = contact.plane_count
        threads = 1 << (max(32, self.iteration.Next.shape[1]) - 1).bit_length()
        can_prepare = (
            threads
            <= gpu.device_properties(self.iteration.Next.device).max_threads_per_block
        )
        if can_prepare:
            self.initializers = (
                gpu.BoundLaunch(kernels.prepare(analytic),
                    self.body.anchor.as_cute(2),
                    self.body.curve.as_cute(2),
                    self.body.factor.as_cute(1),
                    self.body.motion.as_cute(2),
                    self.candidates.ActiveCount.as_cute(0),
                    self.candidates.I.as_cute(1),
                    self.integration.displacement.as_cute(2),
                    self.integration.factors.as_cute(1),
                    self.integration.integers.as_cute(1),
                    self.integration.scalars.as_cute(1),
                    self.integration.status.as_cute(1),
                    self.iteration.Caps.as_cute(1),
                    self.iteration.Next.as_cute(1),
                    self.iteration.Previous.as_cute(1),
                    self.plane_data.table.as_cute(2),
                    self.search_data.Sizes.as_cute(1),
                    threads, not contact.mesh_contacts, self.plane_count, len(world.model.bodies)),
            )
        else:
            self.initializers = (gpu.BoundLaunch(kernels.initialize_dat,
                self.candidates.ActiveCount.as_cute(0),
                self.integration.integers.as_cute(1),
                self.integration.status.as_cute(1),
                self.iteration.Caps.as_cute(1),
                self.iteration.Next.as_cute(1),
                self.iteration.Previous.as_cute(1),
                self.search_data.Sizes.as_cute(1)),)
            if contact.plane_count:
                self.initializers += (gpu.BoundLaunch(kernels.planes(analytic),
                    self.body.anchor.as_cute(2),
                    self.body.curve.as_cute(2),
                    self.body.motion.as_cute(2),
                    self.candidates.I.as_cute(1),
                    self.integration.displacement.as_cute(2),
                    self.integration.factors.as_cute(1),
                    self.integration.scalars.as_cute(1),
                    self.iteration.Caps.as_cute(1),
                    self.iteration.Next.as_cute(1),
                    self.plane_data.table.as_cute(2), self.plane_count, len(world.model.bodies)),)
        self.scalar_initializers = self.initializers
        if point_dat and search is not None:
            self.initializers += (gpu.BoundLaunch(programs().contact.point_dat.coverage,
                self.integration.displacement.as_cute(2), self.search_data.coverage.as_cute(2),
                world.model.soft_vertex_count),)
        self.search_builder = search
        if search is not None:
            self.search = search.bind(self)
        else:
            self.search = {False: (), True: ()}
        self._refinement_inputs: tuple[gpu.Tensor | int, ...] = ()
        self._refinement_calls: tuple[gpu.BoundLaunch, ...] = ()
        self.refinement_rounds = 0
        self.propagation = ()
        candidates, integration = self.candidates, self.integration
        body, iteration = self.body, self.iteration
        capacity = self.search_data.capacity

        header = gpu.BoundLaunch.from_arguments(kernels.header, lambda: (
            candidates.I.as_cute(1), integration.status.as_cute(1), capacity,
        ))
        publish = gpu.BoundLaunch.from_arguments(kernels.publish, lambda: (
            body.factor.as_cute(1), candidates.I.as_cute(1),
            integration.factors.as_cute(1), iteration.Next.as_cute(1),
        ))

        if contact.mesh_contacts and not joint:
            if passes > 1:
                self.allocate_refinement_storage(gpu.empty)
                self.refinement_rounds = passes - 1
                self.propagation = (publish,)
            else:
                self.propagation = (header, publish)
        elif contact.mesh_contacts:
            self.search = {reset: (*calls, header) for reset, calls in self.search.items()}
        elif not can_prepare:
            self.search = {reset: (header, publish) for reset in (False, True)}
        self.empty_refresh = None
        if not contact.mesh_contacts:
            self.local_n, self.local_capacity = (
                contact.local_n,
                contact.local_capacity,
            )
            self.assembly_data = contact.assembly_data
            self.history = contact.history
            self.empty_refresh = gpu.BoundLaunch(kernels.empty_refresh,
                self.assembly_data.contact_ends.as_cute(1),
                self.history.control.as_cute(1),
                self.integration.integers.as_cute(1),
                self.integration.status.as_cute(1),
                self.plane_data.counts.as_cute(0), self.local_n, self.local_capacity)

    def bind_point_motion(self, model):
        state, candidates = self.integration, self.candidates
        worlds, capacity, _ = candidates.Geometry.shape
        ns = model.soft_vertex_count
        heads = gpu.empty((worlds, ns), dtype="int32", device=state.displacement.device)
        links = gpu.empty((worlds, capacity, 4), dtype="int32", device=state.displacement.device)
        return (gpu.BoundLaunch(programs().contact.point_dat.project,
            candidates.I.as_cute(1), candidates.Geometry.as_cute(2), self.plane_data.table.as_cute(2),
            heads.as_cute(1), links.as_cute(2), state.displacement[:, :ns, :].as_cute(2),
            state.factors.as_cute(1), self.iteration.Caps.as_cute(1), state.status.as_cute(1),
            8e-7 * model.units_per_meter),)

    def _refine(self):
        candidates, state, iteration = self.candidates, self.integration, self.iteration
        inputs = (
            self.Counts, self.Cursor, self.Dirty, self.Offsets, self.Kind, self.Owners,
            self.Values, self.Entries, self.Bounds, candidates.Active, candidates.ActiveCount,
            candidates.Coefficients, candidates.I, state.status, state.factors, state.scalars,
            iteration.Next, iteration.Previous, iteration.Caps, self.jobs, self.refinement_rounds,
        )
        if inputs != self._refinement_inputs:
            self._refinement_calls = self._bind_refinement()
            self._refinement_inputs = inputs
        for call in self._refinement_calls:
            call()

    def _bind_refinement(self):
        kernels = programs().contact.dat_refine
        initialize = gpu.BoundLaunch(kernels.initialize_refinement,
            self.Counts.as_cute(1), self.Cursor.as_cute(1), self.Dirty.as_cute(1),
            self.Offsets.as_cute(1), self.candidates.Active.as_cute(1),
            self.candidates.I.as_cute(1), self.integration.status.as_cute(1),
            self.iteration.Next.as_cute(1))
        index = gpu.BoundLaunch(kernels.index,
            self.Counts.as_cute(1), self.Kind.as_cute(1), self.Owners.as_cute(2),
            self.Values.as_cute(2), self.candidates.Active.as_cute(1),
            self.candidates.ActiveCount.as_cute(0), self.candidates.Coefficients.as_cute(2),
            self.candidates.I.as_cute(1), self.integration.factors.as_cute(1),
            self.iteration.Next.as_cute(1), self.jobs)
        prefix = gpu.BoundLaunch(kernels.prefix,
            self.Counts.as_cute(1), self.Offsets.as_cute(1), self.iteration.Next.as_cute(1))
        bounds_args = (
            self.Bounds.as_cute(2), self.Cursor.as_cute(1), self.Dirty.as_cute(1),
            self.Entries.as_cute(1), self.Kind.as_cute(1), self.Offsets.as_cute(1),
            self.Owners.as_cute(2), self.Values.as_cute(2), self.candidates.ActiveCount.as_cute(0),
            self.candidates.I.as_cute(1), self.integration.scalars.as_cute(1),
            self.iteration.Next.as_cute(1), self.iteration.Previous.as_cute(1),
        )
        gather = gpu.BoundLaunch(kernels.gather,
            self.Bounds.as_cute(2), self.Counts.as_cute(1), self.Dirty.as_cute(1),
            self.Entries.as_cute(1), self.Offsets.as_cute(1), self.iteration.Caps.as_cute(1),
            self.iteration.Next.as_cute(1), self.iteration.Previous.as_cute(1))
        first = gpu.BoundLaunch(kernels.bounds, *bounds_args, True, self.jobs)
        calls = (initialize, index, prefix, first, gather)
        if self.refinement_rounds > 1:
            repeat = gpu.BoundLaunch(kernels.bounds, *bounds_args, False, self.jobs)
            calls += (repeat, gather) * (self.refinement_rounds - 1)
        return calls

    def advance(self, reset):
        for stage in self.initializers:
            stage()
        for stage in self.search[reset]:
            stage()
        if self.refinement_rounds:
            self._refine()
        for stage in self.propagation:
            stage()

class SearchPagesAlgo:
    predict: int = 0
    call_group_commit: Callable[[int, int], object]
    call_group_prefix_tiles: Callable[[], object]
    call_group_prefix_offsets: Callable[[int, int], object]
    call_group_scatter: Callable[[int, int], object]
    call_group_filter: Callable[[int, int, int], object]
    pages: SearchData[gpu.Tensor]
    integration: IntegrationData[gpu.Tensor]
    body: RigidBodyStateData
    history: ContactHistoryData[gpu.Tensor]
    curved: bool
    jobs: int
    calls: dict[bool, tuple[Callable, ...]]
    def __init__(self, *, data, integration, history, body, point_dat=False):
        self.pages = data
        self.integration = integration
        self.body = body
        self.history = history
        w, worlds = (data.world, data.worlds)
        self.curved = bool(w.model.bodies) or point_dat
        self.pages.search_delta = gpu.zeros(
            (worlds, w.n, 10 if w.model.analytic_collision else 4 if self.curved else 3)
        )
        self.pages.search_motion = gpu.zeros((worlds, w.n))
        self.pages.cache_motion = gpu.zeros_like(self.pages.search_motion)
        data.trees = [
            (nodes.view(worlds * nn, 4), gpu.empty((worlds * nn, 2, 3)), refits, None)
            for (_, nn, _), (nodes, _, refits, _) in zip(w.tree_specs, data.trees)
        ]
        triangles, edges = w.model.collision_surfaces()
        self.pages.triangles = len(triangles)
        groups = max(1, self.pages.triangles + len(edges))
        capacity = self.pages.capacity
        pages = (capacity + 15) // 16 + groups
        self.pages.allocate_pages(gpu.empty, worlds, capacity, groups, pages)
        self.pages.Heads.fill_(-1)
        self.pages.Lengths.fill_(0)
        self.pages.Mask.fill_(0)
        self.pages.Changed.fill_(0)
        self.pages.DependencyMask.fill_(0)
        self.pages.State.fill_(0)
        self.pages.Sizes.fill_(0)
        self.pages.anchor = gpu.zeros((worlds, w.n, 3))
        self.pages.saved_settings = gpu.zeros((worlds, 14))
        self.pages.control = gpu.zeros((worlds, 6), dtype=gpu.int32)
        self.pages.guard_partial = gpu.empty(
            (worlds, (w.n + 255) // 256, 2), dtype=gpu.int32
        )
        self.pages.vertex_dirty = gpu.zeros((worlds, w.n), dtype=gpu.int32)
        self.pages.node_dirty = gpu.zeros(
            (worlds, sum((spec[1] for spec in w.tree_specs))), dtype=gpu.int32
        )
        self.pages.query_rows = (
            gpu.empty((worlds, self.pages.capacity, 2), dtype=gpu.int32)
            if data.trees
            else self.pages.Queue
        )
        self.pages.query_sizes = (
            gpu.zeros((worlds,), dtype=gpu.int32) if data.trees else self.pages.Sizes
        )

    def bind_trees(self, tree_kernels=None):
        data = self.pages
        w = data.world
        tree_calls = {force: [] for force in (False, True)}
        node_offset = 0
        for index, (_, nodes, _) in enumerate(w.tree_specs):
            tree = SearchTreeAlgo(
                self.pages,
                index,
                node_offset,
                integration=self.integration,
                tree_data=data.trees[index],
                world=w,
                query_plan=data.query_plans[index],
                wide_tree=data.wide_trees[index],
                curved=self.curved, tree_kernels=tree_kernels,
            )
            for force in (False, True):
                tree_calls[force].extend(tree.calls[force])
            tree.calls = {}
            node_offset += nodes
        return tree_calls

    def _bind_group_commit(self, tile, jobs, triangles):
        return gpu.BoundLaunch.from_arguments(programs().contact.dat_search.group_commit(tile), lambda: (
            self.integration.integers.as_cute(1),
            self.integration.status.as_cute(1),
            self.pages.Canonical.as_cute(2),
            self.pages.Changed.as_cute(1),
            self.pages.Counts.as_cute(1),
            self.pages.DependencyMask.as_cute(1),
            self.pages.Free.as_cute(1),
            self.pages.Heads.as_cute(1),
            self.pages.Lengths.as_cute(1),
            self.pages.Mask.as_cute(2),
            self.pages.Pages.as_cute(2),
            self.pages.Queue.as_cute(2),
            self.pages.Raw.as_cute(2),
            self.pages.State.as_cute(1),
            self.pages.control.as_cute(1),
            self.pages.node_dirty.as_cute(1),
            self.pages.vertex_dirty.as_cute(1),
            jobs, triangles,
        ))

    def _native_group_prefix_tiles(self, tile):
        self._bind_group_prefix_tiles(tile)()

    def _bind_group_prefix_tiles(self, tile):
        return gpu.BoundLaunch.from_arguments(programs().contact.dat_search.group_prefix_tiles(tile), lambda: (
            self.integration.status.as_cute(1),
            self.pages.Canonical.as_cute(2),
            self.pages.Changed.as_cute(1),
            self.pages.Counts.as_cute(1),
            self.pages.Free.as_cute(1),
            self.pages.Heads.as_cute(1),
            self.pages.Lengths.as_cute(1),
            self.pages.Mask.as_cute(2),
            self.pages.Pages.as_cute(2),
            self.pages.Queue.as_cute(2),
            self.pages.Raw.as_cute(2),
            self.pages.State.as_cute(1),
            self.pages.control.as_cute(1),
        ))

    def _native_group_prefix_offsets(self, tile, capacity, triangles):
        self._bind_group_prefix_offsets(tile, capacity, triangles)()

    def _bind_group_prefix_offsets(self, tile, capacity, triangles):
        return gpu.BoundLaunch.from_arguments(programs().contact.dat_search.group_prefix_offsets(tile), lambda: (
            self.integration.integers.as_cute(1),
            self.integration.positions.as_cute(2),
            self.integration.status.as_cute(1),
            self.pages.Changed.as_cute(1),
            self.pages.Counts.as_cute(1),
            self.pages.Free.as_cute(1),
            self.pages.Heads.as_cute(1),
            self.pages.Lengths.as_cute(1),
            self.pages.Mask.as_cute(2),
            self.pages.Pages.as_cute(2),
            self.pages.State.as_cute(1),
            self.pages.control.as_cute(1),
            capacity, triangles,
        ))

    def _native_group_scatter(self, tile, jobs, triangles):
        self._bind_group_scatter(tile, jobs, triangles)()

    def _bind_group_scatter(self, tile, jobs, triangles):
        return gpu.BoundLaunch.from_arguments(programs().contact.dat_search.group_scatter(tile), lambda: (
            self.integration.integers.as_cute(1),
            self.integration.positions.as_cute(2),
            self.pages.Canonical.as_cute(2),
            self.pages.Heads.as_cute(1),
            self.pages.Mask.as_cute(2),
            self.pages.Pages.as_cute(2),
            self.pages.Queue.as_cute(2),
            self.pages.Raw.as_cute(2),
            self.pages.Sizes.as_cute(1),
            self.pages.control.as_cute(1),
            jobs, triangles,
        ))

    def _bind_group_filter(self, tile, analytic, jobs, triangles, predict):
        return gpu.BoundLaunch.from_arguments(programs().contact.dat_search.group_filter(tile, analytic), lambda: (
            self.integration.integers.as_cute(1),
            self.integration.positions.as_cute(2),
            self.integration.settings.as_cute(1),
            self.pages.Canonical.as_cute(2),
            self.pages.Pages.as_cute(2),
            self.pages.Queue.as_cute(2),
            self.pages.Raw.as_cute(2),
            self.pages.Sizes.as_cute(1),
            self.pages.State.as_cute(1),
            self.pages.control.as_cute(1),
            self.pages.search_motion.as_cute(1),
            jobs, triangles, predict,
        ))

    def bind(self, detection, *, tree_kernels=None):
        """Complete search with fused candidate detection and first acceptance."""
        w, worlds = (self.pages.world, self.pages.worlds)
        body, candidates = detection.body, detection.candidates
        integration, iteration = detection.integration, detection.iteration
        search_data = detection.search_data
        jobs = max(
            (w.n + 127) // 128,
            min((self.pages.capacity + 127) // 128, max(1, 128 // worlds)),
            1,
        )
        self.jobs = jobs
        guard = SearchCoverageAlgo(
            self.pages,
            integration=self.integration,
            history=self.history,
            body=self.body,
        )
        commit = self._bind_group_commit(128, jobs, int(self.pages.triangles))
        finish = (
            self._bind_group_prefix_tiles(256),
            self._bind_group_prefix_offsets(256, int(self.pages.capacity), int(self.pages.triangles)),
            self._bind_group_scatter(128, jobs, int(self.pages.triangles)),
            self._bind_group_filter(128, w.model.analytic_collision, jobs, int(self.pages.triangles), self.predict),
        )
        predict = detection.predict

        def scan_arguments():
            return (
                body.anchor.as_cute(2),
                body.curve.as_cute(2),
                body.motion.as_cute(2),
                candidates.Active.as_cute(1),
                candidates.ActiveCount.as_cute(0),
                candidates.Coefficients.as_cute(2),
                candidates.Geometry.as_cute(2),
                candidates.I.as_cute(1),
                integration.displacement.as_cute(2),
                integration.factors.as_cute(1),
                integration.keys.as_cute(2),
                integration.positions.as_cute(2),
                integration.scalars.as_cute(1),
                integration.settings.as_cute(1),
                integration.status.as_cute(1),
                iteration.Next.as_cute(1),
                iteration.Previous.as_cute(1),
                search_data.Queue.as_cute(2),
                search_data.Sizes.as_cute(1),
                search_data.search_motion.as_cute(1),
                predict,
            )

        narrow_phase = tuple(
            gpu.BoundLaunch.from_arguments(
                programs().contact.dat_refine.scan_geometry(kind, w.model.analytic_collision),
                scan_arguments,
            )
            for kind in (0, 1)
        )
        tree_calls = self.bind_trees(tree_kernels)
        calls = {}
        self.broad_phase = {}
        for force in (False, True):
            guard.force = int(force)
            self.broad_phase[force] = (
                guard._bind_dat_guard_tiles(256, self.curved, w.model.analytic_collision, float(self.pages.slack), guard.force, guard.dynamic_radius),
                guard._bind_coverage_publish(guard.force, guard.prepared),
                commit,
                *tree_calls[force],
                *finish,
            )
            calls[force] = self.broad_phase[force] + narrow_phase
        return calls


class SearchCoverageAlgo:
    call_coverage_publish: Callable[[int, int], object]
    call_dat_guard_tiles: Callable[[float, int, int], object]
    data: SearchData[gpu.Tensor]
    integration: IntegrationData[gpu.Tensor]
    history: ContactHistoryData[gpu.Tensor] | None
    body: RigidBodyStateData | None
    force: int
    dynamic_radius: int
    prepared: int
    def __init__(self, data, *, integration, history=None, body=None):
        self.data = data
        self.integration = integration
        self.history = history
        self.body = body
        self.force = 0
        self.dynamic_radius = 1
        self.prepared = 0


    def _native_coverage_publish(self, force, prepared):
        self._bind_coverage_publish(force, prepared)()

    def _bind_coverage_publish(self, force, prepared):
        def arguments():
            assert self.history is not None
            return (
                self.data.Counts.as_cute(1),
                self.data.DependencyMask.as_cute(1),
                self.data.control.as_cute(1),
                self.data.guard_partial.as_cute(2),
                self.data.saved_settings.as_cute(1),
                self.data.vertex_dirty.as_cute(1),
                self.history.control.as_cute(1),
                self.integration.integers.as_cute(1),
                self.integration.settings.as_cute(1),
                self.integration.status.as_cute(1),
                force, prepared,
            )

        return gpu.BoundLaunch.from_arguments(programs().contact.dat_search.coverage_publish, arguments)

    def _native_dat_guard_tiles(self, tile, curved, analytic, slack, force, dynamic_radius):
        self._bind_dat_guard_tiles(tile, curved, analytic, slack, force, dynamic_radius)()

    def _bind_dat_guard_tiles(self, tile, curved, analytic, slack, force, dynamic_radius):
        def arguments():
            assert self.body is not None
            return (
                self.body.anchor.as_cute(2),
                self.body.motion.as_cute(2),
                self.data.anchor.as_cute(2),
                self.data.cache_motion.as_cute(1),
                self.data.control.as_cute(1),
                self.data.coverage.as_cute(2),
                self.data.guard_partial.as_cute(2),
                self.data.saved_settings.as_cute(1),
                self.data.search_delta.as_cute(2),
                self.data.search_motion.as_cute(1),
                self.data.vertex_dirty.as_cute(1),
                self.integration.displacement.as_cute(2),
                self.integration.integers.as_cute(1),
                self.integration.positions.as_cute(2),
                self.integration.scalars.as_cute(1),
                self.integration.settings.as_cute(1),
                slack, force, dynamic_radius,
            )

        return gpu.BoundLaunch.from_arguments(programs().contact.dat_search.dat_guard_tiles(tile, curved, analytic), arguments)


class SearchTreeAlgo:
    predict: int = 0
    data: SearchData[gpu.Tensor]
    integration: IntegrationData[gpu.Tensor]
    Tree: gpu.Tensor
    Parents: gpu.Tensor
    Bounds: gpu.Tensor
    Dop: gpu.Tensor
    QueryPlan: gpu.Tensor
    Wide: gpu.Tensor
    Leaf: gpu.Tensor
    node_offset: int
    jobs: int
    calls: dict[bool, tuple[Callable, ...]]
    def __init__(
        self,
        data,
        index,
        node_offset,
        *,
        integration,
        tree_data,
        world,
        query_plan,
        wide_tree,
        curved,
        tree_kernels=None,
    ):
        self.kernels = programs().contact.dat_search if tree_kernels is None else tree_kernels
        self.data = data
        self.integration = integration
        w, worlds = (world, integration.positions.shape[0])
        kind, nodes, lengths = w.tree_specs[index]
        tree, bounds, refits, _ = tree_data
        tree_view = tree.view(worlds, nodes, 4)
        bounds_view = bounds.view(worlds, nodes, 2, 3)
        leaf = refits[0][1].view(worlds, lengths[0])
        parent = gpu.full(tree_view.shape[:2], -1, dtype=gpu.int32)
        self.Tree = tree_view
        self.Parents = parent
        self._native_parents()
        bounds[:, 0].fill_(float("inf"))
        bounds[:, 1].fill_(-float("inf"))
        dop = gpu.empty((worlds, lengths[0], 6, 2))
        small = (1 << (nodes - 1).bit_length()) * 28 <= gpu.device_properties(
            integration.positions.device
        ).shared_memory_per_block
        levels = None
        level_ranges = None
        if small:
            levels = gpu.cat(
                [ids.reshape(worlds, -1) for _, ids in refits], dim=1
            ).contiguous()
            level_ranges = gpu.tensor(
                [(count, sum(lengths[:level])) for level, count in enumerate(lengths)],
                dtype=gpu.int32,
            )
        self.Bounds = bounds_view
        self.Dop = dop
        self.node_offset = node_offset
        self.QueryPlan = query_plan
        self.Wide = wide_tree
        self.Leaf = leaf
        self.Levels = levels
        self.LevelRanges = level_ranges
        grow = (
            self._bind_query_grow_small(kind, curved, w.model.analytic_collision, node_offset, data.slack)
            if small
            else self._bind_query_grow_warp(kind, 128, curved, w.model.analytic_collision, node_offset, data.slack)
        )
        query_count = w.n if kind == 0 else len(w.model.collision_surfaces()[1])
        jobs = max(1, ((w.n if kind == 0 else query_count) + 127) // 128)
        if w.n <= 1024:
            jobs = max(jobs, min((data.capacity + 127) // 128, max(1, 128 // worlds)))
        refit_levels = []
        for level, (_, ids) in enumerate(refits):
            self.ArgAllLevel = ids.view(worlds, lengths[level])
            kernel = self.kernels.refit(
                kind, level == 0, 128, curved, w.model.analytic_collision
            )
            refit_levels.append((kernel, self.ArgAllLevel.as_cute(1)))
        refit = self._bind_refits(refit_levels, self.predict)
        query_calls = []
        if query_count:
            self.jobs = query_count
            query_calls.append(
                self._bind_group_query(kind, curved, w.model.analytic_collision,
                        query_count, node_offset, data.slack, self.predict)
            )
        self.jobs = jobs
        query_calls.append(
            self._bind_group_pair_filter(kind, 128, w.model.analytic_collision,
                    jobs, data.slack, data.triangles, self.predict)
        )
        self.calls = {False: (grow, *query_calls), True: (refit, *query_calls)}


    def _native_parents(self):
        self.kernels.parents(
            self.Parents.as_cute(1),
            self.Tree.as_cute(2),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _bind_group_query(self, kind, curved, analytic, jobs, node_offset, slack, predict):
        return gpu.BoundLaunch.from_arguments(self.kernels.group_query(kind, curved, analytic), lambda: (
            self.Bounds.as_cute(3),
            self.Dop.as_cute(3),
            self.QueryPlan.as_cute(2),
            self.Wide.as_cute(3),
            self.data.control.as_cute(1),
            self.data.node_dirty.as_cute(1),
            self.data.query_rows.as_cute(2),
            self.data.query_sizes.as_cute(0),
            self.data.search_delta.as_cute(2),
            self.data.vertex_dirty.as_cute(1),
            self.integration.integers.as_cute(1),
            self.integration.positions.as_cute(2),
            self.integration.scalars.as_cute(1),
            self.integration.settings.as_cute(1),
            self.integration.status.as_cute(1),
            jobs, node_offset, slack, predict,
        ))

    def _bind_group_pair_filter(self, kind, tile, analytic, jobs, slack, triangles, predict):
        return gpu.BoundLaunch.from_arguments(self.kernels.group_pair_filter(kind, tile, analytic), lambda: (
            self.Bounds.as_cute(3),
            self.Tree.as_cute(2),
            self.data.Counts.as_cute(1),
            self.data.Queue.as_cute(2),
            self.data.Raw.as_cute(2),
            self.data.cache_motion.as_cute(1),
            self.data.control.as_cute(1),
            self.data.node_dirty.as_cute(1),
            self.data.query_rows.as_cute(2),
            self.data.query_sizes.as_cute(0),
            self.data.rest.as_cute(2),
            self.data.search_delta.as_cute(2),
            self.data.vertex_dirty.as_cute(1),
            self.integration.integers.as_cute(1),
            self.integration.positions.as_cute(2),
            self.integration.scalars.as_cute(1),
            self.integration.settings.as_cute(1),
            self.integration.status.as_cute(1),
            jobs, slack, triangles, predict,
        ))

    def _native_query_grow_warp(self, kind, tile, curved, analytic, node_offset, slack):
        self._bind_query_grow_warp(kind, tile, curved, analytic, node_offset, slack)()

    def _bind_query_grow_warp(self, kind, tile, curved, analytic, node_offset, slack):
        return gpu.BoundLaunch.from_arguments(self.kernels.query_grow_warp(kind, tile, curved, analytic), lambda: (
            self.Bounds.as_cute(3),
            self.Dop.as_cute(3),
            self.Leaf.as_cute(1),
            self.Parents.as_cute(1),
            self.Tree.as_cute(2),
            self.data.control.as_cute(1),
            self.data.node_dirty.as_cute(1),
            self.data.query_sizes.as_cute(0),
            self.data.search_delta.as_cute(2),
            self.data.vertex_dirty.as_cute(1),
            self.integration.integers.as_cute(1),
            self.integration.positions.as_cute(2),
            node_offset, slack,
        ))

    def _native_query_grow_small(self, kind, curved, analytic, node_offset, slack):
        self._bind_query_grow_small(kind, curved, analytic, node_offset, slack)()

    def _bind_query_grow_small(self, kind, curved, analytic, node_offset, slack):
        def arguments():
            assert self.Levels is not None and self.LevelRanges is not None
            return (
                self.Bounds.as_cute(3),
                self.Dop.as_cute(3),
                self.Leaf.as_cute(1),
                self.LevelRanges.as_cute(1),
                self.Levels.as_cute(1),
                self.Tree.as_cute(2),
                self.data.control.as_cute(1),
                self.data.node_dirty.as_cute(1),
                self.data.query_sizes.as_cute(0),
                self.data.search_delta.as_cute(2),
                self.data.vertex_dirty.as_cute(1),
                self.integration.integers.as_cute(1),
                self.integration.positions.as_cute(2),
                node_offset, slack,
            )

        return gpu.BoundLaunch.from_arguments(self.kernels.query_grow_small(kind, curved, analytic), arguments)

    def _bind_refits(self, levels, predict):
        @lru_cache(maxsize=1)
        def bind(bounds, dop, tree, sizes, delta, integers, positions, scalars):
            shared = (bounds.as_cute(3), dop.as_cute(3), tree.as_cute(2),
                      sizes.as_cute(0), delta.as_cute(2), integers.as_cute(1),
                      positions.as_cute(2), scalars.as_cute(1))
            return tuple(gpu.BoundLaunch(kernel, level, *shared, predict)
                         for kernel, level in levels)

        def launches():
            return bind(self.Bounds, self.Dop, self.Tree, self.data.query_sizes,
                        self.data.search_delta, self.integration.integers,
                        self.integration.positions, self.integration.scalars)

        launches()
        def refit():
            for launch in launches():
                launch()
        return refit

    def _native_refit(self, kind, leaf, tile, curved, analytic, arg_level, predict):
        kernel = self.kernels.refit(kind, leaf, tile, curved, analytic)
        self._bind_refits(((kernel, arg_level.as_cute(1)),), predict)()
