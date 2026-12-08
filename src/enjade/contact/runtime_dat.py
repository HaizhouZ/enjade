"""Runtime scheduling and storage for DAT."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from weakref import proxy
import cuda.bindings.driver as cuda
from typing import TYPE_CHECKING

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.contact.runtime import _bind_fields, tensor_views
from enjade.contact.data import ContactCandidatesData, DATIterationData, DATRefinementData

if TYPE_CHECKING:
    from enjade.assembly.data import PlaneStateData
    from enjade.contact.data import ContactHistoryData, SearchData
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.solver.data import AssemblyData, IntegrationData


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

    def __init__(self, contact, *, passes, joint=False, point_dat=False, spatial_points=False):
        self.integration = contact.integration
        batch_worlds, world = (contact.search_pages.worlds, contact.search_pages.world)
        if world.model.bodies:
            self.body = contact.body
        else:
            from enjade.model.rigid_data import RigidBodyStateData

            self.body = RigidBodyStateData()
            self.body.anchor = gpu.empty((batch_worlds, 1, 7))
            self.body.motion = gpu.empty((batch_worlds, 1, 6))
            self.body.factor = gpu.ones((batch_worlds, 1))
            self.body.curve = gpu.zeros((batch_worlds, 1, 5))
            contact.body = self.body
        self.search_data = contact.search_pages
        if not self.search_data.capacity:
            from enjade.model.scene import contact_capacity

            if world.contact_dofs is None:
                world.contact_dofs = world.model.contact_dofs
            self.search_data.capacity = contact_capacity(world.contact_dofs, 32768, 32)
        # The final spatial search uses the curved layout even for straight point paths.
        curved_points = point_dat or spatial_points
        if not world.model.bodies:
            self.search_data.coverage = gpu.zeros((batch_worlds, world.n, 5) if curved_points else (1, 1, 1))
        else:
            curve = self.body.curve
            if curve is None:
                raise ValueError("Body contact search requires curve state")
            self.search_data.coverage = gpu.zeros_like(curve) if joint or curved_points else curve
        search = None
        if contact.mesh_contacts and self.search_data.trees:
            search = SearchPagesAlgo(data=self.search_data, integration=self.integration,
                                     history=contact.history, body=self.body, point_dat=curved_points)
        else:
            self.search_data.Queue = gpu.empty(
                (batch_worlds, self.search_data.capacity, 2), dtype="int32"
            )
            self.search_data.Sizes = gpu.zeros((batch_worlds, 2), dtype="int32")
        self.candidates = ContactCandidatesData.allocate(
            batch_worlds, self.integration.integers, self.search_data.capacity
        )
        self.iteration = DATIterationData()
        self.iteration.Previous = gpu.zeros((batch_worlds, world.n + len(world.model.bodies)))
        self.iteration.Next = gpu.ones_like(self.iteration.Previous)
        self.iteration.Caps = gpu.ones_like(self.iteration.Previous)
        self.jobs = min((self.search_data.capacity + 127) // 128, max(8, 128 // batch_worlds))
        analytic = world.model.analytic_collision
        self.plane_data = contact.plane_data
        self.plane_count = contact.plane_count
        bodies = len(world.model.bodies)
        threads = 1 << (max(32, self.iteration.Next.shape[1]) - 1).bit_length()
        can_prepare = threads <= gpu.device_properties(self.iteration.Next.device).max_threads_per_block
        bind = self._bind
        if can_prepare:
            self.initializers = (bind("prepare", (analytic,), threads, not contact.mesh_contacts,
                                      self.plane_count, bodies),)
        else:
            self.initializers = (bind("initialize_dat"),)
            if self.plane_count:
                self.initializers += (bind("planes", (analytic,), self.plane_count, bodies),)
        self.scalar_initializers = self.initializers
        if point_dat and search is not None:
            self.initializers += (gpu.BoundLaunch(programs().contact.point_dat.coverage,
                self.integration.displacement.as_cute(2), self.search_data.coverage.as_cute(2),
                world.model.soft_vertex_count),)
        self.search_builder = search
        self.search = search.bind(self) if search is not None else {False: (), True: ()}
        self.refinement_rounds = 0
        self.propagation = ()
        header = bind("header", (), self.search_data.capacity, refresh=True)
        publish = bind("publish", refresh=True)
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
            self.local_n, self.local_capacity = (contact.local_n, contact.local_capacity)
            self.assembly_data = contact.assembly_data
            self.history = contact.history
            self.empty_refresh = bind("empty_refresh", (), self.local_n, self.local_capacity)

    def _bind(self, name, options=(), *scalars, refresh=False):
        from enjade.contact import dat_refine

        # Rebinding reads live buffers without retaining the owner through its cached launches.
        return _bind_fields(proxy(self), dat_refine, programs().contact.dat_refine, name, options, scalars, refresh)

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
        for call in self._refinement_calls:
            call()

    @cached_property
    def _refinement_calls(self):
        rounds = self.refinement_rounds
        # As with search and publication, buffers are fixed for the lifetime of the graph.
        bind = self._bind
        gather = bind("gather")
        prefix = bind("prefix")

        def schedule(jobs):
            index = bind("index", (), jobs)
            first = bind("bounds", (), True, jobs)
            repeat = bind("bounds", (), False, jobs)

            def sweep():
                index()
                prefix()
                first()
                gather()
                for _ in range(1, rounds):
                    repeat()
                    gather()
            return sweep

        dispatch = gpu.by_contact_count(self.candidates.ActiveCount, schedule, self.jobs)
        return bind("initialize_refinement"), dispatch

    def advance(self, reset):
        for stage in self.initializers:
            stage()
        for stage in self.search[reset]:
            stage()
        if self.refinement_rounds:
            self._refine()
        for stage in self.propagation:
            stage()

class _SearchKernels:
    @cached_property
    def kernels(self):
        return programs().contact.dat_search

    def _bind_search(self, name, *args):
        from enjade.contact import dat_search

        n = len(getattr(dat_search, name).aot_choices[0])
        return _bind_fields(self, dat_search, self.kernels, name, args[:n], args[n:], True)


class SearchPagesAlgo(_SearchKernels):
    predict: int = 0
    pages: SearchData[gpu.Tensor]
    integration: IntegrationData[gpu.Tensor]
    body: RigidBodyStateData
    history: ContactHistoryData[gpu.Tensor]
    curved: bool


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
        data.bounds = [gpu.empty((worlds, nodes, 2, 3)) for _, nodes, _ in w.tree_specs]
        triangles, edges = w.model.collision_surfaces()
        self.pages.triangles = len(triangles)
        groups = max(1, self.pages.triangles + len(edges))
        capacity = self.pages.capacity
        pages = (capacity + 15) // 16 + groups
        self.pages.allocate_pages(gpu.empty, worlds, capacity, groups, pages)
        self.pages.Heads.fill_(-1)
        for buffer in (data.Lengths, data.Mask, data.Changed, data.DependencyMask, data.State, data.Sizes):
            buffer.fill_(0)
        self.pages.anchor = gpu.zeros((worlds, w.n, 3))
        self.pages.saved_settings = gpu.zeros((worlds, 14))
        self.pages.control = gpu.zeros((worlds, 6), dtype=gpu.int32)
        self.pages.guard_partial = gpu.empty((worlds, (w.n + 255) // 256, 2), dtype=gpu.int32)
        self.pages.vertex_dirty = gpu.zeros((worlds, w.n), dtype=gpu.int32)
        self.pages.node_dirty = gpu.zeros(
            (worlds, sum((spec[1] for spec in w.tree_specs))), dtype=gpu.int32
        )
        data.query_rows = gpu.empty((worlds, capacity, 2), dtype=gpu.int32)
        data.query_sizes = gpu.zeros((worlds,), dtype=gpu.int32)

    def bind_trees(self, tree_kernels=None):
        data = self.pages
        w = data.world
        tree_calls = {force: [] for force in (False, True)}
        node_offset = 0
        for index, (_, nodes, _) in enumerate(w.tree_specs):
            tree = SearchTreeAlgo(data, index, node_offset, integration=self.integration,
                                  curved=self.curved, tree_kernels=tree_kernels)
            for force in (False, True):
                tree_calls[force].extend(tree.calls[force])
            tree.calls = {}
            node_offset += nodes
        return tree_calls

    def bind(self, detection, *, tree_kernels=None):
        """Complete search with fused candidate detection and first acceptance."""
        w, worlds = (self.pages.world, self.pages.worlds)
        jobs = max(
            (w.n + 127) // 128,
            min((self.pages.capacity + 127) // 128, max(1, 128 // worlds)),
            1,
        )
        guard = SearchCoverageAlgo(self.pages, self.integration, self.history, self.body)
        commit = self._bind_search("group_commit", 128, jobs, int(self.pages.triangles))
        finish = (
            self._bind_search("group_prefix_tiles", 256),
            self._bind_search("group_prefix_offsets", 256, int(self.pages.capacity), int(self.pages.triangles)),
        )

        def bind_scatter(blocks):
            # The prefix pass has published the retained and new pair counts.
            # Scatter and page filtering use 128 lanes, scans use one warp.
            jobs = max(1, (blocks + 3) // 4)
            return self._bind_search("group_scatter", 128, jobs, int(self.pages.triangles))

        def bind_queue(blocks, *, scan):
            jobs = max(1, (blocks + 3) // 4)
            scatter = bind_scatter(blocks)
            select = self._bind_search("group_filter", 128, w.model.analytic_collision,
                                       jobs, int(self.pages.triangles), self.predict)
            scans = tuple(detection._bind("scan_geometry", (kind, w.model.analytic_collision),
                                          detection.predict, blocks, refresh=True)
                          for kind in (0, 1)) if scan else ()

            def run():
                scatter()
                select()
                for launch in scans:
                    launch()
            return run

        def queue(scan):
            return gpu.by_contact_count(self.pages.State[:, 2], lambda n: bind_queue(n, scan=scan),
                                        max(1, 512 // worlds), rows_per_block=32,
                                        other=self.pages.control[:, 1])

        broad, combined = queue(False), queue(True)
        scatter = gpu.by_contact_count(self.pages.State[:, 2], bind_scatter,
                                       max(1, 512 // worlds), rows_per_block=32,
                                       other=self.pages.control[:, 1])
        tree_calls = self.bind_trees(tree_kernels)
        calls = {}
        self.broad_phase = {}
        self.scatter_phase = {}
        for force in (False, True):
            guard.force = int(force)
            prefix = (
                guard._bind_search("dat_guard_tiles", 256, self.curved, w.model.analytic_collision, float(self.pages.slack), guard.force, guard.dynamic_radius),
                guard._bind_search("coverage_publish", guard.force, guard.prepared),
                commit,
                *tree_calls[force],
                *finish,
            )
            self.broad_phase[force] = (*prefix, broad)
            self.scatter_phase[force] = (*prefix, scatter)
            calls[force] = (*prefix, combined)
        return calls


@dataclass(eq=False)
class SearchCoverageAlgo(_SearchKernels):
    data: SearchData[gpu.Tensor]
    integration: IntegrationData[gpu.Tensor]
    history: ContactHistoryData[gpu.Tensor] | None = None
    body: RigidBodyStateData | None = None
    force: int = 0
    dynamic_radius: int = 1
    prepared: int = 0


class SearchTreeAlgo(_SearchKernels):
    predict = 0

    def __init__(self, data, index, node_offset, *, integration, curved, tree_kernels=None):
        if tree_kernels is not None:
            self.kernels = tree_kernels
        self.data = data
        self.integration = integration
        w, worlds = data.world, data.worlds
        kind, nodes, lengths = w.tree_specs[index]
        tree, refits = data.trees[index]
        self.Tree = tree.view(worlds, nodes, 4)
        self.Leaf = refits[0].view(worlds, lengths[0])
        self.Parents = gpu.full((worlds, nodes), -1, dtype=gpu.int32)
        self._native_parents()
        data.bounds[index][:, :, 0].fill_(float("inf"))
        data.bounds[index][:, :, 1].fill_(-float("inf"))
        self.Dop = gpu.empty((worlds, lengths[0], 6, 2))
        small = (1 << (nodes - 1).bit_length()) * 28 <= gpu.device_properties(
            integration.positions.device
        ).shared_memory_per_block
        levels = None
        level_ranges = None
        if small:
            levels = gpu.cat([ids.reshape(worlds, -1) for ids in refits], dim=1).contiguous()
            level_ranges = gpu.tensor(
                [(count, sum(lengths[:level])) for level, count in enumerate(lengths)],
                dtype=gpu.int32,
            )
        self.Bounds = data.bounds[index]
        self.node_offset = node_offset
        self.QueryPlan = data.query_plans[index]
        self.Wide = data.wide_trees[index]
        self.Levels = levels
        self.LevelRanges = level_ranges
        grow = (
            self._bind_search("query_grow_small", kind, curved, w.model.analytic_collision, node_offset, data.slack)
            if small
            else self._bind_search("query_grow_warp", kind, 128, curved, w.model.analytic_collision, node_offset, data.slack)
        )
        query_count = w.n if kind == 0 else len(w.model.collision_surfaces()[1])
        jobs = max(1, (query_count + 127) // 128)
        if w.n <= 1024:
            jobs = max(jobs, min((data.capacity + 127) // 128, max(1, 128 // worlds)))
        analytic, bind = w.model.analytic_collision, self._bind_search
        # Only the contiguous suffix of narrow parent levels fits one CTA.
        split = len(lengths)
        while split > 1 and lengths[split - 1] <= 128:
            split -= 1
        self.top = None
        if len(lengths) - split >= 2:
            self.top = (
                gpu.cat([ids.view(worlds, -1) for ids in refits[split:]], dim=1),
                gpu.tensor([(lengths[i], sum(lengths[split:i]))
                            for i in range(split, len(lengths))], dtype=gpu.int32),
            )
        else:
            split = len(lengths)
        refit_levels = [(self.kernels.refit(kind, level == 0, 128, curved, analytic),
                         ids.view(worlds, lengths[level]).as_cute(1))
                        for level, ids in enumerate(refits[:split])]
        refit = self._bind_refits(refit_levels, self.predict, self.top)
        query_calls = []
        if query_count:
            query_calls.append(bind("group_query", kind, curved, analytic, query_count,
                                    node_offset, data.slack, self.predict))
        query_calls.append(gpu.by_contact_count(data.query_sizes, lambda count: bind(
            "group_pair_filter", kind, 128, analytic, count, data.slack, data.triangles, self.predict),
            min(512, max(jobs, (data.capacity + 127) // 128))))
        self.calls = {False: (grow, *query_calls), True: (refit, *query_calls)}


    def _native_parents(self):
        self.kernels.parents(
            self.Parents.as_cute(1),
            self.Tree.as_cute(2),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def _bind_refits(self, levels, predict, top=None):
        @lru_cache(maxsize=1)
        def bind(*buffers):
            shared = tensor_views(*buffers)
            calls = tuple(gpu.BoundLaunch(kernel, level, *shared, predict)
                          for kernel, level in levels)
            if top is not None:
                calls += (gpu.BoundLaunch(self.kernels.refit_top, *tensor_views(self.Bounds, self.Tree, *top)),)
            return calls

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
