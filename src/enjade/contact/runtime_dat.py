"""Runtime scheduling and storage for DAT."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING
from weakref import proxy

from enjade.common.state import Lifetime
from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.contact.bvh import SegmentBounds
from enjade.contact.runtime import _bind_fields, tensor_views
from enjade.contact.data import ContactCandidatesData, DATIterationData, DATRefinementData

if TYPE_CHECKING:
    from enjade.assembly.data import PlaneStateData
    from enjade.contact.data import ContactHistoryData, SearchData
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.solver.data import AssemblyData, IntegrationData


class DATRefinementAlgo(DATRefinementData[gpu.Tensor], lifetime=Lifetime.SOLVER, conditional="assembly_data history local_capacity local_n"):
    jobs: int
    initializers: tuple
    scalar_initializers: tuple
    search_builder: SearchPagesAlgo | None
    search: dict
    refinement_rounds: int
    propagation: tuple
    empty_refresh: object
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
            capacity = contact_capacity(world.contact_dofs, 32768, 32)
            if world.contact_cache is not None:
                # Pure primitive BVH. shape_pair_eligible emits only a < b,
                # and each pair contributes at most one DAT candidate.
                shapes = sum(len(body.primitives) for body in world.model.bodies)
                capacity = min(capacity, contact_capacity(shapes * (shapes - 1) // 2, 128, 1))
            self.search_data.capacity = capacity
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
        if world.contact_cache is not None:
            self.initializers = ()
        elif can_prepare:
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
        self.refinement_rounds = max(0, passes - 1) if contact.mesh_contacts and not joint else 0
        self.search = search.bind(self) if search is not None else {False: (), True: ()}
        self.propagation = ()
        header = bind("header", (), self.search_data.capacity, refresh=True)
        publish = bind("publish", refresh=True)
        if contact.mesh_contacts and not joint:
            if passes > 1:
                self.allocate_refinement_storage(gpu.empty)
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

    def bind_point_motion(self, model, *, row_storage=None):
        state, candidates = self.integration, self.candidates
        worlds, capacity, _ = candidates.Geometry.shape
        ns = model.soft_vertex_count
        heads = gpu.empty((worlds, ns), dtype="int32", device=state.displacement.device)
        # Projection follows the last gather or joint commit. Both scratch
        # arrays are dead here, and the next solve rebuilds every live row.
        # Incidence clears heads and writes every reachable link on each use.
        slots = 4 * worlds * capacity
        if self.refinement_rounds:
            links = self.Entries.view(worlds, capacity, 4)
        elif row_storage is not None and row_storage.numel() >= slots:
            links = row_storage[:slots].view("int32").view(worlds, capacity, 4)
        else:
            links = gpu.empty((worlds, capacity, 4), dtype="int32", device=state.displacement.device,
                              sparse=capacity >= 1 << 18)
        return (gpu.BoundLaunch(programs().contact.point_dat.project,
            candidates.I.as_cute(1), candidates.Geometry.as_cute(2), self.plane_data.table.as_cute(2),
            heads.as_cute(1), links.as_cute(2), state.displacement[:, :ns, :].as_cute(2),
            state.factors.as_cute(1), self.iteration.Caps.as_cute(1), state.status.as_cute(1),
            8e-7 * model.units_per_meter),)

    @cached_property
    def _refine(self):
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

        dispatch = gpu.by_contact_count(self.candidates.ActiveCount, schedule, self.jobs, grid=self.search_data.world.contact_grid)
        initialize = bind("initialize_refinement", (), 0)
        branch = gpu.Stream()

        def refine():
            # Only limiting pairs feed the incidence scan and Jacobi passes.
            # Candidate publication and final motion always execute.
            if gpu.is_current_stream_capturing():
                with gpu.conditional(gpu.ConditionalMode.IF, branch, initialize.with_handle):
                    dispatch()
            else:
                initialize()
                dispatch()

        return refine

    def advance(self, reset):
        for stage in self.initializers:
            stage()
        for stage in self.search[reset]:
            stage()
        if self.search_data.world.contact_cache is None:
            self._finish_search()

    def _finish_search(self):
        if self.refinement_rounds:
            self._refine()
        for stage in self.propagation:
            stage()

class _SearchKernels:
    @cached_property
    def kernels(self):
        return programs().contact.dat_search

    def _bind_search(self, name, *args, refresh=True, kernels=None):
        from enjade.contact import dat_search

        n = len(getattr(dat_search, name).aot_choices[0])
        if kernels is None:
            kernels = self.kernels
        return _bind_fields(self, dat_search, kernels, name, args[:n], args[n:], refresh)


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
        # The native mesh scheduler reads (dx, dy, dz, bend) even for
        # linear ACCD. Keep bend zero without enabling curved motion.
        packed = self.curved or w.contact_schedule is not None
        width = 10 if w.model.analytic_collision else 4 if packed else 3
        if w.contact_cache is not None:
            width = SegmentBounds.width
        self.pages.search_delta = gpu.zeros((worlds, w.n, width))
        # Keep the four values needed by each page-filter gather contiguous.
        self.pages.point_motion = gpu.zeros((worlds, w.n, 4))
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
        self.pages.control = gpu.zeros((worlds, 8 if w.contact_cache is not None else 6), dtype=gpu.int32)
        self.pages.guard_partial = gpu.empty((worlds, (w.n + 255) // 256, 2), dtype=gpu.int32)
        self.pages.vertex_dirty = gpu.zeros((worlds, w.n), dtype=gpu.int32)
        self.pages.node_dirty = gpu.zeros(
            (worlds, sum((spec[1] for spec in w.tree_specs))), dtype=gpu.int32
        )
        data.query_rows = gpu.empty((worlds, capacity, 2), dtype=gpu.int32, sparse=capacity >= 1 << 18)
        data.query_sizes = gpu.zeros((worlds,), dtype=gpu.int32)

    def bind_trees(self, *, terminal):
        data = self.pages
        w = data.world
        tree_calls = {force: [] for force in (False, True)}
        trees = []
        node_offset = 0
        for index, (_, nodes, _) in enumerate(w.tree_specs):
            tree = SearchTreeAlgo(data, index, node_offset, integration=self.integration)
            forced, incremental = tree.bind(self.curved, terminal=terminal)
            tree_calls[True].extend(forced)
            tree_calls[False].extend(incremental)
            trees.append((tree, forced))
            node_offset += nodes
        return tree_calls, trees

    def bind(self, detection, *, terminal=False):
        """Complete search with fused candidate detection and first acceptance."""
        w, worlds = (self.pages.world, self.pages.worlds)
        # One warp commits a primary primitive. Page filtering uses
        # 128-thread blocks, geometry scans use one warp per block.
        if w.contact_grid:
            jobs = w.contact_grid
            queue_blocks = 4 * jobs
        else:
            jobs = max(
                (w.n + 127) // 128,
                min((self.pages.capacity + 127) // 128, max(1, 128 // worlds)),
                1,
            )
            queue_blocks = max(1, 512 // worlds)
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

        # The BVHs define the VT and EE producers. Pure analytic worlds have
        # only proxy triangles. Never infer coverage from a live queue count.
        scan_kinds = tuple(kind for kind, _, _ in w.tree_specs)

        def geometry_scans(blocks):
            return tuple(
                detection._bind(
                    "scan_geometry", (kind, w.model.analytic_collision), detection.predict,
                    int(w.contact_cache is not None), blocks, refresh=True
                )
                for kind in scan_kinds
            )

        def bind_queue(blocks, *, scan, cached=False):
            jobs = max(1, (blocks + 3) // 4)
            scatter = None if cached else bind_scatter(blocks)
            select = self._bind_search(
                "group_filter", 128, w.model.analytic_collision, jobs, int(self.pages.triangles), self.predict
            )
            scans = geometry_scans(blocks) if scan else ()
            if scan and w.contact_cache is not None:
                scans += (detection._finish_search,)

            def run():
                if scatter is not None:
                    scatter()
                select()
                for launch in scans:
                    launch()

            return run

        def queue(*, scan):
            return gpu.by_contact_count(
                self.pages.State[:, 2],
                lambda n: bind_queue(n, scan=scan),
                queue_blocks,
                rows_per_block=32,
                other=self.pages.control[:, 1],
                grid=w.contact_grid,
            )

        tree_calls, passes = self.bind_trees(terminal=terminal)

        def guard_tiles(forced):
            return guard._bind_search("dat_guard_tiles", 256, self.curved, w.model.analytic_collision,
                                      float(self.pages.slack), int(forced), guard.dynamic_radius)

        def publish(forced):
            return guard._bind_search("coverage_publish", int(forced), guard.prepared)

        def rebuild(forced):
            return (commit, *tree_calls[forced], *finish)

        schedule = w.contact_schedule
        if schedule is not None and terminal:
            # Terminal search publishes its own queues. Only an audit needs
            # the reference scatter/filter path to produce a second set.
            reference = queue(scan=False) if schedule.audit else None
            forced = schedule.forced(passes, rebuild(True), reference, spatial=True)
            scans = geometry_scans(min(512, queue_blocks))
            return {True: (guard_tiles(True), publish(True), *forced, *scans)}

        broad = queue(scan=False)
        combined = queue(scan=True)
        scatter = gpu.by_contact_count(self.pages.State[:, 2], bind_scatter,
                                       queue_blocks, rows_per_block=32,
                                       other=self.pages.control[:, 1], grid=w.contact_grid)
        cache = schedule or w.contact_cache
        if cache is not None:
            initial = (guard_tiles(True), publish(True))
            check = guard_tiles(False)
            refresh = rebuild(False)
            incremental = (check, cache.incremental(guard, refresh))
            if schedule is not None:
                forced = schedule.forced(passes, rebuild(True), broad, spatial=False)
                anchor = (schedule.stages["anchor"],)
            else:
                # Analytic shapes retain the native swept BVH and pair tests.
                anchor = rebuild(True)
                forced = (*anchor, broad)
            self.broad_phase = {True: (*initial, *forced), False: (*incremental, broad)}
            self.scatter_phase = {True: (*initial, *anchor, scatter), False: (*incremental, scatter)}
            cache.page_grids = cache.budget.page_grids(w)
            if schedule is None:
                # Empty generations have already published their plane caps.
                # Populated generations reuse the ordinary page filter and DAT.
                guard.candidates, guard.iteration = detection.candidates, detection.iteration
                guard.plane_data = detection.plane_data
                cached = bind_queue(queue_blocks, scan=True, cached=True)

                def segment_update(force):
                    publish = guard._bind_search(
                        "segment_coverage", detection.plane_count, float(self.pages.slack), int(force), 0, refresh=False,
                    )
                    # The pure primitive route has a single VT tree. After
                    # traversal, either new rows or old live pages require
                    # filtering. Otherwise only publish the plane factors.
                    *traversal, select = tree_calls[force]

                    def after_query(jobs):
                        def run():
                            # The guard published the plane factors already.
                            # Keep the header for single-pass DAT.
                            stages = detection.propagation[:-1] if jobs == 1 else (select, *finish, combined)
                            for stage in stages:
                                stage()

                        return run

                    process = gpu.by_contact_count(
                        self.pages.query_sizes, after_query, 2, rows_per_block=0, other=self.pages.State[:, 2],
                    )
                    return (cache.incremental(guard, (commit, *traversal), queues=(lambda: None, cached, process),
                                              publish=publish),)

                return {force: segment_update(force) for force in (False, True)}
            if cache.page_grids is None:
                update = (*incremental, combined)
            else:
                # Page reuse skips scatter. The coverage publisher clears
                # the output heads before either cached queue is filtered.
                cached = tuple(bind_queue(4 * n, scan=True, cached=True) for n in cache.page_grids)
                update = (check, cache.incremental(guard, refresh, queues=(*cached, combined)))
            return {False: update, True: (*initial, *anchor, combined)}

        # General DAT and analytic contacts can request arbitrary reset/scan
        # combinations. Mesh Hybrid DAT above has a fixed phase order.
        self.broad_phase, self.scatter_phase, calls = {}, {}, {}
        for force in (False, True):
            prefix = (guard_tiles(force), publish(force), *rebuild(force))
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
    dynamic_radius: int = 1
    prepared: int = 0
    candidates: ContactCandidatesData | None = None
    iteration: DATIterationData | None = None
    plane_data: PlaneStateData | None = None


class SearchTreeAlgo(_SearchKernels):
    predict = 0

    def __init__(self, data, index, node_offset, *, integration):
        self.data = data
        self.index = index
        self.integration = integration
        self.node_offset = node_offset
        worlds = data.worlds
        self.kind, nodes, lengths = data.world.tree_specs[index]
        tree, refits = data.trees[index]
        self.Tree = tree.view(worlds, nodes, 4)
        self.Leaf = refits[0].view(worlds, lengths[0])
        self.Dop = gpu.empty((worlds, lengths[0], 6, 2))
        self.Bounds = data.bounds[index]
        self.Bounds[:, :, 0].fill_(float("inf"))
        self.Bounds[:, :, 1].fill_(-float("inf"))
        self.QueryPlan = data.query_plans[index]
        self.Wide = data.wide_trees[index]

    def bind(self, curved, *, terminal):
        """Return the full refit and the optional incremental pass in launch order."""
        data = self.data
        w, worlds = data.world, data.worlds
        refits = data.trees[self.index][1]
        lengths = w.tree_specs[self.index][2]
        schedule = w.contact_schedule
        analytic = w.model.analytic_collision
        # The spatial LP uses box support for leaf bounds and queries only.
        # Internal nodes and pair filters retain the common DAT kernels.
        geometry = programs().solver._hybrid_dat.search if terminal else self.kernels
        refit = self._bind_full_refit(refits, lengths, curved, analytic, geometry)
        query_count = w.n if self.kind == 0 else len(w.model.collision_surfaces()[1])
        if w.contact_cache is not None and self.kind == 0:
            # Each analytic proxy contributes one query and one degenerate triangle.
            query_count = data.triangles
        queries = ()
        if query_count:
            query = self._bind_search(
                "group_query",
                self.kind,
                curved,
                analytic,
                query_count,
                self.node_offset,
                data.slack,
                self.predict,
                kernels=geometry,
            )
            queries = (query,)
        jobs = max(1, (query_count + 127) // 128)
        if w.n <= 1024:
            jobs = max(jobs, min((data.capacity + 127) // 128, max(1, 128 // worlds)))
        grid = w.contact_grid
        if grid and schedule is not None and not terminal:
            grid = schedule.budget.filter_grid(grid)
        select = gpu.by_contact_count(
            data.query_sizes,
            lambda count: self._bind_search(
                "group_pair_filter", self.kind, 128, analytic, count, data.slack, data.triangles, self.predict
            ),
            min(512, max(jobs, (data.capacity + 127) // 128)),
            grid=grid,
        )
        forced = (refit, *queries, select)
        # The terminal spatial pass always refits, including the audit reference.
        if terminal:
            return forced, ()
        grow = self._bind_growth(refits, lengths, curved, analytic)
        if queries and schedule is not None:
            queries = (schedule.incremental_query(self, queries[0]),)
        return forced, (grow, *queries, select)

    def _bind_growth(self, refits, lengths, curved, analytic):
        worlds, nodes = self.Tree.shape[:2]
        schedule = self.data.world.contact_schedule
        small = (1 << (nodes - 1).bit_length()) * 28 <= gpu.device_properties(
            self.integration.positions.device
        ).shared_memory_per_block
        use_leaves = schedule is not None and not schedule.audit
        # Both warp launchers take a parent table. Only full growth walks it.
        if not small or use_leaves:
            self.Parents = gpu.full((worlds, nodes), -1, dtype=gpu.int32)
            self.kernels.parents(
                self.Parents.as_cute(1), self.Tree.as_cute(2), gpu.current_stream().native_handle
            )
        tail = (curved, analytic, self.node_offset, self.data.slack)
        if small:
            self.Levels, self.LevelRanges = self._pack_levels(refits, lengths)
            full = self._bind_search("query_grow_small", self.kind, *tail)
        else:
            full = self._bind_search("query_grow_warp", self.kind, 128, *tail)
        if not use_leaves:
            return full
        leaves = self._bind_search("query_grow_leaves", self.kind, 128, *tail)

        def grow():
            (leaves if schedule.anchor_grid else full)()

        return grow

    def _pack_levels(self, refits, lengths):
        # Refit orders are immutable. The same BVH backs anchor, terminal
        # and replicated worlds. Keep only a preparation-scoped lookup.
        cache = self.data.world.preparation.refit_levels
        key = (self.data.worlds, tuple(refits))
        if key in cache:
            return cache[key]
        levels = gpu.cat([ids.view(self.data.worlds, -1) for ids in refits], dim=1)
        ranges = []
        offset = 0
        for count in lengths:
            ranges.append((count, offset))
            offset += count
        cache[key] = levels, gpu.tensor(ranges, dtype=gpu.int32)
        return cache[key]

    def _bind_full_refit(self, refits, lengths, curved, analytic, geometry):
        # Only the contiguous suffix of narrow parent levels fits one CTA.
        split = len(lengths)
        while split > 1 and lengths[split - 1] <= 128:
            split -= 1
        top = None
        if len(lengths) - split >= 2:
            top = self._pack_levels(refits[split:], lengths[split:])
        else:
            split = len(lengths)
        levels = [
            (
                (geometry if level == 0 else self.kernels).refit(self.kind, level == 0, 128, curved, analytic),
                ids.view(self.data.worlds, lengths[level]).as_cute(1),
            )
            for level, ids in enumerate(refits[:split])
        ]
        if self.data.world.contact_schedule is not None:
            self.refit_leaves = self._bind_refits(levels[:1])
        return self._bind_refits(levels, top)

    def _bind_refits(self, levels, top=None):
        @lru_cache(maxsize=1)
        def bind(*buffers):
            shared = tensor_views(*buffers)
            calls = tuple(gpu.BoundLaunch(kernel, level, *shared, self.predict) for kernel, level in levels)
            if top is not None:
                calls += (
                    gpu.BoundLaunch(self.kernels.refit_top, *tensor_views(self.Bounds, self.Tree, *top)),
                )
            return calls

        def launches():
            return bind(
                self.Bounds,
                self.Dop,
                self.Tree,
                self.data.query_sizes,
                self.data.search_delta,
                self.integration.integers,
                self.integration.positions,
                self.integration.scalars,
            )

        launches()

        def refit():
            for launch in launches():
                launch()

        return refit
