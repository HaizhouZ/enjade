"""Runtime scheduling and storage for DAT."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING
from weakref import proxy

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.state import Lifetime
from enjade.contact.bvh import SegmentBounds
from enjade.contact.data import (
    ContactCandidatesData,
    DATIterationData,
    DATRefinementData,
)
from enjade.contact.runtime import _bind_fields
from enjade.solver._schedule.policy import RigidSchedule

if TYPE_CHECKING:
    from enjade.assembly.data import PlaneStateData
    from enjade.contact.data import ContactHistoryData, SearchData
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.solver.data import AssemblyData, IntegrationData


class DATRefinementAlgo(DATRefinementData[gpu.Tensor], lifetime=Lifetime.SOLVER, conditional="assembly_data history local_capacity local_n"):
    jobs: int
    initializers: tuple
    scalar_initializers: tuple
    schedule: RigidSchedule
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
            features = world.contact_dofs
            # Mixed VT/EE search budgets the corners of the actual
            # collision surfaces. A rigid body may have many long edges
            # and only six solver DOFs.
            if world.model.bodies and world.model.soft_vertex_count and contact.mesh_contacts:
                triangles, edges = world.model.collision_surfaces()
                features = max(features, 3 * len(triangles) + 2 * len(edges))
            if world.model.fem_reference is not None and len(world.model.data.tet_indices):
                # Fragmentation exposes triangles and edges even when most
                # of their vertices already belonged to the boundary.
                import numpy as np

                ref = world.model.fem_reference
                _, counts = np.unique(ref, axis=0, return_counts=True)
                # A candidate spanning two newly split fans may occur for
                # every pair of copies. Weight density by vertex incidence.
                surface = world.contact_dofs // 3 + len(world.model.surface_triangles) + len(world.model.surface_edges)
                features = max(features, int(surface * (counts @ counts) // len(ref)))
            capacity = contact_capacity(features, 32768, 32)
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
        # The fused analytic plane pass exceeds the block register budget
        # at 1024 threads on SM120. Use the same split as for larger worlds.
        max_threads = gpu.device_properties(self.iteration.Next.device).max_threads_per_block
        can_prepare = threads <= (min(512, max_threads) if analytic else max_threads)
        bind = self._bind
        if world.contact_cache is not None:
            self.initializers = ()
        elif can_prepare:
            self.initializers = (bind("prepare", (analytic,), threads, not contact.mesh_contacts,
                                      self.plane_count, bodies),)
        else:
            self.initializers = (bind("initialize_dat"),)
            if self.plane_count:
                self.initializers += (bind("planes", (analytic,), self.plane_count, bodies, 0),)
        self.scalar_initializers = self.initializers
        if point_dat and search is not None:
            self.initializers += (gpu.BoundLaunch(programs().contact.point_dat.coverage,
                self.integration.displacement.as_cute(2), self.search_data.coverage.as_cute(2),
                world.model.soft_vertex_count),)
        n = self.search_data.triangles if search is not None else 0
        self.schedule = RigidSchedule.select(
            eligible=joint and world.rigid_batch and batch_worlds == 1,
            dynamic=contact.mesh_contacts, faces=n, capacity=self.search_data.capacity,
            proxy_tree=(world.contact_cache is not None and search is not None
                        and tuple(kind for kind, _, _ in world.tree_specs) == (0,)
                        and n == sum(len(body.primitives) for body in world.model.bodies)),
            predict=self.predict or (search is not None and search.predict),
        )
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
        elif contact.mesh_contacts and not self.schedule.flat_pairs:
            self.search = {reset: (*calls, header) for reset, calls in self.search.items()}
        elif not can_prepare and not self.schedule.flat_pairs:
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
        branch = gpu.conditional_stream()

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

    def search_chord(self, reset, *, prescribed=False):
        # A prescribed vertex chord bypasses grid projection, including its
        # plane preclip. Use the complete scalar plane pass in that case.
        for stage in self.scalar_initializers if prescribed and self.search_builder is None else self.initializers:
            stage()
        for stage in self.search[reset]:
            stage()

    def advance(self, reset, *, prescribed=False):
        self.search_chord(reset, prescribed=prescribed)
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
        # Pages and trees own their launch tables. A coverage descriptor
        # is a temporary argument source and is retained by its launches.
        owner = self if isinstance(self, SearchCoverageAlgo) else proxy(self)
        return _bind_fields(owner, dat_search, kernels, name, args[:n], args[n:], refresh)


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
        # Cached primitives also store the live endpoints and swept radius.
        # The BVH keeps its own older bounds until the next coverage miss.
        self.pages.point_motion = gpu.zeros((worlds, w.n, 11 if w.contact_cache is not None else 4))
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
            (worlds, sum(spec[1] for spec in w.tree_specs)), dtype=gpu.int32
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
        # The anchor and terminal builders have separate refit scratch.
        self._trees = tuple(tree for tree, _ in trees)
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

        geometry = w.model.contact_geometry

        def geometry_scans(blocks):
            # A warp scans 32 slots. Bind the grid limit once from the world
            # capacity rather than allocating a key tensor just for its shape.
            blocks = min(blocks, (w.cap + 31) // 32)
            return tuple(
                detection._bind(
                    "scan_geometry", (kind, *(geometry if kind == 0 else (geometry[0], False, False))),
                    detection.predict,
                    2 if detection.schedule.flat_pairs else int(w.contact_cache is not None), blocks, refresh=True
                )
                for kind in scan_kinds
            )

        def bind_queue(blocks, *, scan, cached=False):
            jobs = max(1, (blocks + 3) // 4)
            scatter = None if cached else bind_scatter(blocks)
            select = self._bind_search(
                "group_filter", 128, w.model.analytic_collision, jobs, int(self.pages.triangles), self.predict,
                int(scan and w.contact_cache is not None),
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
                    direct = detection.schedule.flat_pairs
                    publish = guard._bind_search(
                        "segment_coverage", self.pages.triangles if direct else 0,
                        detection.plane_count, float(self.pages.slack), int(force), 0, refresh=False,
                    )
                    if direct:
                        # The coverage block owns the queue on a hit or a
                        # miss. Scan every entry with the usual DAT kernel.
                        return (publish, *geometry_scans(queue_blocks))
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
        schedule = w.contact_schedule
        analytic = w.model.analytic_collision
        # The spatial LP uses box support for leaf bounds and queries only.
        # Internal nodes and pair filters retain the common DAT kernels.
        geometry = programs().solver._hybrid_dat.search if terminal else self.kernels
        refit, grow = self._bind_updates(curved, analytic, geometry, terminal)
        query_count = w.n if self.kind == 0 else len(w.model.collision_surfaces()[1])
        if w.contact_cache is not None and self.kind == 0:
            # Each analytic proxy contributes one query and one degenerate triangle.
            query_count = data.triangles
        m = w.model.mpm
        if self.kind == 0 and m is not None and w.contact_cache is None:
            # The immutable plan packs all unmasked samples ahead of grid nodes.
            query_count -= m.nodes
        self.frontier = self.kind == 0 and w.mesh_budget.particle_frontier(m)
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
                # An audited cached traversal compares against the full BVH.
                int(self.frontier and (schedule is None or not schedule.audit)),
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
        if queries and schedule is not None:
            queries = (schedule.incremental_query(self, queries[0]),)
        return forced, (grow, *queries, select)

    def _bind_updates(self, curved, analytic, geometry, terminal):
        mode = (self.kind, curved, analytic)
        data = self.data
        self.refit_leaves = self._bind_search("refit_leaves", *mode, self.predict, kernels=geometry)
        if self.Tree.shape[1] == 1:
            grow = None if terminal else self._bind_search("grow_leaves", *mode, self.node_offset, data.slack)
            return self.refit_leaves, grow

        counts = data.world.tree_specs[self.index][2][1:]
        self.Levels, self.LevelRanges = self._pack_levels(data.trees[self.index][1][1:], counts)
        self.shared = self._fits_shared()
        if self.shared:
            refit = self._bind_search(
                "refit_wide", *mode, True, self.node_offset, data.slack, self.predict, kernels=geometry
            )
        else:
            refit = self._bind_global_refit(counts)
        if terminal:
            return refit, None

        self.growth_mode = mode
        schedule = data.world.contact_schedule
        if schedule is None or schedule.audit:
            return refit, self._bind_growth(grid=False)

        # Mesh grid selection needs all trees. Bind before capture once the
        # route is known, or on the first eager step if there is no graph.
        self.grow = None

        def incremental():
            if self.grow is None:
                self.grow = self._bind_growth(grid=False)
            self.grow()

        return refit, incremental

    def _bind_growth(self, grid):
        mode = self.growth_mode
        tail = (self.node_offset, self.data.slack)
        if grid:
            return self._bind_search("grow_leaves", *mode, *tail)
        if self.shared:
            return self._bind_search("refit_wide", *mode, False, *tail, self.predict)
        self.Parents = gpu.full(self.Tree.shape[:2], -1, dtype=gpu.int32)
        self._bind_search("wide_parents", refresh=False)()
        return self._bind_search("grow_ancestors", *mode, *tail)

    def prepare_growth(self, grid):
        if self.Tree.shape[1] > 1 and (grid or self.grow is None):
            self.grow = self._bind_growth(grid)

    def _fits_shared(self):
        # Six FP32 bounds and one dirty bit stored as int32 per preorder slot.
        props = gpu.device_properties(self.integration.positions.device)
        return self.Tree.shape[1] * 28 <= props.shared_memory_per_block

    def _bind_global_refit(self, counts):
        # A block contains sixteen eight-lane groups. Consecutive levels can
        # share a launch only when no other block produces their children.
        calls = [self.refit_leaves]
        for level, count in enumerate(counts):
            jobs = (count + 15) // 16
            end = len(counts) if max(counts[level:]) <= 16 else level + 1
            calls.append(self._bind_search("refit_levels", level, end, jobs))
            if end == len(counts):
                break

        def refit():
            for call in calls:
                call()

        return refit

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
