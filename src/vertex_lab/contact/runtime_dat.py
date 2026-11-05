"""Runtime scheduling and storage for DAT."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.data import ContactCandidatesData, DATIterationData, DATRefinementData

if TYPE_CHECKING:
    from vertex_lab.assembly.data import PlaneStateData
    from vertex_lab.contact.data import ContactHistoryData, SearchData
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.solver.data import AssemblyData, IntegrationData


class DATRefinementAlgo(DATRefinementData):
    predict: int = 0
    integration: IntegrationData
    search_data: SearchData
    body: RigidBodyStateData
    plane_data: PlaneStateData
    plane_count: int
    local_n: int
    local_capacity: int
    assembly_data: AssemblyData
    history: ContactHistoryData
    def __init__(self, contact, passes=2, *, joint=False):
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
            self.search_data.coverage = gpu.zeros((1, 1, 1))
        elif joint:
            self.search_data.coverage = gpu.zeros_like(self.body.curve)
        else:
            self.search_data.coverage = self.body.curve
        if contact.mesh_contacts and self.search_data.trees:
            search = SearchPagesAlgo(
                data=self.search_data,
                integration=self.integration,
                history=contact.history,
                body=self.body,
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
                kernels.bind_kernel_prepare(
                    self, threads, not contact.mesh_contacts, analytic
                ),
            )
        else:
            self.initializers = (kernels.bind_kernel_initialize_dat(self),)
            if contact.plane_count:
                self.initializers += (kernels.bind_kernel_planes(self, analytic),)
        if contact.mesh_contacts and self.search_data.trees:
            search.bind(self)
            self.search = search.calls
        else:
            self.search = {False: (), True: ()}
        self.propagation = ()
        if contact.mesh_contacts and (not joint):
            if passes > 1:
                self.allocate_refinement_storage(gpu.empty)
                gather = kernels.bind_kernel_gather(self)
                self.propagation = (
                    kernels.bind_kernel_initialize_refinement(self),
                    kernels.bind_kernel_index(self),
                    kernels.bind_kernel_prefix(self),
                    kernels.bind_kernel_bounds(self, True),
                    gather,
                ) + (kernels.bind_kernel_bounds(self, False), gather) * (passes - 2)
            else:
                self.propagation = (kernels.bind_kernel_header(self),)
            self.propagation += (kernels.bind_kernel_publish(self, analytic),)
        elif joint and contact.mesh_contacts:
            header = kernels.bind_kernel_header(self)
            self.search = {
                reset: (*calls, header) for reset, calls in self.search.items()
            }
        elif not can_prepare:
            header = kernels.bind_kernel_header(self)
            publish = kernels.bind_kernel_publish(self, analytic)
            self.search = {reset: (header, publish) for reset in (False, True)}
        self.empty_refresh = None
        if not contact.mesh_contacts:
            self.local_n, self.local_capacity = (
                contact.local_n,
                contact.local_capacity,
            )
            self.assembly_data = contact.assembly_data
            self.history = contact.history
            self.empty_refresh = kernels.bind_kernel_empty_refresh(self)

    def advance(self, reset):
        for stage in self.initializers:
            stage()
        for stage in self.search[reset]:
            stage()
        for stage in self.propagation:
            stage()

class SearchPagesAlgo:
    predict: int = 0
    call_group_commit: Callable[[], object]
    call_group_prefix_tiles: Callable[[], object]
    call_group_prefix_offsets: Callable[[], object]
    call_group_scatter: Callable[[], object]
    call_group_filter: Callable[[], object]
    pages: SearchData
    integration: IntegrationData
    body: RigidBodyStateData
    history: ContactHistoryData
    curved: bool
    jobs: int
    tree_calls: dict[bool, list[Callable]]
    calls: dict[bool, tuple[Callable, ...]]
    def __init__(self, *, data, integration, history, body):
        self.pages = data
        self.integration = integration
        self.body = body
        self.history = history
        w, worlds = (data.world, data.worlds)
        self.curved = bool(w.model.bodies)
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
        self.tree_calls = {force: [] for force in (False, True)}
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
                curved=self.curved,
            )
            for force in (False, True):
                self.tree_calls[force].extend(tree.calls[force])
            node_offset += nodes

    def bind(self, detection):
        """Complete search with fused candidate detection and first acceptance."""
        w, worlds = (self.pages.world, self.pages.worlds)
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
        programs().contact.dat_search.bind_searchpagesalgo(
            self, w.model.analytic_collision
        )
        commit = self.call_group_commit
        finish = (
            self.call_group_prefix_tiles,
            self.call_group_prefix_offsets,
            self.call_group_scatter,
            self.call_group_filter,
        )
        finish += tuple(
            (
                programs().contact.dat_refine.bind_kernel_scan_geometry(
                    detection, kind, w.model.analytic_collision
                )
                for kind in (0, 1)
            )
        )
        self.calls = {}
        for force in (False, True):
            guard.force = int(force)
            programs().contact.dat_search.bind_searchcoveragealgo(
                guard, 256, self.curved, w.model.analytic_collision
            )
            self.calls[force] = (
                guard.call_dat_guard_tiles,
                guard.call_coverage_publish,
                commit,
                *self.tree_calls[force],
                *finish,
            )
        del self.tree_calls


class SearchCoverageAlgo:
    call_coverage_publish: Callable[[], object]
    call_dat_guard_tiles: Callable[[], object]
    data: SearchData
    integration: IntegrationData
    history: ContactHistoryData
    body: RigidBodyStateData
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


class SearchTreeAlgo:
    predict: int = 0
    data: SearchData
    integration: IntegrationData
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
    ):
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
        programs().contact.dat_search.bind_kernel_parents(self)()
        bounds[:, 0].fill_(float("inf"))
        bounds[:, 1].fill_(-float("inf"))
        dop = gpu.empty((worlds, lengths[0], 6, 2))
        small = (1 << (nodes - 1).bit_length()) * 28 <= gpu.device_properties(
            integration.positions.device
        ).shared_memory_per_block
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
        self.Levels = levels if small else None
        self.LevelRanges = level_ranges if small else None
        kernels = programs().contact.dat_search
        grow = (
            kernels.bind_kernel_query_grow_small(
                self, kind, curved, True, w.model.analytic_collision
            )
            if small
            else kernels.bind_kernel_query_grow_warp(
                self, kind, 128, curved, w.model.analytic_collision
            )
        )
        query_count = w.n if kind == 0 else len(w.model.collision_surfaces()[1])
        jobs = max(1, ((w.n if kind == 0 else query_count) + 127) // 128)
        if w.n <= 1024:
            jobs = max(jobs, min((data.capacity + 127) // 128, max(1, 128 // worlds)))
        refit_calls = []
        for level, (_, ids) in enumerate(refits):
            self.ArgAllLevel = ids.view(worlds, lengths[level])
            refit_calls.append(
                programs().contact.dat_search.bind_kernel_refit(
                    self,
                    kind,
                    level == 0,
                    128,
                    curved,
                    analytic=w.model.analytic_collision,
                    clear_query=True,
                )
            )
        query_calls = []
        if query_count:
            self.jobs = query_count
            query_calls.append(
                programs().contact.dat_search.bind_kernel_group_query(
                    self, kind, curved, analytic=w.model.analytic_collision
                )
            )
        self.jobs = jobs
        query_calls.append(
            programs().contact.dat_search.bind_kernel_group_pair_filter(
                self, kind, 128, analytic=w.model.analytic_collision
            )
        )
        self.calls = {False: (grow, *query_calls), True: (*refit_calls, *query_calls)}
