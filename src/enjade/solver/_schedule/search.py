# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Per-world search bindings. Only immutable topology and conservative candidate lists are shared."""

from collections import defaultdict

import numpy as np

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field

from .execution import runtime
from .policy import MeshBudget


def _metadata(t, layout):
    k = t.kind
    nv = t.integration.positions.shape[1]

    def part(key, count):
        offset = layout[key]
        return layout[offset : offset + count]

    flags = part(Field.particle_flags, nv)
    prescribed = (flags & 2) != 0
    groups = flags >> 2
    masked = (
        part(Field.collision_vertex_mask, nv) != 0
        if layout[Field.collision_vertex_mask]
        else np.ones(nv, bool)
    )
    m = t.data.world.model.mpm
    if m is not None and m.fracture is not None:
        # Precompute candidates for the union. The device mask selects the
        # active representation at admission and during history renewal.
        masked[m.nodes:m.fem_offset] = True
    wide = t.Wide[0].numpy()
    tree = t.Tree[0].numpy()
    L = t.Dop.shape[1]
    if tree.shape != (2 * L - 1, 4):
        raise ValueError("Invalid mesh tree size")
    flat = []

    def emit(root):
        for child in wide[root, 0]:
            if child < 0:
                continue
            _, _, end, id0 = tree[child]
            pos = len(flat)
            flat.append(None)
            if id0 < 0:
                emit(child)
            flat[pos] = (child, id0, end, len(flat))

    emit(0)
    if sorted(int(x[1]) for x in flat if x[1] >= 0) != list(range(L)):
        raise ValueError("Wide tree must cover each primitive once")
    ids = (
        part(Field.surface_edge_indices, L * 4).reshape(-1, 4)[:, 2:]
        if k
        else part(Field.surface_tri_indices, L * 3).reshape(-1, 3)
    )

    def items(v):
        f = masked[v].all(1).astype("i") + 2 * prescribed[v].all(1)
        group = groups[v[:, 0]]
        f |= np.where((groups[v] == group[:, None]).all(1), group << 2, 0)
        return np.column_stack((np.pad(v, ((0, 0), (0, 3 - v.shape[1]))), f))

    m = items(ids)
    if not k:
        m = np.vstack([m, items(np.arange(nv)[:, None])])
    Q = t.QueryPlan[0, : L if k else layout[Field.collision_vertex_count]].numpy()
    Q[:, 1] -= 1
    if not ((Q[:, 0] >= 0) & (Q[:, 0] < (L if k else nv))).all():
        raise ValueError("Invalid query primitive")
    if k and (
        np.any(Q[:, 1] < 0)
        or np.any(Q[:, 1] >= len(tree))
        or not np.array_equal(tree[Q[:, 1], 3], Q[:, 0])
        or not np.all(np.bincount(Q[:, 0], minlength=L) == 1)
    ):
        raise ValueError("Edge queries must cover each leaf exactly once")
    return tuple(np.ascontiguousarray(a, np.int32) for a in (flat, m, Q))


class PageTable:
    """Both forced passes start a fresh page generation."""

    def __init__(self, t):
        d = t.data
        fields = (d.control, d.node_dirty, d.Free, d.Pages, d.State, d.Heads,
                  d.Lengths, d.Changed, d.Mask, d.Counts, t.integration.status)
        if (any(not v.is_contiguous() or v.element_size() != 4 for v in fields)
                or d.Pages.shape[-1] != 3 or d.Mask.shape[-1] != 32 or d.Mask.data_ptr() % 16):
            raise ValueError("Invalid mesh page layout")
        ctrl, dirty, free, pages, state, heads, lengths, changed, mask, counts, status = (
            tensor.cute_flat for tensor in fields
        )
        kernels = programs().solver._schedule.control
        budget = d.world.mesh_budget
        self.clear = gpu.BoundLaunch(
            kernels.clear, ctrl, dirty, free, pages, state, mask, status,
            min(256, budget.workers(8 * d.Counts.shape[1])),
        )
        self.allocate = gpu.BoundLaunch(
            kernels.allocate, ctrl, pages, state, heads, lengths, changed, mask, counts,
            status, t.integration.integers.cute_flat, d.triangles, t.integration.positions.shape[1],
            d.capacity, budget.workers(d.Counts.shape[1]),
        )


class LocalRows:
    """Per-world broad-phase storage shared across consecutive forced passes."""

    def __init__(self, tree, env, items, plan, previous, stats, *, incremental=False):
        nl, nq = tree.Dop.shape[1], plan.shape[0]
        # Keep validation work linear for large meshes. Coarser target groups
        # can invalidate extra rows but cannot suppress a rebuild.
        groups = min(tree.data.world.mesh_budget.share, 64, (nl + 127) // 128)
        # Incremental edges accumulate swept bounds across outer iterations.
        # An overflowing row is still fully emitted, but cannot be reused.
        limit = 64 if incremental and tree.kind == 1 else 32
        width = min(limit, tree.data.capacity // nq)
        if previous is None:
            self.storage = (
                gpu.zeros((nl, 6)),  # target reference boxes
                gpu.empty((groups, 6)),  # changed target regions
                gpu.zeros((nq, 8)),  # query certificates
                gpu.empty((nq, width, 2), dtype=gpu.int32),
            )
        else:
            self.storage = previous.storage
        self.stats = stats
        # CUDA Graph captures raw pointers. Keep both topology tensors alive.
        self.items, self.plan = items, plan
        self.tree, self.scene = tree, env
        self.groups, self.width = groups, width

    def launch(self, spatial, vertices=None, nodes=None):
        tree, d = self.tree, self.tree.data
        ee = bool(tree.kind)
        incremental = vertices is not None
        kernels = programs().solver._schedule.local
        stream = gpu.current_stream().native_handle
        previous, changes, cache, candidates = self.storage
        nl = tree.Dop.shape[1]
        kernels.changed(tree.Bounds.cute_flat, tree.Leaf.cute_flat, previous.cute_flat,
                        changes.cute_flat, nl, self.groups, d.slack, stream)
        kernels.local(ee, bool(spatial and not ee), incremental)(
            *self.scene, self.plan.cute_flat, self.items.cute_flat, tree.integration.integers.cute_flat,
            nl, vertices, nodes, tree.Wide.cute_flat, changes.cute_flat, cache.cute_flat,
            candidates.cute_flat, self.stats.cute_flat, self.width, int(tree.frontier),
            d.world.mesh_budget.workers(len(self.plan), 8), stream,
        )


class GridRows:
    """Share immutable topology across worlds and scratch across serial passes only."""

    def __init__(self, tree, scene, items, plan, order, bins, cell, warps, work):
        self.tree, self.scene = tree, scene
        self.kind = tree.kind
        self.items, self.plan, self.order, self.work = items, plan, order, work
        self.bins, self.cell, self.warps = bins, cell, warps

    def launch(self, spatial, vertices=None, nodes=None):
        if not len(self.plan):
            return
        kernels = programs().solver._schedule.grid
        stream = gpu.current_stream().native_handle
        tree, work, nl = self.tree, self.work, len(self.order)
        budget = tree.data.world.mesh_budget
        ee = bool(self.kind)
        changed = None if ee else nodes
        grouped = self.bins == 0
        if not grouped or changed is not None:
            work[:self.bins + 2].zero_()
        kernels.build(grouped, changed is not None)(
            tree.Bounds.cute_flat, tree.data.control.cute_flat, self.order.cute_flat,
            work.cute_flat, self.bins, self.cell, changed, budget.workers(nl), stream,
        )
        kernels.search(ee, bool(spatial and not ee), nodes is not None, self.warps, grouped)(
            *self.scene, self.plan.cute_flat, self.items.cute_flat, tree.integration.integers.cute_flat,
            nl, vertices, nodes, work.cute_flat, self.bins, self.cell,
            budget.query_grid(len(self.plan) * self.warps), stream,
        )


def _grid_words(leaves, bins):
    slot_words = 32 if leaves <= 65536 else 64
    # grid.py stores a count in the padded header and 32 (group, mask)
    # pairs after the leaves for incremental vertex-triangle searches.
    changed_words = 2 * 32
    return (1 + slot_words) * bins + 4 + 16 * ((leaves + 31) // 32) + 8 * leaves + changed_words


def grid_plan(nodes, items, q, positions, pairs, kind, budget: MeshBudget, slack):
    leaf = nodes[nodes[:, 1] >= 0]
    order = np.ascontiguousarray(leaf[:, [1, 0]], np.int32)
    nl = len(order)
    if kind:
        # The edge item has an unused third vertex slot. For each query,
        # skip full Morton groups whose largest node cannot exceed its own.
        # Prefix maxima also handle trees stored out of node-index order.
        items = items.copy()
        own = order[:, 1]
        items[order[:, 0], 2] = np.searchsorted(np.maximum.accumulate(own), own, side="right") // 32
    bins, warps = budget.frontier(nl, len(q), pairs)
    cell = 1.0  # Group-only traversal never hashes.
    if bins:
        # Use actual leaves in Morton order. A change of cell width only
        # changes the split between bins and conservative spill groups.
        points = positions[items[order[:, 0], : 2 if kind else 3]]
        low, high = points.min(axis=1), points.max(axis=1)
        spans = (high - low).max(axis=1)
        boxes = np.ascontiguousarray(np.column_stack((low + high, spans)), dtype=np.float32)
        choices = np.unique(
            np.asarray(np.quantile(spans, (0.5, 0.75, 0.95, 1.0)) + 4 * slack, dtype=np.float32)
        )
        choices = choices[np.isfinite(choices) & (choices > 0)]
        if choices.size:
            cell = runtime().vertex_schedule_cell(
                boxes.ctypes.data, nl, bins, choices.ctypes.data, len(choices)
            )
    return (gpu.tensor(items), gpu.tensor(q), gpu.tensor(order), bins, cell, warps)


class ForcedSearch:
    def __init__(self, passes, spatial):
        trees, calls = zip(*passes, strict=True)
        self.trees, self.spatial = trees, spatial
        self.d, self.g = d, g = trees[0].data, trees[0].integration
        self.table = None
        self.local = None
        self.grid = None
        self.refits, self.queries, filters = zip(*calls, strict=True)
        self.filters = (
            tuple(
                t._bind_search(
                    "terminal_filter",
                    t.kind,
                    128,
                    False,
                    min(
                        d.world.contact_schedule.budget.filter_grid(d.world.contact_grid),
                        (d.capacity + 127) // 128,
                    ),
                    d.slack,
                    d.triangles,
                    t.predict,
                )
                for t in trees
            )
            if spatial
            else filters
        )
        if d.search_delta.strides[-2:] != (4, 1) or d.search_delta.shape[-1] != 4:
            raise ValueError("Mesh search requires four packed motion components per vertex")
        common = (g.positions, d.search_delta, g.settings, d.control, d.query_sizes, d.query_rows, g.status)
        self.scene = [(*(a.cute_flat for a in (t.Bounds, t.Dop, *common)), d.capacity, d.slack)
                      for t in trees]

    def bind_table(self, tables, limits, pad, count):
        # Uncached traversal never needs a guard stream or rejection counters.
        self.branch = gpu.conditional_stream()
        self.count = count  # hits, misses, first tile, early rejects
        self.table, self.limits, self.pad = tables, limits, pad

    def traverse(self):
        self.collect(False)

    def inspect_table(self):
        self.collect(True)

    def collect(self, cached):
        for tree, refit, query, select, env in zip(
            self.trees, self.refits, self.queries, self.filters, self.scene, strict=True
        ):
            if self.grid:
                tree.refit_leaves()
            else:
                refit()
            if cached:
                pairs = self.table[tree.kind]
                if len(pairs):
                    ee = bool(tree.kind)
                    programs().solver._schedule.bounds.pairs(ee, bool(self.spatial and not ee))(
                        *env, pairs.cute_flat, self.d.world.mesh_budget.workers(len(pairs)),
                        gpu.current_stream().native_handle,
                    )
            elif self.grid:
                self.grid[tree.kind].launch(self.spatial)
            elif self.local is not None:
                self.local[tree.kind].launch(self.spatial)
            else:
                query()
            select()

    def decide(self, handle):
        programs().solver._schedule.bounds.guard(bool(self.spatial))(
            self.g.positions.cute_flat, self.d.search_delta.cute_flat, self.g.settings.cute_flat,
            self.d.control.cute_flat, self.limits.cute_flat, self.d.world.n, self.count.cute_flat,
            self.pad, self.d.slack, handle, gpu.current_stream().native_handle,
        )

    def __call__(self):
        if self.spatial:
            self.d.Sizes.zero_()
            self.d.node_dirty.zero_()
        else:
            self.pages.clear()
        if self.table is None or not gpu.is_current_stream_capturing():
            self.traverse()
        else:
            gpu.graph_switch(self.branch, self.decide, (self.inspect_table, self.traverse))
        if not self.spatial:
            self.pages.allocate()


def _pair_audit(budget, queue, sizes, capacity, counts):
    """Bind one independent comparison buffer per queue, retained through graph capture."""
    slots = gpu.empty(2 << (2 * capacity - 1).bit_length(), dtype=gpu.int64)
    # The native audit accepts [VT, EE]. Incremental queries supply one
    # forward queue at a time, with an empty second lane.
    lanes = gpu.zeros(2, dtype=gpu.int32) if sizes.numel() == 1 else sizes

    def visit(index):
        if lanes is not sizes:
            lanes[:1].copy_(sizes)
        if index == 0:
            slots.zero_()
        programs().solver._schedule.control.visit(
            queue.cute_flat, lanes.cute_flat, capacity, slots.cute_flat, counts.cute_flat,
            index, min(64, budget.workers(capacity)), gpu.current_stream().native_handle,
        )

    return visit


def _checked_keys(phase, rows):
    if any(native != scheduled or errors for native, scheduled, errors in rows):
        raise RuntimeError(f"Hybrid DAT {phase} VT/EE candidates differ {rows}")
    return rows


def _local_counts(rows):
    result = []
    for hits, misses, overflow in rows.tolist():
        result.append(dict(reused=hits, rebuilt=misses, overflow=overflow))
    return result


class PageCache:
    """Schedule incremental BVH and page work after the anchor generation."""

    def __init__(self, budget, counters, contact_grid):
        self.budget = budget
        self.response_grid = budget.response_grid(contact_grid)
        self.cache = counters["cache"]
        self.page_grids = None

    def incremental(self, guard, stages, *, queues=None, publish=None):
        """Use the same coverage publication logic inside and outside graphs."""
        stream = gpu.conditional_stream()
        guard.data.rebuild_stats = self.cache
        limit = 0
        if queues is not None:
            # Above one page per primary on average use the full share.
            limit = guard.data.Counts.shape[1]
            small, large, combined = queues

        def rebuild():
            for stage in stages:
                stage()
            if queues is not None:
                combined()

        if publish is None:
            publish = guard._bind_search("publish_incremental", limit, 0, refresh=False)
            eager_publish = guard._bind_search("coverage_publish", 0, guard.prepared)
        else:
            eager_publish = publish

        def dispatch():
            if not gpu.is_current_stream_capturing():
                eager_publish()
                rebuild()
            elif queues is not None:
                gpu.graph_switch(stream, publish.with_handle, (small, rebuild, large))
            else:
                with gpu.conditional(gpu.ConditionalMode.IF, stream, publish.with_handle):
                    rebuild()

        return dispatch


class MeshSearch(PageCache):
    """One frame owns an anchor page generation and a disposable terminal queue."""

    def __init__(self, audit, budget, counters, contact_grid):
        super().__init__(budget, counters, contact_grid)
        self.audit = audit
        self.stages = {}
        self.reason = "uncaptured"
        self.incremental_audit = set()
        self.incremental_rows = None
        self.counters = counters

    @property
    def anchor_grid(self):
        """The anchor binding chooses the route for all intermediate searches."""
        return self.stages["anchor"].grid

    def validate(self, *, global_ccd=False):
        # Standalone ACCD always uses the anchor and incremental queues.
        if global_ccd:
            if self.stages.keys() != {"anchor"}:
                raise RuntimeError("Global CCD needs a single mesh anchor binding")
            return
        if self.stages.keys() != {"anchor", "terminal"}:
            raise RuntimeError("Mesh Hybrid DAT needs both anchor and terminal bindings")

    def forced(self, passes, reference, broad, *, spatial):
        name = "terminal" if spatial else "anchor"
        if name in self.stages:
            raise RuntimeError(f"Duplicate {name} search binding")
        job = self.stages[name] = ForcedSearch(passes, spatial)
        if not spatial:
            job.pages = PageTable(job.trees[0])
        fast = (job,) if spatial else (job, broad)
        if not self.audit:
            return fast
        return self._compare(job, (*reference, broad), fast, self.counters[name + "_keys"])

    @staticmethod
    def _compare(job, native, fast, counts):
        d = job.d
        visit = _pair_audit(d.world.mesh_budget, d.Queue, d.Sizes, d.capacity, counts)

        def compare():
            # Refits reset the query counts. Repeat from identical positions,
            # preserving the status word, coverage publication and live settings.
            for launch in native:
                launch()
            visit(0)
            d.control[:, 1:2].zero_()
            d.Counts.zero_()
            for launch in fast:
                launch()
            visit(1)

        return (compare,)

    def incremental_query(self, tree, native):
        """The grow pass has updated the tree and cleared the live query counter."""
        kind, data = tree.kind, tree.data
        if self.audit:
            self.incremental_audit.add(kind)
            check = _pair_audit(
                self.budget, data.query_rows, data.query_sizes, data.capacity, self.counters["incremental_keys"][kind]
            )

        def launch():
            job = self.stages["anchor"]
            if not job.grid and self.incremental_rows is None:
                return native()
            if self.audit:
                native()
                check(0)
                data.query_sizes.zero_()
            rows = job.grid if job.grid else self.incremental_rows
            rows[kind].launch(False, data.vertex_dirty.cute_flat,
                              data.node_dirty.view(-1)[tree.node_offset:].cute_flat)
            if self.audit:
                check(1)

        return launch

    def report(self, counters):
        clean, dirty, dense = counters["cache"][0].tolist()
        info = dict(route=self.reason, cache=[clean, dirty])
        if self.page_grids is not None:
            info["page_grids"] = dict(blocks=list(self.page_grids), dense_reuse=dense)
        grid = self.anchor_grid
        if grid:
            info["grid_queries"] = [dict(bins=q.bins, cell=q.cell, warps=q.warps) for q in grid]
        if self.incremental_rows is not None:
            info["incremental_local"] = _local_counts(counters["incremental_local"])
        if self.incremental_audit:
            rows = [counters["incremental_keys"][k, 0].tolist() for k in sorted(self.incremental_audit)]
            info["incremental_keys"] = _checked_keys("incremental", rows)
        for name, stage in self.stages.items():
            if self.audit:
                info[name + "_keys"] = _checked_keys(name, counters[name + "_keys"].tolist())
            if stage.local is not None:
                info[name + "_local"] = _local_counts(counters[name + "_local"])
            if stage.table:
                hits, misses, _, early = counters[name].tolist()
                info[name] = dict(
                    checks=hits + misses,
                    misses=misses,
                    first_tile_rejects=early,
                    pairs=[arr.shape[0] for arr in stage.table],
                )
        return info


def prepare_tables(schedules):
    """Build once per identical collision topology and static eligibility mask."""
    groups = defaultdict(list)
    for schedule in schedules:
        anchor = schedule.stages["anchor"]
        trees = anchor.trees
        if (
            tuple(t.kind for t in trees) != (0, 1)
            or any(t.Dop.shape[1] < 2 for t in trees)
            or anchor.d.slack == 0
            or schedule.budget.direct_search(anchor.d.world)
        ):
            schedule.reason = "traversal"
            continue
        # Shared BVH pointers identify query order, the model owns static exclusions.
        key = (
            anchor.d.world.input_key,
            anchor.d.capacity,
            anchor.d.slack,
            tuple((t.Wide.data_ptr(), t.QueryPlan.data_ptr()) for t in trees),
        )
        groups[key].append(schedule)
    for group in groups.values():
        reason = _bind_group(group)
        for schedule in group:
            schedule.reason = reason
    for schedule in schedules:
        if not schedule.audit:
            for tree in schedule.stages["anchor"].trees:
                tree.prepare_growth(bool(schedule.anchor_grid))


def _capture_envelope(group):
    """Use one real pose for cell sizing and the union for conservative coverage."""
    anchor = group[0].stages["anchor"]
    positions = low = high = anchor.g.positions[0].numpy()
    # Read the live search margins once. Stream poses one at a time to keep
    # temporary memory independent of the number of full meshes in the group.
    jobs = [schedule.stages["anchor"] for schedule in group]
    margins = [job.g.settings[0, 1:2] for job in jobs]
    values = (gpu.stack(margins) if len(margins) > 1 else margins[0]).numpy()
    pad = float(values.max()) + 2 * anchor.d.slack
    for job in jobs[1:]:
        x = job.g.positions[0].numpy()
        low, high = np.minimum(low, x), np.maximum(high, x)
    # Use the physical cache margin in model units. Coverage is always
    # certified at replay, including changes to the live contact radius.
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("Nonfinite mesh coordinates at capture")
    radius = anchor.d.slack
    pad = float(np.nextafter(np.float32(pad), np.float32(np.inf)))
    limits = np.ascontiguousarray(np.column_stack((low - radius, high + radius)), dtype="f")
    return positions, limits, pad


def _filter_rigid_pairs(pairs, items, kind, layout):
    """Remove self pairs and excluded links before uploading the shared table."""
    bodies = int(layout[Field.body_count])
    if not bodies or not len(pairs):
        return pairs.copy()  # Drop the unused tail of the capture buffer.
    owners = layout[layout[Field.vertex_body] :][: layout[Field.vertex_count]]
    left = items[pairs[:, 0], :2] if kind else pairs[:, :1]
    right = items[pairs[:, 2], : 2 if kind else 3]
    links = owners[np.column_stack((left, right))]
    a, b = links[:, 0], links[:, -1]
    reject = (a >= 0) & (links == a[:, None]).all(1)
    offset = int(layout[Field.body_collision_filter])
    if offset > 0:
        rigid = (a >= 0) & (b >= 0)
        excluded = layout[offset : offset + bodies * bodies].reshape(bodies, bodies)
        reject[rigid] |= excluded[a[rigid], b[rigid]] != 0
    return pairs[~reject]


def _candidate_tables(schedule, topology, layout, limits, pad):
    """Bound storage by one world's buffers. Discard both tables on either overflow."""
    stage = schedule.stages["anchor"]
    buffers = [stage.d.query_rows]
    for job in schedule.stages.values():
        for tree in job.trees:
            buffers.extend((tree.Bounds, tree.Wide, tree.Dop, tree.Tree, tree.QueryPlan))
    remaining = sum(b.numel() * b.element_size() for b in {b.data_ptr(): b for b in buffers}.values())
    pair_bytes = 4 * np.dtype(np.int32).itemsize
    tables = []
    for tree, (nodes, items, q) in zip(stage.trees, topology, strict=True):
        capacity = min(remaining // pair_bytes, len(q) * tree.Dop.shape[1], np.iinfo(np.int32).max)
        storage = np.empty((capacity, 4), np.int32)
        n = runtime().vertex_schedule_prepare(
            nodes.ctypes.data,
            items.ctypes.data,
            q.ctypes.data,
            limits.ctypes.data,
            len(q),
            tree.Dop.shape[1],
            len(nodes),
            tree.kind,
            pad,
            storage.ctypes.data,
            capacity,
        )
        if n < 0:
            return None
        pairs = _filter_rigid_pairs(storage[:n], items, tree.kind, layout)
        remaining -= pairs.nbytes
        tables.append(pairs)
        del storage
    return tables


def _bind_group(group):
    """Share immutable inputs, leaving live queues and scratch private to each world."""
    first = group[0]
    stage = first.stages["anchor"]
    positions, limits, pad = _capture_envelope(group)
    layout = stage.g.integers[0].numpy()
    topology = [_metadata(tree, layout) for tree in stage.trees]
    tables = _candidate_tables(first, topology, layout, limits, pad)
    use_grid = all(first.budget.supports_grid(len(q), stage.d.capacity) for _, _, q in topology)
    if tables is None:
        if not use_grid:
            return "capacity"
    else:
        if any(len(t) == 0 for t in tables):
            return "empty"
        device_tables = [gpu.tensor(t) for t in tables]
        device_limits = gpu.tensor(limits)
        for schedule in group:
            for name, job in schedule.stages.items():
                job.bind_table(device_tables, device_limits, pad, schedule.counters[name])

    if use_grid:
        plans = [
            grid_plan(
                nodes,
                items,
                q,
                positions,
                None if tables is None else len(tables[k]),
                k,
                first.budget,
                stage.d.slack,
            )
            for k, (nodes, items, q) in enumerate(topology)
        ]
        # Match grid.py. Only leaf indices are narrowed, never counts or node IDs.
        words = max(_grid_words(len(order), bins) for _, _, order, bins, _, _ in plans)
        for schedule in group:
            work = gpu.empty(words, dtype=gpu.int32)
            for job in schedule.stages.values():
                job.grid = [GridRows(t, job.scene[t.kind], *plans[t.kind], work) for t in job.trees]
        return "live-grid" if tables is None else "guarded-grid"

    if not all(0 < len(q) <= stage.d.capacity for _, _, q in topology):
        return "guarded"
    local = [(gpu.tensor(items), gpu.tensor(q)) for _, items, q in topology]
    for schedule in group:
        shared = None
        for name, job in schedule.stages.items():
            stats = schedule.counters[name + "_local"]
            job.local = [
                LocalRows(
                    t, job.scene[t.kind], *local[t.kind], shared[t.kind] if shared else None, stats[t.kind]
                )
                for t in job.trees
            ]
            shared = job.local
        # Incremental bounds only grow within a frame. Sharing their rows
        # with freshly refit trees invalidates the terminal certificates.
        anchor = schedule.stages["anchor"]
        schedule.incremental_rows = [
            LocalRows(
                t,
                anchor.scene[t.kind],
                *local[t.kind],
                None,
                schedule.counters["incremental_local"][t.kind],
                incremental=True,
            )
            for t in anchor.trees
        ]
    return "guarded"


def cell_queries(world, budget, tri, prev, now, control, head, links, counters, shape, spacing, margin, slots=None):
    """Build the shared Morton/hash frontier and publish per-cell face lists."""
    kernels = programs().solver._schedule.grid
    tree, levels = world.preparation.tree(now, tri, 0)
    n = len(tri)
    bins, queries = budget.cell_frontier(n, shape)
    bounds = gpu.empty((n, 6))
    order = gpu.empty((n, 2), dtype=gpu.int32)
    work = gpu.empty(_grid_words(n, bins), dtype=gpu.int32)
    if control is None:
        control = gpu.ones(1, dtype=gpu.int32)
    workers = budget.workers(n)
    sample = membership = head[:0]
    if slots is not None:
        sample = slots
        membership = world.integers[int(world.header[Field.collision_vertex_mask]):]
    yield gpu.BoundLaunch(
        kernels.swept, prev.cute_flat, now.cute_flat, tri.cute_flat, tree.cute_flat,
        levels[0].cute_flat, control.cute_flat, bounds.cute_flat, order.cute_flat,
        sample.cute_flat, membership.cute_flat, *shape, spacing, margin, workers,
    )
    if bins:
        yield work[:bins + 2].zero_
    yield gpu.BoundLaunch(
        kernels.build(not bins, False), bounds.cute_flat, control.cute_flat, order.cute_flat,
        work.cute_flat, bins, 4.0, None, workers,
    )
    yield gpu.BoundLaunch(
        kernels.cells, work.cute_flat, control.cute_flat, head.cute_flat, links.cute_flat,
        counters.cute_flat, *shape, n, bins, queries,
    )
