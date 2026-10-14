# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Dynamic-radius search cache storage and grouped query dispatch."""

from dataclasses import dataclass

from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for, bind


class GroupedCache:
    """Storage/dispatch adapter owned by SearchCache; all tensors enter snapshots."""

    def __init__(self, batch, cache):
        self.batch, self.cache = (batch, cache)
        self.level_maps = []
        self.query_plans = {}
        w = batch.worlds[0]
        self.triangles = len(w.model.collision_triangles)
        self.groups = max(1, self.triangles + len(w.model.collision_edges))
        W, P, G = (batch.size, cache.capacity, self.groups)
        pages = (P + 15) // 16 + G
        self.raw = gpu.empty((W, P, 4), dtype=gpu.int32, device="cuda")
        self.canonical = gpu.empty((W, pages * 16, 4), dtype=gpu.int32, device="cuda")
        self.queue = gpu.empty((W, P, 2), dtype=gpu.int32, device="cuda")
        self.counts = gpu.empty((W, G), dtype=gpu.int32, device="cuda")
        self.heads = gpu.full((W, G), -1, dtype=gpu.int32, device="cuda")
        self.lengths = gpu.zeros_like(self.heads)
        self.mask = gpu.zeros((W, G, 32), dtype=gpu.int32, device="cuda")
        self.changed = gpu.zeros_like(self.heads)
        self.pages = gpu.empty((W, pages, 3), dtype=gpu.int32, device="cuda")
        self.free = gpu.empty((W, pages), dtype=gpu.int32, device="cuda")
        self.page_state = gpu.zeros((W, 3), dtype=gpu.int32, device="cuda")
        self.sizes = gpu.zeros((W, 2), dtype=gpu.int32, device="cuda")
        jobs = max((w.n + 127) // 128, min((P + 127) // 128, max(1, 128 // W)), 1)
        for name, operation in (
            ("commit", "group_commit_program"),
            ("scatter", "group_scatter_program"),
            ("filter_kernel", "group_filter_program"),
        ):
            filtering = name == "filter_kernel"
            kernel = load_kernel(
                "contact.dat_cache." + operation,
                128,
                **({"analytic": w.model.analytic_collision} if filtering else {}),
            )
            views = {0: (W, w.ni)}
            if filtering:
                views.update({1: (W, w.n, 3), 2: (W, 14), 11: (W, 14)})
            setattr(
                self, name, bind(kernel, views=views, scalars=(jobs, self.triangles))
            )
        self.prefix = load_kernel("contact.dat_cache.group_prefix_tiles_program", 256)
        self.prefix_offsets = bind(
            load_kernel("contact.dat_cache.group_prefix_offsets_program", 256),
            scalars=(P,),
        )
        self.storage_names = (
            "raw",
            "canonical",
            "queue",
            "counts",
            "heads",
            "lengths",
            "mask",
            "changed",
            "pages",
            "free",
            "page_state",
            "sizes",
        )
        for name in self.storage_names:
            batch.storage["grouped_" + name] = getattr(self, name)

    def query(self, index, rows=None, sizes=None):
        b, c = (self.batch, self.cache)
        w = b.worlds[0]
        kind, nn, _ = w.tree_specs[index]
        offset = sum((x[1] for x in w.tree_specs[:index]))
        ne = len(w.model.collision_edges)
        # Both rank order and subtree intervals depend only on immutable BVH
        # topology. Reuse them for prediction and every dirty query.
        from vertex_lab.contact.preparation import query_plan as prepare_query_plan

        query_count = int(w.header[Field.collision_vertex_count])
        if index not in self.query_plans:
            self.query_plans[index] = w.preparation.get(
                "query-plan",
                (tuple(world.input_key for world in b.worlds), index),
                lambda: prepare_query_plan(b, index),
            ).clone()
        query_plan = self.query_plans[index]
        traverse = bind(
            load_kernel(
                "contact.dat_queries.group_query_program",
                kind,
                b.curved,
                128,
                analytic=w.model.analytic_collision,
            ),
            scalars=(query_count if kind == 0 else ne, offset, query_plan),
        )
        jobs = max(1, ((w.n if kind == 0 else ne) + 127) // 128)
        if w.n <= 1024:
            jobs = max(jobs, min((c.capacity + 127) // 128, max(1, 128 // b.size)))
        filt = bind(
            load_kernel(
                "contact.dat_queries.group_pair_filter_program",
                kind,
                128,
                analytic=w.model.analytic_collision,
            ),
            scalars=(jobs, self.triangles, b.search_delta),
        )
        owner = self

        class Query:
            def __init__(self):
                self.traverse, self.pair_filter = traverse, filt
                self.plan = query_plan
                self.rows = (
                    rows
                    if rows is not None
                    else gpu.empty(
                        (b.size, c.capacity, 2), dtype=gpu.int32, device="cuda"
                    )
                )
                self.sizes = (
                    sizes
                    if sizes is not None
                    else gpu.zeros((b.size,), dtype=gpu.int32, device="cuda")
                )

                values = dict(
                    I=b.args[0].view(b.size, w.ni),
                    F=b.args[1].view(b.size, w.nf),
                    Q=c.anchor,
                    Rest=b.rest.view(b.size, w.n, 3),
                    Count=b.count.view(b.size, 3),
                    Keys=b.keys.view(b.size, w.cap, 2),
                    Settings=b.dat_settings.view(b.size, 14),
                    Tree=b.trees[index][0].view(b.size, nn, 4),
                    Bounds=b.trees[index][1].view(b.size, nn, 2, 3),
                    Cache=c.pairs,
                    Axes=c.axes,
                    Dirty=c.vertex_dirty,
                    NodeDirty=c.node_dirty,
                    Control=c.control,
                    slack=c.slack,
                    QueryLeafPairs=self.rows,
                    QueryRows=self.rows,
                    QuerySizes=self.sizes,
                    GroupOfRaw=owner.queue,
                    GroupCounts=owner.counts,
                    Physical=b.settings.view(b.size, 14),
                    Delta=b.search_delta,
                )
                self.inputs = {
                    (name, predict): arguments_for(
                        kernel,
                        values
                        | dict(
                            predict=predict,
                            Motion=motion,
                        ),
                    )
                    for name, kernel, motion in (
                        ("traverse", traverse, b.search_motion),
                        ("pair_filter", filt, b.cache_motion),
                    )
                    for predict in (0, 1)
                }

            def __call__(self, predict):
                self.traverse(*self.inputs["traverse", predict])
                self.pair_filter(*self.inputs["pair_filter", predict])

        return Query()

    def build_geometry(self, dat_geometry):
        self.kernels = {}
        b = self.batch
        w = b.worlds[0]
        W = b.size
        for kind in (0, 1):
            self.kernels[kind] = bind(
                load_kernel(
                    "contact.dat_geometry.prediction_geometry_program",
                    kind,
                    w.model.analytic_collision,
                ),
                views={
                    0: (W, b.dat_i.shape[1]),
                    1: (W, w.nf),
                    2: (W, w.n, 3),
                    3: (W, 3),
                    4: (W, w.cap, 2),
                    5: (W, 14),
                    10: (W, 14),
                },
            )

        values = {
            "I": b.args[0].view(W, w.ni),
            "Q": b.args[2].view(W, w.n, 3),
            "Settings": b.settings.view(W, 14),
            "Failure": b.count.view(W, 3),
            "Dirty": self.cache.vertex_dirty,
            "NodeDirty": self.cache.node_dirty,
            "Control": self.cache.control,
            "State": self.page_state,
            "Motion": b.search_motion,
            "PhysicalSettings": b.settings.view(W, 14),
            "Physical": b.settings.view(W, 14),
            "predict": 0,
        }
        values.update(
            {
                name.title(): getattr(self, name)
                for name in (
                    "canonical",
                    "heads",
                    "lengths",
                    "mask",
                    "changed",
                    "pages",
                    "free",
                    "raw",
                    "queue",
                    "counts",
                    "sizes",
                )
            }
        )
        self.call_args = {
            name: arguments_for(getattr(self, name), values)
            for name in (
                "commit",
                "prefix",
                "prefix_offsets",
                "scatter",
                "filter_kernel",
            )
        }
        acceptance = b.relative_accept
        values.update(
            I=b.dat_i,
            F=b.args[1].view(W, w.nf),
            Count=b.storage["count"],
            Keys=b.storage["keys"],
            DATGeometry=dat_geometry,
            D=b.args[3].view(W, w.n, 3),
            Factors=b.args[4].view(W, w.n),
            Curve=b.curve,
            BodyFactors=b.body_factor,
            Coefficients=acceptance.coefficients,
            Previous=acceptance.previous,
            Next=acceptance.next,
            Active=acceptance.active,
            ActiveCount=acceptance.active_count,
            Status=b.storage["count"],
            BodyPose=b.body_pose,
            BodyMotion=b.body_motion,
        )
        self.geometry_args = {
            key: arguments_for(kernel, values) for key, kernel in self.kernels.items()
        }

    def __call__(self):
        for name in ("prefix", "prefix_offsets", "scatter", "filter_kernel"):
            getattr(self, name)(*self.call_args[name])
        for key, kernel in self.kernels.items():
            kernel(*self.geometry_args[key])

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size() for t in self.level_maps) + sum(
            getattr(self, name).numel() * 4 for name in self.storage_names
        )


class SearchCache:
    def __init__(self, batch, slack, capacity):
        w = batch.worlds[0]
        self.slack = float(slack)
        self.capacity = capacity or w.model.search_capacity
        self.anchor = gpu.zeros((batch.size, w.n, 3), device="cuda")
        self.saved_settings = gpu.zeros((batch.size, 14), device="cuda")
        self.control = gpu.zeros((batch.size, 6), dtype=gpu.int32, device="cuda")
        self.prepared = False

        self.grouped = GroupedCache(batch, self)
        self.pairs = self.grouped.raw
        self.axes = self.pairs.view(gpu.float32)
        self.completion_tile = 256
        self.guard_partial = gpu.empty(
            (batch.size, (w.n + self.completion_tile - 1) // self.completion_tile, 2),
            dtype=gpu.int32,
            device="cuda",
        )
        total_nodes = sum((spec[1] for spec in w.tree_specs))
        self.vertex_dirty = gpu.zeros((batch.size, w.n), dtype=gpu.int32, device="cuda")
        self.node_dirty = gpu.zeros(
            (batch.size, total_nodes), dtype=gpu.int32, device="cuda"
        )
        self.guards = {force: CacheGuard(batch, self, force) for force in (False, True)}
        node_offset = 0
        self.trees = []
        for (kind, nn, lengths), (nodes, bounds, refits, _) in zip(
            w.tree_specs, batch.trees
        ):
            from vertex_lab.contact.preparation import parents

            parent = parents(nodes.reshape(batch.size, nn, 4))
            bounds[:, 0].fill_(float("inf"))
            bounds[:, 1].fill_(-float("inf"))
            query = self.grouped.query(
                len(self.trees),
                None if not self.trees else self.trees[0][2].rows,
                None if not self.trees else self.trees[0][2].sizes,
            )
            spec = TreeLayout(
                kind,
                w.n,
                w.ni,
                nn,
                lengths[0],
                batch.size,
                node_offset,
                128,
                batch.curved,
                w.model.analytic_collision,
            )
            small = (1 << (nn - 1).bit_length()) * 28 <= gpu.device_properties(
                batch.args[2].device
            ).shared_memory_per_block
            extra = ()
            if small:
                level_map = gpu.cat(
                    [ids.reshape(batch.size, -1) for _, ids in refits], dim=1
                ).contiguous()
                self.grouped.level_maps.append(level_map)
                extra = (level_map,)
            grow = spec.grow(tuple(lengths) if small else None)
            refits[-1] = (
                spec.refit(w.nf, lengths[-1], len(lengths) == 1),
                refits[-1][1],
            )
            query.grow_args = (
                batch.args[0],
                self.anchor.flatten(0, 1),
                nodes,
                refits[0][1],
                parent,
                bounds,
                self.vertex_dirty,
                self.node_dirty,
                self.control,
                self.slack,
                query.sizes,
                batch.search_delta,
                *extra,
            )
            query.refit_args = {
                predict: tuple(
                    (
                        *batch.args[:3],
                        nodes,
                        ids,
                        bounds,
                        predict,
                        *((query.sizes,) if level == len(refits) - 1 else ()),
                        batch.search_delta,
                    )
                    for level, (_, ids) in enumerate(refits)
                )
                for predict in (0, 1)
            }
            self.trees.append((parent, grow, query))
            node_offset += nn
        self.emit = self.grouped
        batch.storage.update(
            search_query_rows=(
                self.trees[0][2].rows if self.trees else self.emit.queue
            ),
            search_query_sizes=(
                self.trees[0][2].sizes if self.trees else self.emit.sizes
            ),
            search_geometry_rows=self.emit.queue,
            search_geometry_sizes=self.emit.sizes,
        )

    def refresh(self, batch, predict, force):
        if self.prepared:
            self.guards[force].publish()
        else:
            self.guards[force]()
        self.prepared = False
        self.grouped.commit(*self.grouped.call_args["commit"])
        for (_, _, refits, _), (_, grow, query) in zip(batch.trees, self.trees):
            if force:
                for (kernel, _), args in zip(refits, query.refit_args[predict]):
                    kernel(*args)
            else:
                grow(*query.grow_args)
            query(predict)
        self.emit()

    @property
    def bytes(self):
        tensors = [
            self.anchor,
            self.saved_settings,
            self.control,
            self.vertex_dirty,
            self.node_dirty,
            self.guard_partial,
        ]
        tensors += [parent for parent, _, _ in self.trees]
        if self.trees:
            tensors += [self.trees[0][2].rows, self.trees[0][2].sizes]
        return sum((t.numel() * t.element_size() for t in tensors)) + self.emit.bytes


class CacheGuard:
    def __init__(self, batch, cache, force):
        w, W = batch.worlds[0], batch.size
        self.tiles = bind(
            load_kernel(
                "contact.search_guard.dat_guard_tiles_program",
                cache.completion_tile,
                batch.curved,
                w.model.analytic_collision,
            ),
            scalars=(int(force), 1),
        )
        self.arguments = arguments_for(
            self.tiles,
            dict(
                Q=batch.args[2].view(W, w.n, 3),
                D=batch.args[3].view(W, w.n, 3),
                Delta=batch.search_delta,
                Motion=batch.search_motion,
                CachedMotion=batch.cache_motion,
                Anchor=cache.anchor,
                Settings=batch.dat_settings.view(W, 14),
                Saved=cache.saved_settings,
                Dirty=cache.vertex_dirty,
                Control=cache.control,
                Partial=cache.guard_partial,
                slack=cache.slack,
                Curve=batch.curve,
                I=batch.args[0].view(W, w.ni),
                F=batch.args[1].view(W, w.nf),
                Pose=batch.body_pose,
                BodyMotion=batch.body_motion,
            ),
        )

    def __call__(self):
        self.tiles(*self.arguments)
        self.publish()


@dataclass(frozen=True)
class TreeLayout:
    kind: int
    n: int
    ni: int
    nn: int
    leaves: int
    worlds: int
    node_offset: int
    tile: int = 128
    curved: bool = False
    analytic: bool = False

    def grow(self, level_lengths=None):
        W, n, nn = self.worlds, self.n, self.nn
        views = {
            0: (W, self.ni),
            1: (W, n, 3),
            2: (W, nn, 4),
            3: (W, self.leaves),
            5: (W, nn, 2, 3),
        }
        if level_lengths is None:
            operation, choices = "warp", (self.kind, self.tile, self.curved)
            scalars = (self.node_offset,)
        else:
            operation, choices = "small", (self.kind, self.curved, True)
            ranges = gpu.tensor(
                [
                    (count, sum(level_lengths[:level]))
                    for level, count in enumerate(level_lengths)
                ],
                dtype=gpu.int32,
                device="cuda",
            )
            scalars = (ranges, self.node_offset)
        return bind(
            load_kernel(
                "contact.dat_queries.query_grow_" + operation + "_program",
                *choices,
                analytic=self.analytic,
            ),
            views=views,
            scalars=scalars,
        )

    def refit(self, nf, count, leaf):
        W, n, nn = self.worlds, self.n, self.nn
        return bind(
            load_kernel(
                "contact.spatial.refit_program",
                self.kind,
                leaf,
                self.tile,
                self.curved,
                analytic=self.analytic,
                clear_query=True,
            ),
            views={
                0: (W, self.ni),
                1: (W, nf),
                2: (W, n, 3),
                3: (W, nn, 4),
                4: (W, count),
                5: (W, nn, 2, 3),
            },
        )
