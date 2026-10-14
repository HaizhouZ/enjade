# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Dynamic-radius search cache storage and grouped query dispatch."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

import torch
from dataclasses import fields
from vertex_lab.common.types import ContactSlots
import numpy as np
from vertex_lab.common.types import GeometryState


class GroupedCache:
    """Storage/dispatch adapter owned by SearchCache; all tensors enter snapshots."""

    def __init__(self, batch, cache):
        self.batch, self.cache = (batch, cache)
        self.level_maps = []
        w = batch.worlds[0]
        self.triangles = len(w.model.collision_triangles)
        self.groups = max(1, self.triangles + len(w.model.collision_edges))
        self.wide = max(w.n, len(w.model.collision_edges)) >= 1 << 25
        W, P, G = (batch.size, cache.capacity, self.groups)
        pages = (P + 15) // 16 + G
        self.raw = torch.empty((W, P, 4), dtype=torch.int32, device="cuda")
        self.canonical = torch.empty(
            (W, pages * 16, 4), dtype=torch.int32, device="cuda"
        )
        self.queue = torch.empty((W, P, 2), dtype=torch.int32, device="cuda")
        self.counts = torch.empty((W, G), dtype=torch.int32, device="cuda")
        self.heads = torch.full((W, G), -1, dtype=torch.int32, device="cuda")
        self.lengths = torch.zeros_like(self.heads)
        self.mask = torch.zeros((W, G, 32), dtype=torch.int32, device="cuda")
        self.changed = torch.zeros_like(self.heads)
        self.pages = torch.empty((W, pages, 3), dtype=torch.int32, device="cuda")
        self.free = torch.empty((W, pages), dtype=torch.int32, device="cuda")
        self.page_state = torch.zeros((W, 3), dtype=torch.int32, device="cuda")
        self.sizes = torch.zeros((W, 2), dtype=torch.int32, device="cuda")
        self.commit = bind(
            load_kernel("contact.dat_cache.group_commit_program", self.wide, 128),
            views={0: (W, w.ni)},
            scalars=(
                max(
                    max(1, (w.n + 128 - 1) // 128),
                    min((P + 128 - 1) // 128, max(1, 128 // W)),
                ),
                self.triangles,
            ),
        )
        self.prefix = load_kernel("contact.dat_cache.group_prefix_tiles_program", 256)
        self.prefix_offsets = bind(
            load_kernel("contact.dat_cache.group_prefix_offsets_program", 256),
            scalars=(P,),
        )
        self.scatter = bind(
            load_kernel("contact.dat_cache.group_scatter_program", self.wide, 128),
            views={0: (W, w.ni)},
            scalars=(
                max(
                    max(1, (w.n + 128 - 1) // 128),
                    min((P + 128 - 1) // 128, max(1, 128 // W)),
                ),
                self.triangles,
            ),
        )
        self.filter_kernel = bind(
            load_kernel(
                "contact.dat_cache.group_filter_program",
                self.wide,
                128,
                analytic=w.model.analytic_collision,
            ),
            views={0: (W, w.ni), 1: (W, w.n, 3), 2: (W, 14), 11: (W, 14)},
            scalars=(
                max(
                    max(1, (w.n + 128 - 1) // 128),
                    min((P + 128 - 1) // 128, max(1, 128 // W)),
                ),
                self.triangles,
            ),
        )
        self.prediction = True
        self.first = False
        self.store = None
        self.geometry = None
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
        config = dict(
            worlds=b.size,
            n=w.n,
            ne=ne,
            ni=w.ni,
            nf=w.nf,
            nn=nn,
            cap=w.cap,
            kind=kind,
            cache_cap=c.capacity,
            tile=128,
            analytic=w.model.analytic_collision,
        )
        # Both rank order and subtree intervals depend only on immutable BVH
        # topology. Reuse them for prediction and every dirty query.
        import numpy as np
        from vertex_lab.contact.morton import build_query_plan
        from vertex_lab.contact.morton import query_order

        trees = b.trees[index][0].view(b.size, nn, 4).cpu().numpy()
        query_count = int(w.header[Field.collision_vertex_count])
        # Sort execution identities only. Rigid proxy/body/joint IDs and all
        # persistent contact identities remain unchanged. Preparation is outside
        # capture, and ordering adds no kernels to a step or dirty query.
        query_ids = [
            query_order(world, kind, tree) for world, tree in zip(b.worlds, trees)
        ]
        query_plan = torch.as_tensor(
            np.stack(
                [
                    build_query_plan(
                        tree, ids, 8 if kind == 0 else 2, symmetric=kind == 1
                    )
                    for tree, ids in zip(trees, query_ids)
                ]
            ),
            device="cuda",
        )
        traverse = make_group_query(
            cap=config["cap"],
            kind=config["kind"],
            n=config["n"],
            ne=config["ne"],
            nf=config["nf"],
            ni=config["ni"],
            nn=config["nn"],
            node_offset=offset,
            tile=config["tile"],
            worlds=config["worlds"],
            curved=b.curved,
            query_vertices=query_count,
            query_plan=query_plan,
            analytic=config.get("analytic", False),
        )
        filt = make_group_pair_filter(
            cache_cap=config["cache_cap"],
            cap=config["cap"],
            kind=config["kind"],
            n=config["n"],
            ne=config["ne"],
            nf=config["nf"],
            ni=config["ni"],
            nn=config["nn"],
            tile=config["tile"],
            triangles=self.triangles,
            worlds=config["worlds"],
            search_delta=b.search_delta,
            analytic=config.get("analytic", False),
        )
        owner = self

        class Query:
            def __init__(self):
                self.traverse, self.pair_filter = traverse, filt
                self.plan = query_plan
                self.rows = (
                    rows
                    if rows is not None
                    else torch.empty(
                        (b.size, c.capacity, 2), dtype=torch.int32, device="cuda"
                    )
                )
                self.sizes = (
                    sizes
                    if sizes is not None
                    else torch.zeros((b.size,), dtype=torch.int32, device="cuda")
                )

            def __call__(self, *args):
                self.traverse(
                    *args,
                    self.rows,
                    self.sizes,
                    b.search_motion,
                    b.settings,
                    b.search_delta,
                )
                self.pair_filter(
                    *args,
                    self.rows,
                    self.sizes,
                    owner.queue,
                    owner.counts,
                    b.cache_motion,
                    b.settings,
                )

        return Query()

    def query_initializer(self, kind, constants, sizes, refits=None):
        factory = make_query_refit
        if kind == "grow":
            factory = (
                make_query_grow_small
                if (1 << (constants["nn"] - 1).bit_length()) * 28
                <= torch.cuda.get_device_properties(
                    self.batch.args[2].device
                ).shared_memory_per_block
                else make_query_grow
            )
        extra = ()
        if factory is make_query_grow_small:
            lengths = tuple(ids.numel() // self.batch.size for _, ids in refits)
            level_map = torch.cat(
                [ids.reshape(self.batch.size, -1) for _, ids in refits], dim=1
            ).contiguous()
            assert level_map.shape[1] == constants["nn"]
            self.level_maps.append(level_map)
            extra = (level_map,)
            constants = constants | {"level_lengths": lengths}
        arguments = {
            key: constants[key] for key in ("kind", "n", "ni", "nn", "tile", "worlds")
        }
        if kind == "grow":
            arguments.update(
                leaves=constants["leaves"], node_offset=constants["node_offset"]
            )
            if factory is make_query_grow_small:
                arguments.pop("tile")
                arguments.update(
                    depth=constants["depth"], level_lengths=constants["level_lengths"]
                )
        else:
            arguments.update(
                count=constants["count"], leaf=constants["leaf"], nf=constants["nf"]
            )
        kernel = factory(
            **arguments,
            curved=self.batch.curved,
            analytic=self.batch.worlds[0].model.analytic_collision,
        )

        def run(*args):
            kernel(*args, sizes, self.batch.search_delta, *extra)

        return run

    def build_geometry(self, dat_geometry, store):
        self.geometry, self.store = (dat_geometry, store)
        self.slots = ContactSlots(
            **{
                field.name: store.tensors[field.name]
                for field in fields(ContactSlots)
                if field.name != "degrees"
            },
            degrees=self.batch.storage["degrees"],
        )
        self.kernels = {}
        b = self.batch
        w = b.worlds[0]
        config = dict(
            worlds=b.size,
            n=w.n,
            ni=w.ni,
            nf=w.nf,
            cap=w.cap,
            cache_cap=self.cache.capacity,
            tile=128,
        )
        for kind in (0, 1):
            self.kernels[True, kind] = bind(
                load_kernel(
                    "contact.dat_geometry.prediction_geometry_program",
                    kind,
                    (config | {"ni": b.dat_i.shape[1]})["tile"],
                    b.fused_dat,
                    getattr(b.relative_accept, "cached_projection", False),
                    True,
                    bool(
                        tuple(
                            (
                                w.ni if field == Field.dat_candidates else value
                                for field, value in enumerate(store.layout)
                            )
                        )[Field.shape_geometry]
                    ),
                ),
                views={
                    0: (
                        (config | {"ni": b.dat_i.shape[1]})["worlds"],
                        (config | {"ni": b.dat_i.shape[1]})["ni"],
                    ),
                    1: (
                        (config | {"ni": b.dat_i.shape[1]})["worlds"],
                        (config | {"ni": b.dat_i.shape[1]})["nf"],
                    ),
                    2: (
                        (config | {"ni": b.dat_i.shape[1]})["worlds"],
                        (config | {"ni": b.dat_i.shape[1]})["n"],
                        3,
                    ),
                    3: ((config | {"ni": b.dat_i.shape[1]})["worlds"], 3),
                    4: (
                        (config | {"ni": b.dat_i.shape[1]})["worlds"],
                        (config | {"ni": b.dat_i.shape[1]})["cap"],
                        2,
                    ),
                    5: ((config | {"ni": b.dat_i.shape[1]})["worlds"], 14),
                    10: ((config | {"ni": b.dat_i.shape[1]})["worlds"], 14),
                },
            )

    def retain(self):
        b, c = (self.batch, self.cache)
        self.commit(
            b.args[0],
            c.vertex_dirty,
            c.node_dirty,
            self.canonical,
            self.heads,
            self.lengths,
            self.mask,
            self.changed,
            self.pages,
            self.free,
            self.page_state,
            self.raw,
            self.queue,
            self.counts,
            c.control,
            b.count.view(b.size, 3),
        )

    def __call__(self, state, predict):
        c, b = self.cache, self.batch
        self.prefix(
            c.control,
            self.counts,
            self.heads,
            self.lengths,
            self.changed,
            self.canonical,
            self.pages,
            self.free,
            self.page_state,
            self.raw,
            self.queue,
            b.count.view(b.size, 3),
        )
        self.prefix_offsets(
            c.control,
            self.counts,
            self.heads,
            self.lengths,
            self.changed,
            self.mask,
            self.pages,
            self.free,
            self.page_state,
            b.count.view(b.size, 3),
        )
        self.scatter(
            b.args[0],
            c.vertex_dirty,
            c.control,
            self.raw,
            self.queue,
            self.heads,
            self.mask,
            self.canonical,
            self.pages,
            self.sizes,
        )
        self.filter_kernel(
            state.integers,
            state.positions,
            state.settings,
            c.control,
            self.canonical,
            self.pages,
            self.page_state,
            self.queue,
            self.sizes,
            predict,
            self.batch.search_motion,
            self.batch.settings,
        )
        # Flatten only at the kernel ABI boundary. All callers use named views.
        for kind in (0, 1):
            self.kernels[True, kind](
                self.batch.dat_i.flatten(),
                state.scalars,
                state.positions,
                state.count,
                state.keys,
                state.settings,
                predict,
                self.queue,
                self.sizes,
                state.dat_geometry,
                self.batch.settings,
                self.batch.search_motion,
                *(
                    (
                        self.batch.args[3].view(self.batch.size, -1, 3),
                        self.batch.args[4].view(self.batch.size, -1),
                        self.batch.curve,
                        self.batch.body_factor,
                        self.batch.relative_accept.coefficients,
                        self.batch.relative_accept.previous,
                        self.batch.relative_accept.next,
                        self.batch.relative_accept.active,
                        self.batch.relative_accept.active_count,
                        self.batch.storage["count"],
                        self.batch.body_pose,
                        self.batch.body_motion,
                    )
                ),
            )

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
        self.anchor = torch.zeros((batch.size, w.n, 3), device="cuda")
        self.saved_settings = torch.zeros((batch.size, 14), device="cuda")
        self.control = torch.zeros((batch.size, 6), dtype=torch.int32, device="cuda")
        self.grouped = None
        self.prepared = False

        self.grouped = GroupedCache(batch, self)
        self.pairs = self.grouped.raw
        self.axes = self.pairs.view(torch.float32)
        self.completion_tile = 256
        self.guard_partial = torch.empty(
            (batch.size, (w.n + self.completion_tile - 1) // self.completion_tile, 2),
            dtype=torch.int32,
            device="cuda",
        )
        self.guards = {
            force: CacheGuard(
                batch.size,
                w.n,
                self.guard_partial,
                batch.curve,
                force,
                self.completion_tile,
                batch.curved,
                integers=batch.args[0].view(batch.size, w.ni),
                scalars=batch.args[1].view(batch.size, w.nf),
                pose=batch.body_pose,
                body_motion=batch.body_motion,
                analytic=w.model.analytic_collision,
            )
            for force in (False, True)
        }
        total_nodes = sum((spec[1] for spec in w.tree_specs))
        self.vertex_dirty = torch.zeros(
            (batch.size, w.n), dtype=torch.int32, device="cuda"
        )
        self.node_dirty = torch.zeros(
            (batch.size, total_nodes), dtype=torch.int32, device="cuda"
        )
        self.commit = None
        node_offset = 0
        self.trees = []
        for (kind, nn, lengths), (nodes, bounds, refits, _) in zip(
            w.tree_specs, batch.trees
        ):
            parents = []
            for wi in range(batch.size):
                tree = nodes.reshape(batch.size, nn, 4)[wi].cpu().numpy()
                parent = np.full(nn, -1, np.int32)
                for node, row in enumerate(tree):
                    if row[3] < 0:
                        parent[row[:2]] = node
                parents.append(parent)
            parent = torch.as_tensor(np.stack(parents), device="cuda")
            bounds[:, 0].fill_(float("inf"))
            bounds[:, 1].fill_(-float("inf"))
            query = self.grouped.query(
                len(self.trees),
                None if not self.trees else self.trees[0][2].rows,
                None if not self.trees else self.trees[0][2].sizes,
            )
            grow = self.grouped.query_initializer(
                "grow",
                dict(
                    worlds=batch.size,
                    n=w.n,
                    ni=w.ni,
                    nn=nn,
                    leaves=lengths[0],
                    depth=len(lengths),
                    kind=kind,
                    total_nodes=total_nodes,
                    node_offset=node_offset,
                    tile=128,
                ),
                query.sizes,
                refits=refits,
            )
            last_refit = self.grouped.query_initializer(
                "refit",
                dict(
                    worlds=batch.size,
                    n=w.n,
                    ni=w.ni,
                    nf=w.nf,
                    nn=nn,
                    count=lengths[-1],
                    kind=kind,
                    leaf=len(lengths) == 1,
                    tile=128,
                ),
                query.sizes,
            )
            # Keep the existing kernels/level schedule; bind the latched vector.
            for level, (kernel, ids) in enumerate(refits[:-1]):

                def bind(*args, _kernel=kernel):
                    _kernel(*args, batch.search_delta)

                refits[level] = (bind, ids)
            refits[-1] = (last_refit, refits[-1][1])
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
        i, f, q = batch.args[:3]
        if self.prepared:
            self.guards[force].publish(
                batch.dat_settings,
                self.saved_settings,
                self.control,
                self.guard_partial,
            )
        else:
            self.guards[force](
                q,
                batch.args[3],
                batch.search_delta,
                batch.search_motion,
                batch.cache_motion,
                self.anchor,
                batch.dat_settings,
                self.saved_settings,
                self.vertex_dirty,
                self.control,
                self.slack,
            )
        self.prepared = False
        self.grouped.retain()
        anchors = self.anchor.flatten(0, 1)
        for (nodes, bounds, refits, _), (parents, grow, query) in zip(
            batch.trees, self.trees
        ):
            if force:
                for kernel, ids in refits:
                    kernel(i, f, q, nodes, ids, bounds, predict)
            else:
                grow(
                    i,
                    anchors,
                    nodes,
                    refits[0][1],
                    parents,
                    bounds,
                    self.vertex_dirty,
                    self.node_dirty,
                    self.control,
                    self.slack,
                )
            query(
                i,
                f,
                anchors,
                batch.rest,
                batch.count,
                batch.keys,
                batch.dat_settings,
                nodes,
                bounds,
                self.pairs,
                self.axes,
                self.vertex_dirty,
                self.node_dirty,
                self.control,
                self.slack,
                predict,
            )
        self.emit(
            GeometryState(
                i,
                f,
                q,
                batch.count,
                batch.keys,
                batch.dat_settings,
                self.grouped.geometry,
            ),
            predict,
        )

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
        if self.grouped is None:
            tensors += [self.pairs, self.axes]
        if self.trees:
            tensors += [self.trees[0][2].rows, self.trees[0][2].sizes]
        return sum((t.numel() * t.element_size() for t in tensors)) + self.emit.bytes


class CacheGuard:
    def __init__(
        self,
        worlds,
        n,
        partial,
        curve,
        force=False,
        tile=256,
        curved=False,
        *,
        integers,
        scalars,
        pose,
        body_motion,
        analytic=False,
    ):
        self.geometry = (scalars, pose, body_motion)
        self.integers = integers
        self.partial = partial
        self.curve = curve
        self.tiles = bind(
            load_kernel(
                "contact.search_guard.dat_guard_tiles_program", tile, curved, analytic
            ),
            views={0: (worlds, n, 3), 1: (worlds, n, 3), 6: (worlds, 14)},
            scalars=(int(force), 1),
        )

    def __call__(
        self,
        q,
        d,
        delta,
        motion,
        cached_motion,
        anchor,
        settings,
        saved,
        dirty,
        control,
        slack,
    ):
        self.tiles(
            q,
            d,
            delta,
            motion,
            cached_motion,
            anchor,
            settings,
            saved,
            dirty,
            control,
            self.partial,
            slack,
            self.curve,
            self.integers,
            *self.geometry,
        )
        self.publish(settings, saved, control, self.partial)


def make_group_pair_filter(
    cache_cap,
    cap,
    kind,
    n,
    ne,
    nf,
    ni,
    nn,
    tile,
    triangles,
    worlds,
    search_delta=None,
    analytic=False,
):
    jobs = max(1, ((n if kind == 0 else ne) + tile - 1) // tile)
    if n <= 1024:
        jobs = max(jobs, min((cache_cap + tile - 1) // tile, max(1, 128 // worlds)))
    kernel = load_kernel(
        "contact.dat_queries.group_pair_filter_program", kind, tile, analytic=analytic
    )
    if search_delta is None:
        raise ValueError(
            "Symmetric EE filtering requires the current search displacement"
        )
    result = bind(
        kernel,
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, n, 3),
            4: (worlds, 3),
            5: (worlds, cap, 2),
            6: (worlds, 14),
            7: (worlds, nn, 4),
            8: (worlds, nn, 2, 3),
            21: (worlds, 14),
        },
        scalars=(jobs, triangles, search_delta),
    )
    return result


def make_group_query(
    cap,
    kind,
    n,
    ne,
    nf,
    ni,
    nn,
    node_offset,
    tile,
    worlds,
    curved=False,
    query_vertices=None,
    query_plan=None,
    analytic=False,
):
    """Bind runtime scene extents to a fixed per-world traversal program."""
    kernel = load_kernel(
        "contact.dat_queries.group_query_program", kind, curved, tile, analytic=analytic
    )
    if query_plan is None:
        raise ValueError("Planned query requires immutable topology descriptors")
    shapes = {
        0: (worlds, ni),
        1: (worlds, nf),
        2: (worlds, n, 3),
        3: (worlds, n, 3),
        4: (worlds, 3),
        5: (worlds, cap, 2),
        6: (worlds, 14),
        7: (worlds, nn, 4),
        8: (worlds, nn, 2, 3),
        19: (worlds, 14),
    }

    return bind(
        kernel,
        views=shapes,
        scalars=(
            (n if query_vertices is None else query_vertices) if kind == 0 else ne,
            node_offset,
            query_plan,
        ),
    )


def make_query_grow(
    kind, leaves, n, ni, nn, node_offset, tile, worlds, curved=False, analytic=False
):
    return bind(
        load_kernel(
            "contact.dat_queries.query_grow_warp_program",
            kind,
            tile,
            curved,
            analytic=analytic,
        ),
        views={
            0: (worlds, ni),
            1: (worlds, n, 3),
            2: (worlds, nn, 4),
            3: (worlds, leaves),
            5: (worlds, nn, 2, 3),
        },
        scalars=(node_offset,),
    )


def make_query_grow_small(
    kind,
    leaves,
    n,
    ni,
    nn,
    node_offset,
    worlds,
    depth,
    curved=False,
    level_lengths=None,
    analytic=False,
):
    lengths = tuple(level_lengths) if level_lengths is not None else (nn,) * depth
    ranges = torch.tensor(
        [(count, sum(lengths[:level])) for level, count in enumerate(lengths)],
        dtype=torch.int32,
        device="cuda",
    )
    return bind(
        load_kernel(
            "contact.dat_queries.query_grow_small_program",
            kind,
            curved,
            level_lengths is not None,
            analytic=analytic,
        ),
        views={
            0: (worlds, ni),
            1: (worlds, n, 3),
            2: (worlds, nn, 4),
            3: (worlds, leaves),
            5: (worlds, nn, 2, 3),
        },
        scalars=(ranges, node_offset),
    )


def make_query_refit(
    count, kind, leaf, n, nf, ni, nn, tile, worlds, curved=False, analytic=False
):
    return bind(
        load_kernel(
            "contact.dat_queries.query_refit_program",
            kind,
            leaf,
            tile,
            curved,
            analytic=analytic,
        ),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, nn, 4),
            4: (worlds, count),
            5: (worlds, nn, 2, 3),
        },
    )
