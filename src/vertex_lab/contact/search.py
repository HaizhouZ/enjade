# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""VBD proximity search cache storage and grouped query dispatch."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

import torch
from dataclasses import dataclass, fields
from vertex_lab.common.types import ContactSlots
import numpy as np
from vertex_lab.common.types import GeometryState


@dataclass
class QueryInitializer:
    """Expose the numerical call for composition without duplicating its body."""

    kernel: object
    sizes: torch.Tensor

    def __call__(self, *args):
        self.kernel(*args, self.sizes)


class GroupedCache:
    """Storage/dispatch adapter owned by SearchCache; all tensors enter snapshots."""

    def __init__(self, batch, cache):
        self.batch, self.cache = (batch, cache)
        w = batch.worlds[0]
        self.triangles = len(w.model.collision_triangles)
        self.groups = max(1, self.triangles + len(w.model.collision_edges))
        self.wide = max(w.n, len(w.model.collision_edges)) >= 1 << 25
        W, P, G = (batch.size, cache.capacity, self.groups)
        B = (P + 127) // 128
        self.raw = torch.empty((W, P, 4), dtype=torch.int32, device="cuda")
        self.canonical = torch.empty(
            (W, P, 5 if self.wide else 4), dtype=torch.int32, device="cuda"
        )
        self.queue = torch.empty((W, P, 2), dtype=torch.int32, device="cuda")
        self.counts = torch.empty((W, G), dtype=torch.int32, device="cuda")
        self.offsets = torch.empty((W, G + 1), dtype=torch.int32, device="cuda")
        self.ordinals = torch.empty_like(self.counts)
        self.headers = torch.empty((W, G + B), dtype=torch.int32, device="cuda")
        self.tiles = torch.empty((W, B, 2), dtype=torch.int32, device="cuda")
        self.sizes = torch.zeros((W, 2), dtype=torch.int32, device="cuda")
        self.commit = bind(
            load_kernel("contact.grouped_cache.group_commit_program", self.wide, 128),
            views={0: (W, w.ni)},
            scalars=(max(1, (w.n + 128 - 1) // 128), self.triangles),
        )
        self.prefix = load_kernel("contact.grouped_cache.group_prefix_program", 256)
        self.scatter = bind(
            load_kernel("contact.grouped_cache.group_scatter_program", self.wide, 128),
            scalars=(max(1, (w.n + 128 - 1) // 128),),
        )
        self.filter_kernel = bind(
            load_kernel("contact.grouped_cache.group_filter_program", self.wide, 128),
            views={0: (W, w.ni), 1: (W, w.n, 3), 2: (W, 14)},
            scalars=(
                max(1, (w.n + 128 - 1) // 128),
                self.triangles,
                w.model.units_per_meter,
            ),
        )
        self.prediction = True
        self.first = False
        self.store = None
        self.geometry = None
        for name in (
            "raw",
            "canonical",
            "queue",
            "counts",
            "offsets",
            "ordinals",
            "headers",
            "tiles",
            "sizes",
        ):
            batch.storage["grouped_" + name] = getattr(self, name)

    def query(self, index, rows=None, sizes=None, tight_leaves=False):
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
            tile=128,
        )
        import numpy as np
        from vertex_lab.contact.morton import query_order
        from vertex_lab.contact.morton import build_query_plan

        trees = b.trees[index][0].view(b.size, nn, 4).cpu().numpy()
        orders = [
            query_order(world, kind, tree) for world, tree in zip(b.worlds, trees)
        ]
        if kind == 1:
            orders = [
                build_query_plan(tree, ids, 1, symmetric=True)[: len(ids)].T.reshape(-1)
                for tree, ids in zip(trees, orders)
            ]
        query_ids = torch.as_tensor(np.stack(orders), device="cuda")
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
            tight_leaves=tight_leaves,
            query_vertices=int(w.header[Field.collision_vertex_count]),
            query_ids=query_ids,
        )
        filt = bind(
            load_kernel(
                "contact.search_cache.group_pair_filter_program",
                config["kind"],
                config["tile"],
            ),
            views={
                0: (config["worlds"], config["ni"]),
                1: (config["worlds"], config["nf"]),
                2: (config["worlds"], config["n"], 3),
                3: (config["worlds"], config["n"], 3),
                4: (config["worlds"], 3),
                5: (config["worlds"], config["cap"], 2),
                6: (config["worlds"], 14),
                7: (config["worlds"], config["nn"], 4),
                8: (config["worlds"], config["nn"], 2, 3),
            },
            scalars=(
                max(
                    1,
                    (
                        (config["n"] if config["kind"] == 0 else config["ne"])
                        + config["tile"]
                        - 1
                    )
                    // config["tile"],
                ),
                self.triangles,
            )
            + ((int(tight_leaves),)),
        )
        owner = self

        class Query:
            def __init__(self):
                self.traverse = traverse
                self.ids = query_ids
                self.pair_filter = filt
                self.owner = owner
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
                self.traverse(*args, self.rows, self.sizes)
                self.pair_filter(
                    *args, self.rows, self.sizes, self.owner.queue, self.owner.counts
                )

        return Query()

    def query_initializer(self, kind, constants, sizes):
        arguments = {
            key: constants[key] for key in ("kind", "n", "ni", "nn", "tile", "worlds")
        }
        if kind == "grow":
            kernel = make_query_grow(
                **arguments,
                leaves=constants["leaves"],
                node_offset=constants["node_offset"],
            )
        else:
            kernel = make_query_refit(
                **arguments,
                count=constants["count"],
                leaf=constants["leaf"],
                nf=constants["nf"],
            )

        return QueryInitializer(kernel, sizes)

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
        config = dict(worlds=b.size, n=w.n, ni=w.ni, nf=w.nf, cap=w.cap, tile=128)
        for kind in (0, 1):
            self.kernels[True, kind] = bind(
                load_kernel(
                    "contact.contact_geometry.prediction_geometry_program",
                    kind,
                    config["tile"],
                ),
                views={
                    0: (config["worlds"], config["ni"]),
                    1: (config["worlds"], config["nf"]),
                    2: (config["worlds"], config["n"], 3),
                    3: (config["worlds"], 3),
                    4: (config["worlds"], config["cap"], 2),
                    5: (config["worlds"], 14),
                },
            )
        from vertex_lab.contact.contact_state import ResponseDedup

        self.responses = ResponseDedup(b, dat_geometry)

    def retain(self):
        b, c = (self.batch, self.cache)
        self.commit(
            b.args[0],
            c.vertex_dirty,
            c.node_dirty,
            self.canonical,
            self.headers,
            self.tiles,
            self.raw,
            self.queue,
            self.counts,
            c.control,
        )

    def __call__(self, state, predict):
        c = self.cache
        self.prefix(c.control, self.counts, self.offsets, self.ordinals)
        self.scatter(
            c.control,
            self.raw,
            self.queue,
            self.offsets,
            self.ordinals,
            self.canonical,
            self.headers,
            self.tiles,
            self.sizes,
        )
        self.filter_kernel(
            state.integers,
            state.positions,
            state.settings,
            c.control,
            self.canonical,
            self.headers,
            self.tiles,
            self.queue,
            self.sizes,
            predict,
        )
        if self.prediction:
            for kind in (0, 1):
                self.kernels[True, kind](
                    state.integers,
                    state.scalars,
                    state.positions,
                    state.count,
                    state.keys,
                    state.settings,
                    predict,
                    self.queue,
                    self.sizes,
                    state.dat_geometry,
                )
        else:
            self.responses.refresh(self.first)

    @property
    def bytes(self):
        return sum(
            (
                getattr(self, name).numel() * 4
                for name in (
                    "raw",
                    "canonical",
                    "queue",
                    "counts",
                    "offsets",
                    "ordinals",
                    "headers",
                    "tiles",
                    "sizes",
                )
            )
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
        self.completion_tile = 128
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
                force,
                self.completion_tile,
                integers=batch.args[0].view(batch.size, w.ni),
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
                    kind=kind,
                    total_nodes=total_nodes,
                    node_offset=node_offset,
                    tile=128,
                ),
                query.sizes,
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
                batch.settings, self.saved_settings, self.control, self.guard_partial
            )
        else:
            self.guards[force](
                q,
                self.anchor,
                batch.settings,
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
                batch.settings,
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
                i, f, q, batch.count, batch.keys, batch.settings, self.grouped.geometry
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
    def __init__(self, worlds, n, partial, force=False, tile=256, *, integers):
        self.integers = integers
        self.partial = partial
        self.tiles = bind(
            load_kernel("contact.search_guard.guard_tiles_program", tile),
            views={0: (worlds, n, 3), 2: (worlds, 14)},
            scalars=(int(force),),
        )

    def __call__(self, q, anchor, settings, saved, dirty, control, slack):
        self.tiles(
            q,
            anchor,
            settings,
            saved,
            dirty,
            control,
            self.partial,
            slack,
            self.integers,
        )
        self.publish(settings, saved, control, self.partial)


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
    tight_leaves=False,
    query_vertices=None,
    query_ids=None,
):
    kernel = load_kernel(
        "contact.search_cache.group_query_program", kind, tight_leaves, tile
    )
    if query_ids is None:
        raise ValueError("BVH query requires prepared primitive IDs")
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
        },
        scalars=(
            (n if query_vertices is None else query_vertices) if kind == 0 else ne,
            node_offset,
        )
        + ((query_ids,)),
    )
    return result


def make_query_grow(kind, leaves, n, ni, nn, node_offset, tile, worlds):
    return bind(
        load_kernel("contact.search_cache.query_grow_program", kind, tile),
        views={
            0: (worlds, ni),
            1: (worlds, n, 3),
            2: (worlds, nn, 4),
            3: (worlds, leaves),
            5: (worlds, nn, 2, 3),
        },
        scalars=(node_offset,),
    )


def make_query_refit(count, kind, leaf, n, nf, ni, nn, tile, worlds):
    return bind(
        load_kernel("contact.search_cache.query_refit_program", kind, leaf, tile),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, nn, 4),
            4: (worlds, count),
            5: (worlds, nn, 2, 3),
        },
    )
