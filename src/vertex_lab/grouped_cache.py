# ruff: noqa: E741
"""Single authoritative grouped cache, using the original query/geometry algebra."""

from vertex_lab.kernel_api import (
    make_group_query,
    make_group_pair_filter,
    make_query_grow,
    make_query_refit,
)
from vertex_lab.kernel_api import make_prediction_geometry, make_slot_geometry
import torch
from dataclasses import dataclass, fields
from .tile_types import ContactSlots
from .fields import Field
from vertex_lab.kernel_api import (
    make_group_commit,
    make_group_prefix,
    make_group_scatter,
    make_group_filter,
)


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
        self.commit = make_group_commit(
            W,
            w.n,
            w.ni,
            P,
            G,
            self.triangles,
            sum((x[1] for x in w.tree_specs)),
            self.wide,
        )
        self.prefix = make_group_prefix(W, G)
        self.scatter = make_group_scatter(W, w.n, P, G, self.wide)
        self.filter_kernel = make_group_filter(
            W,
            w.n,
            w.ni,
            P,
            G,
            self.triangles,
            self.wide,
            length_scale=w.model.units_per_meter,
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
        total = sum((x[1] for x in w.tree_specs))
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
            total_nodes=total,
            tile=128,
        )
        import numpy as np
        from .morton import query_order
        from .retained_dat.query_plan import build_query_plan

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
            **config,
            node_offset=offset,
            interleave=False,
            tight_leaves=tight_leaves,
            query_vertices=int(w.header[Field.collision_vertex_count]),
            query_ids=query_ids,
        )
        filt = make_group_pair_filter(
            **config,
            groups=self.groups,
            triangles=self.triangles,
            tight_leaves=tight_leaves,
        )
        if traverse.leaf_pairs != filt.leaf_pairs:
            raise RuntimeError(
                "BVH query/filter artifact ABIs differ; rebuild both operations together"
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
        kernel = (make_query_grow if kind == "grow" else make_query_refit)(**constants)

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
            self.kernels[True, kind] = make_prediction_geometry(**config, kind=kind)
            self.kernels[False, kind] = make_slot_geometry(
                **config, kind=kind, colors=w.nc, layout=store.layout
            )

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
        if not self.prediction:
            self.store.retain(self.first)
        # Flatten only at the kernel ABI boundary. All callers use named views.
        slot_args = (
            ()
            if self.prediction
            else (
                *(getattr(self.slots, field.name) for field in fields(ContactSlots)),
                int(self.first),
            )
        )
        for kind in (0, 1):
            self.kernels[self.prediction, kind](
                state.integers,
                state.scalars,
                state.positions,
                state.count,
                state.keys,
                state.settings,
                predict,
                self.queue,
                self.sizes,
                *slot_args,
                state.dat_geometry,
            )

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
