# ruff: noqa: E741
"""Single authoritative grouped cache, using the original query/geometry algebra."""

from vertex_lab.kernel_api import (
    retained_make_group_query as make_group_query,
    retained_make_group_pair_filter as make_group_pair_filter,
    retained_make_query_grow as make_query_grow,
    retained_make_query_grow_small as make_query_grow_small,
    retained_make_query_refit as make_query_refit,
)
from vertex_lab.kernel_api import (
    retained_make_prediction_geometry as make_prediction_geometry,
)
from vertex_lab.kernel_api import make_slot_geometry
import torch
from dataclasses import fields
from vertex_lab.tile_types import ContactSlots
from vertex_lab.fields import Field
from vertex_lab.kernel_api import (
    retained_make_group_commit as make_group_commit,
    retained_make_group_prefix as make_group_prefix,
    retained_make_group_prefix_tiles as make_group_prefix_tiles,
    retained_make_group_prefix_offsets as make_group_prefix_offsets,
    retained_make_group_scatter as make_group_scatter,
    retained_make_group_filter as make_group_filter,
)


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
        self.prefix_totals = None
        self.prefix_offsets = None
        if G > 256:
            self.prefix_totals = torch.empty(
                (W, (G + 255) // 256, 2), dtype=torch.int32, device="cuda"
            )
            batch.storage["grouped_prefix_totals"] = self.prefix_totals
            self.prefix = make_group_prefix_tiles(W, G)
            self.prefix_offsets = make_group_prefix_offsets(W, G)
        else:
            self.prefix = make_group_prefix(W, G)
        self.scatter = make_group_scatter(W, w.n, P, G, self.wide)
        self.filter_kernel = make_group_filter(
            W, w.n, w.ni, P, G, self.triangles, self.wide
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

    def query(self, index, rows=None, sizes=None):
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
        # Both rank order and subtree intervals depend only on immutable BVH
        # topology. Reuse them for prediction and every dirty query.
        import numpy as np
        from .query_plan import build_query_plan
        from vertex_lab.morton import query_order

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
            **config,
            node_offset=offset,
            interleave=False,
            curved=b.curved,
            query_vertices=query_count,
            query_plan=query_plan,
        )
        filt = make_group_pair_filter(
            **config,
            groups=self.groups,
            triangles=self.triangles,
            search_delta=b.search_delta,
        )
        if traverse.leaf_pairs != filt.leaf_pairs:
            raise RuntimeError(
                "BVH query/filter artifact ABIs differ; rebuild both operations together"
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
        kernel = factory(**constants, curved=self.batch.curved)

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
            self.kernels[True, kind] = make_prediction_geometry(
                **(config | {"ni": b.dat_i.shape[1]}),
                kind=kind,
                dat_cap=b.dat_capacity,
                bodies=len(w.model.bodies),
                fused=b.fused_dat,
                cached_projection=getattr(
                    b.relative_accept, "cached_projection", False
                ),
                layout=tuple(
                    w.ni if field == Field.dat_candidates else value
                    for field, value in enumerate(store.layout)
                ),
            )
            self.kernels[False, kind] = make_slot_geometry(
                **config,
                kind=kind,
                colors=w.nc,
                layout=store.layout,
                cache_dat_geometry=False,
                jobs_limit=max(1, 128 // b.size) if w.n <= 1024 else 4,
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
        if self.prefix_offsets is None:
            self.prefix(c.control, self.counts, self.offsets, self.ordinals)
        else:
            self.prefix(
                c.control, self.counts, self.offsets, self.ordinals, self.prefix_totals
            )
            self.prefix_offsets(
                c.control, self.offsets, self.ordinals, self.prefix_totals
            )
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
            self.batch.search_motion,
            self.batch.settings,
        )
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
                self.batch.dat_i.flatten() if self.prediction else state.integers,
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
                    )
                    if self.prediction
                    else ()
                ),
            )

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size() for t in self.level_maps) + sum(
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
