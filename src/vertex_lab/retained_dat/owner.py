"""Complete retained grouped search and DAT, with native multi-scene storage."""

from copy import copy
from functools import wraps
from types import SimpleNamespace
import torch
from vertex_lab.contact_slots import ContactSlots
from .search_cache import SearchCache
from .tile_search_guard import make_coverage_publish
from .tile_spatial import make_refit
from vertex_lab.tile_contact_slots import make_slot_stage
from dataclasses import fields
from vertex_lab.fields import Field
from vertex_lab.tile_types import ContactSlots as SlotViews
from .tile_parallel_dat import make_parallel_dat
from .integration import make_reset, make_header


def labelled(kernel, name):
    @wraps(kernel)
    def call(*args):
        with torch.cuda.nvtx.range("stage/" + name):
            return kernel(*args)

    return call


class RetainedDAT:
    """Own retained search and truncation; alias PCG state and stable contact AL."""

    def __init__(self, source):
        # Native batches already own every world; alias them without replication.
        W, w = source.size, source.worlds[0]

        def native(value, shape):
            result = value.view(shape)
            if not result.is_contiguous():
                raise ValueError("Native collision requires contiguous scene storage")
            return result

        b = self.batch = SimpleNamespace(size=W, worlds=[w] * W, storage={}, trees=[])
        b.args = [native(x, x.shape) for x in source.args]
        for name in (
            "target",
            "rest",
            "settings",
            "count",
            "keys",
            "degrees",
            "cursor",
        ):
            value = source.storage[name]
            b.storage[name] = native(value, (W, *value.shape[1:]))
            setattr(b, name, b.storage[name].flatten(0, 1))
        b.dat_settings = b.settings
        b.curved = bool(w.model.bodies)
        b.curve = (
            source.rigid_bodies.curve
            if b.curved
            else torch.zeros((1, 1, 1), device="cuda")
        )
        b.search_delta = torch.zeros((W, w.n, 4 if b.curved else 3), device="cuda")
        b.search_motion = torch.zeros((W, w.n), device="cuda")
        b.cache_motion = torch.zeros_like(b.search_motion)
        for (kind, nn, lengths), (nodes, bounds, refits, _) in zip(
            w.tree_specs, source.trees
        ):
            native_refits = [
                (
                    make_refit(
                        w.n,
                        w.ni,
                        w.nf,
                        nn,
                        count,
                        kind,
                        depth == 0,
                        worlds=W,
                        curved=b.curved,
                    ),
                    native(ids, (W * count,)),
                )
                for depth, (count, (_, ids)) in enumerate(zip(lengths, refits))
            ]
            b.trees.append(
                (
                    native(nodes, (W * nn, 4)),
                    torch.empty((W * nn, 2, 3), device="cuda"),
                    native_refits,
                    None,
                )
            )
        c = b.search_cache = SearchCache(
            b, source.search_cache.slack, source.search_cache.capacity
        )
        slots = b.contact_slots = copy(source.contact_slots)
        slots.batch = b
        slots.tensors = {
            name: native(value, (W, *value.shape[1:]))
            for name, value in source.contact_slots.tensors.items()
            if name != "mask"
        }
        slots.tensors["mask"] = source.contact_slots.tensors["mask"]
        self.scratch = source.compact_local
        slots.kernels = {
            mode: labelled(
                make_slot_stage(
                    W,
                    w.n,
                    w.ni,
                    w.nf,
                    w.cap,
                    w.nc,
                    slots.layout,
                    mode,
                    response_dedup=bool(w.model.bodies),
                ),
                "contact_refresh/slot_" + mode,
            )
            for mode in ("clear", "retire", "birth", "finish")
        }
        ContactSlots.attach(slots, self.scratch)
        # Actual PCG proposals can require many more DAT pairs than force contacts.
        # Preserve the retained packed topology ABI, with an independent DAT queue.
        b.dat_capacity = self.dat_capacity = c.capacity
        self.dat_ni = w.ni + 5 * self.dat_capacity
        b.dat_i = self.dat_i = torch.empty(
            (W, self.dat_ni), dtype=torch.int32, device="cuda"
        )
        b.dat_i[:, : w.ni].copy_(b.args[0].view(W, w.ni))
        b.dat_i[:, Field.dat_candidates] = w.ni
        self.geometry = torch.empty((W, self.dat_capacity, 10), device="cuda")
        self.contact_geometry = torch.empty((W, w.cap, 10), device="cuda")
        self.body = getattr(source, "rigid_bodies", None)
        b.body_factor = (
            self.body.factor
            if self.body is not None
            else torch.ones((W, 1), device="cuda")
        )
        b.fused_dat = self.body is not None and self.body.count <= 8 and w.n <= 1024
        c.grouped.build_geometry(self.geometry, slots)
        self.truncate = labelled(
            make_parallel_dat(W, w.n, self.dat_ni, w.nf, self.dat_capacity),
            "dat_anchor/retained_truncate",
        )
        self.body = getattr(source, "rigid_bodies", None)
        if self.body is not None:
            from vertex_lab.tile_body_dat import make_body_dat, make_body_plane_dat

            self.body_truncate = labelled(
                make_body_dat(
                    W, w.n, self.dat_ni, w.nf, self.body.count, self.dat_capacity
                ),
                "dat_anchor/body_truncate",
            )
            self.body_plane = labelled(
                make_body_plane_dat(
                    W,
                    w.n,
                    self.body.soft_n,
                    self.body.count,
                    w.ni,
                    w.nf,
                    source.compact_local.layout,
                    len(w.model.planes),
                ),
                "dat_anchor/body_plane",
            )
        self.reset = make_reset(W, w.ni, w.cap)
        self.reset_contact = make_reset(W, w.ni, w.cap, reset_sizes=False)
        self.header = make_header(W, self.dat_ni, self.dat_capacity)
        for force, guard in c.guards.items():
            publish = labelled(
                make_coverage_publish(
                    force, c.grouped.groups, w.n, w.ni, c.completion_tile, W
                ),
                "dat_anchor/retained_coverage_publish",
            )

            def bound(*args, _publish=publish):
                _publish(
                    *args,
                    c.grouped.counts,
                    slots.tensors["control"],
                    b.storage["count"],
                    b.args[0].view(W, w.ni),
                    int(c.prepared),
                )

            guard.publish = bound
            guard.tiles = labelled(guard.tiles, "dat_anchor/retained_coverage_tiles")
        g = c.grouped
        for name in ("commit", "prefix", "scatter", "filter_kernel"):
            setattr(g, name, labelled(getattr(g, name), "dat_anchor/retained_" + name))
        g.kernels = {
            key: labelled(
                kernel,
                (
                    "dat_anchor/retained_geometry_"
                    if key[0]
                    else "contact_refresh/geometry_"
                )
                + str(key[1]),
            )
            for key, kernel in g.kernels.items()
        }
        for index, (parents, grow, query) in enumerate(c.trees):
            query.traverse = labelled(
                query.traverse, "dat_anchor/retained_search_query_" + str(index)
            )
            query.pair_filter = labelled(
                query.pair_filter, "dat_anchor/retained_pair_filter_" + str(index)
            )
            c.trees[index] = (
                parents,
                labelled(grow, "dat_anchor/retained_search_grow"),
                query,
            )
        b.trees = [
            (
                nodes,
                bounds,
                [
                    (labelled(k, "dat_anchor/retained_search_refit"), ids)
                    for k, ids in refits
                ],
                extra,
            )
            for nodes, bounds, refits, extra in b.trees
        ]
        self.response_dedup = None
        if self.body is not None:
            from vertex_lab.contact_dedup import ResponseDedup

            self.response_dedup = ResponseDedup(b, self.contact_geometry)

    def advance(self, reset):
        b, c = self.batch, self.batch.search_cache
        self.reset(b.args[0].view(b.size, -1), b.storage["count"], c.grouped.sizes)
        c.grouped.prediction = True
        c.refresh(b, predict=0, force=reset)
        self.header(self.dat_i, b.storage["count"])
        args = (
            self.dat_i,
            b.args[1].view(b.size, -1),
            b.args[3].view(b.size, -1, 3),
            b.args[4].view(b.size, -1),
            self.geometry,
        )
        if self.body is None:
            self.truncate(*args, 0)
        else:
            if not b.fused_dat:
                self.body_truncate(*args, self.body.curve, self.body.factor)
            if self.body.planes:
                self.body_plane(
                    b.args[0].view(b.size, -1),
                    b.args[1].view(b.size, -1),
                    self.body.curve,
                    self.body.local_owner.values["PlaneTable"],
                    self.body.factor,
                )

    def refresh(self, first):
        # DAT accepts points on the proposed segments. Its motion-filtered
        # queue already covers every physical contact at the accepted anchor.
        # Keep that queue; only recompute the physical geometry at the new state.
        b, c = self.batch, self.batch.search_cache
        g = c.grouped
        self.reset_contact(b.args[0].view(b.size, -1), b.storage["count"], g.sizes)
        b.contact_slots.run("clear", first)
        if self.response_dedup is not None:
            self.response_dedup.refresh(first)
            b.contact_slots.run("retire", first)
            b.contact_slots.run("birth", first)
            return
        slot_args = tuple(getattr(g.slots, f.name) for f in fields(SlotViews))
        for kind in (0, 1):
            g.kernels[False, kind](
                b.args[0],
                b.args[1],
                b.args[2],
                b.count,
                b.keys,
                b.settings,
                0,
                g.queue,
                g.sizes,
                *slot_args,
                int(first),
                self.contact_geometry,
            )
        b.contact_slots.run("retire", first)
        b.contact_slots.run("birth", first)
