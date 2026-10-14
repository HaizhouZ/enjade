# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Dynamic-radius search and relative-motion DAT ownership."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

import torch
from copy import copy
from functools import wraps
from types import SimpleNamespace
from vertex_lab.contact.contact_state import ContactSlots
from vertex_lab.contact.dat_search import SearchCache


DEFAULT_PASSES = 2


IDENTITY = f"relative-motion-monotone-{DEFAULT_PASSES}-pass"


class RelativeAcceptance:
    def __init__(
        self, owner, passes=DEFAULT_PASSES, *, coefficient_dtype=torch.float32
    ):
        self.owner, self.passes = owner, passes
        b, local = owner.batch, owner.scratch
        w, W = b.worlds[0], b.size
        bodies = len(w.model.bodies)
        self.previous = torch.zeros((W, w.n + bodies), device="cuda")
        self.next = torch.ones_like(self.previous)
        self.caps = torch.ones_like(self.previous)
        self.coefficients = torch.empty(
            (W, owner.dat_capacity, 8), dtype=coefficient_dtype, device="cuda"
        )
        self.active = torch.empty(
            (W, owner.dat_capacity), dtype=torch.int32, device="cuda"
        )
        self.active_count = torch.zeros((W,), dtype=torch.int32, device="cuda")
        self.curve = b.curve if bodies else torch.zeros((W, 1, 5), device="cuda")
        for name in (
            "previous",
            "next",
            "caps",
            "coefficients",
            "curve",
            "active",
            "active_count",
        ):
            b.storage["relative_accept_" + name] = getattr(self, name)
        planes = len(w.model.planes)
        common = dict(worlds=W, n=w.n, bodies=bodies, ni=owner.dat_ni, nf=w.nf)
        compact = w.n + bodies <= 8192
        threads = 1 << (max(32, w.n + bodies) - 1).bit_length()
        can_prepare = (
            threads
            <= torch.cuda.get_device_properties(
                self.previous.device
            ).max_threads_per_block
        )
        self.vector_config = common | dict(
            planes=planes, analytic=w.model.analytic_collision
        )
        modes = (
            ()
            if can_prepare
            else (
                ("initialize", "planes")
                if compact
                else ("initialize", "planes", "reset", "publish")
            )
        )
        self.vectors = {
            mode: bind(
                load_kernel(
                    "contact.dat_accept.vectors_program",
                    mode,
                    self.vector_config.get("analytic", False),
                ),
                scalars=(self.vector_config["planes"],),
            )
            for mode in modes
        }
        self.propagate = (
            None
            if compact or not owner.mesh_contacts
            else bind(
                load_kernel(
                    "contact.dat_accept.pairs_program",
                    False,
                    common.get("cached_projection", False),
                ),
                scalars=(
                    min(
                        (owner.dat_capacity + 127) // 128,
                        max(8, 128 // common["worlds"]),
                    ),
                ),
            )
        )
        self.vector_args = (
            owner.dat_i,
            b.args[1].view(W, -1),
            b.args[3].view(W, w.n, 3),
            self.curve,
            local.values["PlaneTable"],
            self.previous,
            self.next,
            self.caps,
            b.args[4].view(W, w.n),
            b.body_factor,
            self.active_count,
            b.body_pose,
            b.body_motion,
        )
        self.pair_args = (
            *self.vector_args[:4],
            owner.geometry,
            self.coefficients,
            self.previous,
            self.next,
            b.storage["count"],
            self.active,
            self.active_count,
        )
        self.relax = (
            load_kernel("contact.dat_accept.relax_count_program")
            if compact and owner.mesh_contacts
            else None
        )
        self.relax_args = (
            owner.dat_i,
            b.args[1].view(W, -1),
            self.coefficients,
            self.previous,
            self.next,
            self.caps,
            self.active,
            self.active_count,
            b.args[4].view(W, w.n),
            b.body_factor,
            b.storage["count"],
        )
        self.prepare = None
        if can_prepare:
            self.prepare = bind(
                load_kernel(
                    "contact.dat_accept.prepare_program",
                    threads,
                    not owner.mesh_contacts,
                    w.model.analytic_collision,
                ),
                scalars=(planes,),
            )
            self.prepare_args = (
                *self.vector_args[:-2],
                b.args[0].view(W, w.ni),
                b.storage["count"],
                b.search_cache.grouped.sizes,
                b.body_pose,
                b.body_motion,
            )
        self.initialize_counts_kernel = (
            None
            if can_prepare
            else load_kernel("contact.dat_accept.initialize_program")
        )
        self.initialize_counts_args = (
            b.args[0].view(W, w.ni),
            b.storage["count"],
            b.search_cache.grouped.sizes,
            self.previous,
            self.next,
            self.caps,
            self.active_count,
        )
        self.publish_empty = None
        if not owner.mesh_contacts and self.prepare is None:
            publish = bind(
                load_kernel(
                    "contact.dat_accept.vectors_program",
                    "publish",
                    self.vector_config.get("analytic", False),
                ),
                scalars=(self.vector_config["planes"],),
            )
            self.publish_empty = lambda: publish(*self.vector_args)
        self.planes = planes

    def initialize(self):
        # Resource-qualified production uses prepare; build the separated oracle
        # only if explicitly called, outside capture. Do not compile dead stages.
        for mode in ("initialize", "planes"):
            if mode not in self.vectors:
                self.vectors[mode] = bind(
                    load_kernel(
                        "contact.dat_accept.vectors_program",
                        mode,
                        self.vector_config.get("analytic", False),
                    ),
                    scalars=(self.vector_config["planes"],),
                )
        with torch.cuda.nvtx.range("stage/dat_anchor/relative_initialize"):
            self.vectors["initialize"](*self.vector_args)
            if self.planes:
                self.vectors["planes"](*self.vector_args)

    def initialize_counts(self):
        """The separate planes pass may reduce several vertices into one body."""
        self.initialize_counts_kernel(*self.initialize_counts_args)
        if self.planes:
            self.vectors["planes"](*self.vector_args)

    def __call__(self):
        with torch.cuda.nvtx.range("stage/dat_anchor/relative_accept"):
            if self.relax is not None:
                self.relax(*self.relax_args, self.passes)
            else:
                for _ in range(self.passes - 1):
                    self.vectors["reset"](*self.vector_args)
                    self.propagate(*self.pair_args)
                self.vectors["publish"](*self.vector_args)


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
        self.mesh_contacts = getattr(source, "mesh_contacts", True)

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
        b.search_delta = torch.zeros(
            (W, w.n, 10 if w.model.analytic_collision else (4 if b.curved else 3)),
            device="cuda",
        )
        b.search_motion = torch.zeros((W, w.n), device="cuda")
        b.cache_motion = torch.zeros_like(b.search_motion)
        for (kind, nn, lengths), (nodes, bounds, refits, _) in zip(
            w.tree_specs, source.trees
        ):
            native_refits = [
                (
                    bind(
                        load_kernel(
                            "contact.spatial.dat_refit_program",
                            kind,
                            depth == 0,
                            128,
                            b.curved,
                            analytic=w.model.analytic_collision,
                        ),
                        views={
                            0: (W, w.ni),
                            1: (W, w.nf),
                            2: (W, w.n, 3),
                            3: (W, nn, 4),
                            4: (W, count),
                            5: (W, nn, 2, 3),
                        },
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
        self.body = getattr(source, "rigid_bodies", None)
        b.rigid_bodies = self.body
        b.body_pose = (
            self.body.anchor if self.body else torch.empty((W, 1, 7), device="cuda")
        )
        b.body_motion = (
            self.body.motion if self.body else torch.empty((W, 1, 6), device="cuda")
        )
        b.body_factor = (
            self.body.factor
            if self.body is not None
            else torch.ones((W, 1), device="cuda")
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
                bind(
                    load_kernel(
                        "contact.contact_slots.slot_stage_program",
                        "clear_reset" if mode == "clear" else mode,
                        128,
                        bool(slots.layout[Field.shape_geometry]),
                    ),
                    scalars=(
                        max(
                            max(1, (w.n + 128 - 1) // 128),
                            min((w.cap + 128 - 1) // 128, max(1, 128 // W)),
                        ),
                    ),
                ),
                "contact_refresh/slot_" + mode,
            )
            for mode in ("clear", "retire", "birth", "finish")
        }
        slots.kernels["retire"] = labelled(
            source.contact_slots.kernels["retire"], "contact_refresh/slot_retire"
        )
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
        b.fused_dat = False
        b.relative_accept = self.relative_accept = RelativeAcceptance(self)
        c.grouped.build_geometry(self.geometry, slots)
        self.reset = load_kernel("contact.dat_accept.reset_program", True)
        self.header = bind(
            load_kernel("contact.dat_accept.header_program"),
            scalars=(self.dat_capacity,),
        )
        for force, guard in c.guards.items():
            publish = labelled(
                bind(
                    load_kernel("contact.search_guard.coverage_publish_program"),
                    views={0: (W, 14)},
                    scalars=(int(force),),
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
        self.empty_refresh = None
        if not self.mesh_contacts:
            self.empty_refresh = bind(
                load_kernel("contact.dat_accept.empty_refresh_program"),
                scalars=(w.n, w.cap),
            )
            self.empty_refresh_args = (
                b.args[0].view(W, w.ni),
                b.storage["count"],
                slots.tensors["control"],
                source.nonlocal_refresh.plane.counts,
            )

        from vertex_lab.contact.contact_state import ResponseDedup

        self.response_dedup = ResponseDedup(b)

    def advance(self, reset):
        b, c = self.batch, self.batch.search_cache
        with torch.cuda.nvtx.range("stage/dat_anchor/prepare"):
            if self.relative_accept.prepare is not None:
                self.relative_accept.prepare(*self.relative_accept.prepare_args)
            else:
                self.relative_accept.initialize_counts()
        if not self.mesh_contacts:
            if self.relative_accept.prepare is None:
                self.header(self.dat_i, b.storage["count"])
                self.relative_accept.publish_empty()
            return
        c.grouped.prediction = True
        if b.trees:
            c.refresh(b, predict=0, force=reset)
        if self.relative_accept.relax is None:
            self.header(self.dat_i, b.storage["count"])
        self.relative_accept()

    def refresh(self, first):
        # DAT accepts points on the proposed segments. Its motion-filtered
        # queue already covers every physical contact at the accepted anchor.
        # Keep that queue; only recompute the physical geometry at the new state.
        if self.empty_refresh is not None:
            with torch.cuda.nvtx.range("stage/contact_refresh/empty_mesh"):
                self.empty_refresh(*self.empty_refresh_args)
            return
        b = self.batch
        b.contact_slots.run("clear", first)
        self.response_dedup.refresh(first)
        b.contact_slots.run("retire", first)
        b.contact_slots.run("birth", first)
