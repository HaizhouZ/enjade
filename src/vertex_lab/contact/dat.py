# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Dynamic-radius search and relative-motion DAT ownership."""

from functools import partial, wraps
from types import SimpleNamespace

from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for, bind
from vertex_lab.contact.dat_search import SearchCache

DEFAULT_PASSES = 2


IDENTITY = f"relative-motion-monotone-{DEFAULT_PASSES}-pass"


class RelativeAcceptance:
    def __init__(self, owner, passes=DEFAULT_PASSES):
        self.owner, self.passes = owner, passes
        b, local = owner.batch, owner.scratch
        w, W = b.worlds[0], b.size
        bodies = len(w.model.bodies)
        self.previous = gpu.zeros((W, w.n + bodies), device="cuda")
        self.next = gpu.ones_like(self.previous)
        self.caps = gpu.ones_like(self.previous)
        self.coefficients = gpu.empty(
            (W, owner.dat_capacity, 8), dtype=gpu.float32, device="cuda"
        )
        self.active = gpu.empty((W, owner.dat_capacity), dtype=gpu.int32, device="cuda")
        self.active_count = gpu.zeros((W,), dtype=gpu.int32, device="cuda")
        self.curve = b.curve if bodies else gpu.zeros((W, 1, 5), device="cuda")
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
        self.planes, self.analytic = planes, w.model.analytic_collision
        self.values = dict(
            I=owner.dat_i,
            F=b.args[1].view(W, -1),
            D=b.args[3].view(W, w.n, 3),
            Curve=self.curve,
            Table=local.values["PlaneTable"],
            Previous=self.previous,
            Next=self.next,
            Caps=self.caps,
            Factors=b.args[4].view(W, w.n),
            BodyFactors=b.body_factor,
            ActiveCount=self.active_count,
            BodyPose=b.body_pose,
            BodyMotion=b.body_motion,
            Geometry=owner.geometry,
            Coefficients=self.coefficients,
            Active=self.active,
            Count=b.storage["count"],
            Status=b.storage["count"],
            Header=b.args[0].view(W, w.ni),
            Sizes=b.search_cache.grouped.sizes,
            planes=planes,
            Passes=passes,
            jobs=min((owner.dat_capacity + 127) // 128, max(8, 128 // W)),
        )
        compact = w.n + bodies <= 8192
        threads = 1 << (max(32, w.n + bodies) - 1).bit_length()
        can_prepare = (
            threads <= gpu.device_properties(self.previous.device).max_threads_per_block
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
            mode: self.call("vectors_program", mode, self.analytic) for mode in modes
        }
        self.propagate = (
            self.call("pairs_program", False)
            if not compact and owner.mesh_contacts
            else None
        )
        self.relax = (
            self.call("relax_program", True)
            if compact and owner.mesh_contacts
            else None
        )
        self.prepare = (
            self.call(
                "prepare_program", threads, not owner.mesh_contacts, self.analytic
            )
            if can_prepare
            else None
        )
        self.initialize_counts_kernel = self.call("initialize_program")
        self.publish_empty = (
            self.call("vectors_program", "publish", self.analytic)
            if not owner.mesh_contacts and not can_prepare
            else None
        )

    def call(self, operation, *choices):
        kernel = load_kernel("contact.dat_accept." + operation, *choices)
        return partial(kernel, *arguments_for(kernel, self.values))

    def initialize(self):
        # Explicit separated oracle; production uses the resource-qualified preparation.
        for mode in ("initialize", "planes"):
            if mode not in self.vectors:
                self.vectors[mode] = self.call("vectors_program", mode, self.analytic)
        with gpu.trace("stage/dat_anchor/relative_initialize"):
            self.vectors["initialize"]()
            if self.planes:
                self.vectors["planes"]()

    def initialize_counts(self):
        self.initialize_counts_kernel()
        if self.planes:
            self.vectors["planes"]()

    def __call__(self):
        with gpu.trace("stage/dat_anchor/relative_accept"):
            if self.relax is not None:
                self.relax()
            else:
                for _ in range(self.passes - 1):
                    self.vectors["reset"]()
                    self.propagate()
                self.vectors["publish"]()


def labelled(kernel, name):
    @wraps(kernel)
    def call(*args):
        with gpu.trace("stage/" + name):
            return kernel(*args)

    if hasattr(kernel, "argument_names"):
        call.argument_names = kernel.argument_names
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
            else gpu.zeros((1, 1, 1), device="cuda")
        )
        b.search_delta = gpu.zeros(
            (W, w.n, 10 if w.model.analytic_collision else (4 if b.curved else 3)),
            device="cuda",
        )
        b.search_motion = gpu.zeros((W, w.n), device="cuda")
        b.cache_motion = gpu.zeros_like(b.search_motion)
        for (kind, nn, lengths), (nodes, bounds, refits, _) in zip(
            w.tree_specs, source.trees
        ):
            native_refits = [
                (
                    bind(
                        load_kernel(
                            "contact.spatial.refit_program",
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
                    gpu.empty((W * nn, 2, 3), device="cuda"),
                    native_refits,
                    None,
                )
            )
        self.body = getattr(source, "rigid_bodies", None)
        b.rigid_bodies = self.body
        b.body_pose = (
            self.body.anchor if self.body else gpu.empty((W, 1, 7), device="cuda")
        )
        b.body_motion = (
            self.body.motion if self.body else gpu.empty((W, 1, 6), device="cuda")
        )
        b.body_factor = (
            self.body.factor
            if self.body is not None
            else gpu.ones((W, 1), device="cuda")
        )
        c = b.search_cache = SearchCache(b, source.cache_slack, source.cache_capacity)
        source.search_cache = c
        slots = b.contact_slots = source.contact_slots
        self.scratch = source.compact_local
        retire = slots.kernels["retire"]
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
            for mode in ("clear", "finish")
        }
        slots.kernels["retire"] = labelled(retire, "contact_refresh/slot_retire")
        # Actual PCG proposals can require many more DAT pairs than force contacts.
        # Preserve the retained packed topology ABI, with an independent DAT queue.
        b.dat_capacity = self.dat_capacity = c.capacity
        self.dat_ni = w.ni + 5 * self.dat_capacity
        b.dat_i = self.dat_i = gpu.empty(
            (W, self.dat_ni), dtype=gpu.int32, device="cuda"
        )
        b.dat_i[:, : w.ni].copy_(b.args[0].view(W, w.ni))
        b.dat_i[:, Field.dat_candidates] = w.ni
        self.geometry = gpu.empty((W, self.dat_capacity, 10), device="cuda")
        b.relative_accept = self.relative_accept = RelativeAcceptance(self)
        c.grouped.build_geometry(self.geometry)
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

            inputs = dict(
                Settings=b.dat_settings.view(W, 14),
                Saved=c.saved_settings,
                Control=c.control,
                Partial=c.guard_partial,
                GroupCounts=c.grouped.counts,
                SlotControl=slots.tensors["control"],
                Count=b.storage["count"],
                I=b.args[0].view(W, w.ni),
            )
            calls = tuple(
                partial(
                    publish, *arguments_for(publish, inputs | dict(prepared=prepared))
                )
                for prepared in (0, 1)
            )

            def bound(_calls=calls):
                _calls[int(c.prepared)]()

            guard.publish = bound
            guard.tiles = labelled(guard.tiles, "dat_anchor/retained_coverage_tiles")
        g = c.grouped
        for name in ("commit", "prefix", "scatter", "filter_kernel"):
            setattr(g, name, labelled(getattr(g, name), "dat_anchor/retained_" + name))
        g.kernels = {
            kind: labelled(kernel, "dat_anchor/retained_geometry_" + str(kind))
            for kind, kernel in g.kernels.items()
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
                source.nonlocal_step.complete.plane.counts,
                self.scratch.values["ContactEnds"],
            )

        from vertex_lab.contact.contact_state import ResponseDedup

        self.response_dedup = ResponseDedup(b)

    def advance(self, reset):
        b, c = self.batch, self.batch.search_cache
        with gpu.trace("stage/dat_anchor/prepare"):
            if self.relative_accept.prepare is not None:
                self.relative_accept.prepare()
            else:
                self.relative_accept.initialize_counts()
        if not self.mesh_contacts:
            if self.relative_accept.prepare is None:
                self.header(self.dat_i, b.storage["count"])
                self.relative_accept.publish_empty()
            return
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
            with gpu.trace("stage/contact_refresh/empty_mesh"):
                self.empty_refresh(*self.empty_refresh_args)
            return
        b = self.batch
        b.contact_slots.run("clear", first)
        self.response_dedup.refresh(first)
        b.contact_slots.run("retire", first)
        b.contact_slots.run("birth", first)
