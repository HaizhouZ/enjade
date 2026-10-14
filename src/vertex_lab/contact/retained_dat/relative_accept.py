"""Feasible common-motion propagation for the dual-state anchor."""

import torch
from vertex_lab.aot.kernel_api import (
    retained_make_vectors as make_vectors,
    retained_make_pairs as make_pairs,
    retained_make_relax_count as make_relax_count,
    retained_make_initialize as make_initialize,
    retained_make_prepare as make_prepare,
)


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
            mode: make_vectors(**self.vector_config, mode=mode) for mode in modes
        }
        self.propagate = (
            None
            if compact or not owner.mesh_contacts
            else make_pairs(**common, cap=owner.dat_capacity, prepare=False)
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
        self.relax = make_relax_count() if compact and owner.mesh_contacts else None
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
            self.prepare = make_prepare(
                **common,
                original_ni=w.ni,
                planes=planes,
                threads=threads,
                empty_mesh=not owner.mesh_contacts,
                analytic=w.model.analytic_collision,
            )
            self.prepare_args = (
                *self.vector_args[:-2],
                b.args[0].view(W, w.ni),
                b.storage["count"],
                b.search_cache.grouped.sizes,
                b.body_pose,
                b.body_motion,
            )
        self.initialize_counts_kernel = None if can_prepare else make_initialize()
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
            publish = make_vectors(**self.vector_config, mode="publish")
            self.publish_empty = lambda: publish(*self.vector_args)
        self.planes = planes

    def initialize(self):
        # Resource-qualified production uses prepare; build the separated oracle
        # only if explicitly called, outside capture. Do not compile dead stages.
        for mode in ("initialize", "planes"):
            if mode not in self.vectors:
                self.vectors[mode] = make_vectors(**self.vector_config, mode=mode)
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
