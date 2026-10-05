"""Feasible common-motion propagation for the dual-state anchor."""

import torch
from .tile_relative_accept import make_vectors, make_pairs, make_relax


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
        modes = (
            ("initialize", "planes")
            if compact
            else ("initialize", "planes", "reset", "publish")
        )
        self.vectors = {
            mode: make_vectors(**common, planes=planes, mode=mode) for mode in modes
        }
        self.propagate = (
            None
            if compact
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
        self.relax = make_relax(**common, cap=owner.dat_capacity) if compact else None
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
        )
        self.planes = planes

    def initialize(self):
        with torch.cuda.nvtx.range("stage/dat_anchor/relative_initialize"):
            self.vectors["initialize"](*self.vector_args)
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
