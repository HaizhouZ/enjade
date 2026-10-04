"""Dual trial/anchor lifecycle around the retained native LocalPCG kernels."""

import torch
from .compact_local_pcg import install_local_pcg
from .tile_dual_local_pcg import make_dual_state
from .tile_vertex_complete import make_vertex_complete
from .retained_dat.owner import RetainedDAT


class DualStateLocalPCG:
    def __init__(self, batch):
        self.batch = batch
        self.bodies = getattr(batch, "rigid_bodies", None)
        self.original = batch.nonlocal_step
        self.stages = self.original.stages
        self.complete = self.original.complete
        local = batch.compact_local
        w, W = batch.worlds[0], batch.size
        self.q = batch.args[2].view(W, w.n, 3)
        self.trial = self.q.clone()
        self.anchor = self.q.clone()
        batch.storage.update(dual_state_trial=self.trial, dual_state_anchor=self.anchor)
        config = dict(worlds=W, n=w.n, ni=w.ni, nf=w.nf, layout=local.layout)
        self.states = {
            mode: make_dual_state(
                **config, mode=mode, planes=self.complete.plane.planes
            )
            for mode in (
                "trial_step",
                "trial_bind",
                "anchor_bind",
                "anchor_accept",
                "commit",
            )
        }
        self.state_args = (
            batch.args[0].view(W, w.ni),
            batch.args[1].view(W, w.nf),
            self.q,
            batch.args[3].view(W, w.n, 3),
            batch.args[4].view(W, w.n),
            local.values["Q32"],
            self.trial,
            self.anchor,
            batch.target.view(W, w.n, 3),
            batch.velocity.view(W, w.n, 3),
            batch.storage["count"],
            local.pcg.diagnostic,
            local.values["PlaneTable"],
        )
        self.completion = {
            mode: make_vertex_complete(
                **config,
                mode=mode,
                planes=self.complete.plane.planes,
                tile=batch.search_cache.completion_tile,
                update_search=False,
            )
            for mode in ("prediction", "dual")
        }

        self.retained_dat = RetainedDAT(batch)
        # Keep every mutable retained-search buffer in native capture snapshots.
        owner = self.retained_dat
        cache = owner.batch.search_cache
        tensors = dict(owner.batch.storage)
        for prefix, obj in (("owner", owner), ("batch", owner.batch), ("cache", cache)):
            tensors.update(
                (prefix + "_" + name, value)
                for name, value in vars(obj).items()
                if isinstance(value, torch.Tensor)
            )
        for index, (_, bounds, _, _) in enumerate(owner.batch.trees):
            tensors[f"bounds_{index}"] = bounds
        batch.storage.update(
            ("dual_state_radius_" + name, value) for name, value in tensors.items()
        )

    def state(self, mode):
        with torch.cuda.nvtx.range("stage/dual_state/" + mode):
            self.states[mode](*self.state_args)

    def advance_anchor(self, first=False):
        self.state("anchor_bind")
        if self.bodies is not None:
            self.bodies.state("motion")
            self.bodies.publish(self.bodies.anchor, self.anchor, curve=True)
        self.retained_dat.advance(reset=first)
        self.state("anchor_accept")
        if self.bodies is not None:
            self.bodies.state("anchor")
            self.bodies.publish(self.bodies.anchor, self.anchor)

    def refresh(self, first):
        self.retained_dat.refresh(first)
        # LocalPCG reads native vertex-contact incidence, unlike the old operator.
        self.batch.nonlocal_refresh.publish()
        self.state("trial_bind")
        if "contact_prepare" in self.stages:
            self.stages["contact_prepare"](*self.batch.args)

    def advance(self, args, nc, sweeps):
        if nc != 1:
            raise ValueError("Dual-state local PCG requires its single color")
        b = self.batch
        b.in_nonlocal_step = True
        try:
            begin_frame = getattr(b.compact_local.pcg, "begin_frame", None)
            if begin_frame is not None:
                begin_frame()
            self.anchor.copy_(self.q)
            self.complete.predict()
            self.stages["material_prepare"](*args)
            if self.bodies is not None:
                self.bodies.pcg.diagnostic.zero_()
                if self.bodies.joints is not None:
                    self.bodies.joints.state("begin")
                self.bodies.state("begin")
                self.bodies.publish(self.bodies.trial, self.trial)
            self.complete.plane.counts.zero_()
            self.completion["prediction"](*self.complete.args, 0)
            self.trial.copy_(self.q)
            self.advance_anchor(first=True)
            for outer in range(sweeps):
                self.refresh(first=outer == 0)
                self.stages["local"](*args, 0)
                self.state("trial_step")
                if self.bodies is not None:
                    self.bodies.state("trial")
                    if self.bodies.joints is not None:
                        self.bodies.joints.state("dual")
                    self.bodies.publish(self.bodies.trial, self.trial)
                self.complete.plane.counts.zero_()
                self.completion["dual"](*self.complete.args, 0)
                b.contact_slots.finish(False)
                self.advance_anchor()
            self.state("commit")
            if self.bodies is not None:
                self.bodies.state("commit")
                if self.bodies.joints is not None:
                    self.bodies.joints.state("commit")
            b.health()
            b.publish_contact_count()
        finally:
            b.in_nonlocal_step = False


def install_dual_state_local_pcg(simulation, inner=5, *, residual_forwarding=False):
    """Install before stepping/capture; physical substeps and outer budget stay intact."""
    install_local_pcg(simulation, inner)
    for batch in simulation.runtime_batches:
        batch.nonlocal_step = DualStateLocalPCG(batch)
    if residual_forwarding:
        from .local_residual_forwarding import install_local_residual_forwarding

        install_local_residual_forwarding(simulation)
    return simulation
