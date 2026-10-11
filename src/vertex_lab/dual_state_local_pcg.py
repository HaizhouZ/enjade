"""Dual trial/anchor lifecycle around the retained native LocalPCG kernels."""

import torch
from .compact_local_pcg import install_local_pcg
from vertex_lab.kernel_api import make_dual_state
from vertex_lab.kernel_api import make_vertex_complete
from .retained_dat.owner import RetainedDAT


class DualStateLocalPCG:
    def __init__(self, batch):
        self.batch = batch
        from .contact_plan import has_mesh_contact_pairs

        self.mesh_contacts = any(has_mesh_contact_pairs(w.model) for w in batch.worlds)
        batch.mesh_contacts = self.mesh_contacts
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
        self.transitions = {}
        if self.bodies is not None:
            from vertex_lab.kernel_api import make_dual_transition

            bodies = self.bodies
            threads = 1 << (max(32, w.n, bodies.count) - 1).bit_length()
            device = torch.cuda.get_device_properties(self.q.device)
            if threads <= device.max_threads_per_block:
                self.transitions = {
                    mode: make_dual_transition(
                        **config,
                        bodies=bodies.count,
                        soft_n=bodies.soft_n,
                        planes=self.complete.plane.planes,
                        mode=mode,
                        threads=threads,
                    )
                    for mode in ("trial_step", "anchor_bind", "anchor_accept", "commit")
                }
                self.transition_args = (
                    *self.state_args,
                    *bodies.state_args[1:-2],
                    bodies.points,
                    bodies.curve,
                )
        self.completion = {
            mode: make_vertex_complete(
                **config,
                mode=mode,
                planes=self.complete.plane.planes,
                tile=batch.search_cache.completion_tile,
                update_search=False,
                plane_predict=mode == "prediction",
            )
            for mode in ("prediction", "dual", "dual_anchor")
        }

        self.outer_finish = None
        threads = 1 << (max(32, w.n) - 1).bit_length()
        device = torch.cuda.get_device_properties(self.q.device)
        if (
            threads <= device.max_threads_per_block
            and 12 * w.n <= device.shared_memory_per_block
        ):
            from vertex_lab.kernel_api import make_outer_finish

            self.outer_finish = make_outer_finish(
                **config,
                cap=w.cap,
                planes=self.complete.plane.planes,
                threads=threads,
            )
            ca, slots = self.complete.args, batch.contact_slots.tensors
            self.finish_args = (
                *ca[:5],
                ca[6],
                ca[7],
                *ca[9:18],
                batch.storage["settings"],
                *(
                    slots[name]
                    for name in (
                        "ids",
                        "weights",
                        "data",
                        "state",
                        "episode",
                        "rows",
                        "previous",
                        "control",
                    )
                ),
            )

        self.fused_anchor = self.outer_finish is None
        self.anchor_complete_args = list(self.complete.args)
        self.anchor_complete_args[18] = self.anchor
        self.retained_dat = RetainedDAT(batch)
        from .nonlocal_refresh import NonlocalRefresh

        batch.nonlocal_refresh = NonlocalRefresh(batch, preserve_csr=True)
        self.contact_refresh = None
        from .contact_area import ContactArea

        self.contact_area = ContactArea(self)
        if self.contact_area.enabled:
            batch.compact_local.contact_area = self.contact_area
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

    def transition(self, mode):
        if self.transitions:
            with torch.cuda.nvtx.range("stage/dual_state/transition_" + mode):
                self.transitions[mode](*self.transition_args)
            return
        self.state(mode)
        bodies = self.bodies
        if bodies is None:
            return
        body_mode = {
            "trial_step": "trial",
            "anchor_bind": "motion",
            "anchor_accept": "anchor",
            "commit": "commit",
        }[mode]
        bodies.state(body_mode)
        if mode == "trial_step":
            bodies.publish(bodies.trial, self.trial)
        elif mode == "anchor_bind":
            bodies.publish(bodies.anchor, self.anchor, curve=True)
        elif mode == "anchor_accept":
            bodies.publish(bodies.anchor, self.anchor)

    def advance_anchor(self, first=False, bound=False):
        if not bound:
            self.transition("anchor_bind")
        elif self.bodies is not None:
            self.bodies.state("motion")
            self.bodies.publish(self.bodies.anchor, self.anchor, curve=True)
        self.retained_dat.advance(reset=first)
        self.transition("anchor_accept")

    def refresh(self, first):
        self.batch.compact_local.contact_response_ready = False
        if self.contact_refresh is not None:
            self.contact_refresh(first)
            self.batch.compact_local.contact_response_ready = True
            self.contact_area.apply()
            return
        else:
            self.retained_dat.refresh(first)
            # Publish native vertex-contact incidence after refreshing identities.
            if self.mesh_contacts:
                self.batch.nonlocal_refresh.publish()
        prepared = getattr(self, "prepared_material", None)
        if prepared is not None:
            prepared.publish_trial()
        else:
            self.state("trial_bind")
        if self.mesh_contacts and "contact_prepare" in self.stages:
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
            if hasattr(self, "outer_gate"):
                self.refresh(first=True)
                self.stages["local"](*args, 0)
                self.finish_outer()

                def prepare():
                    self.refresh(first=False)
                    b.compact_local.pcg.initialize(*args, 0)

                def solve_finish():
                    b.compact_local.pcg.solve()
                    self.finish_outer()

                self.outer_gate.remaining(prepare, solve_finish, sweeps)
            else:
                for outer in range(sweeps):
                    self.refresh(first=outer == 0)
                    self.stages["local"](*args, 0)
                    self.finish_outer()
            self.transition("commit")
            if self.bodies is not None and self.bodies.joints is not None:
                self.bodies.joints.state("commit")
            b.health()
            b.publish_contact_count()
        finally:
            b.in_nonlocal_step = False

    def finish_outer(self):
        self.transition("trial_step")
        if self.bodies is not None and self.bodies.joints is not None:
            self.bodies.joints.state("dual")
        with torch.cuda.nvtx.range("stage/dual_state/outer_finish"):
            if self.outer_finish is not None:
                self.outer_finish(*self.finish_args)
            else:
                self.complete.plane.counts.zero_()
                if self.fused_anchor:
                    self.completion["dual_anchor"](*self.anchor_complete_args, 0)
                    self.batch.contact_slots.finish(False, positions=self.trial)
                else:
                    self.completion["dual"](*self.complete.args, 0)
                    self.batch.contact_slots.finish(False)
        self.advance_anchor(bound=self.fused_anchor)


def install_dual_state_local_pcg(
    simulation,
    inner=5,
    *,
    residual_forwarding=False,
    outer_atol=None,
    outer_torque_atol=1e-5,
    outer_gap_atol=1e-5,
):
    """Absolute outer tolerances: force N, torque Nm, AL/anchor gap metres."""
    if outer_atol is not None:
        import math

        if not all(
            math.isfinite(x) and 0 <= x <= torch.finfo(torch.float32).max
            for x in (outer_atol, outer_torque_atol, outer_gap_atol)
        ):
            raise ValueError(
                "Outer absolute tolerances must be finite, nonnegative FP32 values"
            )
    install_local_pcg(simulation, inner)
    for batch in simulation.runtime_batches:
        batch.nonlocal_step = DualStateLocalPCG(batch)
    if residual_forwarding:
        from .local_residual_forwarding import install_local_residual_forwarding

        install_local_residual_forwarding(simulation)
    from .prepared_material import PreparedMaterial

    for batch in simulation.runtime_batches:
        base = getattr(batch.compact_local.pcg, "base", batch.compact_local.pcg)
        if PreparedMaterial.supported(base):
            batch.nonlocal_step.prepared_material = PreparedMaterial(
                batch.nonlocal_step
            )
    if outer_atol is not None:
        from .outer_gate import OuterGate

        for batch in simulation.runtime_batches:
            owner = batch.nonlocal_step
            owner.outer_gate = OuterGate(
                owner, outer_atol, outer_torque_atol, outer_gap_atol
            )
    return simulation
