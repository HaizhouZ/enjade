"""Dual trial/anchor lifecycle around the PCG local solver."""

import numpy as np

from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for, bind
from vertex_lab.contact.dat import RetainedDAT
from vertex_lab.model.data import BODY_TRANSITION_NAMES
from vertex_lab.solver.data import SoftState
from vertex_lab.solver.pcg import prepare_local_pcg


class DualStateLocalPCG:
    def __init__(self, batch):
        self.batch = batch

        self.mesh_contacts = any(has_mesh_contact_pairs(w.model) for w in batch.worlds)
        batch.mesh_contacts = self.mesh_contacts
        self.bodies = getattr(batch, "rigid_bodies", None)
        self.stages = batch.nonlocal_step.stages
        self.complete = batch.nonlocal_step.complete
        local = batch.compact_local
        self.complete.values.update(
            BodyPose=local.values["BodyPose"], BodyPrior=local.values["BodyPrior"]
        )
        w, W = batch.worlds[0], batch.size
        self.q = batch.args[2].view(W, w.n, 3)
        self.trial = self.q.clone()
        self.anchor = self.q.clone()
        batch.storage.update(dual_state_trial=self.trial, dual_state_anchor=self.anchor)
        config = dict(worlds=W, layout=local.layout)
        self.states = {
            mode: bind(
                load_kernel(
                    "solver.dual_state.dual_state_program",
                    mode,
                    config.get("tile", 128),
                ),
                scalars=(self.complete.plane.planes,),
            )
            for mode in (
                "trial_step",
                "trial_bind",
                "anchor_bind",
                "anchor_accept",
                "commit",
            )
        }
        self.soft_state = SoftState(
            integers=batch.args[0].view(W, w.ni),
            scalars=batch.args[1].view(W, w.nf),
            positions=self.q,
            displacement=batch.args[3].view(W, w.n, 3),
            factors=batch.args[4].view(W, w.n),
            aligned=local.values["Q32"],
            trial=self.trial,
            anchor=self.anchor,
            target=batch.target.view(W, w.n, 3),
            velocity=batch.velocity.view(W, w.n, 3),
            status=batch.storage["count"],
            diagnostic=local.pcg.diagnostic,
            plane_table=local.values["PlaneTable"],
        )
        self.state_args = arguments_for(self.states["trial_step"], self.soft_state)
        self.transitions = {}
        self.inline_surface = False
        if self.bodies is not None:
            bodies = self.bodies
            self.complete.configure_bodies(bodies)
            threads = 1 << (
                (max(32, (w.n + 31) // 32 * 32 + bodies.count) - 1).bit_length()
            )
            self.inline_surface = (
                threads <= gpu.device_properties(self.q.device).max_threads_per_block
            )
            if self.inline_surface:
                update_values = bodies.lifecycle.named_values(BODY_TRANSITION_NAMES)
                update_values.update(
                    Displacement=local.pcg.displacement,
                    Local=bodies.points,
                    Curve=bodies.curve,
                )
            else:
                update_values = bodies.update_values()
            for mode in ("trial_step", "anchor_bind", "anchor_accept", "commit"):
                program = bind(
                    load_kernel(
                        "solver.dual_state.dual_transition_program", mode, threads
                    )
                    if self.inline_surface
                    else load_kernel(
                        "solver.dual_state.parallel_transition_program",
                        mode,
                    ),
                    scalars=(self.complete.plane.planes,),
                )
                self.transitions[mode] = (
                    program,
                    arguments_for(program, self.soft_state, update_values),
                )
        self.completion = {
            mode: bind(
                load_kernel(
                    "solver.vertex_kernels.vertex_complete_program",
                    mode,
                    128,
                    bool(config["layout"][Field.shape_geometry]),
                    *(
                        (1,)
                        if mode == "dual_anchor" and self.bodies is not None
                        else ()
                    ),
                ),
            )
            for mode in ("prediction", "dual_anchor")
        }

        self.complete.args = arguments_for(
            self.completion["prediction"], self.complete.values
        )

        self.outer_finish = None
        threads = 1 << (max(32, w.n) - 1).bit_length()
        device = gpu.device_properties(self.q.device)
        if (
            threads <= device.max_threads_per_block
            and 12 * w.n <= device.shared_memory_per_block
        ):
            self.outer_finish = load_kernel(
                "solver.convergence.outer_finish_program",
                threads,
                bool(config["layout"][Field.shape_geometry]),
            )
            slots = batch.contact_slots
            values = self.complete.values | slots.values
            values.update(
                PlaneState=self.complete.values["State"],
                Status=batch.storage["count"],
                BodyPose=local.values["BodyPose"],
                BodyPrior=local.values["BodyPrior"],
            )
            self.finish_args = arguments_for(self.outer_finish, values)

        self.anchor_complete_args = list(
            arguments_for(
                self.completion["dual_anchor"],
                self.bodies.update_values() if self.bodies is not None else {},
                self.complete.values,
            )
        )
        self.anchor_complete_args[
            self.completion["dual_anchor"].argument_names.index("Anchor")
        ] = self.anchor
        self.retained_dat = RetainedDAT(batch)
        from vertex_lab.contact.contact_state import ContactArea

        self.contact_area = ContactArea(self)
        if self.contact_area.enabled:
            batch.compact_local.contact_area = self.contact_area
        self.retained_dat.response_dedup.bind_trial(
            self.trial,
            self.bodies.trial
            if self.bodies is not None
            else self.retained_dat.batch.body_pose,
        )
        # Keep every mutable retained-search buffer in native capture snapshots.
        owner = self.retained_dat
        cache = owner.batch.search_cache
        tensors = dict(owner.batch.storage)
        for prefix, obj in (("owner", owner), ("batch", owner.batch), ("cache", cache)):
            tensors.update(
                (prefix + "_" + name, value)
                for name, value in vars(obj).items()
                if isinstance(value, gpu.Tensor)
            )
        for index, (_, bounds, _, _) in enumerate(owner.batch.trees):
            tensors[f"bounds_{index}"] = bounds
        batch.storage.update(
            ("dual_state_radius_" + name, value) for name, value in tensors.items()
        )

    def state(self, mode):
        with gpu.trace("stage/dual_state/" + mode):
            if self.q.numel():
                self.states[mode](*self.state_args)

    def transition(self, mode):
        bodies = self.bodies
        if bodies is None:
            self.state(mode)
            return
        if not self.q.numel():
            bodies.state(
                dict(
                    trial_step="trial",
                    anchor_bind="motion",
                    anchor_accept="anchor",
                    commit="commit",
                )[mode]
            )
            return
        program, args = self.transitions[mode]
        with gpu.trace("stage/dual_state/transition_" + mode):
            program(*args)
        if self.inline_surface:
            return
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
            self.bodies.publish(self.bodies.anchor, self.anchor, curve=True)
        self.retained_dat.advance(reset=first)
        self.transition("anchor_accept")

    def refresh(self, first):
        self.batch.compact_local.contact_response_ready = False
        self.retained_dat.refresh(first)
        # Publish direct BSR support and ordered destination sources.
        if self.mesh_contacts:
            self.batch.compact_local.pcg.refresh_contacts()
        self.batch.compact_local.contact_response_ready = True
        self.contact_area.apply()
        self.state("trial_bind")

    def advance(self, args, sweeps):
        b = self.batch
        b.in_nonlocal_step = True
        try:
            begin_frame = getattr(b.compact_local.pcg, "begin_frame", None)
            if begin_frame is not None:
                begin_frame()
            self.anchor.copy_(self.q)
            if self.bodies is not None:
                self.bodies.pcg.diagnostic.zero_()
            if self.bodies is not None and self.bodies.joints is not None:
                self.bodies.joints.state("begin")
            self.complete.predict()
            self.stages["material_prepare"](*args)
            if self.bodies is not None:
                self.bodies.publish(self.bodies.trial, self.trial)
            self.complete.plane.counts.zero_()
            if self.q.numel():
                self.completion["prediction"](*self.complete.args)
            self.trial.copy_(self.q)
            self.advance_anchor(first=True)
            if hasattr(self, "outer_gate"):
                self.refresh(first=True)
                self.stages["local"](*args)
                self.finish_outer()

                def prepare():
                    self.refresh(first=False)
                    b.compact_local.pcg.initialize(*args)

                def solve_finish():
                    b.compact_local.pcg.solve()
                    self.finish_outer()

                self.outer_gate.remaining(prepare, solve_finish, sweeps)
            else:
                for outer in range(sweeps):
                    self.refresh(first=outer == 0)
                    self.stages["local"](*args)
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
        with gpu.trace("stage/dual_state/outer_finish"):
            if self.outer_finish is not None:
                self.outer_finish(*self.finish_args)
            else:
                self.complete.plane.counts.zero_()
                self.completion["dual_anchor"](*self.anchor_complete_args)
                self.batch.contact_slots.finish(positions=self.trial)
        self.advance_anchor(bound=self.outer_finish is None)


def install_dual_state_local_pcg(
    simulation,
    inner=5,
    *,
    residual_forwarding=True,
    outer_atol=None,
    outer_torque_atol=1e-5,
    outer_gap_atol=1e-5,
    assembly_factory=None,
):
    """Absolute outer tolerances: force N, torque Nm, AL/anchor gap metres."""
    if simulation.graph is not None or simulation.time != 0:
        raise ValueError("Install PCG before the first step and graph capture")
    if outer_atol is not None:
        import math

        if not all(
            math.isfinite(x) and 0 <= x <= np.finfo(gpu.float32).max
            for x in (outer_atol, outer_torque_atol, outer_gap_atol)
        ):
            raise ValueError(
                "Outer absolute tolerances must be finite, nonnegative FP32 values"
            )
    options = dict(
        inner=inner,
        residual_forwarding=residual_forwarding,
        outer_atol=outer_atol,
        outer_torque_atol=outer_torque_atol,
        outer_gap_atol=outer_gap_atol,
        assembly_factory=assembly_factory,
    )
    if getattr(simulation, "pcg_options", None) == options and all(
        batch.compact_local.material_revisions
        == tuple(w.material_revision for w in batch.worlds)
        for batch in simulation.runtime_batches
    ):
        return simulation
    simulation.pcg_options = options
    return rebuild_solver(simulation)


def rebuild_solver(simulation):
    options = simulation.pcg_options
    prepare_local_pcg(
        simulation,
        options["inner"],
        residual_forwarding=options["residual_forwarding"],
        assembly_factory=options["assembly_factory"],
    )
    for batch in simulation.runtime_batches:
        batch.nonlocal_step = DualStateLocalPCG(batch)
    if options["outer_atol"] is not None:
        from vertex_lab.solver.outer_gate import OuterGate

        for batch in simulation.runtime_batches:
            owner = batch.nonlocal_step
            owner.outer_gate = OuterGate(
                owner,
                options["outer_atol"],
                options["outer_torque_atol"],
                options["outer_gap_atol"],
            )
    return simulation


def has_mesh_contact_pairs(model):
    """Conservative proof: soft vertices or any unfiltered body pair need search."""
    if not model.contact.self_contact or (
        not len(model.collision_triangles) and not len(model.collision_edges)
    ):
        return False
    if model.soft_vertex_count:
        return True
    excluded = {
        tuple(sorted((joint.parent, joint.child)))
        for joint in model.joints
        if joint.parent >= 0 and not joint.collide_connected
    }
    pairs = model.data.get("excluded_body_pairs", ())
    if len(pairs):
        # Input topology metadata, never read during graph execution.
        pairs = pairs.numpy() if hasattr(pairs, "numpy") else pairs
        excluded.update(tuple(sorted(map(int, pair))) for pair in pairs)
    return any(
        (a, b) not in excluded
        for a in range(len(model.bodies))
        for b in range(a + 1, len(model.bodies))
    )
