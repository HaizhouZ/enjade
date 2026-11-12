from __future__ import annotations

from functools import partialmethod

import tilelang.language.common as T
from tvm.tirx import Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.model.body_math import curve_fraction
from vertex_lab.model.body import (
    RigidBodyNativeAlgo,
    worlds as transition_worlds,
    bodies as transition_bodies,
    proxies as transition_proxies,
    surface_n as transition_n,
    surface_ni as transition_ni,
    surface_nf as transition_nf,
)
from vertex_lab.model.data import SurfacePhase

"""Dual trial/anchor lifecycle around the PCG local solver."""

from vertex_lab.common.fields import Field
from vertex_lab.model.data import TransitionPhase
from vertex_lab.solver.data import AssemblyData, IntegrationData


transition_planes = T.dynamic("plane_storage")






class DualStateSolve:








    @partialmethod
    @T.macro
    def update_point(self, mode, v, w):
        state = self.integration
        planes = self.plane_count
        plane_table = self.plane_table
        layout = T.make_tensor(
            state.integers.access_ptr("rw"), (state.integers.shape[1],), "int32"
        )
        valid = T.alloc_var("bool", init=state.status[w, 2] == 0)
        if mode == TransitionPhase.ANCHOR_ACCEPT.value:
            if (
                valid
                and (
                    layout[Field.collision_vertex_mask] == 0
                    or state.integers[w, layout[Field.collision_vertex_mask] + v] != 0
                )
                and (
                    layout[Field.body_count] == 0 or v < layout[Field.soft_vertex_count]
                )
            ):
                # Intersect analytic half-spaces with the mesh DAT
                # fraction before the same endpoint publication.
                for plane in T.serial(planes):
                    budget = T.alloc_var("float32", init=-plane_table[w, plane, 7] - state.scalars[w, layout[Field.collision_thickness] + v])
                    closing = T.alloc_var("float32", init=0)
                    for k in T.unroll(3):
                        normal = plane_table[w, plane, k]
                        budget = T.ieee_fmaf(
                            normal,
                            state.scalars[w, layout[Field.reference] + 3 * v + k],
                            budget,
                            rounding_mode="rd",
                        )
                        closing = T.ieee_fmaf(
                            -normal,
                            state.displacement[w, v, k],
                            closing,
                            rounding_mode="ru",
                        )
                    fraction = T.alloc_local((1,), "float32")
                    curve_fraction(
                        T.float32(closing),
                        0.0,
                        T.float32(budget),
                        state.scalars[w, layout[Field.dat_gamma]],
                        fraction,
                    )
                    state.factors[w, v] = T.min(state.factors[w, v], fraction[0])
        if mode == TransitionPhase.TRIAL.value:
            diagnostic = self.diagnostic
            # Every block sees the same completed PCG diagnostics.
            # Do not rely on one block's status write to gate others.
            valid = (
                valid
                and diagnostic[w, 0] == 0
                and diagnostic[w, 1] == 0
                and diagnostic[w, 2] == 0
            )
            if v == 0 and (
                diagnostic[w, 0] != 0 or diagnostic[w, 1] != 0 or diagnostic[w, 2] != 0
            ):
                T.atomic_or(state.status[w, 2], 16)
        packed = T.alloc_local((4,), "float32")
        for k in T.unroll(3):
            value = T.alloc_var("float32", init=state.positions[w, v, k])
            if mode == TransitionPhase.TRIAL.value:
                if valid:
                    value = state.trial[w, v, k] + state.displacement[w, v, k]
                    if (
                        state.integers[w, layout[Field.particle_flags] + v] & 1 == 0
                        or state.scalars[w, layout[Field.particle_mass] + v] == 0
                    ):
                        value = state.target[w, v, k]
                    state.trial[w, v, k] = value
            elif mode == TransitionPhase.TRIAL_BIND.value:
                value = state.trial[w, v, k]
            elif (
                mode == TransitionPhase.ANCHOR_BIND.value
                or mode == TransitionPhase.COMMIT.value
            ):
                value = state.anchor[w, v, k]
            elif mode == TransitionPhase.ANCHOR_ACCEPT.value:
                value = state.anchor[w, v, k]
                if valid and (
                    layout[Field.body_count] == 0 or v < layout[Field.soft_vertex_count]
                ):
                    value = T.ieee_fmaf(
                        state.displacement[w, v, k],
                        state.factors[w, v],
                        state.scalars[w, layout[Field.reference] + 3 * v + k],
                    )
                    state.anchor[w, v, k] = value
            state.positions[w, v, k] = value
            if mode in (TransitionPhase.TRIAL_BIND.value, TransitionPhase.COMMIT.value):
                packed[k] = value
            state.scalars[w, layout[Field.reference] + 3 * v + k] = value
            state.displacement[w, v, k] = 0.0
            if mode == TransitionPhase.ANCHOR_BIND.value:
                state.displacement[w, v, k] = state.trial[w, v, k] - value
            if mode == TransitionPhase.COMMIT.value:
                state.velocity[w, v, k] = (
                    value - state.scalars[w, layout[Field.old_q] + 3 * v + k]
                ) / state.scalars[w, layout[Field.dt]]
            if T.reinterpret(value, "uint32") & T.uint32(0x7F800000) == T.uint32(
                0x7F800000
            ):
                T.atomic_or(state.status[w, 2], 2)
        state.factors[w, v] = 1.0
        if mode in (TransitionPhase.TRIAL_BIND.value, TransitionPhase.COMMIT.value):
            packed[3] = 0.0
            for k in T.vectorized(4):
                state.aligned[v, w, k] = packed[k]

    def _transition_native(self, inline=False, body_dofs=0):
        self.diagnostic = T.Tensor((transition_worlds, 3), "int32")
        state = self.integration = IntegrationData.native(
            transition_worlds,
            transition_n,
            transition_nf,
            ni=transition_ni,
            status=True,
            scalars=True,
            positions=True,
            displacement=True,
            factors=True,
            anchor=True,
        )
        state.aligned = T.Tensor((transition_n, transition_worlds, 4), "float32")
        state.trial = T.Tensor((transition_worlds, transition_n, 3), "float32")
        state.target = T.Tensor((transition_worlds, transition_n, 3), "float32")
        state.velocity = T.Tensor((transition_worlds, transition_n, 3), "float32")
        self.plane_table = T.Tensor((transition_worlds, transition_planes, 22), "float32")
        self.plane_count = Var("planes", "int32")
        if inline or body_dofs:
            self.body_transition = (
                RigidBodyNativeAlgo(points=transition_proxies, curve=transition_n)
                if inline else RigidBodyNativeAlgo(body_dofs)
            )
            self.body_transition.integration = self.integration
            self.body_transition.assembly = AssemblyData(
                diagnostic=self.diagnostic,
                displacement=self.body_transition.assembly.displacement,
            )

    @variants(
        *(
            (mode, 128)
            for mode in (
                TransitionPhase.TRIAL.value,
                TransitionPhase.TRIAL_BIND.value,
                TransitionPhase.ANCHOR_BIND.value,
                TransitionPhase.ANCHOR_ACCEPT.value,
                TransitionPhase.COMMIT.value,
            )
        ),
        state=lambda owner, mode, tile: owner._transition_native(),
        bind=True,
        selected=True,
    )
    def dual_state(self, mode, tile=128):
        with T.Kernel(T.ceildiv(transition_n, tile), transition_worlds) as (
            block,
            world,
        ):
            for lane in T.Parallel(tile):
                vertex = block * tile + lane
                if vertex < transition_n:
                    self.update_point(mode, vertex, world)

    @variants(
        *(
            (mode, threads)
            for mode in (
                TransitionPhase.TRIAL.value,
                TransitionPhase.ANCHOR_BIND.value,
                TransitionPhase.ANCHOR_ACCEPT.value,
                TransitionPhase.COMMIT.value,
            )
            for threads in (32, 64, 128, 256, 512, 1024)
        ),
        state=lambda owner, mode, threads: owner._transition_native(inline=True),
        bind=True,
        selected=True,
    )
    def dual_transition(self, mode, threads):
        body_state = self.body_transition
        with T.Kernel(transition_worlds, threads=threads) as world:
            soft_threads = T.ceildiv(transition_n, 32) * 32
            for lane in T.Parallel(threads):
                if lane < soft_threads:
                    if lane < transition_n:
                        self.update_point(mode, lane, world)
                else:
                    body = lane - soft_threads
                    if body < transition_bodies:
                        body_state.update_point(
                            mode,
                            body,
                            world,
                        )
            T.sync_threads()
            if mode != TransitionPhase.COMMIT.value:
                for point in T.Parallel(threads):
                    if point < transition_proxies:
                        body_state.surface_point(
                            SurfacePhase.TRIAL
                            if mode == TransitionPhase.TRIAL.value
                            else (
                                SurfacePhase.CURVE
                                if mode == TransitionPhase.ANCHOR_BIND.value
                                else SurfacePhase.ANCHOR
                            ),
                            point,
                            world,
                        )

    @variants(
        *(
            (mode, dofs)
            for mode in (
                TransitionPhase.TRIAL.value,
                TransitionPhase.ANCHOR_BIND.value,
                TransitionPhase.ANCHOR_ACCEPT.value,
                TransitionPhase.COMMIT.value,
            )
            for dofs in (6, 12)
        ),
        state=lambda owner, mode, body_dofs: owner._transition_native(
            body_dofs=body_dofs
        ),
        bind=True,
        selected=True,
    )
    def parallel_transition(self, mode, body_dofs=6):
        jobs = T.ceildiv(transition_bodies, 128)
        with T.Kernel(
            jobs + T.ceildiv(transition_n, 128), transition_worlds, threads=128
        ) as (block, world):
            if block < jobs:
                self.body_transition.update_block(mode, world, block)
            else:
                for lane in T.Parallel(128):
                    vertex = (block - jobs) * 128 + lane
                    if vertex < transition_n:
                        self.update_point(mode, vertex, world)

    def _outer_finish_native(self, threads, analytic, has_bodies):
        self._aot_prune_unused = True
        from vertex_lab.assembly.data import PlaneStateData
        from vertex_lab.assembly.local_step import CompactLocalData
        from vertex_lab.solver.vertex_kernels import VertexCompleteAlgo
        from vertex_lab.contact.data import ContactHistoryData
        from vertex_lab.contact.contact_area import ContactAlgo
        from vertex_lab.model.body import RigidBodyStateData

        W, n, ni, nf, cap, planes = T.dynamic("worlds n ni nf cap planes")
        fields = T.dynamic("contact_fields")
        pw, pb, pf = T.dynamic("pose_worlds pose_bodies pose_fields")
        self.integration = IntegrationData.native(
            W,
            n,
            nf,
            ni=ni,
            status=True,
            scalars=True,
            positions=True,
            displacement=True,
            factors=True,
        )
        self.integration.settings = T.Tensor((W, 14), "float32")
        self.complete = VertexCompleteAlgo()
        self.complete.degrees = T.Tensor((W, n + 1), "int32")
        self.complete.cursor = T.Tensor((W, n), "int32")
        self.complete.local = CompactLocalData()
        self.complete.local.error = T.Tensor((1,), "int32")
        self.complete.plane = PlaneStateData.native(W, n, planes, analytic)
        self.complete.plane.counts = T.Tensor((W,), "int32")
        self.complete.integration = self.integration
        self.contact = ContactAlgo()
        self.contact.integration = self.integration
        self.contact.history = ContactHistoryData.allocate(W, cap, fields, finish=True)
        if analytic:
            self.contact_trial_pose = T.Tensor((pw, pb, pf), "float32")
            if has_bodies:
                self.rigid_data = RigidBodyStateData.native_pose(
                    pw, pb, pf, prior=True
                )
            else:
                self.assembly_body = RigidBodyStateData.native_pose(
                    W, 0, 7, trial=True
                )

    @variants(
        *(
            (threads, analytic, bodies)
            for threads in (32, 64, 128, 256, 512, 1024)
            for analytic, bodies in ((False, False), (True, False), (True, True))
        ),
        state=_outer_finish_native,
        bind=True,
        selected=True,
    )
    def outer_finish(self, threads, analytic, has_bodies):
        state, plane, history = self.integration, self.complete.plane, self.contact.history
        slots = self.contact
        I, F, Q = state.integers, state.scalars, state.positions
        D, Factors, Status = state.displacement, state.factors, state.status
        Error, Degrees, Cursor = self.complete.local.error, self.complete.degrees, self.complete.cursor
        Control, PlaneCounts = history.control, plane.counts
        W, n, ni = I.shape[0], Q.shape[1], I.shape[1]
        cap = history.rows.shape[1]
        BodyPose = self.contact_trial_pose if analytic else None
        BodyPrior = (
            (
                self.rigid_data.prior
                if has_bodies
                else self.assembly_body.trial
            )
            if analytic
            else None
        )
        layout = T.make_tensor((I).access_ptr("rw"), (ni,), "int32")
        with T.Kernel(W, threads=threads) as w:
            Positions = T.alloc_shared((1, n, 3), "float32")
            Live = T.alloc_fragment((threads,), "int32")
            Total = T.alloc_fragment((1,), "int32")
            for v in T.Parallel(threads):
                Live[v] = 0
                if v < n:
                    if v == 0:
                        if (Error)[0] != 0:
                            T.atomic_or((Status)[w, 2], 2)
                        (Degrees)[w, n] = 0
                    position = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        position[k] = (Q)[w, v, k]
                        Positions[0, v, k] = position[k]
                    (Factors)[w, v] = 1.0
                    live = T.alloc_local((1,), "int32")
                    self.complete.complete_plane(
                        layout,
                        False,
                        position,
                        v,
                        w,
                        live,
                        BodyPose if analytic else None,
                        BodyPrior if analytic else None,
                    )
                    Live[v] = live[0]
                    for k in T.unroll(3):
                        (F)[w, layout[Field.reference] + 3 * v + k] = position[k]
                        (D)[w, v, k] = 0.0
                    (Degrees)[w, v] = 0
                    (Cursor)[w, v] = 0
            T.reduce_sum(Live, Total, dim=0)
            for once in T.Parallel(1):
                (PlaneCounts)[w] = Total[0]
                (Control)[w, 1] = T.min((Status)[w, 1], cap)
            T.sync_threads()
            for step in T.serial(T.ceildiv(T.min((Status)[w, 1], cap), threads)):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < T.min((Status)[w, 1], cap):
                        slots.finish_point(w, row, 0, Positions, analytic)


globals().update(export_methods(DualStateSolve))
