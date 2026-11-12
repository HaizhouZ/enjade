"""Device-controlled outer loop; no frozen-PCG convergence test."""
from __future__ import annotations


from functools import partialmethod

import tilelang.language.common as T

from vertex_lab.aot.backend import set_conditional
from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.contact.data import ContactHistoryData
from vertex_lab.solver.data import AssemblyData, IntegrationData
from vertex_lab.common.fields import Field
from vertex_lab.common.math import dot
from vertex_lab.common.views import local_arrays
from vertex_lab.contact.response import projected_force
from vertex_lab.contact.geometry import plane_positions
from vertex_lab.model.body_math import relative_position





class OuterGateAlgo:


    @partialmethod
    @T.macro
    def contact_error(self, x, old, normal, lam, kn, depth, relaxed, mu, error):
        """Existing AVBD multiplier projection, divided by its stiffness."""
        slip = T.alloc_local((3,), "float32")
        for k in T.unroll(3):
            slip[k] = x[k] - old[k]
        projected_force(normal, slip, lam, depth, relaxed, kn, mu, slip)
        for k in T.unroll(3):
            value = T.abs(slip[k] - lam[k]) / T.max(kn, 1e-30)
            error[0] = T.max(
                error[0],
                T.if_then_else(T.isfinite(value), value, T.infinity("float32")),
            )

    def _native(
        self, analytic=False, has_bodies=False, has_joints=False, *, control=False
    ):
        from tvm.tirx import Var
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.model.joint import JointData

        W, n, g, nf, ni = T.dynamic("worlds n geometry_n nf ni")
        cap, contact_fields, planes = T.dynamic("cap contact_fields planes")
        bodies, pose_width, joints = T.dynamic("body_count pose_width joints")
        if control:
            self.integration = IntegrationData(status=T.Tensor((W, 3), "int32"))
        else:
            self.integration = IntegrationData(
                integers=T.Tensor((W, ni), "int32"),
                scalars=T.Tensor((W, nf), "float32"),
                trial=T.Tensor((W, g, 3), "float32"),
                anchor=T.Tensor((W, g, 3), "float32"),
                status=T.Tensor((W, 3), "int32"),
            )
        self.assembly = AssemblyData()
        if control:
            self.assembly.diagnostic = T.Tensor((W, 3), "int32")
        else:
            self.assembly.residual = T.Tensor((n, 3, W), "float32")
            self.assembly.soft = Var("soft_n", "int32")
            self.history = ContactHistoryData.allocate(
                W, cap, contact_fields
            )
            self.plane = PlaneStateData.native(
                W, g, planes, analytic, previous=False
            )
            if analytic and not has_bodies:
                self.body = RigidBodyStateData.native_pose(W, 0, 7, trial=True)
            if has_bodies and (analytic or has_joints):
                self.body = RigidBodyStateData.native_pose(
                    W, bodies, pose_width, prior=analytic, trial=analytic
                )
                if has_joints:
                    self.joint_data = JointData.native_monitor(W, joints)
        self.metrics = T.Tensor((W, 4), "float32")
        if control:
            self.state = T.Tensor((4,), "int32")
            self.tolerances = (
                Var("force_atol", "float32"),
                Var("torque_atol", "float32"),
                Var("gap_atol", "float32"),
            )
        else:
            self.old_q_offset = Var("old_q_offset", "int32")
            self.units_per_meter = Var("units_per_meter", "float32")

    @variants(
        (False, False, False),
        (False, True, False),
        (False, True, True),
        (True, False, False),
        (True, True, False),
        (True, True, True),
        state=_native,
        bind=True,
        selected=True,
    )
    def outer_metrics(self, analytic, has_bodies, has_joints):
        state = self.integration
        history = self.history
        plane = self.plane
        R, Trial, Anchor, F, I = (
            self.assembly.residual,
            state.trial,
            state.anchor,
            state.scalars,
            state.integers,
        )
        Ids, Weights, Data, State, Rows = (
            history.ids,
            history.weights,
            history.data,
            history.state,
            history.rows,
        )
        Counts = self.integration.status
        PlaneValues, PlaneActive, PlaneDepth, PlaneTable = (
            plane.state,
            plane.active,
            plane.depth,
            plane.table,
        )
        Metrics = self.metrics
        W, g, nf = Trial.shape[0], Trial.shape[1], F.shape[1]
        n, cap, planes = R.shape[0], Rows.shape[1], PlaneTable.shape[1]
        joints = 0
        if has_joints:
            joint = self.joint_data
            JointResponse, JointMultiplier, JointParams = (
                joint.response,
                joint.multiplier,
                joint.params,
            )
            joints = JointParams.shape[1]
        if analytic:
            BodyPose = (
                self.body.trial
                if has_bodies
                else self.body.trial
            )
            BodyPrior = (
                self.body.prior
                if has_bodies
                else self.body.trial
            )
        soft_n = self.assembly.soft
        old_q_offset = self.old_q_offset
        units_per_meter = self.units_per_meter
        with T.Kernel(W, threads=128) as w:
            if analytic:
                ii = T.make_tensor(
                    I.access_ptr("rw", offset=w * I.shape[1]), (I.shape[1],), "int32"
                )
                ff = T.make_tensor(F.access_ptr("rw", offset=w * nf), (nf,), "float32")
                qq = T.make_tensor(
                    Trial.access_ptr("rw", offset=w * g * 3), (g, 3), "float32"
                )
            force = T.alloc_fragment((128,), "float32")
            torque = T.alloc_fragment((128,), "float32")
            gap = T.alloc_fragment((128,), "float32")
            constraint = T.alloc_fragment((128,), "float32")
            reduced = T.alloc_fragment((1,), "float32")
            T.clear(force)
            T.clear(torque)
            T.clear(gap)
            T.clear(constraint)
            for block in T.serial(T.ceildiv(T.max(n, g), 128)):
                for lane in T.Parallel(128):
                    v = block * 128 + lane
                    if v < n:
                        for k in T.unroll(3):
                            r = T.abs(R[v, k, w])
                            r = T.if_then_else(
                                T.isfinite(r),
                                r,
                                T.infinity("float32"),
                            )
                            if v >= soft_n and (v - soft_n) % 2 == 1:
                                torque[lane] = T.max(
                                    torque[lane],
                                    r / (units_per_meter * units_per_meter),
                                )
                            else:
                                force[lane] = T.max(force[lane], r / units_per_meter)
                    if v < g:
                        for k in T.unroll(3):
                            delta = (
                                T.abs(Trial[w, v, k] - Anchor[w, v, k])
                                / units_per_meter
                            )
                            gap[lane] = T.max(
                                gap[lane],
                                T.if_then_else(
                                    T.isfinite(delta),
                                    delta,
                                    T.infinity("float32"),
                                ),
                            )
                        for p in T.serial(planes):
                            if PlaneActive[p, v, w] != 0:
                                x, old, normal, lam = local_arrays(4)
                                err = T.alloc_local((1,), "float32")
                                for k in T.unroll(3):
                                    x[k] = Trial[w, v, k]
                                    old[k] = F[w, old_q_offset + 3 * v + k]
                                    normal[k] = PlaneTable[w, p, k]
                                    lam[k] = PlaneValues[p, v, k, w]
                                if analytic:
                                    plane_positions(
                                        ii,
                                        ff,
                                        qq,
                                        BodyPose,
                                        BodyPrior,
                                        PlaneValues,
                                        w,
                                        p,
                                        v,
                                        x,
                                        old,
                                    )
                                err[0] = 0
                                self.contact_error(
                                    x,
                                    old,
                                    normal,
                                    lam,
                                    PlaneValues[p, v, 3, w],
                                    PlaneTable[w, p, 3] + F[w, I[w, Field.collision_thickness] + v] - dot(normal, x),
                                    PlaneTable[w, p, 10] * PlaneDepth[p, v, w],
                                    PlaneTable[w, p, 8],
                                    err,
                                )
                                constraint[lane] = T.max(
                                    constraint[lane], err[0] / units_per_meter
                                )
            for block in T.serial(T.ceildiv(T.min(Counts[w, 1], cap), 128)):
                for lane in T.Parallel(128):
                    row = block * 128 + lane
                    if row < T.min(Counts[w, 1], cap):
                        slot = Rows[w, row]
                        if slot >= 0 and slot < cap and State[w, slot, 7] > 0:
                            x, old, normal, lam = local_arrays(4)
                            err = T.alloc_local((1,), "float32")
                            for k in T.unroll(3):
                                x[k] = 0
                                old[k] = Data[w, k, slot]
                                normal[k] = State[w, slot, 4 + k]
                                lam[k] = State[w, slot, k]
                            if analytic:
                                relative_position(
                                    Data, BodyPose, qq, Ids, Weights, w, slot, x
                                )
                            else:
                                for c in T.unroll(4):
                                    v = Ids[w, c, slot]
                                    if v >= 0:
                                        for k in T.unroll(3):
                                            x[k] += Weights[w, c, slot] * Trial[w, v, k]
                            err[0] = 0
                            self.contact_error(
                                x,
                                old,
                                normal,
                                lam,
                                State[w, slot, 3],
                                Data[w, 15, slot] - dot(normal, x),
                                Data[w, 14, slot],
                                Data[w, 12, slot],
                                err,
                            )
                            constraint[lane] = T.max(
                                constraint[lane],
                                State[w, slot, 7] * err[0] / units_per_meter,
                            )
            if has_joints:
                for block in T.serial(T.ceildiv(joints, 128)):
                    for lane in T.Parallel(128):
                        j = block * 128 + lane
                        if j < joints:
                            for k in T.unroll(12):
                                c = (
                                    T.abs(
                                        JointResponse[w, j, k]
                                        + JointMultiplier[w, j, k]
                                    )
                                    / T.max(JointParams[w, j, 1], 1e-30)
                                    / units_per_meter
                                )
                                constraint[lane] = T.max(
                                    constraint[lane],
                                    T.if_then_else(
                                        T.isfinite(c),
                                        c,
                                        T.infinity("float32"),
                                    ),
                                )
            T.reduce_max(force, reduced, dim=0)
            Metrics[w, 0] = reduced[0]
            T.reduce_max(torque, reduced, dim=0)
            Metrics[w, 1] = reduced[0]
            T.reduce_max(gap, reduced, dim=0)
            Metrics[w, 2] = reduced[0]
            T.reduce_max(constraint, reduced, dim=0)
            Metrics[w, 3] = reduced[0]

    @variants((), state=lambda owner: owner._native(control=True), bind=True)
    def outer_control(
        self, mode: T.int32 = 0, maximum: T.int32 = 0, handle: T.int64 = 0
    ):
        W = self.metrics.shape[0]
        with T.Kernel(1, threads=32):
            for lane in T.Parallel(1):
                active = T.alloc_var("int32", init=1)
                if mode == 0:
                    self.state[0] = 1
                    self.state[1] = 1
                    self.state[2] = 0
                    self.state[3] = 0
                elif mode == 1:
                    active = 0
                    for w in T.serial(W):
                        for k in T.unroll(4):
                            threshold = T.if_then_else(
                                k == 0,
                                self.tolerances[0],
                                T.if_then_else(
                                    k == 1, self.tolerances[1], self.tolerances[2]
                                ),
                            )
                            if (
                                not T.isfinite(self.metrics[w, k])
                                or self.metrics[w, k] > threshold
                            ):
                                active = 1
                        if self.integration.status[w, 2] != 0:
                            active = 1
                        for k in T.unroll(3):
                            if (
                                self.assembly.diagnostic[
                                    w, k
                                ]
                                != 0
                            ):
                                active = 1
                    self.state[0] = active
                    self.state[2] += 1
                    self.state[3] = 1 - active
                else:
                    self.state[1] += self.state[0]
                    active = T.Cast(
                        "int32", self.state[0] != 0 and self.state[1] < maximum
                    )
                if handle != T.int64(0):
                    set_conditional(handle, T.Cast("uint32", active))


globals().update(export_methods(OuterGateAlgo))
