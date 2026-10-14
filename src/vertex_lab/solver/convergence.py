# ruff: noqa: E741
"""World-owned plane/mesh AL completion, with one resident geometry load."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.solver.vertex_kernels import complete_plane_point
from vertex_lab.contact.contact_slots import finish_slot_point
from vertex_lab.model.body_math import relative_position
from vertex_lab.contact.shape_bounds import plane_positions
from vertex_lab.common.math import dot


@variants(
    (256, False),
    (32, False),
    (256, True),
    (32, True),
    (64, False),
    (64, True),
    (128, False),
    (128, True),
    (512, False),
    (512, True),
    (1024, False),
    (1024, True),
)
def outer_finish_program(threads, analytic=False):
    worlds, n, ni, nf, cap, planes = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "cap", "planes")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Error: T.Tensor((1,), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        PlaneState: T.Tensor((planes, n, 8 if analytic else 4, worlds), "float32"),
        Active: T.Tensor((planes, n, worlds), "int32"),
        Depth: T.Tensor((planes, n, worlds), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        PreviousNormals: T.Tensor((worlds, planes, 3), "float32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        H: T.Tensor((1, n, 6, worlds), "float32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((worlds, cap, 8), "float32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        BodyPrior: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(worlds, threads=threads) as w:
            Positions = T.alloc_shared((1, n, 3), "float32")
            Live = T.alloc_fragment((threads,), "int32")
            Total = T.alloc_fragment((1,), "int32")
            for v in T.Parallel(threads):
                Live[v] = 0
                if v < n:
                    if v == 0:
                        if Error[0] != 0:
                            T.atomic_or(Status[w, 2], 2)
                        Degrees[w, n] = 0
                    position = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        position[k] = Q[w, v, k]
                        Positions[0, v, k] = position[k]
                    Factors[w, v] = 1.0
                    live = T.alloc_local((1,), "int32")
                    complete_plane_point(
                        I,
                        F,
                        PlaneState,
                        Active,
                        Depth,
                        Table,
                        PreviousNormals,
                        Status,
                        layout,
                        "dual",
                        planes,
                        position,
                        v,
                        w,
                        live,
                        BodyPose if analytic else None,
                        BodyPrior if analytic else None,
                    )
                    Live[v] = live[0]
                    for k in T.unroll(3):
                        F[w, layout[Field.reference] + 3 * v + k] = position[k]
                        D[w, v, k] = 0.0
                    Degrees[w, v] = 0
                    Cursor[w, v] = 0
                    I[w, layout[Field.dat_mask] + v] = 0
                    for k in T.unroll(6):
                        H[0, v, k, w] = 0.0
            T.reduce_sum(Live, Total, dim=0)
            for once in T.Parallel(1):
                PlaneCounts[w] = Total[0]
                Control[w, 1] = T.min(Status[w, 1], cap)
            T.sync_threads()
            for step in T.serial(T.ceildiv(T.min(Status[w, 1], cap), threads)):
                for lane in T.Parallel(threads):
                    row = step * threads + lane
                    if row < T.min(Status[w, 1], cap):
                        finish_slot_point(
                            F,
                            Positions,
                            Status,
                            Settings,
                            Ids,
                            Weights,
                            Data,
                            State,
                            Rows,
                            Previous,
                            layout,
                            w,
                            row,
                            0,
                            pose=BodyPose if analytic else None,
                        )

    return main


@T.macro
def contact_error(x, old, normal, lam, kn, depth, relaxed, mu, error):
    """Existing AVBD multiplier projection, divided by its stiffness."""
    slip = T.alloc_local((3,), "float32")
    tangent = T.alloc_local((3,), "float32")
    oldn = dot(lam, normal)
    fn = T.max(0.0, oldn + kn * T.if_then_else(depth < 0, depth, depth - relaxed))
    for k in T.unroll(3):
        slip[k] = x[k] - old[k]
    ns = dot(normal, slip)
    for k in T.unroll(3):
        tangent[k] = lam[k] - normal[k] * oldn - kn * (slip[k] - normal[k] * ns)
    length = T.sqrt(dot(tangent, tangent))
    limit = mu * fn
    for k in T.unroll(3):
        projected = normal[k] * fn + tangent[k] * T.if_then_else(
            length > limit and length > 0, limit / length, 1.0
        )
        value = T.abs(projected - lam[k]) / T.max(kn, 1e-30)
        error[0] = T.max(
            error[0],
            T.if_then_else(
                T.call_extern("bool", "isfinite", value), value, T.infinity("float32")
            ),
        )


@variants((False,), (True,))
def outer_metrics_program(analytic=False):
    n, W, g, nf, cap, planes, joints = (
        T.dynamic(k)
        for k in ("n", "worlds", "geometry_n", "nf", "cap", "planes", "joints")
    )

    @T.prim_func
    def main(
        R: T.Tensor((n, 3, W), "float32"),
        Trial: T.Tensor((W, g, 3), "float32"),
        Anchor: T.Tensor((W, g, 3), "float32"),
        F: T.Tensor((W, nf), "float32"),
        Ids: T.Tensor((W, 4, cap), "int32"),
        Weights: T.Tensor((W, 4, cap), "float32"),
        Data: T.Tensor((W, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((W, cap, 8), "float32"),
        Rows: T.Tensor((W, cap), "int32"),
        Counts: T.Tensor((W, 3), "int32"),
        PlaneState: T.Tensor((planes, g, 8 if analytic else 4, W), "float32"),
        PlaneActive: T.Tensor((planes, g, W), "int32"),
        PlaneDepth: T.Tensor((planes, g, W), "float32"),
        PlaneTable: T.Tensor((W, planes, 22), "float32"),
        JointResponse: T.Tensor((W, joints, 13), "float32"),
        JointMultiplier: T.Tensor((W, joints, 12), "float32"),
        JointParams: T.Tensor((W, joints, 3), "float32"),
        Metrics: T.Tensor((W, 4), "float32"),
        I: T.Tensor((W, T.dynamic("ni")), "int32"),
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        BodyPrior: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        soft_n: T.int32,
        old_q_offset: T.int32,
        units_per_meter: T.float32,
    ):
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
                                T.call_extern("bool", "isfinite", r),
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
                                    T.call_extern("bool", "isfinite", delta),
                                    delta,
                                    T.infinity("float32"),
                                ),
                            )
                        for p in T.serial(planes):
                            if PlaneActive[p, v, w] != 0:
                                x = T.alloc_local((3,), "float32")
                                old = T.alloc_local((3,), "float32")
                                normal = T.alloc_local((3,), "float32")
                                lam = T.alloc_local((3,), "float32")
                                err = T.alloc_local((1,), "float32")
                                for k in T.unroll(3):
                                    x[k] = Trial[w, v, k]
                                    old[k] = F[w, old_q_offset + 3 * v + k]
                                    normal[k] = PlaneTable[w, p, k]
                                    lam[k] = PlaneState[p, v, k, w]
                                if analytic:
                                    plane_positions(
                                        ii,
                                        ff,
                                        qq,
                                        BodyPose,
                                        BodyPrior,
                                        PlaneState,
                                        w,
                                        p,
                                        v,
                                        x,
                                        old,
                                    )
                                err[0] = 0
                                contact_error(
                                    x,
                                    old,
                                    normal,
                                    lam,
                                    PlaneState[p, v, 3, w],
                                    PlaneTable[w, p, 3] - dot(normal, x),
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
                            x = T.alloc_local((3,), "float32")
                            old = T.alloc_local((3,), "float32")
                            normal = T.alloc_local((3,), "float32")
                            lam = T.alloc_local((3,), "float32")
                            err = T.alloc_local((1,), "float32")
                            for k in T.unroll(3):
                                x[k] = 0
                                old[k] = Data[w, k, slot]
                                normal[k] = State[w,slot,4+k]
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
                            contact_error(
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
            for block in T.serial(T.ceildiv(joints, 128)):
                for lane in T.Parallel(128):
                    j = block * 128 + lane
                    if j < joints:
                        for k in T.unroll(12):
                            c = (
                                T.abs(JointResponse[w, j, k] + JointMultiplier[w, j, k])
                                / T.max(JointParams[w, j, 1], 1e-30)
                                / units_per_meter
                            )
                            constraint[lane] = T.max(
                                constraint[lane],
                                T.if_then_else(
                                    T.call_extern("bool", "isfinite", c),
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

    return main


@variants(())
def outer_control_program():
    W = T.dynamic("worlds")

    @T.prim_func
    def main(
        Metrics: T.Tensor((W, 4), "float32"),
        Diagnostic: T.Tensor((W, 3), "int32"),
        Counts: T.Tensor((W, 3), "int32"),
        State: T.Tensor((4,), "int32"),
        force_atol: T.float32,
        torque_atol: T.float32,
        gap_atol: T.float32,
        mode: T.int32,
        maximum: T.int32,
        handle: T.int64,
    ):
        with T.Kernel(1, threads=32):
            for lane in T.Parallel(1):
                active = T.alloc_var("int32", init=1)
                if mode == 0:
                    State[0] = 1
                    State[1] = 1
                    State[2] = 0
                    State[3] = 0
                elif mode == 1:
                    active = 0
                    for w in T.serial(W):
                        for k in T.unroll(4):
                            threshold = T.if_then_else(
                                k == 0,
                                force_atol,
                                T.if_then_else(k == 1, torque_atol, gap_atol),
                            )
                            if (
                                not T.call_extern("bool", "isfinite", Metrics[w, k])
                                or Metrics[w, k] > threshold
                            ):
                                active = 1
                        if Counts[w, 2] != 0:
                            active = 1
                        for k in T.unroll(3):
                            if Diagnostic[w, k] != 0:
                                active = 1
                    State[0] = active
                    State[2] += 1
                    State[3] = 1 - active
                else:
                    State[1] += State[0]
                    active = T.Cast("int32", State[0] != 0 and State[1] < maximum)
                if handle != T.int64(0):
                    T.call_extern(
                        "void",
                        "cudaGraphSetConditional",
                        handle,
                        T.Cast("uint32", active),
                    )

    return main
