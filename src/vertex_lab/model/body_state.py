# ruff: noqa: E741
"""Rigid dual-state pose lifecycle and surface caches. No contact force law."""

from vertex_lab.aot.declarations import variants
from vertex_lab.common.types import BodyStateView
import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.model.body_math import (
    quaternion_matrix,
    quaternion_multiply,
    quaternion_log,
    rotation_increment,
)




@T.macro
def body_state_point(
    body_state,
    F,
    Displacement,
    Status,
    Diagnostic,
    layout,
    mode,
    soft_n,
    body,
    w,
    dt_offset=None,
):
    dt = F[w, layout[Field.dt] if dt_offset is None else dt_offset]
    q = T.alloc_local((4,), "float32")
    qr = T.alloc_local((4,), "float32")
    inc = T.alloc_local((4,), "float32")
    out = T.alloc_local((4,), "float32")
    theta = T.alloc_local((3,), "float32")
    R = T.alloc_local((3, 3), "float32")
    valid = (
        Status[w, 2] == 0
        and Diagnostic[w, 0] == 0
        and Diagnostic[w, 1] == 0
        and Diagnostic[w, 2] == 0
    )
    if mode == "begin":
        for i in T.unroll(7):
            body_state.prior[w, body, i] = body_state.committed[w, body, i]
            body_state.anchor[w, body, i] = body_state.committed[w, body, i]
            body_state.trial[w, body, i] = body_state.committed[w, body, i]
        for i in T.unroll(4):
            q[i] = body_state.committed[w, body, 3 + i]
        quaternion_matrix(q, R)
        for i in T.unroll(3):
            body_state.inertia[w, body, i] = (
                body_state.committed[w, body, i]
                + dt * body_state.velocity[w, body, i]
                + dt * dt * (body_state.gravity[w, i] + body_state.force[w, body, i] / body_state.params[w, body, 0])
            )
            j, k = (i + 1) % 3, (i + 2) % 3
            theta[i] = 0
            for a in T.unroll(3):
                body_state.inertia[w, body, 3 + 3 * i + a] = R[i, a] + dt * body_state.rdot[w, body, i, a]
                theta[i] += (
                    dt
                    * 0.5
                    * (body_state.rdot[w, body, k, a] * R[j, a] - body_state.rdot[w, body, j, a] * R[k, a])
                )
        rotation_increment(theta, inc)
        quaternion_multiply(inc, q, out)
        if body_state.mode[body] == 0:
            for i in T.unroll(3):
                body_state.trial[w, body, i] = body_state.inertia[w, body, i]
            for i in T.unroll(4):
                body_state.trial[w, body, 3 + i] = out[i]
        elif body_state.mode[body] == 1:
            for i in T.unroll(7):
                body_state.trial[w, body, i] = body_state.target[w, body, i]
    elif mode == "trial":
        if valid and body_state.mode[body] == 0:
            for i in T.unroll(3):
                body_state.trial[w, body, i] += Displacement[soft_n + 2 * body, i, w]
                theta[i] = Displacement[soft_n + 2 * body + 1, i, w]
            for i in T.unroll(4):
                q[i] = body_state.trial[w, body, 3 + i]
            rotation_increment(theta, inc)
            quaternion_multiply(inc, q, out)
            norm = T.alloc_var("float32", init=0)
            for i in T.unroll(4):
                norm += out[i] * out[i]
            for i in T.unroll(4):
                body_state.trial[w, body, 3 + i] = out[i] * T.rsqrt(norm)
    elif mode == "motion":
        body_state.factor[w, body] = 1
        for i in T.unroll(4):
            q[i] = body_state.trial[w, body, 3 + i]
            qr[i] = body_state.anchor[w, body, 3 + i] * T.if_then_else(i == 0, 1.0, -1.0)
        quaternion_multiply(q, qr, out)
        quaternion_log(out, theta)
        for i in T.unroll(3):
            body_state.motion[w, body, i] = body_state.trial[w, body, i] - body_state.anchor[w, body, i]
            body_state.motion[w, body, 3 + i] = theta[i]
    elif mode == "anchor":
        if Status[w, 2] == 0:
            for i in T.unroll(3):
                body_state.anchor[w, body, i] += body_state.factor[w, body] * body_state.motion[w, body, i]
                theta[i] = body_state.factor[w, body] * body_state.motion[w, body, 3 + i]
            for i in T.unroll(4):
                q[i] = body_state.anchor[w, body, 3 + i]
            rotation_increment(theta, inc)
            quaternion_multiply(inc, q, out)
            norm = T.alloc_var("float32", init=0)
            for i in T.unroll(4):
                norm += out[i] * out[i]
            for i in T.unroll(4):
                body_state.anchor[w, body, 3 + i] = out[i] * T.rsqrt(norm)
    elif mode == "commit":
        if Status[w, 2] == 0:
            for i in T.unroll(4):
                q[i] = body_state.anchor[w, body, 3 + i]
                qr[i] = body_state.prior[w, body, 3 + i]
            quaternion_matrix(q, R)
            Rn = T.alloc_local((3, 3), "float32")
            quaternion_matrix(qr, Rn)
            for i in T.unroll(3):
                body_state.velocity[w, body, i] = (body_state.anchor[w, body, i] - body_state.prior[w, body, i]) / dt
                for j in T.unroll(3):
                    body_state.rdot[w, body, i, j] = (R[i, j] - Rn[i, j]) / dt
            for i in T.unroll(7):
                body_state.committed[w, body, i] = body_state.anchor[w, body, i]


@variants(("begin",), ("trial",), ("motion",), ("anchor",), ("commit",))
def body_state_program(mode):
    worlds, bodies, size, nf = (
        T.dynamic(name) for name in ("worlds", "bodies", "size", "nf")
    )

    @T.prim_func
    def main(
        F: T.Tensor((worlds, nf), "float32"),
        Mode: T.Tensor((bodies,), "int32"),
        Committed: T.Tensor((worlds, bodies, 7), "float32"),
        Prior: T.Tensor((worlds, bodies, 7), "float32"),
        Trial: T.Tensor((worlds, bodies, 7), "float32"),
        Anchor: T.Tensor((worlds, bodies, 7), "float32"),
        Target: T.Tensor((worlds, bodies, 7), "float32"),
        Velocity: T.Tensor((worlds, bodies, 3), "float32"),
        Rdot: T.Tensor((worlds, bodies, 3, 3), "float32"),
        Inertia: T.Tensor((worlds, bodies, 12), "float32"),
        Motion: T.Tensor((worlds, bodies, 6), "float32"),
        Factor: T.Tensor((worlds, bodies), "float32"),
        Gravity: T.Tensor((worlds, 3), "float32"),
        Force: T.Tensor((worlds, bodies, 3), "float32"),
        Params: T.Tensor((worlds, bodies, 10), "float32"),
        Displacement: T.Tensor((size, 3, worlds), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
        Diagnostic: T.Tensor((worlds, 3), "int32"),
        dt_offset: T.int32,
    ):
        with T.Kernel(T.ceildiv(bodies * worlds, 32), threads=32) as block:
            for lane in T.Parallel(32):
                task = block * 32 + lane
                body, w = task // worlds, task % worlds
                if body < bodies:
                    body_state_point(
                        BodyStateView(
                            mode=Mode,
                            committed=Committed,
                            prior=Prior,
                            trial=Trial,
                            anchor=Anchor,
                            target=Target,
                            velocity=Velocity,
                            rdot=Rdot,
                            inertia=Inertia,
                            motion=Motion,
                            factor=Factor,
                            gravity=Gravity,
                            force=Force,
                            params=Params,
                        ),
                        F,
                        Displacement,
                        Status,
                        Diagnostic,
                        None,
                        mode,
                        size - 2 * bodies,
                        body,
                        w,
                        dt_offset,
                    )

    return main


@T.macro
def body_point(
    I, F, Pose, Local, Motion, Curve, Q, Q32, D, Surface, layout, mode, soft_n, p, w
):
    v = soft_n + p
    b = I[w, layout[Field.vertex_body] + v]
    q = T.alloc_local((4,), "float32")
    R = T.alloc_local((3, 3), "float32")
    rho = T.alloc_local((3,), "float32")
    for i in T.unroll(4):
        q[i] = Pose[w, b, 3 + i]
    quaternion_matrix(q, R)
    for i in T.unroll(3):
        rho[i] = 0
        for j in T.unroll(3):
            rho[i] += R[i, j] * Local[p, j, w]
    if mode == "curve":
        angle2 = T.alloc_var("float32", init=0)
        perp2 = T.alloc_var("float32", init=0)
        trans2 = T.alloc_var("float32", init=0)
        for i in T.unroll(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            tang = Motion[w, b, 3 + j] * rho[k] - Motion[w, b, 3 + k] * rho[j]
            perp2 += tang * tang
            angle2 += Motion[w, b, 3 + i] * Motion[w, b, 3 + i]
            trans2 += Motion[w, b, i] * Motion[w, b, i]
            Curve[w, v, i] = Motion[w, b, i] + tang
        angle = T.sqrt(angle2)
        Curve[w, v, 3] = angle * T.sqrt(perp2)
        Curve[w, v, 4] = T.sqrt(trans2) + T.if_then_else(
            angle2 > 1e-20,
            2 * T.sqrt(perp2) / T.max(angle, 1e-20) * T.sin(angle * 0.5),
            0.0,
        )
    else:
        for i in T.unroll(3):
            value = Pose[w, b, i] + rho[i]
            D[w, v, i] = 0
            Surface[w, v, i] = value
            Q[w, v, i] = value
            Q32[v, w, i] = value
            F[w, layout[Field.reference] + 3 * v + i] = value


@variants(("publish",), ("curve",))
def body_points_program(mode):
    worlds, bodies, n, ni, nf, proxies = (
        T.dynamic(x) for x in ("worlds", "bodies", "n", "ni", "nf", "proxies")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Pose: T.Tensor((worlds, bodies, 7), "float32"),
        Local: T.Tensor((proxies, 3, worlds), "float32"),
        Motion: T.Tensor((worlds, bodies, 6), "float32"),
        Curve: T.Tensor((worlds, n, 5), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Surface: T.Tensor((worlds, n, 3), "float32"),
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        soft_n = n - proxies
        with T.Kernel(T.ceildiv(proxies * worlds, 128), threads=128) as block:
            for lane in T.Parallel(128):
                task = block * 128 + lane
                p, w = task // worlds, task % worlds
                if p < proxies:
                    body_point(
                        I,
                        F,
                        Pose,
                        Local,
                        Motion,
                        Curve,
                        Q,
                        Q32,
                        D,
                        Surface,
                        layout,
                        mode,
                        soft_n,
                        p,
                        w,
                    )

    return main
