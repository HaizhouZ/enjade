# ruff: noqa: E741
"""Rigid dual-state pose lifecycle and surface caches. No contact force law."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_body_math import (
    quaternion_matrix,
    quaternion_multiply,
    quaternion_log,
    rotation_increment,
)


@jit
def make_body_state(worlds, bodies, soft_n, nf, layout, mode):
    size = soft_n + 2 * bodies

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
    ):
        with T.Kernel(T.ceildiv(bodies * worlds, 32), threads=32) as block:
            for lane in T.Parallel(32):
                task = block * 32 + lane
                body, w = task // worlds, task % worlds
                if body < bodies:
                    dt = F[w, layout[Field.dt]]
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
                            Prior[w, body, i] = Committed[w, body, i]
                            Anchor[w, body, i] = Committed[w, body, i]
                            Trial[w, body, i] = Committed[w, body, i]
                        for i in T.unroll(4):
                            q[i] = Committed[w, body, 3 + i]
                        quaternion_matrix(q, R)
                        for i in T.unroll(3):
                            Inertia[w, body, i] = (
                                Committed[w, body, i]
                                + dt * Velocity[w, body, i]
                                + dt
                                * dt
                                * (
                                    Gravity[w, i]
                                    + Force[w, body, i] / Params[w, body, 0]
                                )
                            )
                            j, k = (i + 1) % 3, (i + 2) % 3
                            theta[i] = 0
                            for a in T.unroll(3):
                                Inertia[w, body, 3 + 3 * i + a] = (
                                    R[i, a] + dt * Rdot[w, body, i, a]
                                )
                                theta[i] += (
                                    dt
                                    * 0.5
                                    * (
                                        Rdot[w, body, k, a] * R[j, a]
                                        - Rdot[w, body, j, a] * R[k, a]
                                    )
                                )
                        rotation_increment(theta, inc)
                        quaternion_multiply(inc, q, out)
                        if Mode[body] == 0:
                            for i in T.unroll(3):
                                Trial[w, body, i] = Inertia[w, body, i]
                            for i in T.unroll(4):
                                Trial[w, body, 3 + i] = out[i]
                        elif Mode[body] == 1:
                            for i in T.unroll(7):
                                Trial[w, body, i] = Target[w, body, i]
                    elif mode == "trial":
                        if valid and Mode[body] == 0:
                            for i in T.unroll(3):
                                Trial[w, body, i] += Displacement[
                                    soft_n + 2 * body, i, w
                                ]
                                theta[i] = Displacement[soft_n + 2 * body + 1, i, w]
                            for i in T.unroll(4):
                                q[i] = Trial[w, body, 3 + i]
                            rotation_increment(theta, inc)
                            quaternion_multiply(inc, q, out)
                            norm = T.alloc_var("float32", init=0)
                            for i in T.unroll(4):
                                norm += out[i] * out[i]
                            for i in T.unroll(4):
                                Trial[w, body, 3 + i] = out[i] * T.rsqrt(norm)
                    elif mode == "motion":
                        Factor[w, body] = 1
                        for i in T.unroll(4):
                            q[i] = Trial[w, body, 3 + i]
                            qr[i] = Anchor[w, body, 3 + i] * T.if_then_else(
                                i == 0, 1.0, -1.0
                            )
                        quaternion_multiply(q, qr, out)
                        quaternion_log(out, theta)
                        for i in T.unroll(3):
                            Motion[w, body, i] = Trial[w, body, i] - Anchor[w, body, i]
                            Motion[w, body, 3 + i] = theta[i]
                    elif mode == "anchor":
                        if Status[w, 2] == 0:
                            for i in T.unroll(3):
                                Anchor[w, body, i] += (
                                    Factor[w, body] * Motion[w, body, i]
                                )
                                theta[i] = Factor[w, body] * Motion[w, body, 3 + i]
                            for i in T.unroll(4):
                                q[i] = Anchor[w, body, 3 + i]
                            rotation_increment(theta, inc)
                            quaternion_multiply(inc, q, out)
                            norm = T.alloc_var("float32", init=0)
                            for i in T.unroll(4):
                                norm += out[i] * out[i]
                            for i in T.unroll(4):
                                Anchor[w, body, 3 + i] = out[i] * T.rsqrt(norm)
                    elif mode == "commit":
                        if Status[w, 2] == 0:
                            for i in T.unroll(4):
                                q[i] = Anchor[w, body, 3 + i]
                                qr[i] = Prior[w, body, 3 + i]
                            quaternion_matrix(q, R)
                            Rn = T.alloc_local((3, 3), "float32")
                            quaternion_matrix(qr, Rn)
                            for i in T.unroll(3):
                                Velocity[w, body, i] = (
                                    Anchor[w, body, i] - Prior[w, body, i]
                                ) / dt
                                for j in T.unroll(3):
                                    Rdot[w, body, i, j] = (R[i, j] - Rn[i, j]) / dt
                            for i in T.unroll(7):
                                Committed[w, body, i] = Anchor[w, body, i]

    return main


@jit
def make_body_points(worlds, bodies, n, soft_n, ni, nf, layout, mode):
    proxies = n - soft_n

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
        with T.Kernel(T.ceildiv(proxies * worlds, 128), threads=128) as block:
            for lane in T.Parallel(128):
                task = block * 128 + lane
                p, w = task // worlds, task % worlds
                if p < proxies:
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
                            tang = (
                                Motion[w, b, 3 + j] * rho[k]
                                - Motion[w, b, 3 + k] * rho[j]
                            )
                            perp2 += tang * tang
                            angle2 += Motion[w, b, 3 + i] * Motion[w, b, 3 + i]
                            trans2 += Motion[w, b, i] * Motion[w, b, i]
                            Curve[w, v, i] = Motion[w, b, i] + tang
                        angle = T.sqrt(angle2)
                        Curve[w, v, 3] = angle * T.sqrt(perp2)
                        Curve[w, v, 4] = T.sqrt(trans2) + T.if_then_else(
                            angle2 > 1e-20,
                            2
                            * T.sqrt(perp2)
                            / T.max(angle, 1e-20)
                            * T.sin(angle * 0.5),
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

    return main
