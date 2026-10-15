# ruff: noqa: E741
"""Rigid dual-state pose lifecycle and surface caches. No contact force law."""

from types import SimpleNamespace

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import argument, arguments
from vertex_lab.common.fields import Field
from vertex_lab.model.body_math import (
    quaternion_log,
    quaternion_matrix,
    quaternion_multiply,
    rotation_increment,
)
from vertex_lab.model.data import BODY_UPDATE_NAMES, BodyState, BodySurface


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
                + dt
                * dt
                * (
                    body_state.gravity[w, i]
                    + body_state.force[w, body, i] / body_state.params[w, body, 0]
                )
            )
            j, k = (i + 1) % 3, (i + 2) % 3
            theta[i] = 0
            for a in T.unroll(3):
                body_state.inertia[w, body, 3 + 3 * i + a] = (
                    R[i, a] + dt * body_state.rdot[w, body, i, a]
                )
                theta[i] += (
                    dt
                    * 0.5
                    * (
                        body_state.rdot[w, body, k, a] * R[j, a]
                        - body_state.rdot[w, body, j, a] * R[k, a]
                    )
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
            qr[i] = body_state.anchor[w, body, 3 + i] * T.if_then_else(
                i == 0, 1.0, -1.0
            )
        quaternion_multiply(q, qr, out)
        quaternion_log(out, theta)
        for i in T.unroll(3):
            body_state.motion[w, body, i] = (
                body_state.trial[w, body, i] - body_state.anchor[w, body, i]
            )
            body_state.motion[w, body, 3 + i] = theta[i]
    elif mode == "anchor":
        if Status[w, 2] == 0:
            for i in T.unroll(3):
                body_state.anchor[w, body, i] += (
                    body_state.factor[w, body] * body_state.motion[w, body, i]
                )
                theta[i] = (
                    body_state.factor[w, body] * body_state.motion[w, body, 3 + i]
                )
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
                body_state.velocity[w, body, i] = (
                    body_state.anchor[w, body, i] - body_state.prior[w, body, i]
                ) / dt
                for j in T.unroll(3):
                    body_state.rdot[w, body, i, j] = (R[i, j] - Rn[i, j]) / dt
            for i in T.unroll(7):
                body_state.committed[w, body, i] = body_state.anchor[w, body, i]


@variants(("begin",), ("trial",), ("motion",), ("anchor",), ("commit",))
def body_state_program(mode):
    worlds, bodies, size, nf = T.dynamic("worlds bodies size nf")

    dimensions = dict(worlds=worlds, bodies=bodies)

    @T.prim_func
    def main():
        F = argument("F", T.Tensor((worlds, nf), "float32"))
        state = BodyState.declare(dimensions)
        p = arguments(
            Displacement=T.Tensor((size, 3, worlds), "float32"),
            Status=T.Tensor((worlds, 3), "int32"),
            Diagnostic=T.Tensor((worlds, 3), "int32"),
            dt_offset=T.int32,
        )
        with T.Kernel(T.ceildiv(bodies * worlds, 32), threads=32) as block:
            for lane in T.Parallel(32):
                task = block * 32 + lane
                body, w = task // worlds, task % worlds
                if body < bodies:
                    body_state_point(
                        state,
                        F,
                        p.Displacement,
                        p.Status,
                        p.Diagnostic,
                        None,
                        mode,
                        size - 2 * bodies,
                        body,
                        w,
                        p.dt_offset,
                    )

    return main


@T.macro
def body_point(surface, layout, mode, soft_n, p, w):
    v = soft_n + p
    b = surface.integers[w, layout[Field.vertex_body] + v]
    q = T.alloc_local((4,), "float32")
    R = T.alloc_local((3, 3), "float32")
    rho = T.alloc_local((3,), "float32")
    for i in T.unroll(4):
        q[i] = surface.pose[w, b, 3 + i]
    quaternion_matrix(q, R)
    for i in T.unroll(3):
        rho[i] = 0
        for j in T.unroll(3):
            rho[i] += R[i, j] * surface.points[p, j, w]
    if mode == "curve":
        angle2 = T.alloc_var("float32", init=0)
        perp2 = T.alloc_var("float32", init=0)
        trans2 = T.alloc_var("float32", init=0)
        for i in T.unroll(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            tang = (
                surface.motion[w, b, 3 + j] * rho[k]
                - surface.motion[w, b, 3 + k] * rho[j]
            )
            perp2 += tang * tang
            angle2 += surface.motion[w, b, 3 + i] * surface.motion[w, b, 3 + i]
            trans2 += surface.motion[w, b, i] * surface.motion[w, b, i]
            surface.curve[w, v, i] = surface.motion[w, b, i] + tang
        angle = T.sqrt(angle2)
        surface.curve[w, v, 3] = angle * T.sqrt(perp2)
        surface.curve[w, v, 4] = T.sqrt(trans2) + T.if_then_else(
            angle2 > 1e-20,
            2 * T.sqrt(perp2) / T.max(angle, 1e-20) * T.sin(angle * 0.5),
            0.0,
        )
    else:
        for i in T.unroll(3):
            value = surface.pose[w, b, i] + rho[i]
            surface.displacement[w, v, i] = 0
            surface.surface[w, v, i] = value
            surface.positions[w, v, i] = value
            surface.aligned[v, w, i] = value
            surface.scalars[w, layout[Field.reference] + 3 * v + i] = value


@variants(("publish",), ("curve",))
def body_points_program(mode):
    worlds, bodies, n, ni, nf, proxies = T.dynamic("worlds bodies n ni nf proxies")

    dimensions = dict(worlds=worlds, bodies=bodies, n=n, ni=ni, nf=nf, proxies=proxies)

    @T.prim_func
    def main():
        surface = BodySurface.declare(dimensions)
        layout = T.make_tensor(surface.integers.access_ptr("rw"), (ni,), "int32")
        soft_n = n - proxies
        with T.Kernel(T.ceildiv(proxies * worlds, 128), threads=128) as block:
            for lane in T.Parallel(128):
                task = block * 128 + lane
                p, w = task // worlds, task % worlds
                if p < proxies:
                    body_point(
                        surface,
                        layout,
                        mode,
                        soft_n,
                        p,
                        w,
                    )

    return main


def declare_update(dimensions, mode, scalars, status=None, diagnostic=None):
    d = dimensions | dict(zip(("bodies", "size"), T.dynamic("bodies size")))
    physical = BodyState.declare(d, names=BODY_UPDATE_NAMES)
    if status is None:
        status = arguments(Status=T.Tensor((d["worlds"], 3), "int32")).Status
    if diagnostic is None:
        diagnostic = arguments(
            Diagnostic=T.Tensor((d["worlds"], 3), "int32")
        ).Diagnostic
    displacement = scalars
    if mode == "trial":
        step = arguments(Displacement=T.Tensor((d["size"], 3, d["worlds"]), "float32"))
        displacement = step.Displacement
    jobs = T.ceildiv(d["bodies"], 128)

    return SimpleNamespace(
        physical=physical,
        displacement=displacement,
        status=status,
        diagnostic=diagnostic,
        scalars=scalars,
        jobs=jobs,
    )


@T.macro
def update_block(update, layout, mode, soft, world, job):
    for lane in T.Parallel(128):
        body = job * 128 + lane
        if body < update.physical.mode.shape[0]:
            body_state_point(
                update.physical,
                update.scalars,
                update.displacement,
                update.status,
                update.diagnostic,
                layout,
                mode,
                soft,
                body,
                world,
            )
