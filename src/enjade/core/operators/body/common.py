from __future__ import annotations

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import BodyPhaseId as BodyPhase
from enjade.core.fields.spec import Field
from enjade.core.fields.spec import SurfacePhaseId as SurfacePhase
from enjade.core.layout.body_math.common import (
    quaternion_log,
    quaternion_matrix,
    quaternion_multiply,
    rotation_increment,
)


@common_kernel
@cute.jit
def _advance_rotation(
    pose: GMemReadWrite[F32],
    theta: CuteTensorLike,
    w: int | Integer,
    body: int | Integer,
) -> None:
    q, inc, out = local_arrays(3, (4,))
    for i in cutlass.range_constexpr(4):
        q[i] = pose.load((w, body, 3 + i))
    rotation_increment(theta, inc)
    quaternion_multiply(inc, q, out)
    norm = cutlass.Float32(0)
    for i in cutlass.range_constexpr(4):
        norm += out[i] * out[i]
    for i in cutlass.range_constexpr(4):
        pose.store(out[i] * cute.math.rsqrt(norm), (w, body, 3 + i))


@common_kernel
@cute.jit
def advance_body(
    mode: Constexpr[int],
    body: int | Integer,
    w: int | Integer,
    committed: GMemReadWrite[F32],
    prior: GMemReadWrite[F32],
    anchor: GMemReadWrite[F32],
    trial: GMemReadWrite[F32],
    target: GMemRead[F32],
    inertia: GMemWrite[F32],
    velocity: GMemReadWrite[F32],
    force: GMemRead[F32],
    params: GMemRead[F32],
    rdot: GMemReadWrite[F32],
    mode_tensor: GMemRead[I32],
    factor: GMemReadWrite[F32],
    motion: GMemReadWrite[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    status: GMemRead[I32],
    gravity: GMemRead[F32],
    displacement: GMemRead[F32],
    diagnostic: GMemRead[I32],
) -> None:
    soft_n = integers.load((0, Field.soft_vertex_count))
    dt = cutlass.Float32(scalars.load((w, cutlass.Int32(integers.load((0, Field.dt))))))
    q, qr, out = local_arrays(3, (4,))
    theta = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    R = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    valid = (
        status.load((w, 2)) == 0
        and diagnostic.load((w, 0)) == 0
        and (diagnostic.load((w, 1)) == 0)
        and (diagnostic.load((w, 2)) == 0)
    )
    if mode == BodyPhase.BEGIN:
        for i in cutlass.range_constexpr(7):
            prior.store(cutlass.Float32(committed.load((w, body, i))), (w, body, i))
            anchor.store(cutlass.Float32(committed.load((w, body, i))), (w, body, i))
            trial.store(cutlass.Float32(committed.load((w, body, i))), (w, body, i))
        for i in cutlass.range_constexpr(4):
            q[i] = cutlass.Float32(committed.load((w, body, 3 + i)))
        quaternion_matrix(q, R)
        for i in cutlass.range_constexpr(3):
            inertia.store(
                cutlass.Float32(committed.load((w, body, i)))
                + dt * cutlass.Float32(velocity.load((w, body, i)))
                + dt
                * dt
                * (
                    cutlass.Float32(gravity.load((w, i)))
                    + cutlass.Float32(force.load((w, body, i)))
                    / cutlass.Float32(params.load((w, body, 0)))
                ),
                (w, body, i),
            )
            for a in cutlass.range_constexpr(3):
                inertia.store(
                    R[i, a] + dt * cutlass.Float32(rdot.load((w, body, i, a))),
                    (w, body, 3 + 3 * i + a),
                )
        if cutlass.Int32(mode_tensor.load(body)) == 1:
            for i in cutlass.range_constexpr(7):
                trial.store(target.load((w, body, i)), (w, body, i))
    elif mode == BodyPhase.TRIAL:
        if valid and cutlass.Int32(mode_tensor.load(body)) == 0:
            for i in cutlass.range_constexpr(3):
                trial.store(
                    cutlass.Float32(trial.load((w, body, i)))
                    + cutlass.Float32(displacement.load((soft_n + 2 * body, i, w))),
                    (w, body, i),
                )
                theta[i] = displacement.load((soft_n + 2 * body + 1, i, w))
            _advance_rotation(trial, theta, w, body)
    elif mode == BodyPhase.MOTION:
        factor.store(1.0, (w, body))
        for i in cutlass.range_constexpr(4):
            q[i] = cutlass.Float32(trial.load((w, body, 3 + i)))
            qr[i] = cutlass.Float32(anchor.load((w, body, 3 + i))) * (
                1.0 if i == 0 else -1.0
            )
        quaternion_multiply(q, qr, out)
        quaternion_log(out, theta)
        for i in cutlass.range_constexpr(3):
            motion.store(
                cutlass.Float32(trial.load((w, body, i)))
                - cutlass.Float32(anchor.load((w, body, i))),
                (w, body, i),
            )
            motion.store(theta[i], (w, body, 3 + i))
    elif mode == BodyPhase.ANCHOR:
        if status.load((w, 2)) == 0:
            for i in cutlass.range_constexpr(3):
                anchor.store(
                    cutlass.Float32(anchor.load((w, body, i)))
                    + cutlass.Float32(factor.load((w, body)))
                    * cutlass.Float32(motion.load((w, body, i))),
                    (w, body, i),
                )
                theta[i] = cutlass.Float32(factor.load((w, body))) * cutlass.Float32(
                    motion.load((w, body, 3 + i))
                )
            _advance_rotation(anchor, theta, w, body)
    elif mode == BodyPhase.COMMIT:
        status_active = status.load((w, 2)) == 0
        if status_active:
            for i in cutlass.range_constexpr(4):
                q[i] = cutlass.Float32(anchor.load((w, body, 3 + i)))
                qr[i] = cutlass.Float32(prior.load((w, body, 3 + i)))
            quaternion_matrix(q, R)
            Rn = cute.make_rmem_tensor(
                cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
            )
            quaternion_matrix(qr, Rn)
            for i in cutlass.range_constexpr(3):
                velocity.store(
                    (
                        cutlass.Float32(anchor.load((w, body, i)))
                        - cutlass.Float32(prior.load((w, body, i)))
                    )
                    / dt,
                    (w, body, i),
                )
                for j in cutlass.range_constexpr(3):
                    rdot.store((R[i, j] - Rn[i, j]) / dt, (w, body, i, j))
            for i in cutlass.range_constexpr(7):
                committed.store(
                    cutlass.Float32(anchor.load((w, body, i))), (w, body, i)
                )


@common_kernel
@cute.jit
def surface_point(
    phase: Constexpr[int],
    body_dofs: Constexpr[int],
    p: int | Integer,
    w: int | Integer,
    points_tensor: GMemRead[F32],
    pose: GMemRead[F32],
    motion_tensor: GMemRead[F32],
    curve_tensor: GMemWrite[F32],
    integers: GMemRead[I32],
    positions: GMemWrite[F32],
    displacement: GMemWrite[F32],
    aligned: GMemWrite[F32],
    scalars: GMemWrite[F32],
    output: GMemWrite[F32],
    positions_count: int | Integer,
    points_count: int | Integer,
) -> None:
    soft_n = positions_count - points_count
    curve = phase == SurfacePhase.CURVE
    v = soft_n + p
    b = integers.load((w, cutlass.Int32(integers.load((0, Field.vertex_body))) + v))
    if body_dofs == 12:
        square = cutlass.Float32(0.0)
        for i in cutlass.range_constexpr(3):
            value = cutlass.Float32(
                cutlass.Float32(motion_tensor.load((w, b, i)))
                if curve
                else pose.load((w, b, i))
            )
            for j in cutlass.range_constexpr(3):
                value = cute.math.fma(
                    cutlass.Float32(motion_tensor.load((w, b, 3 + 3 * j + i)))
                    if curve
                    else pose.load((w, b, 3 + 3 * j + i)),
                    cutlass.Float32(points_tensor.load((p, j, w))),
                    value,
                )
            if curve:
                curve_tensor.store(value, (w, v, i))
                square += value * value
            else:
                displacement.store(0.0, (w, v, i))
                output.store(value, (w, v, i))
                positions.store(value, (w, v, i))
                aligned.store(value, (v, w, i))
                scalars.store(
                    value, (w, integers.load((0, Field.reference)) + 3 * v + i)
                )
        if curve:
            curve_tensor.store(0.0, (w, v, 3))
            curve_tensor.store(cute.math.sqrt(square), (w, v, 4))
    else:
        q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        R = cute.make_rmem_tensor(
            cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
        )
        rho = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for i in cutlass.range_constexpr(4):
            q[i] = pose.load((w, b, 3 + i))
        quaternion_matrix(q, R)
        for i in cutlass.range_constexpr(3):
            rho[i] = 0.0
            for j in cutlass.range_constexpr(3):
                rho[i] += R[i, j] * cutlass.Float32(points_tensor.load((p, j, w)))
        if curve:
            angle2 = cutlass.Float32(0)
            perp2 = cutlass.Float32(0)
            trans2 = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                j, k = ((i + 1) % 3, (i + 2) % 3)
                tang = (
                    cutlass.Float32(motion_tensor.load((w, b, 3 + j))) * rho[k]
                    - cutlass.Float32(motion_tensor.load((w, b, 3 + k))) * rho[j]
                )
                perp2 += tang * tang
                angle2 += cutlass.Float32(
                    motion_tensor.load((w, b, 3 + i))
                ) * cutlass.Float32(motion_tensor.load((w, b, 3 + i)))
                trans2 += cutlass.Float32(
                    motion_tensor.load((w, b, i))
                ) * cutlass.Float32(motion_tensor.load((w, b, i)))
                curve_tensor.store(
                    cutlass.Float32(motion_tensor.load((w, b, i))) + tang, (w, v, i)
                )
            angle = cute.math.sqrt(angle2)
            curve_tensor.store(angle * cute.math.sqrt(perp2), (w, v, 3))
            curve_tensor.store(
                cute.math.sqrt(trans2)
                + (
                    2
                    * cute.math.sqrt(perp2)
                    / max(angle, 1e-20)
                    * cute.math.sin(angle * 0.5)
                    if angle2 > 1e-20
                    else 0.0
                ),
                (w, v, 4),
            )
        else:
            for i in cutlass.range_constexpr(3):
                value = pose.load((w, b, i)) + rho[i]
                displacement.store(0.0, (w, v, i))
                output.store(value, (w, v, i))
                positions.store(value, (w, v, i))
                aligned.store(value, (v, w, i))
                scalars.store(
                    value, (w, integers.load((0, Field.reference)) + 3 * v + i)
                )
