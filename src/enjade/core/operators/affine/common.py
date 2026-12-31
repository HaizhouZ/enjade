from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import BodyPhaseId as BodyPhase
from enjade.core.fields.spec import Field
from enjade.core.layout.body_math.common import inverse_frame, quaternion_matrix


@common_kernel
@cute.jit
def orthogonality_correction(
    state: CuteTensorLike,
    direction: CuteTensorLike,
    coefficient: float | Float,
    polynomial: CuteTensorLike,
) -> None:
    """Exact alpha²/alpha³/alpha⁴ correction to the GN line-search model."""
    for degree in cutlass.range_constexpr(3):
        polynomial[degree] = 0.0
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            c0 = cutlass.Float32(-cutlass.Float32(i == j))
            c1 = cutlass.Float32(0.0)
            c2 = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(3):
                ai, aj = state[3 + 3 * i + k], state[3 + 3 * j + k]
                di, dj = direction[3 + 3 * i + k], direction[3 + 3 * j + k]
                c0 += ai * aj
                c1 += ai * dj + di * aj
                c2 += di * dj
            polynomial[0] += 2.0 * coefficient * c0 * c2
            polynomial[1] += 2.0 * coefficient * c1 * c2
            polynomial[2] += coefficient * c2 * c2


@common_kernel
@cute.jit
def joint_work_correction(
    states: CuteTensorLike,
    direction: CuteTensorLike,
    frames: CuteTensorLike,
    kind: int | Integer,
    stiffness: float | Float,
    drive_stiffness: float | Float,
    response: CuteTensorLike,
    work: CuteTensorLike,
    directional: Constexpr[bool] = False,
) -> None:
    """Actual frozen-AL work minus GN; affine attachment rows cancel exactly."""
    for choice in cutlass.range_constexpr(9):
        work[choice] = 0.0
    if kind == 1 or kind == 2:
        parent, delta = local_arrays(2, (3, 3))
        rhs, rhs_delta = local_arrays(2)
        U = cute.make_rmem_tensor(
            cute.make_ordered_layout((2, 3, 3), order=(2, 1, 0)), cutlass.Float32
        )
        for side in cutlass.range_constexpr(2):
            quaternion = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            rotation = cute.make_rmem_tensor(
                cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
            )
            for k in cutlass.range_constexpr(4):
                quaternion[k] = frames[side, 3 + k]
            quaternion_matrix(quaternion, rotation)
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    U[side, i, j] = rotation[i, j]
        for i in cutlass.range_constexpr(3):
            rhs[i], rhs_delta[i] = 0.0, 0.0
            for j in cutlass.range_constexpr(3):
                parent[i, j], delta[i, j] = 0.0, 0.0
                for k in cutlass.range_constexpr(3):
                    parent[i, j] += states[0, 3 + 3 * k + i] * U[0, k, j]
                    delta[i, j] += direction[0, 3 + 3 * k + i] * U[0, k, j]
            if kind == 1:
                for j in cutlass.range_constexpr(3):
                    rhs[i] += states[1, 3 + 3 * j + i] * U[1, j, 0]
                    rhs_delta[i] += direction[1, 3 + 3 * j + i] * U[1, j, 0]
            else:
                rhs[i] = states[1, i] - states[0, i]
                rhs_delta[i] = direction[1, i] - direction[0, i]
                for side in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(3):
                        rhs[i] += (
                            (2 * side - 1)
                            * states[side, 3 + 3 * j + i]
                            * frames[side, j]
                        )
                        rhs_delta[i] += (
                            (2 * side - 1)
                            * direction[side, 3 + 3 * j + i]
                            * frames[side, j]
                        )
        inverse = cute.make_rmem_tensor(
            cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
        )
        valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
        inverse_frame(parent, inverse, valid)
        relative, derivative = local_arrays(2)
        for i in cutlass.range_constexpr(3):
            relative[i] = 0.0
            for k in cutlass.range_constexpr(3):
                relative[i] += inverse[i, k] * rhs[k]
        for i in cutlass.range_constexpr(3):
            derivative[i] = 0.0
            for k in cutlass.range_constexpr(3):
                change = cutlass.Float32(rhs_delta[k])
                for j in cutlass.range_constexpr(3):
                    change -= delta[k, j] * relative[j]
                derivative[i] += inverse[i, k] * change
        angle = cute.math.atan2(relative[1], relative[0])
        square = relative[0] * relative[0] + relative[1] * relative[1]
        slope = (
            (relative[0] * derivative[1] - relative[1] * derivative[0])
            / max(square, 1e-12)
            if kind == 1
            else derivative[2]
        )
        moved = cute.make_rmem_tensor(
            cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
        )
        current = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for choice in cutlass.range(9):
            alpha = cutlass.Float32(1.0) / cutlass.Float32(1 << choice)
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    moved[i, j] = parent[i, j] + alpha * delta[i, j]
            inverse_frame(moved, inverse, valid)
            for i in cutlass.range_constexpr(3):
                current[i] = 0.0
                for k in cutlass.range_constexpr(3):
                    current[i] += inverse[i, k] * (rhs[k] + alpha * rhs_delta[k])
            change = cutlass.Float32(current[2] - relative[2])
            if kind == 1:
                change = cute.math.atan2(current[1], current[0]) - angle
                change = cute.math.atan2(cute.math.sin(change), cute.math.cos(change))
                if (
                    square < 1e-12
                    or current[0] * current[0] + current[1] * current[1] < 1e-12
                ):
                    valid[0] = 0
            if cutlass.const_expr(directional):
                # Differentiate M(a) y(a) = b(a) in the current joint frame.
                rate = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                for i in cutlass.range_constexpr(3):
                    rate[i] = 0.0
                    for k in cutlass.range_constexpr(3):
                        rem = cutlass.Float32(rhs_delta[k])
                        for j in cutlass.range_constexpr(3):
                            rem -= delta[k, j] * current[j]
                        rate[i] += inverse[i, k] * rem
                speed = cutlass.Float32(rate[2])
                if kind == 1:
                    speed = (current[0] * rate[1] - current[1] * rate[0]) / max(
                        current[0] * current[0] + current[1] * current[1], 1e-12
                    )
                value = (speed - slope) * (-response[12]) + drive_stiffness * (
                    change * speed - alpha * slope * slope
                )
                if kind == 2:
                    for r in cutlass.range_constexpr(2):
                        value += (rate[r] - derivative[r]) * (
                            -response[r]
                        ) + stiffness * (
                            (current[r] - relative[r]) * rate[r]
                            - alpha * derivative[r] * derivative[r]
                        )
            else:
                model = alpha * slope
                value = cutlass.Float32(
                    (change - model)
                    * (-response[12] + 0.5 * drive_stiffness * (change + model)),
                )
                if kind == 2:
                    for r in cutlass.range_constexpr(2):
                        change = current[r] - relative[r]
                        model = alpha * derivative[r]
                        value += (change - model) * (
                            -response[r] + 0.5 * stiffness * (change + model)
                        )
            work[choice] = value if valid[0] != 0 else cutlass.Float32(1e30)


@common_kernel
@cute.jit
def update_affine(
    mode: Constexpr[int],
    w: int | Integer,
    body: int | Integer,
    committed: GMemReadWrite[F32],
    prior: GMemReadWrite[F32],
    anchor: GMemReadWrite[F32],
    trial: GMemReadWrite[F32],
    target: GMemRead[F32],
    velocity: GMemReadWrite[F32],
    inertia: GMemWrite[F32],
    force: GMemRead[F32],
    parameters: GMemRead[F32],
    mode_tensor: GMemRead[I32],
    basis: GMemRead[F32],
    factor: GMemReadWrite[F32],
    motion: GMemReadWrite[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    status: GMemRead[I32],
    gravity: GMemRead[F32],
    displacement: GMemRead[F32],
    diagnostic: GMemRead[I32],
) -> None:
    soft = integers.load((0, Field.soft_vertex_count))
    dt = cutlass.Float32(scalars.load((w, cutlass.Int32(integers.load((0, Field.dt))))))
    valid = (
        status.load((w, 2)) == 0
        and diagnostic.load((w, 0)) == 0
        and (diagnostic.load((w, 1)) == 0)
        and (diagnostic.load((w, 2)) == 0)
    )
    if cutlass.const_expr(mode == BodyPhase.BEGIN):
        for a in cutlass.range_constexpr(12):
            current = cutlass.Float32(committed.load((w, body, a)))
            prior.store(current, (w, body, a))
            anchor.store(current, (w, body, a))
            prediction = cutlass.Float32(
                current + dt * cutlass.Float32(velocity.load((w, body, a)))
            )
            if a < 3:
                prediction += (
                    dt
                    * dt
                    * (
                        gravity.load((w, a))
                        + force.load((w, body, a))
                        / cutlass.Float32(parameters.load((w, body, 0)))
                    )
                )
            inertia.store(prediction, (w, body, a))
            trial.store(current, (w, body, a))
            if cutlass.Int32(mode_tensor.load(body)) == 1:
                trial.store(target.load((w, body, a)), (w, body, a))
            elif cutlass.Int32(mode_tensor.load(body)) == 0:
                trial.store(prediction, (w, body, a))
    elif cutlass.const_expr(mode == BodyPhase.TRIAL):
        if valid and cutlass.Int32(mode_tensor.load(body)) == 0:
            for a in cutlass.range_constexpr(12):
                value = cutlass.Float32(0.0)
                for b in cutlass.range_constexpr(12):
                    value += cutlass.Float32(
                        basis.load((w, body, a, b))
                    ) * cutlass.Float32(
                        displacement.load((soft + 4 * body + b // 3, b % 3, w))
                    )
                trial.store(trial.load((w, body, a)) + value, (w, body, a))
    elif cutlass.const_expr(mode == BodyPhase.MOTION):
        factor.store(1.0, (w, body))
        for a in cutlass.range_constexpr(12):
            motion.store(
                cutlass.Float32(trial.load((w, body, a)))
                - cutlass.Float32(anchor.load((w, body, a))),
                (w, body, a),
            )
    elif cutlass.const_expr(mode == BodyPhase.ANCHOR):
        if status.load((w, 2)) == 0:
            for a in cutlass.range_constexpr(12):
                anchor.store(
                    cutlass.Float32(anchor.load((w, body, a)))
                    + cutlass.Float32(factor.load((w, body)))
                    * cutlass.Float32(motion.load((w, body, a))),
                    (w, body, a),
                )
    elif cutlass.const_expr(mode == BodyPhase.COMMIT):
        status_active = status.load((w, 2)) == 0
        if status_active:
            for a in cutlass.range_constexpr(12):
                velocity.store(
                    (
                        cutlass.Float32(anchor.load((w, body, a)))
                        - cutlass.Float32(prior.load((w, body, a)))
                    )
                    / dt,
                    (w, body, a),
                )
                committed.store(
                    cutlass.Float32(anchor.load((w, body, a))), (w, body, a)
                )
