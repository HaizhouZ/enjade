"""Twelve-dimensional affine body algebra, in four three-vector BSR nodes.

The state is (translation, A[:, 0], A[:, 1], A[:, 2]). These operations
never project an accepted affine state onto a rigid pose.
"""

import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from cutlass.runtime import make_fake_stream

from vertex_lab.aot.declarations import variants
from vertex_lab.common.views import local_arrays
from vertex_lab.common.fields import Field
from vertex_lab.model.data import BodyPhase
from vertex_lab.model.body_math import inverse_frame, quaternion_matrix


@cute.jit
def transform(state, point, output):
    for axis in cutlass.range_constexpr(3):
        output[axis] = state[axis]
        for column in cutlass.range_constexpr(3):
            output[axis] += state[3 + 3 * column + axis] * point[column]


@cute.jit
def point_jacobian(point, basis, output):
    """Pull a material point into the current complete twelve-column solve basis."""
    for axis in cutlass.range_constexpr(3):
        for column in cutlass.range(12):
            output[axis, column] = basis[axis, column]
            for part in cutlass.range_constexpr(3):
                output[axis, column] += point[part] * basis[3 + 3 * part + axis, column]


@cute.jit
def orthogonality_correction(state, direction, coefficient, polynomial):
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


@cute.jit
def joint_work_correction(
    states, direction, frames, kind, stiffness, drive_stiffness, response, work, directional: cutlass.Constexpr = False
):
    """Actual frozen-AL work minus GN; affine attachment rows cancel exactly."""
    for choice in cutlass.range_constexpr(9):
        work[choice] = 0.0
    if kind == 1 or kind == 2:
        parent, delta = local_arrays(2, (3, 3))
        rhs, rhs_delta = local_arrays(2)
        U = cute.make_rmem_tensor(cute.make_ordered_layout((2, 3, 3), order=(2, 1, 0)), cutlass.Float32)
        for side in cutlass.range_constexpr(2):
            quaternion = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            rotation = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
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
        inverse = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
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
        slope = ((relative[0] * derivative[1] - relative[1] * derivative[0])
                 / max(square, 1e-12) if kind == 1 else derivative[2])
        moved = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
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
                            rem -= delta[k,j] * current[j]
                        rate[i] += inverse[i,k] * rem
                speed = cutlass.Float32(rate[2])
                if kind == 1:
                    speed = (current[0]*rate[1] - current[1]*rate[0]) / max(
                        current[0]*current[0] + current[1]*current[1], 1e-12)
                value = (speed - slope) * (-response[12]) + drive_stiffness * (
                    change * speed - alpha * slope * slope)
                if kind == 2:
                    for r in cutlass.range_constexpr(2):
                        value += (rate[r] - derivative[r]) * (-response[r]) + stiffness * (
                            (current[r] - relative[r]) * rate[r] - alpha * derivative[r] * derivative[r])
            else:
                model = alpha * slope
                value = cutlass.Float32((change - model)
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


@cute.jit
def second_moment(inertia, output):
    trace = inertia[0, 0] + inertia[1, 1] + inertia[2, 2]
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            output[i, j] = 0.5 * trace * cutlass.Float32(i == j) - inertia[i, j]


@cute.jit
def mass_entry(mass, moment, a, b):
    part_a, part_b = a // 3, b // 3
    value = cutlass.Float32(0.0)
    if a % 3 == b % 3:
        if part_a == 0 and part_b == 0:
            value = mass
        elif part_a > 0 and part_b > 0:
            value = moment[part_a - 1, part_b - 1]
    return value


@cute.jit
def orthogonality(state, coefficient, energy, gradient, exact, positive):
    """Actual quartic energy/gradient and its exact and GN Hessians."""
    A, C, left = local_arrays(3, (3, 3))
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            A[i, j] = state[3 + 3 * j + i]
    energy[0] = 0.0
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            C[i, j] = -cutlass.Float32(i == j)
            left[i, j] = 0.0
            for k in cutlass.range_constexpr(3):
                C[i, j] += A[k, i] * A[k, j]
                left[i, j] += A[i, k] * A[j, k]
            energy[0] += coefficient * C[i, j] * C[i, j]
    for a in cutlass.range(12):
        gradient[a] = 0.0
        for b in cutlass.range(12):
            exact[a, b], positive[a, b] = 0.0, 0.0
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            a = 3 + 3 * j + i
            for k in cutlass.range_constexpr(3):
                gradient[a] += 4.0 * coefficient * A[i, k] * C[k, j]
            for k in cutlass.range_constexpr(3):
                for column in cutlass.range_constexpr(3):
                    b = 3 + 3 * column + k
                    positive[a, b] = (
                        4.0
                        * coefficient
                        * (A[i, column] * A[k, j] + cutlass.Float32(j == column) * left[i, k])
                    )
                    exact[a, b] = positive[a, b] + (
                        4.0 * coefficient * cutlass.Float32(i == k) * C[column, j]
                    )



@cute.kernel
def _energy(State: cute.Tensor, Target: cute.Tensor, Parameters: cute.Tensor, Energy: cute.Tensor, Gradient: cute.Tensor, Hessian: cute.Tensor, Positive: cute.Tensor, dt: cutlass.Float32):
    _block = cute.arch.block_idx()[0]
    body = _block * 32 + cute.arch.thread_idx()[0]
    if body < cute.size(State, mode=[0]):
        state = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
        inertia, moment = local_arrays(2, (3, 3))
        energy = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        gradient = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
        exact, positive = local_arrays(2, (12, 12))
        for a in cutlass.range(12):
            state[a] = State[body, a]
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                inertia[i, j] = Parameters[body, 1 + 3 * i + j]
        second_moment(inertia, moment)
        orthogonality(
            state, Parameters[body, 10], energy, gradient, exact, positive
        )
        for a in cutlass.range(12):
            for b in cutlass.range(12):
                mass = mass_entry(Parameters[body, 0], moment, a, b) / (dt * dt)
                delta = cutlass.Float32(State[body, b]) - cutlass.Float32(Target[body, b])
                gradient[a] += mass * delta
                energy[0] += 0.5 * (state[a] - Target[body, a]) * mass * delta
                Hessian[body, a, b] = exact[a, b] + mass
                Positive[body, a, b] = positive[a, b] + mass
            Gradient[body, a] = gradient[a]
        Energy[body] = energy[0]


@variants(())
@cute.jit
def energy(
    State: cute.Tensor,
    Target: cute.Tensor,
    Parameters: cute.Tensor,
    Energy: cute.Tensor,
    Gradient: cute.Tensor,
    Hessian: cute.Tensor,
    Positive: cute.Tensor,
    dt: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(State, mode=[0]) > 0:
        _energy(State, Target, Parameters, Energy, Gradient, Hessian, Positive, dt).launch(grid=[cute.ceil_div(cute.size(State, mode=[0]), 32), 1, 1], block=[32, 1, 1], stream=stream)

@cute.kernel
def _initialize_affine(initial_pose: cute.Tensor, initial_twist: cute.Tensor, committed: cute.Tensor, prior: cute.Tensor, trial: cute.Tensor, anchor: cute.Tensor, target: cute.Tensor, inertia: cute.Tensor, motion: cute.Tensor, velocity: cute.Tensor, basis: cute.Tensor, factor: cute.Tensor, ranges: cute.Tensor, chunks: cute.Tensor, integers: cute.Tensor):
    block = cute.arch.block_idx()[0]
    task = block * 32 + cute.arch.thread_idx()[0]
    body_count = cute.size(initial_pose, mode=[1])
    w, body = task // body_count, task % body_count
    if w < cute.size(initial_pose, mode=[0]):
        q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        A = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        for i in cutlass.range_constexpr(4):
            q[i] = initial_pose[w, body, 3 + i]
        quaternion_matrix(q, A)
        for a in cutlass.range_constexpr(12):
            i, column = a % 3, a // 3 - 1
            value = (initial_pose[w, body, i] if a < 3
                     else A[i, max(0, column)])
            committed[w, body, a] = value
            prior[w, body, a] = value
            trial[w, body, a] = value
            anchor[w, body, a] = value
            target[w, body, a] = value
            inertia[w, body, a] = value
            motion[w, body, a] = 0.0
            if a < 3:
                velocity[w, body, a] = initial_twist[
                    w, body, i
                ]
            else:
                j, k = (i + 1) % 3, (i + 2) % 3
                velocity[w, body, a] = (
                    initial_twist[w, body, 3 + j] * A[k, column]
                    - initial_twist[w, body, 3 + k] * A[j, column]
                )
        for a in cutlass.range_constexpr(12):
            for b in cutlass.range_constexpr(12):
                basis[w, body, a, b] = cutlass.Float32(a == b)
        factor[w, body] = 1.0
        if w == 0:
            for at in cutlass.range(
                cutlass.Int32(ranges[body]), cutlass.Int32(ranges[body + 1]), 1
            ):
                chunks[at, 0] = body
                soft_n = cutlass.Int32(integers[0, Field.soft_vertex_count])
                chunks[at, 1] = soft_n + at
                chunks[at, 2] = soft_n + at + 1



@variants(())
@cute.jit
def initialize_affine(
    initial_pose: cute.Tensor,
    initial_twist: cute.Tensor,
    committed: cute.Tensor,
    prior: cute.Tensor,
    trial: cute.Tensor,
    anchor: cute.Tensor,
    target: cute.Tensor,
    inertia: cute.Tensor,
    motion: cute.Tensor,
    velocity: cute.Tensor,
    basis: cute.Tensor,
    factor: cute.Tensor,
    ranges: cute.Tensor,
    chunks: cute.Tensor,
    integers: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(initial_pose, mode=[0]) > 0 and cute.size(initial_pose, mode=[1]) > 0:
        _initialize_affine(initial_pose, initial_twist, committed, prior, trial, anchor, target, inertia, motion, velocity, basis, factor, ranges, chunks, integers).launch(grid=[cute.ceil_div(cute.size(initial_pose, mode=[0]) * cute.size(initial_pose, mode=[1]), 32), 1, 1], block=[32, 1, 1], stream=stream)

@cute.jit
def _update_affine(mode: cutlass.Constexpr, w, body, committed: cute.Tensor, prior: cute.Tensor, anchor: cute.Tensor, trial: cute.Tensor, target: cute.Tensor, velocity: cute.Tensor, inertia: cute.Tensor, force: cute.Tensor, parameters: cute.Tensor, mode_tensor: cute.Tensor, basis: cute.Tensor, factor: cute.Tensor, motion: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, status: cute.Tensor, gravity: cute.Tensor, displacement: cute.Tensor, diagnostic: cute.Tensor, retain_trial: cutlass.Boolean = cutlass.Boolean(False)):
    soft = integers[0, Field.soft_vertex_count]
    dt = cutlass.Float32(scalars[w, cutlass.Int32(integers[0, Field.dt])])
    valid = (
        status[w, 2] == 0
        and diagnostic[w, 0] == 0
        and diagnostic[w, 1] == 0
        and diagnostic[w, 2] == 0
    )
    if cutlass.const_expr(mode == BodyPhase.BEGIN):
        for a in cutlass.range_constexpr(12):
            current = cutlass.Float32(committed[w, body, a])
            prior[w, body, a], anchor[w, body, a] = (
                current,
                current,
            )
            prediction = cutlass.Float32(current + dt * cutlass.Float32(velocity[w, body, a])
            )
            if a < 3:
                prediction += (
                    dt
                    * dt
                    * (
                        gravity[w, a]
                        + force[w, body, a]
                        / cutlass.Float32(parameters[w, body, 0])
                    )
                )
            inertia[w, body, a] = prediction
            if not retain_trial:
                trial[w, body, a] = current
                if cutlass.Int32(mode_tensor[body]) == 1:
                    trial[w, body, a] = target[w, body, a]
                elif cutlass.Int32(mode_tensor[body]) == 0:
                    trial[w, body, a] = prediction
            elif cutlass.Int32(mode_tensor[body]) == 1:
                trial[w, body, a] = target[w, body, a]
    elif cutlass.const_expr(mode == BodyPhase.TRIAL):
        if valid and cutlass.Int32(mode_tensor[body]) == 0:
            for a in cutlass.range_constexpr(12):
                value = cutlass.Float32(0.0)
                for b in cutlass.range_constexpr(12):
                    value += (
                        cutlass.Float32(basis[w, body, a, b])
                        * cutlass.Float32(displacement[soft + 4 * body + b // 3, b % 3, w])
                    )
                trial[w, body, a] += value
    elif cutlass.const_expr(mode == BodyPhase.MOTION):
        factor[w, body] = 1.0
        for a in cutlass.range_constexpr(12):
            motion[w, body, a] = (
                cutlass.Float32(trial[w, body, a]) - cutlass.Float32(anchor[w, body, a])
            )
    elif cutlass.const_expr(mode == BodyPhase.ANCHOR):
        if status[w, 2] == 0:
            for a in cutlass.range_constexpr(12):
                anchor[w, body, a] = cutlass.Float32(anchor[w, body, a]) + (
                    cutlass.Float32(factor[w, body]) * cutlass.Float32(motion[w, body, a])
                )
    elif cutlass.const_expr(mode == BodyPhase.COMMIT):
        if status[w, 2] == 0:
            for a in cutlass.range_constexpr(12):
                velocity[w, body, a] = (
                    cutlass.Float32(anchor[w, body, a]) - cutlass.Float32(prior[w, body, a])
                ) / dt
                committed[w, body, a] = cutlass.Float32(anchor[w, body, a])



@cute.kernel
def _state(mode: cutlass.Constexpr, committed: cute.Tensor, prior: cute.Tensor, anchor: cute.Tensor, trial: cute.Tensor, target: cute.Tensor, velocity: cute.Tensor, inertia: cute.Tensor, force: cute.Tensor, parameters: cute.Tensor, mode_tensor: cute.Tensor, basis: cute.Tensor, factor: cute.Tensor, motion: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, status: cute.Tensor, gravity: cute.Tensor, displacement: cute.Tensor, diagnostic: cute.Tensor):
    task = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
    body_count = cute.size(trial, mode=[1])
    world, body = task // body_count, task % body_count
    if world < cute.size(trial, mode=[0]):
        _update_affine(mode, world, body, committed, prior, anchor, trial, target, velocity, inertia, force, parameters, mode_tensor, basis, factor, motion, integers, scalars, status, gravity, displacement, diagnostic)


@variants((0,), (1,), (2,), (3,), (4,))
@cute.jit
def state(
    mode: cutlass.Constexpr,
    committed: cute.Tensor,
    prior: cute.Tensor,
    anchor: cute.Tensor,
    trial: cute.Tensor,
    target: cute.Tensor,
    velocity: cute.Tensor,
    inertia: cute.Tensor,
    force: cute.Tensor,
    parameters: cute.Tensor,
    mode_tensor: cute.Tensor,
    basis: cute.Tensor,
    factor: cute.Tensor,
    motion: cute.Tensor,
    integers: cute.Tensor,
    scalars: cute.Tensor,
    status: cute.Tensor,
    gravity: cute.Tensor,
    displacement: cute.Tensor,
    diagnostic: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(trial, mode=[0]) > 0 and cute.size(trial, mode=[1]) > 0:
        _state(mode, committed, prior, anchor, trial, target, velocity, inertia, force, parameters, mode_tensor, basis, factor, motion, integers, scalars, status, gravity, displacement, diagnostic).launch(grid=[cute.ceil_div(cute.size(trial, mode=[0]) * cute.size(trial, mode=[1]), 32), 1, 1], block=[32, 1, 1], stream=stream)

def aot_exports():
    for function in (energy, initialize_affine, state):
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "model_affine_" + function.__name__ + ("_" + suffix if suffix else "")


def aot_arguments(function, choices):
    import inspect
    integers = {"ranges", "chunks", "integers", "mode_tensor", "status", "diagnostic"}
    ranks = iter({
        "energy": (2, 2, 2, 1, 2, 3, 3),
        "initialize_affine": (3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 2, 1, 2, 2),
        "state": (3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 4, 2, 3, 2, 2, 2, 2, 3, 2),
    }[function.__name__])
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        if parameter.annotation is cute.Tensor:
            rank = next(ranks)
            values.append(cute.runtime.make_fake_tensor(
                cutlass.Int32 if name in integers else cutlass.Float32,
                tuple(cute.sym_int32() for _ in range(rank)),
                (*[cute.sym_int64() for _ in range(rank - 1)], 1),
            ))
        elif parameter.annotation is cutlass.Int32:
            values.append(cutlass.Int32(0))
        elif parameter.annotation is cutlass.Int64:
            values.append(cutlass.Int64(0))
        elif parameter.annotation is cutlass.Float32:
            values.append(cutlass.Float32(0.0))
        elif parameter.annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            raise TypeError(f"Unsupported affine AOT argument: {function.__name__}.{name}")
    return tuple(values)
