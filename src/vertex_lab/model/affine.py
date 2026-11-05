"""Twelve-dimensional affine body algebra, in four three-vector BSR nodes.

The state is (translation, A[:, 0], A[:, 1], A[:, 2]). These operations
never project an accepted affine state onto a rigid pose.
"""

import tilelang.language as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.views import local_arrays
from vertex_lab.model.body_math import inverse_frame, quaternion_matrix


@T.macro
def transform(state, point, output):
    for axis in T.unroll(3):
        output[axis] = state[axis]
        for column in T.unroll(3):
            output[axis] += state[3 + 3 * column + axis] * point[column]


@T.macro
def point_jacobian(point, basis, output):
    """Pull a material point into the current complete twelve-column solve basis."""
    for axis in T.unroll(3):
        for column in T.serial(12):
            output[axis, column] = basis[axis, column]
            for part in T.unroll(3):
                output[axis, column] += point[part] * basis[3 + 3 * part + axis, column]


@T.macro
def orthogonality_correction(state, direction, coefficient, polynomial):
    """Exact alpha²/alpha³/alpha⁴ correction to the GN line-search model."""
    for degree in T.unroll(3):
        polynomial[degree] = 0.0
    for i in T.unroll(3):
        for j in T.unroll(3):
            c0 = T.alloc_var("float32", init=-T.float32(i == j))
            c1 = T.alloc_var("float32", init=0.0)
            c2 = T.alloc_var("float32", init=0.0)
            for k in T.unroll(3):
                ai, aj = state[3 + 3 * i + k], state[3 + 3 * j + k]
                di, dj = direction[3 + 3 * i + k], direction[3 + 3 * j + k]
                c0 += ai * aj
                c1 += ai * dj + di * aj
                c2 += di * dj
            polynomial[0] += 2.0 * coefficient * c0 * c2
            polynomial[1] += 2.0 * coefficient * c1 * c2
            polynomial[2] += coefficient * c2 * c2


@T.macro
def joint_work_correction(
    states, direction, frames, kind, stiffness, drive_stiffness, response, work
):
    """Actual frozen-AL work minus GN; affine attachment rows cancel exactly."""
    for choice in T.unroll(9):
        work[choice] = 0.0
    if kind == 1 or kind == 2:
        parent, delta = local_arrays(2, (3, 3))
        rhs, rhs_delta = local_arrays(2)
        U = T.alloc_local((2, 3, 3), "float32")
        for side in T.unroll(2):
            quaternion = T.alloc_local((4,), "float32")
            rotation = T.alloc_local((3, 3), "float32")
            for k in T.unroll(4):
                quaternion[k] = frames[side, 3 + k]
            quaternion_matrix(quaternion, rotation)
            for i in T.unroll(3):
                for j in T.unroll(3):
                    U[side, i, j] = rotation[i, j]
        for i in T.unroll(3):
            rhs[i], rhs_delta[i] = 0.0, 0.0
            for j in T.unroll(3):
                parent[i, j], delta[i, j] = 0.0, 0.0
                for k in T.unroll(3):
                    parent[i, j] += states[0, 3 + 3 * k + i] * U[0, k, j]
                    delta[i, j] += direction[0, 3 + 3 * k + i] * U[0, k, j]
            if kind == 1:
                for j in T.unroll(3):
                    rhs[i] += states[1, 3 + 3 * j + i] * U[1, j, 0]
                    rhs_delta[i] += direction[1, 3 + 3 * j + i] * U[1, j, 0]
            else:
                rhs[i] = states[1, i] - states[0, i]
                rhs_delta[i] = direction[1, i] - direction[0, i]
                for side in T.unroll(2):
                    for j in T.unroll(3):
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
        inverse = T.alloc_local((3, 3), "float32")
        valid = T.alloc_local((1,), "int32")
        inverse_frame(parent, inverse, valid)
        relative, derivative = local_arrays(2)
        for i in T.unroll(3):
            relative[i] = 0.0
            for k in T.unroll(3):
                relative[i] += inverse[i, k] * rhs[k]
        for i in T.unroll(3):
            derivative[i] = 0.0
            for k in T.unroll(3):
                change = T.alloc_var("float32", init=rhs_delta[k])
                for j in T.unroll(3):
                    change -= delta[k, j] * relative[j]
                derivative[i] += inverse[i, k] * change
        angle = T.atan2(relative[1], relative[0])
        square = relative[0] * relative[0] + relative[1] * relative[1]
        slope = T.if_then_else(
            kind == 1,
            (relative[0] * derivative[1] - relative[1] * derivative[0])
            / T.max(square, 1e-12),
            derivative[2],
        )
        moved = T.alloc_local((3, 3), "float32")
        current = T.alloc_local((3,), "float32")
        for choice in T.serial(9):
            alpha = T.float32(1.0) / T.float32(1 << choice)
            for i in T.unroll(3):
                for j in T.unroll(3):
                    moved[i, j] = parent[i, j] + alpha * delta[i, j]
            inverse_frame(moved, inverse, valid)
            for i in T.unroll(3):
                current[i] = 0.0
                for k in T.unroll(3):
                    current[i] += inverse[i, k] * (rhs[k] + alpha * rhs_delta[k])
            change = T.alloc_var("float32", init=current[2] - relative[2])
            if kind == 1:
                change = T.atan2(current[1], current[0]) - angle
                change = T.atan2(T.__sin(change), T.__cos(change))
                if (
                    square < 1e-12
                    or current[0] * current[0] + current[1] * current[1] < 1e-12
                ):
                    valid[0] = 0
            model = alpha * slope
            value = T.alloc_var(
                "float32",
                init=(change - model)
                * (-response[12] + 0.5 * drive_stiffness * (change + model)),
            )
            if kind == 2:
                for r in T.unroll(2):
                    change = current[r] - relative[r]
                    model = alpha * derivative[r]
                    value += (change - model) * (
                        -response[r] + 0.5 * stiffness * (change + model)
                    )
            work[choice] = T.if_then_else(valid[0] != 0, value, T.float32(1e30))


@T.macro
def second_moment(inertia, output):
    trace = inertia[0, 0] + inertia[1, 1] + inertia[2, 2]
    for i in T.unroll(3):
        for j in T.unroll(3):
            output[i, j] = 0.5 * trace * T.float32(i == j) - inertia[i, j]


@T.macro
def mass_entry(mass, moment, a, b):
    part_a, part_b = a // 3, b // 3
    value = T.if_then_else(
        part_a == 0 and part_b == 0,
        mass,
        T.if_then_else(
            part_a > 0 and part_b > 0,
            moment[T.max(0, part_a - 1), T.max(0, part_b - 1)],
            0.0,
        ),
    )
    return T.if_then_else(a % 3 == b % 3, value, 0.0)


@T.macro
def orthogonality(state, coefficient, energy, gradient, exact, positive):
    """Actual quartic energy/gradient and its exact and GN Hessians."""
    A, C, left = local_arrays(3, (3, 3))
    for i in T.unroll(3):
        for j in T.unroll(3):
            A[i, j] = state[3 + 3 * j + i]
    energy[0] = 0.0
    for i in T.unroll(3):
        for j in T.unroll(3):
            C[i, j] = -T.float32(i == j)
            left[i, j] = 0.0
            for k in T.unroll(3):
                C[i, j] += A[k, i] * A[k, j]
                left[i, j] += A[i, k] * A[j, k]
            energy[0] += coefficient * C[i, j] * C[i, j]
    for a in T.serial(12):
        gradient[a] = 0.0
        for b in T.serial(12):
            exact[a, b], positive[a, b] = 0.0, 0.0
    for i in T.unroll(3):
        for j in T.unroll(3):
            a = 3 + 3 * j + i
            for k in T.unroll(3):
                gradient[a] += 4.0 * coefficient * A[i, k] * C[k, j]
            for k in T.unroll(3):
                for column in T.unroll(3):
                    b = 3 + 3 * column + k
                    positive[a, b] = (
                        4.0
                        * coefficient
                        * (A[i, column] * A[k, j] + T.float32(j == column) * left[i, k])
                    )
                    exact[a, b] = positive[a, b] + (
                        4.0 * coefficient * T.float32(i == k) * C[column, j]
                    )


@variants((), policy="grouped_jit")
def energy_program():
    """Independent body terms, used to verify the shared assembly algebra."""
    count = T.dynamic("count")

    @T.prim_func
    def main(
        State: T.Tensor((count, 12), "float32"),
        Target: T.Tensor((count, 12), "float32"),
        Parameters: T.Tensor((count, 11), "float32"),
        Energy: T.Tensor((count,), "float32"),
        Gradient: T.Tensor((count, 12), "float32"),
        Hessian: T.Tensor((count, 12, 12), "float32"),
        Positive: T.Tensor((count, 12, 12), "float32"),
        dt: T.float32,
    ):
        with T.Kernel(T.ceildiv(count, 32), threads=32) as _block:
            body = _block * 32 + T.get_thread_binding()
            if body < count:
                state = T.alloc_local((12,), "float32")
                inertia, moment = local_arrays(2, (3, 3))
                energy = T.alloc_local((1,), "float32")
                gradient = T.alloc_local((12,), "float32")
                exact, positive = local_arrays(2, (12, 12))
                for a in T.serial(12):
                    state[a] = State[body, a]
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        inertia[i, j] = Parameters[body, 1 + 3 * i + j]
                second_moment(inertia, moment)
                orthogonality(
                    state, Parameters[body, 10], energy, gradient, exact, positive
                )
                for a in T.serial(12):
                    for b in T.serial(12):
                        mass = mass_entry(Parameters[body, 0], moment, a, b) / (dt * dt)
                        delta = State[body, b] - Target[body, b]
                        gradient[a] += mass * delta
                        energy[0] += 0.5 * (state[a] - Target[body, a]) * mass * delta
                        Hessian[body, a, b] = exact[a, b] + mass
                        Positive[body, a, b] = positive[a, b] + mass
                    Gradient[body, a] = gradient[a]
                Energy[body] = energy[0]

    return main

    # Affine state and its device operators share a single owner.


from tvm.tirx import Var

from vertex_lab.aot.declarations import export_methods
from vertex_lab.model.body import RigidBodySystemAlgo
from vertex_lab.model.rigid import AffineBodiesAlgo as AffineBodiesRuntime
from vertex_lab.model.body import (
    RigidBodyNativeAlgo,
    worlds,
    bodies,
)
from vertex_lab.model.data import BodyPhase


class AffineBodiesAlgo(AffineBodiesRuntime, RigidBodyNativeAlgo):


    _aot_prune_unused = True

    def _native_initialize(self):
        RigidBodySystemAlgo.__init__(self, 12)
        self.data.initial_pose = T.Tensor((worlds, bodies, 7), "float32")
        self.data.initial_twist = T.Tensor((worlds, bodies, 6), "float32")
        self.data.ranges = T.Tensor((bodies + 1,), "int32")
        self.data.chunks = T.Tensor((T.dynamic("proxies"), 3), "int32")
        self.soft_n = Var("soft_n", "int32")

    def _native_transition(self):
        RigidBodyNativeAlgo.__init__(self, 12)

    @variants(
        (),
        policy="grouped_jit",
        state=lambda owner: owner._native_initialize(),
        bind=True,
    )
    def initialize_affine(self):
        with T.Kernel(T.ceildiv(worlds * bodies, 32), threads=32) as block:
            task = block * 32 + T.get_thread_binding()
            w, body = task // bodies, task % bodies
            if w < worlds:
                q = T.alloc_local((4,), "float32")
                A = T.alloc_local((3, 3), "float32")
                for i in T.unroll(4):
                    q[i] = self.data.initial_pose[w, body, 3 + i]
                quaternion_matrix(q, A)
                for a in T.unroll(12):
                    i, column = a % 3, a // 3 - 1
                    value = T.if_then_else(
                        a < 3,
                        self.data.initial_pose[w, body, i],
                        A[i, T.max(0, column)],
                    )
                    self.data.committed[w, body, a] = value
                    self.data.prior[w, body, a] = value
                    self.data.trial[w, body, a] = value
                    self.data.anchor[w, body, a] = value
                    self.data.target[w, body, a] = value
                    self.data.inertia[w, body, a] = value
                    self.data.motion[w, body, a] = 0.0
                    if a < 3:
                        self.data.velocity[w, body, a] = self.data.initial_twist[
                            w, body, i
                        ]
                    else:
                        j, k = (i + 1) % 3, (i + 2) % 3
                        self.data.velocity[w, body, a] = (
                            self.data.initial_twist[w, body, 3 + j] * A[k, column]
                            - self.data.initial_twist[w, body, 3 + k] * A[j, column]
                        )
                for a in T.unroll(12):
                    for b in T.unroll(12):
                        self.data.basis[w, body, a, b] = T.float32(a == b)
                self.data.factor[w, body] = 1.0
                if w == 0:
                    for at in T.serial(
                        self.data.ranges[body], self.data.ranges[body + 1]
                    ):
                        self.data.chunks[at, 0] = body
                        self.data.chunks[at, 1] = self.soft_n + at
                        self.data.chunks[at, 2] = self.soft_n + at + 1

    @variants(
        (BodyPhase.BEGIN.value,),
        (BodyPhase.TRIAL.value,),
        (BodyPhase.MOTION.value,),
        (BodyPhase.ANCHOR.value,),
        (BodyPhase.COMMIT.value,),
        policy="grouped_jit",
        state=lambda owner, mode: owner._native_transition(),
        bind=True,
        selected=True,
    )
    def state(self, mode):
        with T.Kernel(T.ceildiv(worlds * bodies, 32), threads=32) as block:
            task = block * 32 + T.get_thread_binding()
            world, body = task // bodies, task % bodies
            if world < worlds:
                self.update_affine(mode, world, body)



globals().update(export_methods(AffineBodiesAlgo))
