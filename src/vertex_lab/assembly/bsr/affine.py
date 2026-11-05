"""Warp-local affine inertia/rigidity assembly and full body preconditioning."""

from functools import partialmethod

import tilelang.language as T

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.common.math import sym_index
from vertex_lab.model.affine import AffineBodiesAlgo
from vertex_lab.model.joint import JointData
from vertex_lab.solver.data import AssemblyData, IntegrationData


@T.macro
def contact_diagonal(accum, weight, material, force, tangent):
    """J=(weight I, material[0] I, ...) without forming a 3x12 matrix."""
    # Ten material-coordinate products, each multiplying the same symmetric K.
    # Keep only their six independent entries until the existing publication.
    for a in T.unroll(4):
        left = T.if_then_else(a == 0, weight, material[T.max(0, a - 1)])
        for i in T.unroll(3):
            accum[3 * a + i] += left * force[i]
        for b in T.unroll(a, 4):
            right = T.if_then_else(b == 0, weight, material[T.max(0, b - 1)])
            for i in T.unroll(3):
                for j in T.unroll(i, 3):
                    accum[12 + 6 * sym_index(a, b, 4) + sym_index(i, j, 3)] += (
                        left * right * tangent[i, j]
                    )


worlds, model_bodies, chunks, joint_rows, joint_entries, ni, nf = T.dynamic(
    "worlds model_bodies chunks joint_rows joint_entries ni nf"
)


class AffineAssemblyAlgo(AffineBodiesAlgo):
    def __init__(self):
        super().__init__(
            None, native_worlds=worlds, native_bodies=model_bodies, native_chunks=chunks
        )
        self.integration = IntegrationData(
            integers=T.Tensor((worlds, ni), "int32"),
            scalars=T.Tensor((worlds, nf), "float32"),
        )
        self.assembly = AssemblyData(diagnostic=T.Tensor((worlds, 3), "int32"))
        self.joint_data = JointData.__new__(JointData)
        self.joint_data.offsets = T.Tensor((model_bodies + 1,), "int32")
        self.joint_data.entries = T.Tensor((joint_entries,), "int32")
        self.joint_data.partial = T.Tensor((worlds, joint_rows, 90), "float32")

    @partialmethod
    @T.macro
    def strain_entry(self, mode, row, column):
        a = T.if_then_else(mode == 5, 1, 0)
        b = T.if_then_else(mode == 3, 1, 2)
        return T.if_then_else(
            mode < 3,
            T.float32(row == mode and column == mode),
            0.7071067811865476
            * T.float32((row == a and column == b) or (row == b and column == a)),
        )

    @partialmethod
    @T.macro
    def accumulate_partial(self, owner, world, channel, has_joints):
        value = T.alloc_var("float32", init=0.0)
        for at in T.serial(self.data.ranges[owner], self.data.ranges[owner + 1]):
            value += self.data.partial[world, at, channel]
        if has_joints:
            for at in T.serial(
                self.joint_data.offsets[owner], self.joint_data.offsets[owner + 1]
            ):
                value += self.joint_data.partial[world, self.joint_data.entries[at], channel]
        return value

    def _configure(self, has_joints):
        if not has_joints:
            self.joint_data = None

    @variants((False,), (True,), policy="grouped_jit", bind=True, selected=True)
    def assemble(self, has_joints):
        bodies = worlds * model_bodies
        with T.Kernel(T.ceildiv(bodies, 4), threads=128) as block:
            dt = self.integration.scalars[
                0, self.integration.integers[0, Field.dt]
            ]
            thread = T.get_thread_binding()
            warp, lane = thread // 32, thread % 32
            body = 4 * block + warp
            A = T.alloc_shared((4, 3, 3), "float32")
            C = T.alloc_shared((4, 3, 3), "float32")
            inverse_affine = T.alloc_shared((4, 3, 3), "float32")
            basis = T.alloc_shared((4, 12, 12), "float32")
            product = T.alloc_shared((4, 12, 12), "float32")
            force = T.alloc_shared((4, 12), "float32")
            external = T.alloc_shared((4, 12, 12), "float32")
            factor = T.alloc_shared((4, 12, 12), "float32")
            moment = T.alloc_shared((4, 3, 3), "float32")
            if body < bodies:
                owner, world = body % model_bodies, body // model_bodies
                if self.data.mode[owner] == 0:
                    for tile in T.serial(5):
                        entry = 32 * tile + lane
                        if entry < 144:
                            row, column = entry // 12, entry % 12
                            channel = 12 + sym_index(row, column, 12)
                            external[warp, row, column] = self.accumulate_partial(
                                owner, world, channel, has_joints
                            )
                    if lane < 12:
                        force[warp, lane] = self.accumulate_partial(
                            owner, world, lane, has_joints
                        )
                    if lane < 9:
                        i, j = lane // 3, lane % 3
                        A[warp, i, j] = self.data.trial[world, owner, 3 + 3 * j + i]
                        trace = (
                            self.data.parameters[world, owner, 1]
                            + self.data.parameters[world, owner, 5]
                            + self.data.parameters[world, owner, 9]
                        )
                        moment[warp, i, j] = (
                            0.5 * trace * T.float32(i == j)
                            - self.data.parameters[world, owner, 1 + 3 * i + j]
                        )
                    T.sync_warp()
                    stiffness = self.data.parameters[world, owner, 10]
                    if lane < 9:
                        i, j = lane // 3, lane % 3
                        cc = T.alloc_var("float32", init=-T.float32(i == j))
                        determinant = T.alloc_var("float32", init=0.0)
                        for k in T.unroll(3):
                            cc += A[warp, k, i] * A[warp, k, j]
                            u, v = (k + 1) % 3, (k + 2) % 3
                            determinant += A[warp, 0, k] * (
                                A[warp, 1, u] * A[warp, 2, v]
                                - A[warp, 1, v] * A[warp, 2, u]
                            )
                        C[warp, i, j] = cc
                        if lane == 0 and determinant <= 1e-12:
                            T.atomic_or(self.assembly.diagnostic[0, 0], 2)
                        a, b, c, d = (j + 1) % 3, (j + 2) % 3, (i + 1) % 3, (i + 2) % 3
                        inverse_affine[warp, i, j] = (
                            A[warp, a, c] * A[warp, b, d]
                            - A[warp, a, d] * A[warp, b, c]
                        ) / T.max(determinant, 1e-30)
                    T.sync_warp()
                    for tile in T.serial(5):
                        entry = 32 * tile + lane
                        if entry < 144:
                            row, column = entry // 12, entry % 12
                            i, j = row % 3, row // 3 - 1
                            value = T.alloc_var("float32", init=0.0)
                            if row < 3:
                                value = T.float32(row == column)
                            elif column >= 3 and column < 6:
                                if column - 3 == (i + 1) % 3:
                                    value = A[warp, (i + 2) % 3, j]
                                elif column - 3 == (i + 2) % 3:
                                    value = -A[warp, (i + 1) % 3, j]
                            elif column >= 6:
                                for k in T.unroll(3):
                                    value += inverse_affine[
                                        warp, k, i
                                    ] * self.strain_entry(column - 6, k, j)
                            basis[warp, row, column] = value
                            self.data.basis[world, owner, row, column] = value
                    T.sync_warp()
                    if lane < 12:
                        a, i = lane // 3, lane % 3
                        gradient = T.alloc_var("float32", init=0.0)
                        if a == 0:
                            gradient = (
                                self.data.parameters[world, owner, 0]
                                * (
                                    self.data.trial[world, owner, i]
                                    - self.data.inertia[world, owner, i]
                                )
                                / (dt * dt)
                            )
                        else:
                            for j in T.unroll(3):
                                gradient += (
                                    moment[warp, a - 1, j]
                                    * (
                                        self.data.trial[world, owner, 3 + 3 * j + i]
                                        - self.data.inertia[world, owner, 3 + 3 * j + i]
                                    )
                                    / (dt * dt)
                                )
                        force[warp, lane] -= gradient
                        # Transform only inertia and external tangents. Forming the large
                        # orthogonality matrix first would already discard the weak modes.
                    for tile in T.serial(5):
                        entry = 32 * tile + lane
                        if entry < 144:
                            row, column = entry // 12, entry % 12
                            value = T.alloc_var("float32", init=0.0)
                            for k in T.unroll(12):
                                a, b = row // 3, k // 3
                                mass = T.alloc_var("float32", init=0.0)
                                if row % 3 == k % 3:
                                    if a == 0 and b == 0:
                                        mass = self.data.parameters[world, owner, 0] / (
                                            dt * dt
                                        )
                                    elif a > 0 and b > 0:
                                        mass = moment[warp, a - 1, b - 1] / (dt * dt)
                                value += (mass + external[warp, row, k]) * basis[
                                    warp, k, column
                                ]
                            product[warp, row, column] = value
                    T.sync_warp()
                    if lane < 12:
                        value = T.alloc_var("float32", init=0.0)
                        for k in T.unroll(12):
                            value += basis[warp, k, lane] * force[warp, k]
                        if lane >= 6:
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    value -= (
                                        4.0
                                        * stiffness
                                        * C[warp, i, j]
                                        * self.strain_entry(lane - 6, i, j)
                                    )
                        self.data.rhs[world, owner, lane] = value
                    for tile in T.serial(5):
                        entry = 32 * tile + lane
                        if entry < 144:
                            row, column = entry // 12, entry % 12
                            value = T.alloc_var("float32", init=0.0)
                            for k in T.unroll(12):
                                value += basis[warp, k, row] * product[warp, k, column]
                            if row == column and row >= 6:
                                value += 8.0 * stiffness
                            self.data.diagonal[
                                world, owner, row // 3, column // 3, row % 3, column % 3
                            ] = value
                            factor[warp, row, column] = value
                    T.sync_warp()
                    # Right-looking factorization: all trailing entries update in parallel.
                    for k in T.serial(12):
                        if lane == 0:
                            pivot = factor[warp, k, k]
                            if pivot <= 0 or not T.isfinite(pivot):
                                T.atomic_or(self.assembly.diagnostic[0, 0], 1)
                            factor[warp, k, k] = T.sqrt(T.max(pivot, 1e-30))
                        T.sync_warp()
                        if lane > k and lane < 12:
                            factor[warp, lane, k] /= factor[warp, k, k]
                        T.sync_warp()
                        for tile in T.serial(5):
                            entry = 32 * tile + lane
                            row, column = entry // 12, entry % 12
                            if row < 12 and row >= column and column > k:
                                factor[warp, row, column] -= (
                                    factor[warp, row, k] * factor[warp, column, k]
                                )
                        T.sync_warp()
                    if lane < 12:
                        solution = T.alloc_local((12,), "float32")
                        for row in T.serial(12):
                            value = T.alloc_var("float32", init=T.float32(row == lane))
                            for k in T.serial(row):
                                value -= factor[warp, row, k] * solution[k]
                            solution[row] = value / factor[warp, row, row]
                            basis[warp, row, lane] = solution[row]
                    T.sync_warp()
                    for tile in T.serial(5):
                        entry = 32 * tile + lane
                        if entry < 144:
                            row, column = entry // 12, entry % 12
                            value = T.alloc_var("float32", init=0.0)
                            for k in T.unroll(12):
                                value += basis[warp, k, row] * basis[warp, k, column]
                            self.data.inverse[owner, row, column, world] = value
                else:
                    if lane < 12:
                        self.data.rhs[world, owner, lane] = 0.0
                    for tile in T.serial(5):
                        entry = 32 * tile + lane
                        if entry < 144:
                            row, column = entry // 12, entry % 12
                            self.data.diagonal[
                                world, owner, row // 3, column // 3, row % 3, column % 3
                            ] = 0.0
                            self.data.inverse[owner, row, column, world] = 0.0
                            self.data.basis[world, owner, row, column] = T.float32(
                                row == column
                            )


globals().update(export_methods(AffineAssemblyAlgo))
