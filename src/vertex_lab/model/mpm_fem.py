"""Hexahedral MPM bulk operator and dependent collision-surface interpolation."""

# ruff: noqa: E741
import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.math import determinant


@variants(())
def embedding_program():
    """Bind sample displacement to one Cartesian face; retain its rest offset."""
    count = T.dynamic("count")

    @T.prim_func
    def main(
        X: T.Tensor((count, 3), "float32"),
        Ids: T.Tensor((count, 4), "int32"),
        Weights: T.Tensor((count, 4), "float32"),
        Status: T.Tensor((1,), "int32"),
        nn: T.int32,
        h: T.float32,
    ):
        with T.Kernel(T.ceildiv(count, 128), threads=128) as block:
            for lane in T.Parallel(128):
                sample = block * 128 + lane
                if sample < count:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    axis = T.alloc_var("int32", init=0)
                    distance = T.alloc_var("float32", init=1)
                    valid = T.alloc_var("bool", init=True)
                    for k in T.unroll(3):
                        base[k] = T.int32(T.floor(X[sample, k] / h))
                        frac[k] = X[sample, k] / h - base[k]
                        gap = T.min(frac[k], 1 - frac[k])
                        if gap < distance:
                            axis = k
                            distance = gap
                        valid = valid & (base[k] >= 0) & (base[k] + 1 < nn)
                    if not valid:
                        T.atomic_or(Status[0], 32)
                    for corner in T.unroll(4):
                        node = T.alloc_var("int32", init=0)
                        weight = T.alloc_var("float32", init=1)
                        tangent = T.alloc_var("int32", init=0)
                        for k in T.unroll(3):
                            bit = T.alloc_var("int32", init=0)
                            if k == axis:
                                bit = T.int32(frac[k] > 0.5)
                            else:
                                bit = T.if_then_else(
                                    tangent == 0, corner // 2, corner % 2
                                )
                                weight *= T.if_then_else(bit == 0, 1 - frac[k], frac[k])
                                tangent += 1
                            node = node * nn + base[k] + bit
                        Ids[sample, corner] = T.if_then_else(valid, node, 0)
                        Weights[sample, corner] = T.if_then_else(valid, weight, 0.0)

    return main


def embedding_apply_program(transpose=False):
    count = T.dynamic("count")
    nodes = T.dynamic("nodes")

    @T.prim_func
    def main(
        Ids: T.Tensor((count, 4), "int32"),
        Weights: T.Tensor((count, 4), "float32"),
        Grid: T.Tensor((nodes, 3), "float32"),
        Surface: T.Tensor((count, 3), "float32"),
    ):
        with T.Kernel(T.ceildiv(count, 128), threads=128) as block:
            for lane in T.Parallel(128):
                s = block * 128 + lane
                if s < count:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0.0)
                        for slot in T.serial(4):
                            if transpose:
                                T.atomic_add(
                                    Grid[Ids[s, slot], k],
                                    Weights[s, slot] * Surface[s, k],
                                )
                            else:
                                value += Weights[s, slot] * Grid[Ids[s, slot], k]
                        if not transpose:
                            Surface[s, k] = value

    return main


@T.macro
def constitutive_psd(F, mu, lam, volume, cache, cell):
    from vertex_lab.model.mpm_kernels import eig3

    U = T.alloc_local((3, 3), "float32")
    V = T.alloc_local((3, 3), "float32")
    singular = T.alloc_local((3,), "float32")
    diagonal = T.alloc_local((3, 3), "float32")
    basis = T.alloc_local((3, 3), "float32")
    projected = T.alloc_local((3, 3), "float32")
    for i in T.unroll(3):
        for j in T.unroll(3):
            U[i, j], V[i, j] = F[i, j], T.float32(i == j)
    for sweep in T.serial(8):
        for p in T.unroll(2):
            for q in T.unroll(p + 1, 3):
                alpha = T.alloc_var("float32", init=0)
                beta = T.alloc_var("float32", init=0)
                gamma = T.alloc_var("float32", init=0)
                for k in T.unroll(3):
                    alpha += U[k, p] * U[k, p]
                    beta += U[k, q] * U[k, q]
                    gamma += U[k, p] * U[k, q]
                if T.abs(gamma) > 1e-7 * T.sqrt(alpha * beta):
                    theta = (beta - alpha) / (2 * gamma)
                    tangent = T.copysign(
                        1 / (T.abs(theta) + T.sqrt(1 + theta * theta)), theta
                    )
                    cosine = 1 / T.sqrt(1 + tangent * tangent)
                    sine = tangent * cosine
                    for k in T.unroll(3):
                        up, uq, vp, vq = U[k, p], U[k, q], V[k, p], V[k, q]
                        U[k, p], U[k, q] = (
                            cosine * up - sine * uq,
                            sine * up + cosine * uq,
                        )
                        V[k, p], V[k, q] = (
                            cosine * vp - sine * vq,
                            sine * vp + cosine * vq,
                        )
    for i in T.unroll(3):
        singular[i] = T.sqrt(U[0, i] * U[0, i] + U[1, i] * U[1, i] + U[2, i] * U[2, i])
        for k in T.unroll(3):
            U[k, i] /= singular[i]
    coefficient = mu - lam * T.log(T.max(determinant(F), 1e-20))
    for i in T.unroll(3):
        for j in T.unroll(3):
            diagonal[i, j] = mu * T.float32(i == j) + (
                lam + coefficient * T.float32(i == j)
            ) / (singular[i] * singular[j])
    eig3(diagonal, basis)
    for i in T.unroll(3):
        for j in T.unroll(3):
            projected[i, j] = 0
            for k in T.unroll(3):
                projected[i, j] += (
                    basis[i, k] * T.max(diagonal[k, k], 0.0) * basis[j, k]
                )
    for row in T.serial(9):
        for column in T.serial(9):
            value = T.alloc_var("float32", init=0)
            for i in T.unroll(3):
                for j in T.unroll(3):
                    value += (
                        U[row // 3, i]
                        * V[row % 3, i]
                        * projected[i, j]
                        * U[column // 3, j]
                        * V[column % 3, j]
                    )
            for i in T.unroll(2):
                for j in T.unroll(i + 1, 3):
                    left = U[row // 3, i] * V[row % 3, j]
                    reverse_left = U[row // 3, j] * V[row % 3, i]
                    right = U[column // 3, i] * V[column % 3, j]
                    reverse_right = U[column // 3, j] * V[column % 3, i]
                    coupling = coefficient / (singular[i] * singular[j])
                    value += (
                        0.5
                        * T.max(mu + coupling, 0.0)
                        * (left + reverse_left)
                        * (right + reverse_right)
                    )
                    value += (
                        0.5
                        * T.max(mu - coupling, 0.0)
                        * (left - reverse_left)
                        * (right - reverse_right)
                    )
            cache[cell, 9 + 9 * row + column] = volume * value


@variants(())
def hex_tangent_program():
    geometry_n = T.dynamic("geometry_n")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        Q: T.Tensor((geometry_n, 3), "float32"),
        S: T.Tensor((cells, 9), "float32"),
        C: T.Tensor((cells, 23), "float32"),
        Cache: T.Tensor((cells, 90), "float32"),
        Status: T.Tensor((1,), "int32"),
        nn: T.int32,
        h: T.float32,
        Material: T.Tensor((4,), "float32"),
    ):
        nc = nn - 1
        with T.Kernel(T.ceildiv(cells, 64), threads=64) as block:
            mu, lam = Material[0], Material[1]
            for lane in T.Parallel(64):
                c = block * 64 + lane
                if c < cells:
                    if C[c, 1] > 0:
                        L = T.alloc_local((3, 3), "float32")
                        F = T.alloc_local((3, 3), "float32")
                        A = T.alloc_local((3, 3), "float32")
                        cx, cy, cz = c // (nc * nc), c // nc % nc, c % nc
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                L[i, j] = 0
                        for corner in T.serial(8):
                            bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                            node = ((cx + bx) * nn + cy + by) * nn + cz + bz
                            for i in T.unroll(3):
                                L[i, 0] += Q[node, i] * (2 * bx - 1) / (4 * h)
                                L[i, 1] += Q[node, i] * (2 * by - 1) / (4 * h)
                                L[i, 2] += Q[node, i] * (2 * bz - 1) / (4 * h)
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                F[i, j] = 0
                                for k in T.unroll(3):
                                    F[i, j] += L[i, k] * S[c, 3 * k + j]
                        J = determinant(F)
                        if not (J > 0 and J < 1e10):
                            T.atomic_or(Status[0], 64)
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                A[i, j] = (
                                    F[(i + 1) % 3, (j + 1) % 3]
                                    * F[(i + 2) % 3, (j + 2) % 3]
                                    - F[(i + 1) % 3, (j + 2) % 3]
                                    * F[(i + 2) % 3, (j + 1) % 3]
                                ) / T.max(J, 1e-20)
                                Cache[c, 3 * i + j] = C[c, 1] * (
                                    mu * F[i, j]
                                    + (lam * T.log(T.max(J, 1e-20)) - mu) * A[i, j]
                                )
                        constitutive_psd(F, mu, lam, C[c, 1], Cache, c)
                    else:
                        for k in T.serial(90):
                            Cache[c, k] = 0

    return main


@variants(())
def hex_step_bound_program():
    geometry_n = T.dynamic("geometry_n")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        Q: T.Tensor((geometry_n, 3), "float32"),
        D: T.Tensor((geometry_n, 3), "float32"),
        C: T.Tensor((cells, 23), "float32"),
        Alpha: T.Tensor((1,), "float32"),
        nn: T.int32,
        h: T.float32,
    ):
        nc = nn - 1
        with T.Kernel(T.ceildiv(cells, 128), threads=128) as block:
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < cells and C[c, 1] > 0:
                    L = T.alloc_local((3, 3), "float32")
                    Delta = T.alloc_local((3, 3), "float32")
                    cx, cy, cz = c // (nc * nc), c // nc % nc, c % nc
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            L[i, j], Delta[i, j] = 0, 0
                    for corner in T.serial(8):
                        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                        node = ((cx + bx) * nn + cy + by) * nn + cz + bz
                        for j in T.unroll(3):
                            sign = (
                                (2 * bx - 1)
                                if j == 0
                                else ((2 * by - 1) if j == 1 else (2 * bz - 1))
                            )
                            for i in T.unroll(3):
                                L[i, j] += Q[node, i] * sign / (4 * h)
                                Delta[i, j] += D[node, i] * sign / (4 * h)
                    det = determinant(L)
                    norm2 = T.alloc_var("float32", init=0)
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            value = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                inv = (
                                    L[(k + 1) % 3, (i + 1) % 3]
                                    * L[(k + 2) % 3, (i + 2) % 3]
                                    - L[(k + 1) % 3, (i + 2) % 3]
                                    * L[(k + 2) % 3, (i + 1) % 3]
                                ) / T.max(det, 1e-20)
                                value += inv * Delta[k, j]
                            norm2 += value * value
                    bound = T.min(1.0, 0.9 / T.max(T.sqrt(norm2), 1e-20))
                    T.atomic_min(Alpha[0], bound)

    return main


@variants(())
def scale_step_program():
    geometry_n = T.dynamic("geometry_n")
    solver_n = T.dynamic("solver_n")

    @T.prim_func
    def main(
        D: T.Tensor((geometry_n, 3), "float32"),
        SolverD: T.Tensor((solver_n, 3, 1), "float32"),
        Alpha: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(T.max(geometry_n, solver_n), 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                v = block * 128 + lane
                for k in T.unroll(3):
                    if v < geometry_n:
                        D[v, k] *= Alpha[0]
                    if v < solver_n:
                        SolverD[v, k, 0] *= Alpha[0]

    return main
