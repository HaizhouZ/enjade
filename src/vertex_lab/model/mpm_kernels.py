# ruff: noqa: E741
"""Explicit pressure-dependent sand relaxation of the elastic particle history."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.math import determinant
from vertex_lab.common.math import inverse3


def relax_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        F: T.Tensor((n, 9), "float32"),
        Jp: T.Tensor((n,), "float32"),
        Status: T.Tensor((1,), "int32"),
        mu: T.float32,
        lam: T.float32,
        alpha: T.float32,
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < n:
                    f = T.alloc_local((3, 3), "float32")
                    B = T.alloc_local((3, 3), "float32")
                    U = T.alloc_local((3, 3), "float32")
                    e = T.alloc_local((3,), "float32")
                    tau = T.alloc_local((3,), "float32")
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            f[i, j] = F[p, 3 * i + j]
                    J = determinant(f)
                    if J > 0 and J < 1e10:
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                B[i, j] = 0
                                for k in T.unroll(3):
                                    B[i, j] += f[i, k] * f[j, k]
                        eig3(B, U)
                        mean = T.log(J) / 3
                        for i in T.unroll(3):
                            e[i] = 0.5 * T.log(T.max(B[i, i], 1e-20))
                        lo = T.alloc_var("float32", init=0)
                        hi = T.alloc_var("float32", init=1)
                        a = T.alloc_var("float32", init=0)
                        if mean < 0:
                            for it in T.serial(25):
                                a = T.if_then_else(it == 0, 1.0, 0.5 * (lo + hi))
                                for i in T.unroll(3):
                                    tau[i] = (
                                        mu * (T.exp(2 * (mean + a * (e[i] - mean))) - 1)
                                        + lam * 3 * mean
                                    )
                                tm = (tau[0] + tau[1] + tau[2]) / 3
                                norm = T.sqrt(
                                    (tau[0] - tm) * (tau[0] - tm)
                                    + (tau[1] - tm) * (tau[1] - tm)
                                    + (tau[2] - tm) * (tau[2] - tm)
                                )
                                if norm + alpha * 3 * tm <= 0:
                                    lo = a
                                else:
                                    hi = a
                            a = lo
                        else:
                            a = 0
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                value = T.alloc_var("float32", init=0)
                                for k in T.unroll(3):
                                    scale = T.exp(
                                        T.if_then_else(
                                            mean < 0, mean + a * (e[k] - mean), 0.0
                                        )
                                        - e[k]
                                    )
                                    for row in T.unroll(3):
                                        value += U[i, k] * scale * U[row, k] * f[row, j]
                                F[p, 3 * i + j] = value
                        if mean >= 0:
                            Jp[p] *= J
                    else:
                        T.atomic_or(Status[0], 4)

    return main


@T.macro
def eig3(A, U):
    for i in T.unroll(3):
        for j in T.unroll(3):
            U[i, j] = T.float32(i == j)
    for sweep in T.serial(8):
        for pair in T.unroll(3):
            p = 0 if pair < 2 else 1
            q = 1 if pair == 0 else 2
            if T.abs(A[p, q]) > 1e-7 * (1 + T.abs(A[p, p]) + T.abs(A[q, q])):
                theta = (A[q, q] - A[p, p]) / (2 * A[p, q])
                t = T.copysign(1.0 / (T.abs(theta) + T.sqrt(1 + theta * theta)), theta)
                c = 1 / T.sqrt(1 + t * t)
                s = t * c
                apq = A[p, q]
                A[p, p] -= t * apq
                A[q, q] += t * apq
                A[p, q] = 0
                A[q, p] = 0
                for k in T.unroll(3):
                    if k != p and k != q:
                        ap = A[k, p]
                        aq = A[k, q]
                        A[k, p] = c * ap - s * aq
                        A[p, k] = A[k, p]
                        A[k, q] = s * ap + c * aq
                        A[q, k] = A[k, q]
                    up = U[k, p]
                    uq = U[k, q]
                    U[k, p] = c * up - s * uq
                    U[k, q] = s * up + c * uq


@T.macro
def cell_geometry(cell, S, V, h, dt, nc, nn, F):
    cx = cell // (nc * nc)
    cy = cell // nc % nc
    cz = cell % nc
    L = T.alloc_local((3, 3), "float32")
    for i in T.unroll(3):
        for j in T.unroll(3):
            L[i, j] = T.float32(i == j)
    for corner in T.unroll(8):
        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
        node = ((cx + bx) * nn + cy + by) * nn + cz + bz
        for i in T.unroll(3):
            L[i, 0] += dt * V[node, i] * (2 * bx - 1) / (4 * h)
            L[i, 1] += dt * V[node, i] * (2 * by - 1) / (4 * h)
            L[i, 2] += dt * V[node, i] * (2 * bz - 1) / (4 * h)
    for i in T.unroll(3):
        for j in T.unroll(3):
            F[i, j] = 0
            for k in T.unroll(3):
                F[i, j] += L[i, k] * S[cell, 3 * k + j]


@variants(())
def unload_program():
    n = T.dynamic("n")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        X: T.Tensor((n, 3), "float32"),
        V: T.Tensor((n, 3), "float32"),
        F: T.Tensor((n, 9), "float32"),
        G: T.Tensor((n, 9), "float32"),
        M: T.Tensor((n,), "float32"),
        Vol: T.Tensor((n,), "float32"),
        C: T.Tensor((cells, 23), "float32"),
        Status: T.Tensor((1,), "int32"),
        nc: T.int32,
        h: T.float32,
        mu: T.float32,
        lam: T.float32,
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < n:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    f = T.alloc_local((3, 3), "float32")
                    tau = T.alloc_local((3, 3), "float32")
                    for k in T.unroll(3):
                        base[k] = T.Cast("int32", T.floor(X[p, k] / h - 0.5))
                        frac[k] = X[p, k] / h - 0.5 - base[k]
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            f[i, j] = F[p, 3 * i + j]
                    J = determinant(f)
                    valid = T.alloc_var("bool", init=(J > 0) & (J < 1e10))
                    for k in T.unroll(3):
                        valid = valid & (base[k] >= 0) & (base[k] + 1 < nc)
                    if valid:
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                tau[i, j] = T.if_then_else(
                                    i == j, lam * T.log(J) - mu, 0.0
                                )
                                for k in T.unroll(3):
                                    tau[i, j] += mu * f[i, k] * f[j, k]
                        for corner in T.unroll(8):
                            bits = T.alloc_local((3,), "int32")
                            bits[0], bits[1], bits[2] = (
                                corner // 4,
                                corner // 2 % 2,
                                corner % 2,
                            )
                            w = T.alloc_var("float32", init=1.0)
                            d = T.alloc_local((3,), "float32")
                            for k in T.unroll(3):
                                w *= T.if_then_else(bits[k] == 0, 1 - frac[k], frac[k])
                                d[k] = (base[k] + bits[k] + 0.5) * h - X[p, k]
                            c = (
                                ((base[0] + bits[0]) * nc + base[1] + bits[1]) * nc
                                + base[2]
                                + bits[2]
                            )
                            T.atomic_add(C[c, 0], w * M[p])
                            T.atomic_add(C[c, 1], w * Vol[p])
                            for i in T.unroll(3):
                                velocity = T.alloc_var("float32", init=V[p, i])
                                for j in T.unroll(3):
                                    velocity += G[p, 3 * i + j] * d[j]
                                    T.atomic_add(
                                        C[c, 5 + 3 * i + j], w * M[p] * G[p, 3 * i + j]
                                    )
                                    T.atomic_add(
                                        C[c, 14 + 3 * i + j], w * Vol[p] * tau[i, j]
                                    )
                                T.atomic_add(C[c, 2 + i], w * M[p] * velocity)
                    else:
                        T.atomic_or(Status[0], 1)

    return main


@variants(())
def centers_program():
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        C: T.Tensor((cells, 23), "float32"),
        S: T.Tensor((cells, 9), "float32"),
        Status: T.Tensor((1,), "int32"),
        mu: T.float32,
        lam: T.float32,
    ):
        with T.Kernel(T.ceildiv(cells, 128), threads=128) as block:
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < cells:
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            S[c, 3 * i + j] = T.float32(i == j)
                    if C[c, 0] > 0:
                        for k in T.unroll(12):
                            C[c, 2 + k] /= C[c, 0]
                        if mu == 0:
                            mean_stress = (C[c, 14] + C[c, 18] + C[c, 22]) / (
                                3 * C[c, 1]
                            )
                            stretch = T.exp(mean_stress / (3 * lam))
                            for k in T.unroll(3):
                                S[c, 4 * k] = stretch
                        else:
                            A = T.alloc_local((3, 3), "float32")
                            U = T.alloc_local((3, 3), "float32")
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    A[i, j] = C[c, 14 + 3 * i + j] / C[c, 1]
                            eig3(A, U)
                            high = T.alloc_var(
                                "float32",
                                init=T.min(A[0, 0], T.min(A[1, 1], A[2, 2])) + mu,
                            )
                            low = T.alloc_var(
                                "float32",
                                init=-T.max(
                                    T.abs(A[0, 0]),
                                    T.max(T.abs(A[1, 1]), T.abs(A[2, 2])),
                                )
                                - mu
                                - lam,
                            )
                            z = T.alloc_var("float32", init=0.0)
                            for iteration in T.serial(40):
                                z = (low + high) * 0.5
                                value = T.alloc_var("float32", init=-2 * z / lam)
                                for k in T.unroll(3):
                                    value += T.log(
                                        T.max((A[k, k] + mu - z) / mu, 1e-30)
                                    )
                                if value > 0:
                                    low = z
                                else:
                                    high = z
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    value = T.alloc_var("float32", init=0.0)
                                    for k in T.unroll(3):
                                        value += (
                                            U[i, k]
                                            * T.sqrt(
                                                T.max((A[k, k] + mu - z) / mu, 1e-30)
                                            )
                                            * U[j, k]
                                        )
                                    S[c, 3 * i + j] = value

    return main


@variants(())
def nodes_program():
    nodes = T.dynamic("nodes")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        C: T.Tensor((cells, 23), "float32"),
        M: T.Tensor((nodes,), "float32"),
        Target: T.Tensor((nodes, 3), "float32"),
        V: T.Tensor((nodes, 3), "float32"),
        nn: T.int32,
        h: T.float32,
        dt: T.float32,
        gravity0: T.float32,
        gravity1: T.float32,
        gravity2: T.float32,
        boundary: T.int32,
    ):
        nc = nn - 1
        with T.Kernel(T.ceildiv(nodes, 128), threads=128) as block:
            for lane in T.Parallel(128):
                node = block * 128 + lane
                if node < nodes:
                    x, y, z = node // (nn * nn), node // nn % nn, node % nn
                    mass = T.alloc_var("float32", init=0.0)
                    momentum = T.alloc_local((3,), "float32")
                    for i in T.unroll(3):
                        momentum[i] = 0
                    for corner in T.unroll(8):
                        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                        cx, cy, cz = x - bx, y - by, z - bz
                        if (
                            cx >= 0
                            and cy >= 0
                            and cz >= 0
                            and cx < nc
                            and cy < nc
                            and cz < nc
                        ):
                            c = (cx * nc + cy) * nc + cz
                            mass += C[c, 0] / 8
                            for i in T.unroll(3):
                                speed = C[c, 2 + i] + h * (
                                    C[c, 5 + 3 * i] * (bx - 0.5)
                                    + C[c, 6 + 3 * i] * (by - 0.5)
                                    + C[c, 7 + 3 * i] * (bz - 0.5)
                                )
                                momentum[i] += C[c, 0] * speed / 8
                    M[node] = mass
                    fixed = (
                        x < boundary
                        or y < boundary
                        or z < boundary
                        or x >= nn - boundary
                        or y >= nn - boundary
                        or z >= nn - boundary
                    )
                    for i in T.unroll(3):
                        speed = T.if_then_else(
                            mass > 0,
                            momentum[i] / T.max(mass, 1e-30)
                            + dt
                            * T.if_then_else(
                                i == 0,
                                gravity0,
                                T.if_then_else(i == 1, gravity1, gravity2),
                            ),
                            0.0,
                        )
                        Target[node, i] = speed
                        V[node, i] = T.if_then_else(fixed, 0.0, speed)

    return main


@variants(())
def integrate_program():
    nodes = T.dynamic("nodes")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        C: T.Tensor((cells, 23), "float32"),
        S: T.Tensor((cells, 9), "float32"),
        M: T.Tensor((nodes,), "float32"),
        Target: T.Tensor((nodes, 3), "float32"),
        V: T.Tensor((nodes, 3), "float32"),
        Status: T.Tensor((1,), "int32"),
        color: T.int32,
        nn: T.int32,
        h: T.float32,
        dt: T.float32,
        mu: T.float32,
        lam: T.float32,
        boundary: T.int32,
    ):
        nc = nn - 1
        half = (nn + 1) // 2
        with T.Kernel(T.ceildiv(half * half * half, 64), threads=64) as block:
            for lane in T.Parallel(64):
                task = block * 64 + lane
                x = 2 * (task // (half * half)) + color // 4
                y = 2 * (task // half % half) + color // 2 % 2
                z = 2 * (task % half) + color % 2
                if (
                    x >= boundary
                    and y >= boundary
                    and z >= boundary
                    and x < nn - boundary
                    and y < nn - boundary
                    and z < nn - boundary
                ):
                    node = (x * nn + y) * nn + z
                    if M[node] > 0:
                        grad = T.alloc_local((3,), "float32")
                        H = T.alloc_local((3, 3), "float32")
                        inv = T.alloc_local((3, 3), "float32")
                        cache = T.alloc_local((8, 9), "float32")
                        for i in T.unroll(3):
                            grad[i] = M[node] * (V[node, i] - Target[node, i])
                            for j in T.unroll(3):
                                H[i, j] = T.if_then_else(i == j, M[node], 0.0)
                        for corner in T.serial(8):
                            bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                            c = ((x - bx) * nc + y - by) * nc + z - bz
                            volume = C[c, 1]
                            for k in T.unroll(9):
                                cache[corner, k] = 0
                            if volume > 0:
                                F = T.alloc_local((3, 3), "float32")
                                cell_geometry(c, S, V, h, dt, nc, nn, F)
                                J = determinant(F)
                                if not (J > 0 and J < 1e10):
                                    T.atomic_or(Status[0], 8)
                                logJ = T.log(T.max(J, 1e-20))
                                b = T.alloc_local((3,), "float32")
                                a = T.alloc_local((3,), "float32")
                                fg = T.alloc_local((3,), "float32")
                                for i in T.unroll(3):
                                    b[i] = (
                                        (2 * bx - 1) * S[c, i]
                                        + (2 * by - 1) * S[c, 3 + i]
                                        + (2 * bz - 1) * S[c, 6 + i]
                                    ) / (4 * h)
                                # F^-T b via cofactors; no inverted-cell repair.
                                for i in T.unroll(3):
                                    a[i] = 0
                                    fg[i] = 0
                                    for j in T.unroll(3):
                                        a[i] += (
                                            (
                                                F[(i + 1) % 3, (j + 1) % 3]
                                                * F[(i + 2) % 3, (j + 2) % 3]
                                                - F[(i + 1) % 3, (j + 2) % 3]
                                                * F[(i + 2) % 3, (j + 1) % 3]
                                            )
                                            * b[j]
                                            / T.max(J, 1e-20)
                                        )
                                        fg[i] += F[i, j] * b[j]
                                b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2]
                                coeff = T.max(mu + lam * (1 - logJ), 0.0)
                                for i in T.unroll(3):
                                    grad[i] += (
                                        dt
                                        * volume
                                        * (mu * fg[i] + (lam * logJ - mu) * a[i])
                                    )
                                    for j in T.unroll(3):
                                        H[i, j] += (
                                            dt
                                            * dt
                                            * volume
                                            * (
                                                coeff * a[i] * a[j]
                                                + T.if_then_else(i == j, mu * b2, 0.0)
                                            )
                                        )
                                    cache[corner, i] = a[i]
                                    cache[corner, 3 + i] = fg[i]
                                cache[corner, 6], cache[corner, 7], cache[corner, 8] = (
                                    b2,
                                    logJ,
                                    volume,
                                )
                        inverse3(H, inv)
                        delta = T.alloc_local((3,), "float32")
                        for i in T.unroll(3):
                            delta[i] = 0
                            for j in T.unroll(3):
                                delta[i] -= inv[i, j] * grad[j]
                        alpha = T.alloc_var("float32", init=1.0)
                        for corner in T.unroll(8):
                            d = dt * (
                                delta[0] * cache[corner, 0]
                                + delta[1] * cache[corner, 1]
                                + delta[2] * cache[corner, 2]
                            )
                            if d < 0:
                                alpha = T.min(alpha, -0.9 / d)
                        accepted = T.alloc_var("int32", init=0)
                        for backtrack in T.serial(12):
                            if accepted == 0:
                                change = T.alloc_var("float32", init=0.0)
                                norm = T.alloc_var("float32", init=0.0)
                                for i in T.unroll(3):
                                    step = alpha * delta[i]
                                    norm += step * step
                                    change += M[node] * (
                                        (V[node, i] - Target[node, i]) * step
                                        + 0.5 * step * step
                                    )
                                for corner in T.unroll(8):
                                    ratio = (
                                        dt
                                        * alpha
                                        * (
                                            delta[0] * cache[corner, 0]
                                            + delta[1] * cache[corner, 1]
                                            + delta[2] * cache[corner, 2]
                                        )
                                    )
                                    l = T.log(1 + ratio)
                                    linear = alpha * (
                                        delta[0] * cache[corner, 3]
                                        + delta[1] * cache[corner, 4]
                                        + delta[2] * cache[corner, 5]
                                    )
                                    change += cache[corner, 8] * (
                                        mu * dt * linear
                                        + 0.5 * mu * dt * dt * norm * cache[corner, 6]
                                        + (lam * cache[corner, 7] - mu) * l
                                        + 0.5 * lam * l * l
                                    )
                                if change <= 0:
                                    accepted = 1
                                else:
                                    alpha *= 0.5
                        if accepted != 0:
                            for i in T.unroll(3):
                                V[node, i] += alpha * delta[i]

    return main


@variants(())
def load_centers_program():
    nodes = T.dynamic("nodes")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        V: T.Tensor((nodes, 3), "float32"),
        CV: T.Tensor((cells, 12), "float32"),
        nn: T.int32,
        h: T.float32,
    ):
        nc = nn - 1
        with T.Kernel(T.ceildiv(cells, 128), threads=128) as block:
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < cells:
                    x, y, z = c // (nc * nc), c // nc % nc, c % nc
                    for k in T.unroll(12):
                        CV[c, k] = 0
                    for corner in T.unroll(8):
                        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                        node = ((x + bx) * nn + y + by) * nn + z + bz
                        for i in T.unroll(3):
                            CV[c, i] += V[node, i] / 8
                            CV[c, 3 + 3 * i] += V[node, i] * (2 * bx - 1) / (4 * h)
                            CV[c, 4 + 3 * i] += V[node, i] * (2 * by - 1) / (4 * h)
                            CV[c, 5 + 3 * i] += V[node, i] * (2 * bz - 1) / (4 * h)

    return main


@variants((False,))
def load_program(volume_only=False):
    n = T.dynamic("n")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        X: T.Tensor((n, 3), "float32"),
        V: T.Tensor((n, 3), "float32"),
        F: T.Tensor((n, 9), "float32"),
        G: T.Tensor((n, 9), "float32"),
        CV: T.Tensor((cells, 12), "float32"),
        Status: T.Tensor((1,), "int32"),
        nc: T.int32,
        h: T.float32,
        dt: T.float32,
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < n:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    valid = T.alloc_var("int32", init=1)
                    for k in T.unroll(3):
                        base[k] = T.Cast("int32", T.floor(X[p, k] / h - 0.5))
                        frac[k] = X[p, k] / h - 0.5 - base[k]
                        if base[k] < 0 or base[k] + 1 >= nc:
                            valid = 0
                    if valid != 0:
                        values = T.alloc_local((12,), "float32")
                        newF = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(12):
                            values[k] = 0
                        for corner in T.unroll(8):
                            bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                            c = ((base[0] + bx) * nc + base[1] + by) * nc + base[2] + bz
                            w = (
                                T.if_then_else(bx == 0, 1 - frac[0], frac[0])
                                * T.if_then_else(by == 0, 1 - frac[1], frac[1])
                                * T.if_then_else(bz == 0, 1 - frac[2], frac[2])
                            )
                            for k in T.unroll(12):
                                values[k] += w * CV[c, k]
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                newF[i, j] = F[p, 3 * i + j]
                                for k in T.unroll(3):
                                    newF[i, j] += (
                                        dt * values[3 + 3 * i + k] * F[p, 3 * k + j]
                                    )
                        J = determinant(newF)
                        if J > 0 and J < 1e10:
                            for i in T.unroll(3):
                                V[p, i] = values[i]
                                X[p, i] += dt * values[i]
                                if X[p, i] < 0.5 * h or X[p, i] >= (nc - 0.5) * h:
                                    T.atomic_or(Status[0], 2)
                                for j in T.unroll(3):
                                    if volume_only:
                                        F[p, 3 * i + j] = T.if_then_else(
                                            i == j, T.pow(J, 1.0 / 3.0), 0.0
                                        )
                                    else:
                                        F[p, 3 * i + j] = newF[i, j]
                                    G[p, 3 * i + j] = values[3 + 3 * i + j]
                        else:
                            T.atomic_or(Status[0], 4)
                    else:
                        T.atomic_or(Status[0], 1)

    return main
