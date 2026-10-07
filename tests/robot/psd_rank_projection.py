"""Analytic evaluation of the libuipc/IPC full vertex-space PSD rule.

In orthonormal translation-free coordinates, tangent H = H0 + ln*g*g^T.
H0 has two eigenvalues, each repeated twice. The rank-one update changes only
one direction in each eigenspace, so a2x2 projection completes the4x4 tangent.
The remaining normal block is2x2. No change to the target full9x9 projection.
"""

import tilelang.language.common as T

ABSOLUTE = False


@T.macro
def spectral2(a, b, d, result):
    mid = T.alloc_var("float32", init=0.5 * (a + d))
    half = T.alloc_var("float32", init=0.5 * (a - d))
    radius = T.alloc_var("float32", init=T.sqrt(half * half + b * b))
    lo = T.alloc_var(
        "float32", init=T.abs(mid - radius) if ABSOLUTE else T.max(0.0, mid - radius)
    )
    hi = T.alloc_var(
        "float32", init=T.abs(mid + radius) if ABSOLUTE else T.max(0.0, mid + radius)
    )
    slope = T.alloc_var("float32", init=0.5 * (hi - lo) / T.max(radius, 1e-30))
    result[0] = 0.5 * (hi + lo) + slope * half
    result[1] = slope * b
    result[2] = 0.5 * (hi + lo) - slope * half


@T.macro
def rank_matrix(geometry, p, mu, ln, s, projected):
    c = T.alloc_local((2, 2), "float32")
    gram = T.alloc_local((2, 2), "float32")
    for a in T.unroll(2):
        c[a, 0] = (2 * p[a] + p[2 + a]) * 0.7071067811865475
        c[a, 1] = 3 * p[2 + a] * 0.4082482904638631
    for a in T.unroll(2):
        for b in T.unroll(2):
            gram[a, b] = c[0, a] * c[0, b] + c[1, a] * c[1, b]
    if geometry[7, 0] <= 1.0001e-10:
        for a in T.unroll(2):
            for i in T.unroll(3):
                for b in T.unroll(2):
                    for j in T.unroll(3):
                        projected[3 * a + i, 3 * b + j] = (
                            mu * gram[a, b] * T.float32(i == j)
                        )
    else:
        g = T.alloc_local((2, 3), "float32")
        u = T.alloc_local((2, 2, 3), "float32")
        norm = T.alloc_local((2,), "float32")
        delta = T.alloc_local((3,), "float32")
        hn = T.alloc_local((2, 2), "float32")
        pn = T.alloc_local((3,), "float32")
        sd = T.alloc_var("float32", init=s * (c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0]))
        mid = T.alloc_var("float32", init=0.5 * mu * (gram[0, 0] + gram[1, 1]))
        half = T.alloc_var("float32", init=0.5 * mu * (gram[0, 0] - gram[1, 1]))
        radius = T.alloc_var(
            "float32",
            init=T.sqrt(half * half + mu * mu * gram[0, 1] * gram[0, 1] + sd * sd),
        )
        hi = T.alloc_var("float32", init=mid + radius)
        lo = T.alloc_var("float32", init=mid - radius)
        phi = T.alloc_var("float32", init=T.abs(hi) if ABSOLUTE else T.max(0.0, hi))
        plo = T.alloc_var("float32", init=T.abs(lo) if ABSOLUTE else T.max(0.0, lo))
        slope = T.alloc_var("float32", init=0.5 * (phi - plo) / T.max(radius, 1e-30))
        offset = T.alloc_var("float32", init=0.5 * (phi + plo) - slope * mid)
        for a in T.unroll(2):
            for i in T.unroll(3):
                g[a, i] = c[0, a] * geometry[3, i] + c[1, a] * geometry[4, i]
        for a in T.unroll(2):
            for i in T.unroll(3):
                value = T.alloc_var(
                    "float32",
                    init=mu * (gram[a, 0] * g[0, i] + gram[a, 1] * g[1, i])
                    - mid * g[a, i],
                )
                value += (
                    (1 - 2 * a)
                    * sd
                    * (
                        g[1 - a, (i + 1) % 3] * geometry[2, (i + 2) % 3]
                        - g[1 - a, (i + 2) % 3] * geometry[2, (i + 1) % 3]
                    )
                )
                u[0, a, i] = 0.5 * (g[a, i] + value / T.max(radius, 1e-30))
                u[1, a, i] = g[a, i] - u[0, a, i]
        for mode in T.unroll(2):
            norm[mode] = 0
            for a in T.unroll(2):
                for i in T.unroll(3):
                    norm[mode] += u[mode, a, i] * u[mode, a, i]
            norm[mode] = T.sqrt(norm[mode])
            for a in T.unroll(2):
                for i in T.unroll(3):
                    u[mode, a, i] /= T.max(norm[mode], 1e-20)
        spectral2(
            hi + ln * norm[0] * norm[0],
            ln * norm[0] * norm[1],
            lo + ln * norm[1] * norm[1],
            delta,
        )
        delta[0] -= phi
        delta[2] -= plo
        na = T.alloc_var("float32", init=mu + s / geometry[7, 0] * geometry[6, 1])
        nb = T.alloc_var("float32", init=-s / geometry[7, 0] * geometry[6, 2])
        nd = T.alloc_var("float32", init=mu + s / geometry[7, 0] * geometry[6, 0])
        for a in T.unroll(2):
            for b in T.unroll(2):
                hn[a, b] = c[0, a] * (na * c[0, b] + nb * c[1, b]) + c[1, a] * (
                    nb * c[0, b] + nd * c[1, b]
                )
        spectral2(hn[0, 0], hn[0, 1], hn[1, 1], pn)
        for a in T.unroll(2):
            for i in T.unroll(3):
                for b in T.unroll(2):
                    for j in T.unroll(3):
                        nij = T.alloc_var(
                            "float32", init=geometry[2, i] * geometry[2, j]
                        )
                        value = T.alloc_var(
                            "float32",
                            init=(mu * slope * gram[a, b] + offset * T.float32(a == b))
                            * (T.float32(i == j) - nij),
                        )
                        if a != b:
                            value += (
                                slope
                                * sd
                                * (1 - 2 * a)
                                * (
                                    T.float32(j == (i + 1) % 3)
                                    * geometry[2, (i + 2) % 3]
                                    - T.float32(j == (i + 2) % 3)
                                    * geometry[2, (i + 1) % 3]
                                )
                            )
                        value += (
                            delta[0] * u[0, a, i] * u[0, b, j]
                            + delta[2] * u[1, a, i] * u[1, b, j]
                            + delta[1]
                            * (u[0, a, i] * u[1, b, j] + u[1, a, i] * u[0, b, j])
                        )
                        projected[3 * a + i, 3 * b + j] = value + pn[a + b] * nij
