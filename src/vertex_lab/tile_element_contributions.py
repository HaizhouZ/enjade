# ruff: noqa: E741
"""Final symmetric element contributions; no global factor intermediates."""

import tilelang.language.common as T


@T.macro
def write_contributions(value, E, world, e, kind, diagonal_only=False):
    degree = 3 if kind == 0 else 4
    dim = 2 if kind == 0 else 3
    ns = degree * dim
    factor_stride = (28, 14, 43)[kind]
    force_begin = factor_stride if diagonal_only else (45 if kind == 0 else 78)
    for i in T.unroll(degree):
        for k in T.unroll(3):
            force = T.alloc_var("float32", init=0.0)
            if kind == 1:
                force = value[12] * value[3 * i + k]
            else:
                for a in T.unroll(dim):
                    force += value[dim * i + a] * value[ns + 3 * a + k]
            E[world, force_begin + 3 * i + k, e] = force
        for j in T.unroll(i if diagonal_only else 0, i + 1):
            base = (
                factor_stride + 3 * degree + 6 * i
                if diagonal_only
                else (i * (i + 1) // 2 + j) * 9 - 3 * i
            )
            gi = T.alloc_local((3,), "float32")
            gj = T.alloc_local((3,), "float32")
            diag = T.alloc_var("float32", init=0.0)
            if kind != 1:
                for a in T.unroll(dim):
                    diag += (
                        value[ns + dim * 9] * value[dim * i + a] * value[dim * j + a]
                    )
                for k in T.unroll(3):
                    gi[k] = 0.0
                    gj[k] = 0.0
                    for a in T.unroll(dim):
                        gi[k] += value[dim * i + a] * value[ns + dim * 6 + 3 * a + k]
                        gj[k] += value[dim * j + a] * value[ns + dim * 6 + 3 * a + k]
                if kind == 0:
                    for k in T.unroll(3):
                        wi = (
                            value[dim * i] * value[ns + 9 + k]
                            - value[dim * i + 1] * value[ns + 6 + k]
                        )
                        wj = (
                            value[dim * j] * value[ns + 9 + k]
                            - value[dim * j + 1] * value[ns + 6 + k]
                        )
                        diag += value[ns + dim * 9 + 2] * wi * wj
            for row in T.unroll(3):
                for col in T.unroll(row + 1 if i == j else 3):
                    h = T.alloc_var("float32", init=0.0)
                    if kind == 1:
                        h = value[13] * value[3 * i + row] * value[3 * j + col]
                    else:
                        r = value[ns + dim * 9 + 2]
                        h = (
                            T.float32(row == col) * diag
                            + (value[ns + dim * 9 + 1] - r) * gi[row] * gj[col]
                        )
                        if kind == 0:
                            a0 = value[ns + 6 + row]
                            a1 = value[ns + 6 + col]
                            b0 = value[ns + 9 + row]
                            b1 = value[ns + 9 + col]
                            m0, m1 = value[2 * i], value[2 * i + 1]
                            n0, n1 = value[2 * j], value[2 * j + 1]
                            h += r * (
                                -m0 * n0 * b0 * b1
                                - m1 * n1 * a0 * a1
                                + m0 * n1 * (2.0 * a0 * b1 - b0 * a1)
                                + m1 * n0 * (2.0 * b0 * a1 - a0 * b1)
                            )
                        if value[ns + dim * 9 + 3] > 0:
                            for a in T.unroll(dim):
                                for b in T.unroll(a, dim):
                                    u = (
                                        value[dim * i + a]
                                        * value[ns + dim * 3 + 3 * b + row]
                                        + value[dim * i + b]
                                        * value[ns + dim * 3 + 3 * a + row]
                                    )
                                    v = (
                                        value[dim * j + a]
                                        * value[ns + dim * 3 + 3 * b + col]
                                        + value[dim * j + b]
                                        * value[ns + dim * 3 + 3 * a + col]
                                    )
                                    h += (
                                        value[ns + dim * 9 + 3]
                                        * (1.0 if a == b else 2.0)
                                        * u
                                        * v
                                    )
                    offset = row * (row + 1) // 2 + col if i == j else 3 * row + col
                    E[world, base + offset, e] = h
