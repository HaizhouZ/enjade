"""Experimental adapters for library membrane tangents; copied only into isolated sources.

Column-major 3x2 F. Position-space projection uses orthonormal translation-free
vertex coordinates, exactly equivalent to projecting the full 9x9 matrix.
"""

import tilelang.language.common as T

POSITION_SPACE = False


@T.macro
def spectral_weights(corner, p, weights):
    if POSITION_SPACE:
        weights[0] = (
            T.float32(corner == 1) - T.float32(corner == 0)
        ) * 0.7071067811865475
        weights[1] = (
            2 * T.float32(corner == 2) - T.float32(corner != 2)
        ) * 0.4082482904638631
    else:
        for a in T.unroll(2):
            weights[a] = p[a] * (T.float32(corner == 1) - T.float32(corner == 0)) + p[
                2 + a
            ] * (T.float32(corner == 2) - T.float32(corner == 0))


@T.macro
def spectral_matrix(geometry, p, mu, ln, s, projected):
    h = T.alloc_local((6, 6), "float32")
    dw = T.alloc_local((6, 3), "float32")
    J = T.alloc_var("float32", init=geometry[7, 0])
    for a in T.unroll(2):
        for i in T.unroll(3):
            for k in T.unroll(3):
                if a == 0:
                    dw[3 * a + i, k] = (
                        T.float32(i == (k + 1) % 3) * geometry[1, (k + 2) % 3]
                        - T.float32(i == (k + 2) % 3) * geometry[1, (k + 1) % 3]
                    )
                else:
                    dw[3 * a + i, k] = geometry[0, (k + 1) % 3] * T.float32(
                        i == (k + 2) % 3
                    ) - geometry[0, (k + 2) % 3] * T.float32(i == (k + 1) % 3)
    for a in T.unroll(2):
        for i in T.unroll(3):
            for b in T.unroll(2):
                for j in T.unroll(3):
                    area_h = T.alloc_var(
                        "float32", init=-geometry[3 + a, i] * geometry[3 + b, j]
                    )
                    for k in T.unroll(3):
                        area_h += dw[3 * a + i, k] * dw[3 * b + j, k]
                    area_h /= J
                    if a != b:
                        for k in T.unroll(3):
                            if a == 0:
                                area_h += geometry[2, k] * (
                                    T.float32(i == (k + 1) % 3 and j == (k + 2) % 3)
                                    - T.float32(i == (k + 2) % 3 and j == (k + 1) % 3)
                                )
                            else:
                                area_h += geometry[2, k] * (
                                    T.float32(j == (k + 1) % 3 and i == (k + 2) % 3)
                                    - T.float32(j == (k + 2) % 3 and i == (k + 1) % 3)
                                )
                    h[3 * a + i, 3 * b + j] = T.float32(a == b and i == j) * mu
                    if J > 1.0001e-10:
                        h[3 * a + i, 3 * b + j] += (
                            ln * geometry[3 + a, i] * geometry[3 + b, j] + s * area_h
                        )
    T.evaluate(
        T.call_extern(
            "int32",
            "vertex_library_psd",
            h.access_ptr("r"),
            p.access_ptr("r"),
            projected.access_ptr("w"),
        )
    )
