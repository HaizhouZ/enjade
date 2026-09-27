# ruff: noqa: E741
"""Tet prior preparation used by the baseline material tables."""

import tilelang.language.common as T
from .fields import Field
from .tile_math import determinant


@T.macro
def prepare_tet(e, I, F):
    p = T.alloc_local((3, 3), "float32")
    ep = T.alloc_local((3, 3), "float32")
    fp = T.alloc_local((3, 3), "float32")
    for i in T.unroll(3):
        for k in T.unroll(3):
            p[i, k] = F[I[Field.tet_poses] + 9 * e + 3 * i + k]
            ep[i, k] = (
                F[I[Field.old_q] + 3 * I[I[Field.tet_indices] + 4 * e + i + 1] + k]
                - F[I[Field.old_q] + 3 * I[I[Field.tet_indices] + 4 * e] + k]
            )
    F[I[Field.prior_tet_state] + 19 * e] = 1.0 / (determinant(p) * 6.0)
    for order in T.unroll(4):
        for k in T.unroll(3):
            F[I[Field.prior_tet_state] + 19 * e + 1 + 3 * order + k] = (
                -(p[0, k] + p[1, k] + p[2, k]) if order == 0 else p[order - 1, k]
            )
    for i in T.unroll(3):
        for k in T.unroll(3):
            fp[i, k] = ep[0, k] * p[0, i] + ep[1, k] * p[1, i] + ep[2, k] * p[2, i]
    for i in T.unroll(3):
        for j in T.unroll(3):
            if j >= i:
                metric_index = i * 3 - i * (i - 1) // 2 + j - i
                F[I[Field.prior_tet_state] + 19 * e + 13 + metric_index] = (
                    fp[i, 0] * fp[j, 0] + fp[i, 1] * fp[j, 1] + fp[i, 2] * fp[j, 2]
                )
