"""GPU-only finite-state, motion, volume and frozen-contact gap diagnostics."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import determinant


@jit
def make_coloring_metrics(n, ni, nf, cap, nz, layout):
    @T.prim_func
    def main(
        AllI: T.Tensor((ni, 8), "int32"),
        AllF: T.Tensor((nf, 8), "float32"),
        AllQ: T.Tensor((n * 3, 8), "float32"),
        AllD: T.Tensor((n * 3, 8), "float32"),
        Stats: T.Tensor((8,), "float32"),
    ):
        with T.Kernel(T.ceildiv(max(n, cap, nz), 16), threads=128) as bx:
            for v, w in T.Parallel(16, 8):
                idx = bx * 16 + v
                if idx < n:
                    squared = T.alloc_var("float32", init=0.0)
                    for k in T.unroll(3):
                        q = T.alloc_var("float32", init=AllQ[3 * idx + k, w])
                        delta = T.alloc_var(
                            "float32",
                            init=q - AllF[layout[Field.reference] + 3 * idx + k, w],
                        )
                        squared += delta * delta
                        if not (T.abs(q) <= 3.402823466e38):
                            T.atomic_add(Stats[0], 1.0)
                        T.atomic_max(
                            Stats[6],
                            T.abs(
                                q
                                - (
                                    AllF[layout[Field.reference] + 3 * idx + k, w]
                                    + AllD[3 * idx + k, w]
                                )
                            ),
                        )
                    T.atomic_max(Stats[1], T.sqrt(squared))
                    T.atomic_add(Stats[2], squared)
                if idx < nz:
                    e = T.alloc_local((3, 3), "float32")
                    dm = T.alloc_local((3, 3), "float32")
                    root = T.alloc_var(
                        "int32", init=AllI[layout[Field.tet_indices] + 4 * idx, w]
                    )
                    for j in T.unroll(3):
                        other = T.alloc_var(
                            "int32",
                            init=AllI[layout[Field.tet_indices] + 4 * idx + j + 1, w],
                        )
                        for k in T.unroll(3):
                            e[k, j] = AllQ[3 * other + k, w] - AllQ[3 * root + k, w]
                            dm[k, j] = AllF[
                                layout[Field.tet_poses] + 9 * idx + 3 * k + j, w
                            ]
                    ratio = T.alloc_var(
                        "float32", init=determinant(e) * determinant(dm)
                    )
                    T.atomic_min(Stats[4], ratio)
                    if ratio <= 0.0:
                        T.atomic_add(Stats[3], 1.0)
                if idx < cap:
                    x = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        x[k] = 0.0
                    for j in T.unroll(4):
                        vertex = T.alloc_var(
                            "int32",
                            init=AllI[layout[Field.contact_ids] + 4 * idx + j, w],
                        )
                        if vertex >= 0:
                            weight = T.alloc_var(
                                "float32",
                                init=AllF[
                                    layout[Field.contact_weights] + 4 * idx + j, w
                                ],
                            )
                            for k in T.unroll(3):
                                x[k] += weight * AllQ[3 * vertex + k, w]
                    depth = T.alloc_var(
                        "float32",
                        init=AllF[layout[Field.contact_params] + 7 * idx + 5, w],
                    )
                    for k in T.unroll(3):
                        depth -= (
                            x[k] * AllF[layout[Field.contact_normals] + 3 * idx + k, w]
                        )
                    T.atomic_max(Stats[5], depth)
                    if depth > 0.0:
                        T.atomic_add(Stats[7], 1.0)

    return main
