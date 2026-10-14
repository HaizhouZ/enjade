# ruff: noqa: E741
"""Per-world physical-prior quantities, prepared once per physical substep."""

import tilelang.language.common as T
from vertex_lab.common.tile_math import prior_membrane_metric, prior_bending_angle, determinant
from vertex_lab.common.fields import Field


from vertex_lab.aot.kernel_api import (
    make_material_state as make_material_state,
)


def material_state_program(tile=256):
    worlds, n, ni, nf = (T.dynamic(x) for x in ("worlds", "n", "ni", "nf"))

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        nt: T.int32,
        ne: T.int32,
        nz: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        with T.Kernel(T.ceildiv(T.max(T.max(nt, ne), T.max(nz, 1)), tile), worlds) as (
            bx,
            world,
        ):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            for j in T.Parallel(tile):
                e = bx * tile + j
                if e < nt:
                    metric = T.alloc_local((3,), "float32")
                    prior_membrane_metric(e, I, F, metric)
                    for k in T.unroll(3):
                        F[I[Field.prior_tri_metric] + 3 * e + k] = metric[k]
                if e < nz:
                    p = T.alloc_local((3, 3), "float32")
                    ep = T.alloc_local((3, 3), "float32")
                    fp = T.alloc_local((3, 3), "float32")
                    for i in T.unroll(3):
                        for k in T.unroll(3):
                            p[i, k] = F[I[Field.tet_poses] + 9 * e + 3 * i + k]
                            ep[i, k] = (
                                F[
                                    I[Field.old_q]
                                    + 3 * I[I[Field.tet_indices] + 4 * e + i + 1]
                                    + k
                                ]
                                - F[
                                    I[Field.old_q]
                                    + 3 * I[I[Field.tet_indices] + 4 * e]
                                    + k
                                ]
                            )
                    F[I[Field.prior_tet_state] + 19 * e] = 1.0 / (determinant(p) * 6.0)
                    for order in T.unroll(4):
                        for k in T.unroll(3):
                            F[I[Field.prior_tet_state] + 19 * e + 1 + 3 * order + k] = (
                                -(p[0, k] + p[1, k] + p[2, k])
                                if order == 0
                                else p[order - 1, k]
                            )
                    for i in T.unroll(3):
                        for k in T.unroll(3):
                            fp[i, k] = (
                                ep[0, k] * p[0, i]
                                + ep[1, k] * p[1, i]
                                + ep[2, k] * p[2, i]
                            )
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            if j >= i:
                                metric_index = i * 3 - i * (i - 1) // 2 + j - i
                                F[
                                    I[Field.prior_tet_state]
                                    + 19 * e
                                    + 13
                                    + metric_index
                                ] = (
                                    fp[i, 0] * fp[j, 0]
                                    + fp[i, 1] * fp[j, 1]
                                    + fp[i, 2] * fp[j, 2]
                                )
                if e < ne:
                    theta = T.alloc_local((1,), "float32")
                    valid = T.alloc_local((1,), "int32")
                    theta[0] = 0.0
                    valid[0] = 0
                    if (
                        I[I[Field.edge_indices] + 4 * e] >= 0
                        and I[I[Field.edge_indices] + 4 * e + 1] >= 0
                    ):
                        prior_bending_angle(e, I, F, theta, valid)
                    F[I[Field.prior_edge_angle] + 2 * e] = theta[0]
                    F[I[Field.prior_edge_angle] + 2 * e + 1] = T.float32(valid[0])

    return main
