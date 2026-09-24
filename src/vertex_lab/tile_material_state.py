# ruff: noqa: E741
"""Per-world physical-prior quantities, prepared once per physical substep."""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_math import prior_membrane_metric, bend_geometry
from .fields import Field


@jit
def make_material_state(
    worlds: int, n: int, ni: int, nf: int, nt: int, ne: int, tile: int = 256
):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
    ):
        with T.Kernel(T.ceildiv(max(nt, ne, 1), tile), worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            for j in T.Parallel(tile):
                e = bx * tile + j
                if e < nt:
                    metric = T.alloc_local((3,), "float32")
                    prior_membrane_metric(e, I, F, metric)
                    for k in T.unroll(3):
                        F[I[Field.prior_tri_metric] + 3 * e + k] = metric[k]
                if e < ne:
                    theta = T.alloc_local((1,), "float32")
                    valid = T.alloc_local((1,), "int32")
                    unused = T.alloc_local((3,), "float32")
                    theta[0] = 0.0
                    valid[0] = 0
                    if (
                        I[I[Field.edge_indices] + 4 * e] >= 0
                        and I[I[Field.edge_indices] + 4 * e + 1] >= 0
                    ):
                        bend_geometry(e, 0, I, F, Q, True, False, unused, theta, valid)
                    F[I[Field.prior_edge_angle] + 2 * e] = theta[0]
                    F[I[Field.prior_edge_angle] + 2 * e + 1] = T.float32(valid[0])

    return main
