# ruff: noqa: E741
"""Single-workgroup DAT ownership with disjoint non-endpoint application."""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_dat_geometry import reference_geometry, apply_geometry
from .fields import Field


@jit
def make_dat_apply(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    color_capacity: int,
    tile: int = 128,
):
    jobs = T.ceildiv(color_capacity * 3, tile)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        color: T.int32,
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            if bx == 0:
                for step in T.serial(T.ceildiv(I[Field.candidate_count], tile)):
                    for j in T.Parallel(tile):
                        e = step * tile + j
                        if e < I[Field.candidate_count]:
                            geo = T.alloc_local((10,), "float32")
                            if color == 0:
                                reference_geometry(e, I, F, geo)
                                for k in T.unroll(10):
                                    Geometry[world, e, k] = geo[k]
                            else:
                                for k in T.unroll(10):
                                    geo[k] = Geometry[world, e, k]
                            apply_geometry(e, I, F, D, Factors, geo)
                T.sync_threads()
                for step in T.serial(T.ceildiv(I[Field.dat_vertex_count] * 3, tile)):
                    for j in T.Parallel(tile):
                        index = step * tile + j
                        if index < I[Field.dat_vertex_count] * 3:
                            v = I[I[Field.dat_vertices] + index // 3]
                            k = index % 3
                            delta = D[v, k] * Factors[v]
                            D[v, k] = delta
                            Q[v, k] = F[I[Field.reference] + v * 3 + k] + delta
            for j in T.Parallel(tile):
                index = bx * tile + j
                start = I[I[Field.color_offsets] + color]
                if index < (I[I[Field.color_offsets] + color + 1] - start) * 3:
                    v = I[I[Field.color_ids] + start + index // 3]
                    if I[I[Field.dat_mask] + v] == 0:
                        k = index % 3
                        delta = D[v, k] * Factors[v]
                        D[v, k] = delta
                        Q[v, k] = F[I[Field.reference] + v * 3 + k] + delta

    return main


class DATApply:
    def __init__(self, worlds, n, ni, nf, cap, capacity, geometry):
        self.geometry = geometry
        self.kernel = make_dat_apply(worlds, n, ni, nf, cap, capacity)

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        self.kernel(i, f, q, d, factors, self.geometry, color)
