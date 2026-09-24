# ruff: noqa: E741
# I is the packed integer input, matching the preserved CUDA oracle.
"""Tile-expressed local VBD assembly, adjacency reduction and 3x3 solve.

No thread indices, warp shuffles, explicit fragment layouts or CUDA source.
A logical tile is vertices x adjacency partitions, independent of thread count.
"""

import tilelang
import tilelang.language as T
from .tile_math import membrane, bending, tet, contact, determinant


@tilelang.jit(
    compile_flags=["--fmad=true", "-lineinfo"],
    pass_configs={"tl.disable_safe_memory_legalize": True},
)
def make_local(
    n: int,
    vertices: int = 16,
    adjacency: int = 8,
    threads: int = 128,
    diagnostic: int = -1,
    color_capacity: int = 0,
):
    assert n > 0 and color_capacity > 0 and color_capacity <= n
    assert vertices > 0 and adjacency > 0 and threads > 0
    # Packed adjacency indices are validated at preparation; explicit masks
    # guard tile tails. Avoid exponential automatic bounds analysis of CSR.
    blocks = (color_capacity + vertices - 1) // vertices
    reset_tile = tilelang.next_power_of_2((n + blocks - 1) // blocks)
    ni, nf, nk = T.dynamic("ni nf nk")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        D: T.Tensor((n, 3), "float32"),
        Ts: T.Tensor((n,), "float32"),
        L: T.Tensor((nk, 3), "float32"),
        K: T.Tensor((nk,), "float32"),
        Output: T.Tensor((n, 12), "float32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            partial = T.alloc_fragment((vertices, adjacency, 12), "float32")
            cp = T.alloc_fragment((vertices, adjacency, 12), "float32")
            total = T.alloc_fragment((vertices, 12), "float32")
            ct = T.alloc_fragment((vertices, 12), "float32")
            # This also resets factors for non-color vertices, as in baseline.
            for i in T.Parallel(reset_tile):
                v = bx * reset_tile + i
                if v < n:
                    Ts[v] = 1.0
            T.clear(partial)
            T.clear(cp)
            for i, j in T.Parallel(vertices, adjacency):
                idx = I[I[6] + color] + bx * vertices + i
                if idx < I[I[6] + color + 1]:
                    v = I[I[7] + idx]
                    if (I[I[4] + v] & 1) != 0 and F[I[32] + v] != 0:
                        dt = F[I[48]]
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        branches = T.alloc_local((4,), "int32")
                        for k in T.unroll(3):
                            ff[k] = 0.0
                        for a in T.unroll(3):
                            for b in T.unroll(3):
                                hh[a, b] = 0.0
                        if diagnostic == -1 or diagnostic == 0:
                            for k in T.serial(
                                T.ceildiv(I[I[11] + v + 1] - I[I[11] + v], adjacency)
                            ):
                                pos = I[I[11] + v] + k * adjacency + j
                                if pos < I[I[11] + v + 1]:
                                    e = I[I[12] + pos]
                                    membrane(e // 3, e % 3, I, F, Q, dt, ff, hh)
                        if diagnostic == -1 or diagnostic == 1:
                            for k in T.serial(
                                T.ceildiv(I[I[15] + v + 1] - I[I[15] + v], adjacency)
                            ):
                                pos = I[I[15] + v] + k * adjacency + j
                                if pos < I[I[15] + v + 1]:
                                    e = I[I[16] + pos]
                                    bending(e // 4, e % 4, I, F, Q, dt, ff, hh)
                        if diagnostic == -1 or diagnostic == 2:
                            for k in T.serial(
                                T.ceildiv(I[I[13] + v + 1] - I[I[13] + v], adjacency)
                            ):
                                pos = I[I[13] + v] + k * adjacency + j
                                if pos < I[I[13] + v + 1]:
                                    e = I[I[14] + pos]
                                    tet(e // 4, e % 4, I, F, Q, dt, ff, hh)
                        for k in T.unroll(12):
                            partial[i, j, k] = T.if_then_else(
                                k < 3, ff[k % 3], hh[(k - 3) // 3, (k - 3) % 3]
                            )
                        for k in T.unroll(3):
                            ff[k] = 0.0
                        for a in T.unroll(3):
                            for b in T.unroll(3):
                                hh[a, b] = 0.0
                        if diagnostic == -1 or diagnostic == 3:
                            for k in T.serial(
                                T.ceildiv(I[I[18] + v + 1] - I[I[18] + v], adjacency)
                            ):
                                pos = I[I[18] + v] + k * adjacency + j
                                if pos < I[I[18] + v + 1]:
                                    e = I[I[19] + pos]
                                    contact(
                                        e // 4,
                                        e % 4,
                                        I,
                                        F,
                                        Q,
                                        L,
                                        K,
                                        dt,
                                        ff,
                                        hh,
                                        branches,
                                    )
                        for k in T.unroll(12):
                            cp[i, j, k] = T.if_then_else(
                                k < 3, ff[k % 3], hh[(k - 3) // 3, (k - 3) % 3]
                            )
            T.reduce_sum(partial, total, dim=1)
            T.reduce_sum(cp, ct, dim=1)
            for i in T.Parallel(vertices):
                values = T.alloc_local((12,), "float32")
                contacts = T.alloc_local((12,), "float32")
                for k in T.unroll(12):
                    values[k] = total[i, k]
                    contacts[k] = ct[i, k]
                idx = I[I[6] + color] + bx * vertices + i
                if idx < I[I[6] + color + 1]:
                    v = I[I[7] + idx]
                    if diagnostic >= 0:
                        for k in T.unroll(12):
                            Output[v, k] = values[k] + contacts[k]
                    else:
                        if (I[I[4] + v] & 1) != 0 and F[I[32] + v] != 0:
                            ff = T.alloc_local((3,), "float32")
                            hh = T.alloc_local((3, 3), "float32")
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    hh[a, b] = values[3 + 3 * a + b]
                            invdt2 = 1.0 / (F[I[48]] * F[I[48]])
                            mass = F[I[32] + v]
                            for k in T.unroll(3):
                                hh[k, k] += mass * invdt2
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    hh[a, b] += contacts[3 + 3 * a + b]
                            for k in T.unroll(3):
                                ff[k] = values[k] + (
                                    (F[I[34] + 3 * v + k] - Q[v, k]) * (mass * invdt2)
                                    + contacts[k]
                                )
                            det = determinant(hh)
                            if T.abs(det) > 1e-8:
                                inv = 1.0 / det
                                for k in T.unroll(3):
                                    a = (k + 1) % 3
                                    b = (k + 2) % 3
                                    cof0 = hh[1, a] * hh[2, b] - hh[2, a] * hh[1, b]
                                    cof1 = hh[2, a] * hh[0, b] - hh[0, a] * hh[2, b]
                                    cof2 = hh[0, a] * hh[1, b] - hh[1, a] * hh[0, b]
                                    D[v, k] += (
                                        cof0 * ff[0] + cof1 * ff[1] + cof2 * ff[2]
                                    ) * inv
                        else:
                            for k in T.unroll(3):
                                D[v, k] = 0.0

    return main
