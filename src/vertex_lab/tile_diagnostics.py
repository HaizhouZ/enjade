# ruff: noqa: E741
"""Read-only component probes, not a production scheduling alternative.

Component assembly shares the production macros and launch shape. Standalone
solve/gather probes use inferred layouts; their times are not additive costs.
"""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_sweep import update_color
from .tile_math import determinant
from .fields import Field


@jit
def make_component(
    n: int,
    ni: int,
    nf: int,
    nk: int,
    kind: int,
    prepared: bool,
    blocks: int = 24,
    vertices: int = 40,
    contracted_bending: bool = False,
    compact_assembly: bool = False,
    bind_assembly: bool = False,
    serial_contacts: bool = False,
    symmetric: bool = False,
    adjacency: int = 8,
    inferred: bool = False,
):
    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        D: T.Tensor((n, 3), "float32"),
        L: T.Tensor((nk, 3), "float32"),
        K: T.Tensor((nk,), "float32"),
        Out: T.Tensor((n, 12), "float32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, threads=None if inferred else vertices * 8) as bx:
            partial = T.alloc_fragment(
                (vertices, adjacency, 9 if symmetric else 12), "float32"
            )
            total = T.alloc_fragment((vertices, 9 if symmetric else 12), "float32")
            contacts = T.alloc_fragment((vertices, 9 if symmetric else 12), "float32")
            update_color(
                I,
                F,
                Q,
                D,
                L,
                K,
                color,
                bx,
                blocks,
                vertices,
                adjacency,
                partial,
                total,
                contacts,
                diagnostic=kind,
                Output=Out,
                prepared=prepared,
                contracted_bending=contracted_bending,
                compact_assembly=compact_assembly,
                bind_assembly=bind_assembly,
                serial_contacts=serial_contacts,
                symmetric=symmetric,
            )

    return main


@jit
def make_solve(
    n: int, ni: int, extent: int, all_vertices: bool = False, tile: int = 256
):
    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        A: T.Tensor((n, 3, 3), "float32"),
        B: T.Tensor((n, 3), "float32"),
        Out: T.Tensor((n, 3), "float32"),
        color: T.int32,
    ):
        with T.Kernel(T.ceildiv(extent, tile)) as bx:
            for j in T.Parallel(tile):
                index = (
                    (0 if all_vertices else I[I[Field.color_offsets] + color])
                    + bx * tile
                    + j
                )
                if index < (
                    n if all_vertices else I[I[Field.color_offsets] + color + 1]
                ):
                    v = index if all_vertices else I[I[Field.color_ids] + index]
                    h = T.alloc_local((3, 3), "float32")
                    f = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        f[k] = B[v, k]
                        for l in T.unroll(3):
                            h[k, l] = A[v, k, l]
                    det = determinant(h)
                    for k in T.unroll(3):
                        Out[v, k] = 0.0
                    if (I[I[Field.particle_flags] + v] & 1) != 0 and T.abs(det) > 1e-8:
                        inv = 1.0 / det
                        for k in T.unroll(3):
                            a = (k + 1) % 3
                            b = (k + 2) % 3
                            c0 = h[1, a] * h[2, b] - h[2, a] * h[1, b]
                            c1 = h[2, a] * h[0, b] - h[0, a] * h[2, b]
                            c2 = h[0, a] * h[1, b] - h[1, a] * h[0, b]
                            Out[v, k] = (c0 * f[0] + c1 * f[1] + c2 * f[2]) * inv

    return main


@jit
def make_gather(n: int, ni: int, tile: int = 40, blocks: int = 24):
    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        Q: T.Tensor((n, 3), "float32"),
        Out: T.Tensor((n, 3), "float32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, threads=tile * 8) as bx:
            partial = T.alloc_fragment((tile, 8, 3), "float32")
            total = T.alloc_fragment((tile, 3), "float32")
            T.clear(partial)
            for i, lane in T.Parallel(tile, 8):
                index = (
                    I[I[Field.color_offsets] + color]
                    + (i // 4 * blocks + bx) * 4
                    + i % 4
                )
                if index < I[I[Field.color_offsets] + color + 1]:
                    v = I[I[Field.color_ids] + index]
                    if (I[I[Field.particle_flags] + v] & 1) != 0:
                        accum = T.alloc_local((3,), "float32")
                        for k in T.unroll(3):
                            accum[k] = 0.0
                        for kind in T.unroll(4):
                            offset = (
                                Field.tri_offsets
                                if kind == 0
                                else Field.edge_offsets
                                if kind == 1
                                else Field.tet_offsets
                                if kind == 2
                                else Field.contact_offsets
                            )
                            inc = (
                                Field.tri_inc
                                if kind == 0
                                else Field.edge_inc
                                if kind == 1
                                else Field.tet_inc
                                if kind == 2
                                else Field.contact_inc
                            )
                            ids = (
                                Field.tri_indices
                                if kind == 0
                                else Field.edge_indices
                                if kind == 1
                                else Field.tet_indices
                                if kind == 2
                                else Field.contact_ids
                            )
                            width = 3 if kind == 0 else 4
                            for step in T.serial(
                                T.ceildiv(I[I[offset] + v + 1] - I[I[offset] + v], 8)
                            ):
                                p = I[I[offset] + v] + step * 8 + lane
                                if p < I[I[offset] + v + 1]:
                                    e = I[I[inc] + p] // width
                                    for c in T.unroll(width):
                                        neighbor = I[I[ids] + e * width + c]
                                        if neighbor >= 0:
                                            for k in T.unroll(3):
                                                accum[k] += Q[neighbor, k]
                        for k in T.unroll(3):
                            partial[i, lane, k] = accum[k]
            T.reduce_sum(partial, total, dim=1)
            for i, k in T.Parallel(tile, 3):
                index = (
                    I[I[Field.color_offsets] + color]
                    + (i // 4 * blocks + bx) * 4
                    + i % 4
                )
                if index < I[I[Field.color_offsets] + color + 1]:
                    Out[I[I[Field.color_ids] + index], k] = total[i, k]

    return main
