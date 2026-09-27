"""Publish exactly the color vertices and disjoint dynamic DAT endpoint list."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field


@jit
def make_indexed_apply(
    worlds,
    n,
    ni,
    nf,
    layout,
    max_color_vertices,
    contiguous=True,
    vertices=8,
    world_tile=8,
    dat_tiles=16,
):
    color_tiles = T.ceildiv(max_color_vertices, vertices)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n * 3), "float32"),
        AllD: T.Tensor((worlds, n * 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Q16: T.Tensor((n, worlds, 4), "float16"),
        Error: T.Tensor((1,), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        color: T.int32,
    ):
        with T.Kernel(color_tiles + dat_tiles, T.ceildiv(worlds, world_tile)) as (
            bv,
            bw,
        ):
            indices = T.alloc_shared((world_tile, vertices), "int32")
            scale = T.alloc_fragment((world_tile, vertices), "float32")
            encoded = T.alloc_shared((vertices, world_tile, 4), "float16")
            extent = T.alloc_var("int32", init=1)
            if bv >= color_tiles:
                largest = T.alloc_var("int32", init=0)
                for w in T.unroll(world_tile):
                    if bw * world_tile + w < worlds:
                        largest = T.max(
                            largest, AllI[bw * world_tile + w, Field.dat_vertex_count]
                        )
                extent = T.ceildiv(largest, dat_tiles * vertices)
            for step in T.serial(extent):
                for w, v in T.Parallel(world_tile, vertices):
                    world = bw * world_tile + w
                    indices[w, v] = -1
                    scale[w, v] = 1.0
                    if world < worlds:
                        if bv < color_tiles:
                            start = AllI[world, layout[Field.color_offsets] + color]
                            stop = AllI[world, layout[Field.color_offsets] + color + 1]
                            position = start + bv * vertices + v
                            if position < stop:
                                vertex = (
                                    position
                                    if contiguous
                                    else AllI[world, layout[Field.color_ids] + position]
                                )
                                indices[w, v] = vertex
                                scale[w, v] = Factors[world, vertex]
                        else:
                            slot = (step * dat_tiles + bv - color_tiles) * vertices + v
                            if slot < AllI[world, Field.dat_vertex_count]:
                                endpoint = AllI[
                                    world, layout[Field.dat_vertices] + slot
                                ]
                                if (
                                    AllI[
                                        world, layout[Field.particle_colors] + endpoint
                                    ]
                                    != color
                                ):
                                    indices[w, v] = endpoint
                                    scale[w, v] = Factors[world, endpoint]
                for w, v, k in T.Parallel(world_tile, vertices, 4):
                    world = bw * world_tile + w
                    vertex = indices[w, v]
                    if vertex >= 0:
                        if k < 3:
                            delta = AllD[world, vertex * 3 + k] * scale[w, v]
                            value = (
                                AllF[world, layout[Field.reference] + vertex * 3 + k]
                                + delta
                            )
                            AllD[world, vertex * 3 + k] = delta
                            AllQ[world, vertex * 3 + k] = value
                            half = T.Cast("float16", value)
                            if (
                                T.reinterpret(half, "uint16") & T.uint16(0x7C00)
                            ) == T.uint16(0x7C00):
                                T.atomic_max(Error[0], 1)
                                T.atomic_or(Status[world, 2], 2)
                            encoded[v, w, k] = half
                        else:
                            encoded[v, w, k] = T.float16(0)
                for v, w in T.Parallel(vertices, world_tile):
                    world = bw * world_tile + w
                    vertex = indices[w, v]
                    if vertex >= 0:
                        for k in T.vectorized(4):
                            Q16[vertex, world, k] = encoded[v, w, k]
                        Factors[world, vertex] = 1.0
            for w in T.Parallel(world_tile):
                world = bw * world_tile + w
                if bv == 0 and world < worlds and Error[0] != 0:
                    T.atomic_or(Status[world, 2], 2)

    return main
