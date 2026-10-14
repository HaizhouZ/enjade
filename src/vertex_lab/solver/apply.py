# ruff: noqa: E741
"""Publish color vertices and prescribed vertices, without duplicate writes."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.fields import Field


@variants((False, 8, 8), (True, 8, 8))
def indexed_apply_program(contiguous=True, vertices=8, world_tile=8):
    worlds, n, ni, nf, max_prescribed = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "max_prescribed")
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n * 3), "float32"),
        AllD: T.Tensor((worlds, n * 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        Error: T.Tensor((1,), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        PrescribedIds: T.Tensor((worlds, max_prescribed), "int32"),
        PrescribedCounts: T.Tensor((worlds,), "int32"),
        color: T.int32,
        max_color_vertices: T.int32,
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        color_tiles = T.ceildiv(max_color_vertices, vertices)
        dat_tiles = T.ceildiv(max_prescribed, vertices)
        with T.Kernel(color_tiles + dat_tiles, T.ceildiv(worlds, world_tile)) as (
            bv,
            bw,
        ):
            indices = T.alloc_shared((world_tile, vertices), "int32")
            scale = T.alloc_fragment((world_tile, vertices), "float32")
            encoded = T.alloc_shared((vertices, world_tile, 4), "float32")
            extent = T.alloc_var("int32", init=1)
            if bv >= color_tiles:
                largest = T.alloc_var("int32", init=0)
                for w in T.unroll(world_tile):
                    if bw * world_tile + w < worlds:
                        largest = T.max(largest, PrescribedCounts[bw * world_tile + w])
                extent = T.ceildiv(largest, dat_tiles * vertices)
            for step in T.serial(extent):
                for w, v in T.Parallel(world_tile, vertices):
                    world = bw * world_tile + w
                    indices[w, v] = -1
                    scale[w, v] = 1.0
                    if world < worlds and Status[world, 2] == 0:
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
                            if slot < PrescribedCounts[world]:
                                endpoint = PrescribedIds[world, slot]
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
                            value = T.ieee_fmaf(
                                AllD[world, vertex * 3 + k],
                                scale[w, v],
                                AllF[world, layout[Field.reference] + vertex * 3 + k],
                            )
                            AllD[world, vertex * 3 + k] = delta
                            AllQ[world, vertex * 3 + k] = value
                            stored = T.Cast("float32", value)
                            if (
                                T.reinterpret(stored, "uint32") & T.uint32(0x7F800000)
                            ) == T.uint32(0x7F800000):
                                T.atomic_max(Error[0], 1)
                                T.atomic_or(Status[world, 2], 2)
                            encoded[v, w, k] = stored
                        else:
                            encoded[v, w, k] = T.float32(0)
                for v, w in T.Parallel(vertices, world_tile):
                    world = bw * world_tile + w
                    vertex = indices[w, v]
                    if vertex >= 0:
                        for k in T.vectorized(4):
                            Q32[vertex, world, k] = encoded[v, w, k]
                        Factors[world, vertex] = 1.0
            for w in T.Parallel(world_tile):
                world = bw * world_tile + w
                if bv == 0 and world < worlds and Error[0] != 0:
                    T.atomic_or(Status[world, 2], 2)

    return main


@variants((False, 32, 8), (True, 32, 8))
def compact_apply_program(sparse=True, vertices=32, world_tile=8):
    worlds, n, ni, nf = (T.dynamic(x) for x in ("worlds", "n", "ni", "nf"))

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n * 3), "float32"),
        AllD: T.Tensor((worlds, n * 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        Error: T.Tensor((1,), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        color: T.int32,
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(T.ceildiv(n, vertices), T.ceildiv(worlds, world_tile)) as (
            bv,
            bw,
        ):
            enabled = T.alloc_shared((world_tile, vertices), "int32")
            scale = T.alloc_fragment((world_tile, vertices), "float32")
            encoded = T.alloc_shared((vertices, world_tile, 4), "float32")
            for w, v in T.Parallel(world_tile, vertices):
                world = bw * world_tile + w
                vertex = bv * vertices + v
                enabled[w, v] = 0
                scale[w, v] = 1.0
                if world < worlds and vertex < n:
                    if Status[world, 2] == 0 and (
                        not sparse
                        or color < 0
                        or AllI[world, layout[Field.particle_colors] + vertex] == color
                        or AllI[world, layout[Field.dat_mask] + vertex] != 0
                    ):
                        enabled[w, v] = 1
                        scale[w, v] = Factors[world, vertex]
            # Coordinates/vertices of each world are adjacent for FP32 traffic.
            for w, v, k in T.Parallel(world_tile, vertices, 4):
                world = bw * world_tile + w
                vertex = bv * vertices + v
                if enabled[w, v] != 0:
                    if k < 3:
                        delta = AllD[world, vertex * 3 + k] * scale[w, v]
                        value = T.ieee_fmaf(
                            AllD[world, vertex * 3 + k],
                            scale[w, v],
                            AllF[world, layout[Field.reference] + vertex * 3 + k],
                        )
                        AllD[world, vertex * 3 + k] = delta
                        AllQ[world, vertex * 3 + k] = value
                        stored = T.Cast("float32", value)
                        # An all-ones stored exponent covers both infinity and NaN;
                        # avoid comparison simplification losing the NaN case.
                        if (
                            T.reinterpret(stored, "uint32") & T.uint32(0x7F800000)
                        ) == T.uint32(0x7F800000):
                            T.atomic_max(Error[0], 1)
                            T.atomic_or(Status[world, 2], 2)
                        encoded[v, w, k] = stored
                    else:
                        encoded[v, w, k] = T.float32(0)
            # Change tile layout once in shared memory; each record is eight bytes.
            for v, w in T.Parallel(vertices, world_tile):
                world = bw * world_tile + w
                vertex = bv * vertices + v
                if enabled[w, v] != 0:
                    for k in T.vectorized(4):
                        Q32[vertex, world, k] = encoded[v, w, k]
                    Factors[world, vertex] = 1.0
                if bv == 0 and v == 0 and world < worlds:
                    if Error[0] != 0:
                        T.atomic_or(Status[world, 2], 2)

    return main
