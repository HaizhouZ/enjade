# ruff: noqa: E741
"""Experimental compact-input local with bounded color-entry coordinate reuse."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import determinant
from .precompute_math import compact_fem, compact_bending
from .precompute_contact import compact_contact
from .world_pack_plan import PACK, VERTICES


@jit
def make_precompute_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    nc: int,
    blocks: int,
    packets: int,
    layout: tuple,
    spec: tuple,
    low_precision: bool,
    world_tile: int = PACK,
    vertices: int = VERTICES,
    block_threads: int = 128,
    storage_pack: int = PACK,
    windows: int = 1,
    neighbor_budget: int = 64,
    neighbor_groups: int = 0,
):
    if storage_pack <= 0:
        raise ValueError("Storage pack must be positive")
    if (
        world_tile <= 0
        or storage_pack % world_tile
        or vertices * world_tile != block_threads
    ):
        raise ValueError("World tile must divide storage pack; one update per thread")
    slices = storage_pack // world_tile
    packs = (worlds + storage_pack - 1) // storage_pack
    nt, ne, nz = spec[:3]
    if low_precision:
        raise ValueError("Compact numerical records are FP32 in this experiment")

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, storage_pack), "int32"),
        AllF: T.Tensor((packs, nf, storage_pack), "float32"),
        AllQ: T.Tensor((packs, n * 3, storage_pack), "float32"),
        AllD: T.Tensor((packs, n * 3, storage_pack), "float32"),
        Factors: T.Tensor((packs, n, storage_pack), "float32"),
        AllLam: T.Tensor((packs, cap * 3, storage_pack), "float32"),
        AllKs: T.Tensor((packs, cap, storage_pack), "float32"),
        Jobs: T.Tensor((nc, blocks, vertices), "int32"),
        Ranges: T.Tensor((nc, blocks, 3, 2), "int32"),
        Entries: T.Tensor((packets, vertices), "int32"),
        Descriptors: T.Tensor((packets, 4, vertices), "int32"),
        Windows: T.Tensor((windows, 3 if neighbor_groups else 2), "int32"),
        Neighbors: T.Tensor(
            (neighbor_groups if neighbor_groups else windows, neighbor_budget), "int32"
        ),
        Records: T.Tensor((packs, nt * 9 + ne * 4 + nz * 14, storage_pack), "float32"),
        RecordFlags: T.Tensor((packs, nt + ne + nz, storage_pack), "uint8"),
        Base: T.Tensor((packs, n, storage_pack), "float32"),
        ContactPrior: T.Tensor((packs, cap * 3, storage_pack), "float32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, packs * slices, threads=block_threads) as (
            bx,
            world_group,
        ):
            wp = world_group // slices
            world_base = (world_group % slices) * world_tile
            acc_f = T.alloc_fragment((3, vertices, world_tile), "float32")
            acc_h = T.alloc_fragment((3, 3, vertices, world_tile), "float32")
            next_f = T.alloc_fragment((3, vertices, world_tile), "float32")
            next_h = T.alloc_fragment((3, 3, vertices, world_tile), "float32")
            center = T.alloc_fragment((3, vertices, world_tile), "float32")
            enabled = T.alloc_fragment((vertices, world_tile), "int32")
            NeighborQ = T.alloc_shared((neighbor_budget * 3, world_tile), "float32")
            T.clear(acc_f)
            T.clear(acc_h)
            T.clear(center)
            T.clear(enabled)
            for v, lane in T.Parallel(vertices, world_tile):
                w = world_base + lane
                vertex = Jobs[color, bx, v]
                if wp * storage_pack + w < worlds and vertex >= 0:
                    enabled[v, lane] = T.int32(
                        (AllI[wp, layout[Field.particle_flags] + vertex, w] & 1) != 0
                        and AllF[wp, layout[Field.particle_mass] + vertex, w] != 0
                    )
                    for k in T.unroll(3):
                        center[k, v, lane] = AllQ[wp, 3 * vertex + k, w]
                        acc_h[k, k, v, lane] = Base[wp, vertex, w]
            # Reset every factor exactly once before the separate DAT dispatch.
            for t, lane in T.Parallel(T.ceildiv(n, blocks), world_tile):
                w = world_base + lane
                vertex = bx * T.ceildiv(n, blocks) + t
                if vertex < n and wp * storage_pack + w < worlds:
                    Factors[wp, vertex, w] = 1.0
            loaded_group = T.alloc_var("int32", init=-1)
            for kind in T.unroll(3, explicit=True):
                for window in T.serial(
                    Ranges[color, bx, kind, 0], Ranges[color, bx, kind, 1]
                ):
                    group = T.alloc_var(
                        "int32", init=Windows[window, 2] if neighbor_groups else window
                    )
                    if loaded_group != group:
                        for coordinate, lane in T.Parallel(
                            neighbor_budget * 3, world_tile
                        ):
                            u, k = coordinate // 3, coordinate % 3
                            neighbor = Neighbors[group, u]
                            if (
                                neighbor >= 0
                                and wp * storage_pack + world_base + lane < worlds
                            ):
                                NeighborQ[u * 3 + k, lane] = AllQ[
                                    wp, 3 * neighbor + k, world_base + lane
                                ]
                            else:
                                NeighborQ[u * 3 + k, lane] = 0.0
                        loaded_group = group
                    for step in T.serial(Windows[window, 0], Windows[window, 1]):
                        for v, lane in T.Parallel(vertices, world_tile):
                            w = world_base + lane
                            ff = T.alloc_local((3,), "float32")
                            hh = T.alloc_local((3, 3), "float32")
                            for k in T.unroll(3):
                                ff[k] = acc_f[k, v, lane]
                                for j in T.unroll(3):
                                    hh[k, j] = acc_h[k, j, v, lane]
                            if enabled[v, lane] != 0 and Descriptors[step, 0, v] >= 0:
                                I = T.make_tensor(
                                    AllI.access_ptr(
                                        "rw", offset=wp * ni * storage_pack + w
                                    ),
                                    (ni,),
                                    "int32",
                                    strides=(storage_pack,),
                                )
                                F = T.make_tensor(
                                    AllF.access_ptr(
                                        "rw", offset=wp * nf * storage_pack + w
                                    ),
                                    (nf,),
                                    "float32",
                                    strides=(storage_pack,),
                                )
                                Q = T.make_tensor(
                                    AllQ.access_ptr(
                                        "rw", offset=wp * n * 3 * storage_pack + w
                                    ),
                                    (n, 3),
                                    "float32",
                                    strides=(3 * storage_pack, storage_pack),
                                )
                                encoded = T.alloc_var(
                                    "int32", init=Descriptors[step, 0, v]
                                )
                                element = T.alloc_var("int32", init=encoded // 4)
                                order = T.alloc_var("int32", init=encoded % 4)
                                degree = 3 if kind == 0 else 4
                                x = T.alloc_local((4, 3), "float32")
                                for j in T.unroll(degree):
                                    for k in T.unroll(3):
                                        if j == order:
                                            x[j, k] = center[k, v, lane]
                                        else:
                                            other = j - T.int32(j > order)
                                            slot = Descriptors[step, 1 + other, v]
                                            x[j, k] = NeighborQ[slot * 3 + k, lane]
                                R = T.make_tensor(
                                    Records.access_ptr(
                                        "rw",
                                        offset=wp
                                        * (nt * 9 + ne * 4 + nz * 14)
                                        * storage_pack
                                        + w,
                                    ),
                                    (nt * 9 + ne * 4 + nz * 14,),
                                    "float32",
                                    strides=(storage_pack,),
                                )
                                offset = (
                                    0 if kind == 0 else nt if kind == 1 else nt + ne
                                )
                                flags = T.alloc_var(
                                    "int32",
                                    init=T.int32(RecordFlags[wp, offset + element, w]),
                                )
                                if kind == 0:
                                    compact_fem(
                                        2, x, order, R, element * 9, flags, ff, hh
                                    )
                                elif kind == 1:
                                    compact_bending(
                                        x, order, R, nt * 9 + element * 4, flags, ff, hh
                                    )
                                else:
                                    compact_fem(
                                        3,
                                        x,
                                        order,
                                        R,
                                        nt * 9 + ne * 4 + element * 14,
                                        flags,
                                        ff,
                                        hh,
                                    )
                            for k in T.unroll(3):
                                next_f[k, v, lane] = ff[k]
                                for j in T.unroll(3):
                                    next_h[k, j, v, lane] = hh[k, j]
                        T.copy(next_f, acc_f)
                        T.copy(next_h, acc_h)
            for v, lane in T.Parallel(vertices, world_tile):
                w = world_base + lane
                vertex = Jobs[color, bx, v]
                if wp * storage_pack + w < worlds and vertex >= 0:
                    if enabled[v, lane] != 0:
                        I = T.make_tensor(
                            AllI.access_ptr("rw", offset=wp * ni * storage_pack + w),
                            (ni,),
                            "int32",
                            strides=(storage_pack,),
                        )
                        F = T.make_tensor(
                            AllF.access_ptr("rw", offset=wp * nf * storage_pack + w),
                            (nf,),
                            "float32",
                            strides=(storage_pack,),
                        )
                        Q = T.make_tensor(
                            AllQ.access_ptr("rw", offset=wp * n * 3 * storage_pack + w),
                            (n, 3),
                            "float32",
                            strides=(3 * storage_pack, storage_pack),
                        )
                        L = T.make_tensor(
                            AllLam.access_ptr(
                                "rw", offset=wp * cap * 3 * storage_pack + w
                            ),
                            (cap, 3),
                            "float32",
                            strides=(3 * storage_pack, storage_pack),
                        )
                        K = T.make_tensor(
                            AllKs.access_ptr("rw", offset=wp * cap * storage_pack + w),
                            (cap,),
                            "float32",
                            strides=(storage_pack,),
                        )
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        branches = T.alloc_local((4,), "int32")
                        for a in T.unroll(3):
                            ff[a] = 0.0
                            for b in T.unroll(3):
                                hh[a, b] = 0.0
                        for p in T.serial(
                            I[layout[Field.contact_offsets] + vertex],
                            I[layout[Field.contact_offsets] + vertex + 1],
                        ):
                            entry = T.alloc_var(
                                "int32", init=I[layout[Field.contact_inc] + p]
                            )
                            compact_contact(
                                entry // 4,
                                entry % 4,
                                I,
                                F,
                                Q,
                                L,
                                K,
                                F[layout[Field.dt]],
                                ff,
                                hh,
                                branches,
                                static_layout=layout,
                                prior=T.make_tensor(
                                    ContactPrior.access_ptr(
                                        "rw", offset=wp * cap * 3 * storage_pack + w
                                    ),
                                    (cap * 3,),
                                    "float32",
                                    strides=(storage_pack,),
                                ),
                            )
                        mass = T.alloc_var(
                            "float32", init=F[layout[Field.particle_mass] + vertex]
                        )
                        invdt2 = T.alloc_var(
                            "float32",
                            init=1.0 / (F[layout[Field.dt]] * F[layout[Field.dt]]),
                        )
                        for a in T.unroll(3):
                            ff[a] = acc_f[a, v, lane] + (
                                (
                                    F[layout[Field.inertia] + 3 * vertex + a]
                                    - center[a, v, lane]
                                )
                                * (mass * invdt2)
                                + ff[a]
                            )
                            for b in T.unroll(3):
                                hh[a, b] = (
                                    acc_h[a, b, v, lane]
                                    + T.if_then_else(a == b, mass * invdt2, 0.0)
                                ) + hh[a, b]
                        det = T.alloc_var("float32", init=determinant(hh))
                        if T.abs(det) > 1e-8:
                            inv = T.alloc_var("float32", init=1.0 / det)
                            for k in T.unroll(3):
                                a, b = (k + 1) % 3, (k + 2) % 3
                                cof0 = hh[1, a] * hh[2, b] - hh[2, a] * hh[1, b]
                                cof1 = hh[2, a] * hh[0, b] - hh[0, a] * hh[2, b]
                                cof2 = hh[0, a] * hh[1, b] - hh[1, a] * hh[0, b]
                                AllD[wp, 3 * vertex + k, w] += (
                                    cof0 * ff[0] + cof1 * ff[1] + cof2 * ff[2]
                                ) * inv
                    else:
                        for k in T.unroll(3):
                            AllD[wp, 3 * vertex + k, w] = 0.0

    return main
