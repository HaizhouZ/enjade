# ruff: noqa: E741
"""Isolated selective descriptor/ID/Valid lookahead; unchanged material math."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import membrane, bending, tet, contact, determinant
from .world_pack_plan import PACK, VERTICES
from .world_pack_direct import load_record


@jit
def make_prefetch_local(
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
):
    if world_tile <= 0 or PACK % world_tile or vertices * world_tile != block_threads:
        raise ValueError("World tile must divide storage pack; one update per thread")
    slices = PACK // world_tile
    packs = (worlds + PACK - 1) // PACK
    nt, ne, nz, ct, ce, cz, id_dtype = spec[:7]
    ng = nt * 5 + ne * 2 + nz * 9
    npv = nt * 3 + ne + nz * 6
    dtype = "float16" if low_precision else "float32"
    id_bits = {"uint8": 8, "uint16": 16, "uint32": 32}[id_dtype]
    ids_per_word = 32 // id_bits
    if world_tile % 4:
        raise ValueError("Packed prefetch requires complete four-world groups")

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, PACK), "int32"),
        AllF: T.Tensor((packs, nf, PACK), "float32"),
        AllQ: T.Tensor((packs, n * 3, PACK), "float32"),
        AllD: T.Tensor((packs, n * 3, PACK), "float32"),
        Factors: T.Tensor((packs, n, PACK), "float32"),
        AllLam: T.Tensor((packs, cap * 3, PACK), "float32"),
        AllKs: T.Tensor((packs, cap, PACK), "float32"),
        Jobs: T.Tensor((nc, blocks, vertices), "int32"),
        Ranges: T.Tensor((nc, blocks, 3, 2), "int32"),
        Entries: T.Tensor((packets, vertices), "int32"),
        Descriptors: T.Tensor((packets, vertices, 12), "int32"),
        MaterialIds: T.Tensor((packs, max(1, nt + ne + nz), PACK), id_dtype),
        PreparedMaterials: T.Tensor((packs, ct + ce + cz, PACK, 8), "float32"),
        Geometry: T.Tensor((packs, max(1, ng), PACK), dtype),
        Prior: T.Tensor((packs, max(1, npv), PACK), dtype),
        Valid: T.Tensor((packs, max(1, ne), PACK), "uint8"),
        Volumes: T.Tensor((packs, max(1, nz), PACK), "float32"),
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
            T.clear(acc_f)
            T.clear(acc_h)
            T.clear(center)
            T.clear(enabled)
            for v, lane in T.Parallel(vertices, world_tile):
                w = world_base + lane
                vertex = Jobs[color, bx, v]
                if wp * PACK + w < worlds and vertex >= 0:
                    enabled[v, lane] = T.int32(
                        (AllI[wp, layout[Field.particle_flags] + vertex, w] & 1) != 0
                        and AllF[wp, layout[Field.particle_mass] + vertex, w] != 0
                    )
                    for k in T.unroll(3):
                        center[k, v, lane] = AllQ[wp, 3 * vertex + k, w]
            # Reset every factor exactly once before the separate DAT dispatch.
            for t, lane in T.Parallel(T.ceildiv(n, blocks), world_tile):
                w = world_base + lane
                vertex = bx * T.ceildiv(n, blocks) + t
                if vertex < n and wp * PACK + w < worlds:
                    Factors[wp, vertex, w] = 1.0
            IdWords = T.view(
                MaterialIds,
                (packs, max(1, nt + ne + nz), PACK // ids_per_word),
                "uint32",
            )
            ValidWords = T.view(Valid, (packs, max(1, ne), PACK // 4), "uint32")
            for kind in T.unroll(3, explicit=True):
                begin = T.alloc_var("int32", init=Ranges[color, bx, kind, 0])
                end = T.alloc_var("int32", init=Ranges[color, bx, kind, 1])
                id_tile = T.alloc_shared((vertices, world_tile), "uint32")
                valid_tile = T.alloc_shared((vertices, world_tile), "uint32")
                for iteration in T.Pipelined(
                    end - begin,
                    stage=[0, 0, 1, 1, 1],
                    order=[0, 1, 2, 3, 4],
                ):
                    step = begin + iteration
                    for v, word in T.Parallel(vertices, world_tile, prefer_async=True):
                        id_tile[v, word] = IdWords[
                            wp,
                            T.if_then_else(
                                Descriptors[step, v, 0] >= 0,
                                Descriptors[step, v, 2],
                                0 if kind == 0 else nt if kind == 1 else nt + ne,
                            ),
                            (world_base + word) // ids_per_word,
                        ]
                    for v, word in T.Parallel(vertices, world_tile, prefer_async=True):
                        valid_tile[v, word] = ValidWords[
                            wp,
                            T.max(Descriptors[step, v, 0], 0) if kind == 1 else 0,
                            (world_base + word) // 4,
                        ]
                    for v, lane in T.Parallel(vertices, world_tile):
                        w = world_base + lane
                        metadata = T.alloc_local((1, 12, 1), "int32")
                        for chunk in T.unroll(3):
                            for field in T.vectorized(4):
                                metadata[0, chunk * 4 + field, 0] = Descriptors[
                                    step, v, chunk * 4 + field
                                ]
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(3):
                            ff[k] = acc_f[k, v, lane]
                            for j in T.unroll(3):
                                hh[k, j] = acc_h[k, j, v, lane]
                        if enabled[v, lane] != 0 and metadata[0, 0, 0] >= 0:
                            I = T.make_tensor(
                                AllI.access_ptr("rw", offset=wp * ni * PACK + w),
                                (ni,),
                                "int32",
                                strides=(PACK,),
                            )
                            F = T.make_tensor(
                                AllF.access_ptr("rw", offset=wp * nf * PACK + w),
                                (nf,),
                                "float32",
                                strides=(PACK,),
                            )
                            Q = T.make_tensor(
                                AllQ.access_ptr("rw", offset=wp * n * 3 * PACK + w),
                                (n, 3),
                                "float32",
                                strides=(3 * PACK, PACK),
                            )
                            element = T.alloc_var("int32", init=metadata[0, 0, 0])
                            degree = 3 if kind == 0 else 4
                            order = T.alloc_var("int32", init=metadata[0, 1, 0])
                            x = T.alloc_local((4, 3), "float32")
                            numbers = T.alloc_local((21, 1), "float32")
                            corners = T.alloc_local((4, 1), "int32")
                            load_record(
                                kind,
                                0,
                                0,
                                wp,
                                w,
                                metadata,
                                MaterialIds,
                                PreparedMaterials,
                                Geometry,
                                Prior,
                                Valid,
                                Volumes,
                                spec,
                                low_precision,
                                numbers,
                                material_id=T.int32(
                                    (
                                        id_tile[v, lane]
                                        >> ((lane % ids_per_word) * id_bits)
                                    )
                                    & T.uint32((1 << id_bits) - 1)
                                ),
                                bending_valid=T.float32(
                                    (valid_tile[v, lane] >> ((lane % 4) * 8))
                                    & T.uint32(255)
                                ),
                            )
                            for j in T.unroll(degree):
                                corners[j, 0] = metadata[0, 6 + j, 0]
                                for k in T.unroll(3):
                                    x[j, k] = T.if_then_else(
                                        j == order,
                                        center[k, v, lane],
                                        AllQ[wp, corners[j, 0] * 3 + k, w],
                                    )
                            if kind == 0:
                                membrane(
                                    element,
                                    order,
                                    I,
                                    F,
                                    Q,
                                    F[layout[Field.dt]],
                                    ff,
                                    hh,
                                    prepared=True,
                                    static_layout=layout,
                                    bind_scalars=True,
                                    element_positions=(x,),
                                    record=(corners, numbers, 0, 0),
                                    material_record=True,
                                )
                            elif kind == 1:
                                bending(
                                    element,
                                    order,
                                    I,
                                    F,
                                    Q,
                                    F[layout[Field.dt]],
                                    ff,
                                    hh,
                                    prepared=True,
                                    contracted=True,
                                    compact=True,
                                    reuse_indices=True,
                                    static_layout=layout,
                                    bind_scalars=True,
                                    element_positions=(x,),
                                    record=(corners, numbers, 0, 0),
                                    stream_geometry=True,
                                )
                            else:
                                tet(
                                    element,
                                    order,
                                    I,
                                    F,
                                    Q,
                                    F[layout[Field.dt]],
                                    ff,
                                    hh,
                                    compact=True,
                                    static_layout=layout,
                                    bind_scalars=True,
                                    element_positions=(x,),
                                    record=(corners, numbers, 0, 0),
                                    reconstruct_gradient=True,
                                    prepared_record=True,
                                    material_record=True,
                                    early_gradient=True,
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
                if wp * PACK + w < worlds and vertex >= 0:
                    if enabled[v, lane] != 0:
                        I = T.make_tensor(
                            AllI.access_ptr("rw", offset=wp * ni * PACK + w),
                            (ni,),
                            "int32",
                            strides=(PACK,),
                        )
                        F = T.make_tensor(
                            AllF.access_ptr("rw", offset=wp * nf * PACK + w),
                            (nf,),
                            "float32",
                            strides=(PACK,),
                        )
                        Q = T.make_tensor(
                            AllQ.access_ptr("rw", offset=wp * n * 3 * PACK + w),
                            (n, 3),
                            "float32",
                            strides=(3 * PACK, PACK),
                        )
                        L = T.make_tensor(
                            AllLam.access_ptr("rw", offset=wp * cap * 3 * PACK + w),
                            (cap, 3),
                            "float32",
                            strides=(3 * PACK, PACK),
                        )
                        K = T.make_tensor(
                            AllKs.access_ptr("rw", offset=wp * cap * PACK + w),
                            (cap,),
                            "float32",
                            strides=(PACK,),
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
                            contact(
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
