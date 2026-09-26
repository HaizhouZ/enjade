# ruff: noqa: E741
"""Experimental one-index factored shared tables; FP16 rest geometry, FP32 solve."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import membrane, bending, tet, contact, determinant
from .contact_cache import cached_contact
from .precompute_math import sym_index
from .world_pack_plan import PACK, VERTICES
from .small_table_prepare import load_small_record


@jit
def make_small_table_local(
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
    template_count: int = 1,
    window_count: int = 1,
    row_count: int = 1,
    table_capacity: int = 64,
    material_count: int = 1,
    material_row_count: int = 1,
    contact_cached: bool = False,
    contact_incidences: int = 1,
):
    if low_precision:
        raise ValueError("Small table experiment keeps history and computation in FP32")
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
    npv = nt * 3 + ne + nz * 6
    dtype = "float16" if low_precision else "float32"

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
        Descriptors: T.Tensor((packets, 10, vertices), "int32"),
        TemplateIds: T.Tensor((packets, vertices), "int32"),
        TemplateWindows: T.Tensor((window_count, 6), "int32"),
        GeometryRows: T.Tensor((row_count,), "int32"),
        MaterialRows: T.Tensor((material_row_count,), "int32"),
        GeometryTable: T.Tensor((packs, template_count, 16, storage_pack), "float16"),
        MaterialTemplates: T.Tensor(
            (packs, material_count, 8, storage_pack), "float32"
        ),
        Volumes: T.Tensor((packs, max(1, nz), storage_pack), "float32"),
        Prior: T.Tensor((packs, max(1, npv), storage_pack), dtype),
        Valid: T.Tensor((packs, max(1, ne), storage_pack), "uint8"),
        ContactData: T.Tensor((packs, cap, 16, storage_pack), "float32"),
        ContactResponse: T.Tensor((packs, cap, 5, storage_pack), "float32"),
        ContactH: T.Tensor((packs, n, 6, storage_pack), "float32"),
        ContactPrevious: T.Tensor(
            (packs, contact_incidences, 2, storage_pack), "float32"
        ),
        color: T.int32,
    ):
        with T.Kernel(blocks, packs * slices, threads=block_threads) as (
            bx,
            world_group,
        ):
            wp = world_group // slices
            world_base = (world_group % slices) * world_tile
            Geo = T.alloc_shared((table_capacity, 16, world_tile), "float16")
            Mat = T.alloc_shared((16, 8, world_tile), "float32")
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
                if wp * storage_pack + w < worlds and vertex >= 0:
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
                if vertex < n and wp * storage_pack + w < worlds:
                    Factors[wp, vertex, w] = 1.0
            for kind in T.unroll(3, explicit=True):
                for window in T.serial(
                    Ranges[color, bx, kind, 0], Ranges[color, bx, kind, 1]
                ):
                    for row, f, lane in T.Parallel(table_capacity, 16, world_tile):
                        if row < TemplateWindows[window, 3] and f < (
                            5 if kind == 0 else 2 if kind == 1 else 9
                        ):
                            Geo[row, f, lane] = GeometryTable[
                                wp,
                                GeometryRows[TemplateWindows[window, 2] + row],
                                f,
                                world_base + lane,
                            ]
                    for row, f, lane in T.Parallel(16, 8, world_tile):
                        if row < TemplateWindows[window, 5] and f < (
                            2 if kind == 1 else 5
                        ):
                            Mat[row, f, lane] = MaterialTemplates[
                                wp,
                                MaterialRows[TemplateWindows[window, 4] + row],
                                f,
                                world_base + lane,
                            ]
                    for step in T.serial(
                        TemplateWindows[window, 0], TemplateWindows[window, 1]
                    ):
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
                                element = T.alloc_var(
                                    "int32", init=Descriptors[step, 0, v]
                                )
                                degree = 3 if kind == 0 else 4
                                order = T.alloc_var(
                                    "int32", init=Descriptors[step, 1, v]
                                )
                                x = T.alloc_local((4, 3), "float32")
                                numbers = T.alloc_local((21, 1), "float32")
                                corners = T.alloc_local((4, 1), "int32")
                                table_row = T.alloc_var(
                                    "int32", init=TemplateIds[step, v]
                                )
                                load_small_record(
                                    kind,
                                    element,
                                    table_row,
                                    wp,
                                    w,
                                    lane,
                                    Geo,
                                    Mat,
                                    Prior,
                                    Valid,
                                    Volumes,
                                    numbers,
                                    spec,
                                )
                                for j in T.unroll(degree):
                                    corners[j, 0] = Descriptors[step, 6 + j, v]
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
                                hh[a, b] = (
                                    ContactH[wp, vertex, sym_index(a, b, 3), w]
                                    if contact_cached
                                    else 0.0
                                )
                        for p in T.serial(
                            I[layout[Field.contact_offsets] + vertex],
                            I[layout[Field.contact_offsets] + vertex + 1],
                        ):
                            entry = T.alloc_var(
                                "int32", init=I[layout[Field.contact_inc] + p]
                            )
                            if contact_cached:
                                cached_contact(
                                    entry // 4,
                                    entry % 4,
                                    p,
                                    wp,
                                    w,
                                    F,
                                    layout,
                                    ContactData,
                                    ContactResponse,
                                    ContactPrevious,
                                    ff,
                                    hh,
                                )
                            else:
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
                        if contact_cached:
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    if b >= a:
                                        ContactH[wp, vertex, sym_index(a, b, 3), w] = (
                                            hh[a, b]
                                        )
                                    else:
                                        hh[a, b] = hh[b, a]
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
