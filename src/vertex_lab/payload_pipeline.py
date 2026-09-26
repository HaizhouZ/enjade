# ruff: noqa: E741
"""Experimental small-table loop with private dynamic-input lookahead."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import membrane, bending, tet, contact, determinant
from .contact_cache import cached_contact
from .precompute_math import sym_index
from .world_pack_plan import PACK, VERTICES
from .small_table_prepare import load_small_record
from .private_payload import request_payload


@jit
def make_private_payload_local(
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
    index_lookahead: bool = True,
    boundary_lookahead: bool = False,
    contact_lookahead: bool = False,
    payload_at_cut: bool = True,
):
    if boundary_lookahead or contact_lookahead or not index_lookahead:
        raise ValueError("Payload experiment uses the verified index-only layout")
    if boundary_lookahead and not index_lookahead:
        raise ValueError("Boundary prefetch requires within-kind prefetch")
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
            pending = T.alloc_fragment((7, vertices, world_tile), "int32")
            next_pending = T.alloc_fragment((7, vertices, world_tile), "int32")
            contact_head = T.alloc_fragment((3, vertices, world_tile), "int32")
            for v, lane in T.Parallel(vertices, world_tile):
                for j in T.unroll(7):
                    pending[j, v, lane] = 0
                for j in T.unroll(3):
                    contact_head[j, v, lane] = 0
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
            if boundary_lookahead:
                for v, lane in T.Parallel(vertices, world_tile):
                    initial = T.alloc_local((7,), "int32")
                    begin_window = Ranges[color, bx, 0, 0]
                    end_window = Ranges[color, bx, 2, 1]
                    if begin_window < end_window:
                        first_step = T.alloc_var(
                            "int32", init=TemplateWindows[begin_window, 0]
                        )
                        initial[0] = Descriptors[first_step, 0, v]
                        initial[1] = Descriptors[first_step, 1, v]
                        initial[2] = TemplateIds[first_step, v]
                        for j in T.unroll(4):
                            initial[3 + j] = Descriptors[first_step, 6 + j, v]
                        for j in T.unroll(7):
                            pending[j, v, lane] = initial[j]
            if contact_lookahead:
                for v, lane in T.Parallel(vertices, world_tile):
                    initial_contact = T.alloc_local((3,), "int32")
                    w = world_base + lane
                    vertex = Jobs[color, bx, v]
                    if wp * storage_pack + w < worlds and vertex >= 0:
                        begin_contact = T.alloc_var(
                            "int32",
                            init=AllI[wp, layout[Field.contact_offsets] + vertex, w],
                        )
                        end_contact = T.alloc_var(
                            "int32",
                            init=AllI[
                                wp, layout[Field.contact_offsets] + vertex + 1, w
                            ],
                        )
                        initial_contact[0] = begin_contact
                        initial_contact[1] = end_contact
                        initial_contact[2] = 0
                        if begin_contact < end_contact:
                            initial_contact[2] = AllI[
                                wp, layout[Field.contact_inc] + begin_contact, w
                            ]
                        for j in T.unroll(3):
                            contact_head[j, v, lane] = initial_contact[j]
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
                    for v, lane in T.Parallel(vertices, world_tile):
                        w = world_base + lane
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        origin = T.alloc_local((3,), "float32")
                        head = T.alloc_local((7,), "int32")
                        current = T.alloc_local((7,), "int32")
                        active = T.alloc_var("int32", init=enabled[v, lane])
                        first = T.alloc_var("int32", init=TemplateWindows[window, 0])
                        last = T.alloc_var("int32", init=TemplateWindows[window, 1])
                        for k in T.unroll(3):
                            ff[k] = acc_f[k, v, lane]
                            origin[k] = center[k, v, lane]
                            for j in T.unroll(3):
                                hh[k, j] = acc_h[k, j, v, lane]
                        next_meta = T.alloc_local((7,), "int32")
                        data = T.alloc_local((19,), "float32")
                        issued = T.alloc_local((1,), "int32")
                        for j in T.unroll(7):
                            head[j] = 0
                            current[j] = 0
                        for j in T.unroll(19):
                            data[j] = 0.0
                        if first < last:
                            current[0] = Descriptors[first, 0, v]
                            current[1] = Descriptors[first, 1, v]
                            current[2] = TemplateIds[first, v]
                            for j in T.unroll(3 if kind == 0 else 4):
                                current[3 + j] = Descriptors[first, 6 + j, v]
                            request_payload(
                                (
                                    kind,
                                    current,
                                    wp,
                                    w,
                                    lane,
                                    AllQ,
                                    Prior,
                                    Valid,
                                    Volumes,
                                    Mat,
                                    data,
                                    issued,
                                    spec,
                                    active != 0,
                                )
                            )
                        if first + 1 < last:
                            head[0] = Descriptors[first + 1, 0, v]
                            head[1] = Descriptors[first + 1, 1, v]
                            head[2] = TemplateIds[first + 1, v]
                            for j in T.unroll(3 if kind == 0 else 4):
                                head[3 + j] = Descriptors[first + 1, 6 + j, v]
                        for step in T.serial(first, last):
                            for j in T.unroll(7):
                                next_meta[j] = head[j]
                            if step + 2 < last:
                                head[0] = Descriptors[step + 2, 0, v]
                                head[1] = Descriptors[step + 2, 1, v]
                                head[2] = TemplateIds[step + 2, v]
                                for j in T.unroll(3 if kind == 0 else 4):
                                    head[3 + j] = Descriptors[step + 2, 6 + j, v]
                            issued[0] = 0
                            pipeline = (
                                kind,
                                next_meta,
                                wp,
                                w,
                                lane,
                                AllQ,
                                Prior,
                                Valid,
                                Volumes,
                                Mat,
                                data,
                                issued,
                                spec,
                                active != 0 and step + 1 < last,
                            )
                            if active != 0 and current[0] >= 0:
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
                                element = T.alloc_var("int32", init=current[0])
                                degree = 3 if kind == 0 else 4
                                order = T.alloc_var("int32", init=current[1])
                                x = T.alloc_local((4, 3), "float32")
                                numbers = T.alloc_local((21, 1), "float32")
                                corners = T.alloc_local((4, 1), "int32")
                                table_row = T.alloc_var("int32", init=current[2])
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
                                    dynamic=data,
                                )
                                for j in T.unroll(degree):
                                    corners[j, 0] = current[3 + j]
                                    for k in T.unroll(3):
                                        x[j, k] = T.if_then_else(
                                            j == order,
                                            origin[k],
                                            data[3 * j + k],
                                        )
                                if not payload_at_cut:
                                    request_payload(pipeline)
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
                                        pipeline=pipeline if payload_at_cut else None,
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
                                        pipeline=pipeline if payload_at_cut else None,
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
                                        pipeline=pipeline if payload_at_cut else None,
                                    )
                            if issued[0] == 0:
                                request_payload(pipeline)
                            for j in T.unroll(7):
                                current[j] = next_meta[j]
                        for k in T.unroll(3):
                            next_f[k, v, lane] = ff[k]
                            for j in T.unroll(3):
                                next_h[k, j, v, lane] = hh[k, j]
                    if boundary_lookahead and window + 1 < Ranges[color, bx, 2, 1]:
                        T.copy(next_pending, pending)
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
                        contact_begin = T.alloc_var("int32", init=0)
                        contact_end = T.alloc_var("int32", init=0)
                        next_entry = T.alloc_var("int32", init=0)
                        contact_input = T.alloc_local((3,), "int32")
                        if contact_lookahead:
                            for j in T.unroll(3):
                                contact_input[j] = contact_head[j, v, lane]
                            contact_begin = contact_input[0]
                            contact_end = contact_input[1]
                            next_entry = contact_input[2]
                        else:
                            contact_begin = I[layout[Field.contact_offsets] + vertex]
                            contact_end = I[layout[Field.contact_offsets] + vertex + 1]
                        for p in T.serial(contact_begin, contact_end):
                            entry = T.alloc_var("int32", init=0)
                            if contact_lookahead:
                                entry = next_entry
                                if p + 1 < contact_end:
                                    next_entry = I[layout[Field.contact_inc] + p + 1]
                            else:
                                entry = I[layout[Field.contact_inc] + p]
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
