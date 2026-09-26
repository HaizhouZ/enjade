# ruff: noqa: E741
"""Experimental metadata/payload/consume pipeline; original per-color map.

All numerical material/contact macros remain shared with the FP32 oracle.
World-adjacent half pairs are copied as opaque32-bit words, decoded at consumption.
No hand-set thread layout, warp role, register cap or device-specific intrinsic.
"""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import membrane, bending, tet, contact, determinant
from .world_pack_plan import PACK, VERTICES


def encoded_value(raw, f, v, w, low_precision):
    if low_precision:
        return T.float32(
            T.reinterpret("float16", T.uint16(raw[f, v, w // 2] >> ((w % 2) * 16)))
        )
    return T.reinterpret("float32", raw[f, v, w])


@T.macro
def prefetch_ids(kind, step, wp, worlds, Entries, MaterialIds, ids, spec):
    for v, w in T.Parallel(VERTICES, PACK):
        e = T.max(Entries[step, v], 0) // (3 if kind == 0 else 4)
        base = 0 if kind == 0 else spec[0] if kind == 1 else spec[0] + spec[1]
        ids[v, w] = T.uint32(MaterialIds[wp, base + e, w])


@T.macro
def prefetch_floats(
    kind,
    step,
    wp,
    worlds,
    Entries,
    ids,
    MaterialTable,
    Valid,
    Volumes,
    params,
    aux,
    spec,
):
    for f, v, w in T.Parallel(2 if kind == 1 else 3, VERTICES, PACK, prefer_async=True):
        params[f, v, w] = MaterialTable[
            wp,
            (
                0
                if kind == 0
                else spec[3] * 3
                if kind == 1
                else spec[3] * 3 + spec[4] * 2
            )
            + T.int32(ids[v, w]) * (2 if kind == 1 else 3)
            + f,
            w,
        ]
    for v, w in T.Parallel(VERTICES, PACK, prefer_async=True):
        e = T.max(Entries[step, v], 0) // 4
        if kind == 2:
            aux[v, w] = Volumes[wp, e, w]
        elif kind == 1:
            aux[v, w] = T.float32(Valid[wp, e, w])
        else:
            aux[v, w] = 0.0


@T.macro
def prefetch_encoded(
    kind, step, wp, worlds, Entries, GWords, PWords, encoded, prior, spec, words
):
    for f, v, w in T.Parallel(
        5 if kind == 0 else 2 if kind == 1 else 9, VERTICES, words, prefer_async=True
    ):
        e = T.max(Entries[step, v], 0) // (3 if kind == 0 else 4)
        if kind == 0:
            encoded[f, v, w] = GWords[
                wp, T.if_then_else(f < 4, e * 4 + f, spec[0] * 4 + e), w
            ]
        elif kind == 1:
            encoded[f, v, w] = GWords[wp, spec[0] * 5 + f * spec[1] + e, w]
        else:
            encoded[f, v, w] = GWords[wp, spec[0] * 5 + spec[1] * 2 + e * 9 + f, w]
    for f, v, w in T.Parallel(
        3 if kind == 0 else 1 if kind == 1 else 6, VERTICES, words, prefer_async=True
    ):
        e = T.max(Entries[step, v], 0) // (3 if kind == 0 else 4)
        if kind == 0:
            prior[f, v, w] = PWords[wp, e * 3 + f, w]
        elif kind == 1:
            prior[f, v, w] = PWords[wp, spec[0] * 3 + e, w]
        else:
            prior[f, v, w] = PWords[wp, spec[0] * 3 + spec[1] + e * 6 + f, w]


@T.macro
def decode_record(
    kind, params, aux, encoded, prior, v, w, spec, low_precision, numbers
):
    if kind == 0:
        for f in T.unroll(3):
            numbers[f, 0] = params[f, v, w]
        for f in T.unroll(4):
            numbers[f + 3, 0] = encoded_value(encoded, f, v, w, low_precision) * (
                spec[7] if low_precision else 1.0
            )
        numbers[7, 0] = encoded_value(encoded, 4, v, w, low_precision) * (
            spec[8] if low_precision else 1.0
        )
        for f in T.unroll(3):
            numbers[f + 8, 0] = encoded_value(prior, f, v, w, low_precision) + (
                T.float32(f != 1) if low_precision else 0.0
            )
    elif kind == 1:
        for f in T.unroll(2):
            numbers[f, 0] = params[f, v, w]
        numbers[2, 0] = encoded_value(encoded, 0, v, w, low_precision) * (
            spec[9] if low_precision else 1.0
        )
        numbers[3, 0] = encoded_value(encoded, 1, v, w, low_precision) * (
            spec[10] if low_precision else 1.0
        )
        numbers[4, 0] = encoded_value(prior, 0, v, w, low_precision) + (
            numbers[3, 0] if low_precision else 0.0
        )
        numbers[5, 0] = aux[v, w]
    else:
        for f in T.unroll(3):
            numbers[f, 0] = params[f, v, w]
        for f in T.unroll(9):
            numbers[f + 3, 0] = encoded_value(encoded, f, v, w, low_precision) * (
                spec[11] if low_precision else 1.0
            )
        numbers[12, 0] = aux[v, w]
        for f in T.unroll(6):
            numbers[f + 13, 0] = encoded_value(prior, f, v, w, low_precision) + (
                T.float32(f == 0 or f == 3 or f == 5) if low_precision else 0.0
            )


@jit
def make_streamline_local(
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
):
    packs = (worlds + PACK - 1) // PACK
    nt, ne, nz, ct, ce, cz, id_dtype = spec[:7]
    ng = nt * 5 + ne * 2 + nz * 9
    npv = nt * 3 + ne + nz * 6
    dtype = "float16" if low_precision else "float32"
    words = PACK // 2 if low_precision else PACK

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, PACK), "int32"),
        AllF: T.Tensor((packs, nf, PACK), "float32"),
        AllQ: T.Tensor((packs, n * 3, PACK), "float32"),
        AllD: T.Tensor((packs, n * 3, PACK), "float32"),
        Factors: T.Tensor((packs, n, PACK), "float32"),
        AllLam: T.Tensor((packs, cap * 3, PACK), "float32"),
        AllKs: T.Tensor((packs, cap, PACK), "float32"),
        Jobs: T.Tensor((nc, blocks, VERTICES), "int32"),
        Ranges: T.Tensor((nc, blocks, 3, 2), "int32"),
        Entries: T.Tensor((packets, VERTICES), "int32"),
        Neighbors: T.Tensor((packets, 3, VERTICES), "int32"),
        MaterialIds: T.Tensor((packs, max(1, nt + ne + nz), PACK), id_dtype),
        MaterialTable: T.Tensor(
            (packs, max(1, ct * 3 + ce * 2 + cz * 3), PACK), "float32"
        ),
        Geometry: T.Tensor((packs, max(1, ng), PACK), dtype),
        Prior: T.Tensor((packs, max(1, npv), PACK), dtype),
        Valid: T.Tensor((packs, max(1, ne), PACK), "uint8"),
        Volumes: T.Tensor((packs, max(1, nz), PACK), "float32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, packs) as (bx, wp):
            acc_f = T.alloc_fragment((3, VERTICES, PACK), "float32")
            acc_h = T.alloc_fragment((3, 3, VERTICES, PACK), "float32")
            next_f = T.alloc_fragment((3, VERTICES, PACK), "float32")
            next_h = T.alloc_fragment((3, 3, VERTICES, PACK), "float32")
            center = T.alloc_fragment((3, VERTICES, PACK), "float32")
            enabled = T.alloc_fragment((VERTICES, PACK), "int32")
            coords = T.alloc_shared((3, 3, VERTICES, PACK), "float32")
            T.clear(acc_f)
            T.clear(acc_h)
            T.clear(center)
            T.clear(enabled)
            for v, w in T.Parallel(VERTICES, PACK):
                vertex = Jobs[color, bx, v]
                if wp * PACK + w < worlds and vertex >= 0:
                    enabled[v, w] = T.int32(
                        (AllI[wp, layout[Field.particle_flags] + vertex, w] & 1) != 0
                        and AllF[wp, layout[Field.particle_mass] + vertex, w] != 0
                    )
                    for k in T.unroll(3):
                        center[k, v, w] = AllQ[wp, 3 * vertex + k, w]
            # Reset every factor exactly once before the separate DAT dispatch.
            for t, w in T.Parallel(T.ceildiv(n, blocks), PACK):
                vertex = bx * T.ceildiv(n, blocks) + t
                if vertex < n and wp * PACK + w < worlds:
                    Factors[wp, vertex, w] = 1.0
            GWords = T.view(Geometry, (packs, max(1, ng), words), "uint32")
            PWords = T.view(Prior, (packs, max(1, npv), words), "uint32")
            for kind in T.unroll(3, explicit=True):
                ids = T.alloc_shared((VERTICES, PACK), "uint32")
                params = T.alloc_shared((3, VERTICES, PACK), "float32")
                aux = T.alloc_shared((VERTICES, PACK), "float32")
                encoded = T.alloc_shared((9, VERTICES, words), "uint32")
                prior = T.alloc_shared((6, VERTICES, words), "uint32")
                for iteration in T.Pipelined(
                    Ranges[color, bx, kind, 1] - Ranges[color, bx, kind, 0],
                    stage=[0, 1, 1, 1, 1, 1, 2, 2, 2],
                    order=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                ):
                    step = Ranges[color, bx, kind, 0] + iteration
                    prefetch_ids(
                        kind, step, wp, worlds, Entries, MaterialIds, ids, spec
                    )
                    for j, k, v, w in T.Parallel(
                        3, 3, VERTICES, PACK, prefer_async=True
                    ):
                        coords[j, k, v, w] = AllQ[wp, Neighbors[step, j, v] * 3 + k, w]
                    prefetch_floats(
                        kind,
                        step,
                        wp,
                        worlds,
                        Entries,
                        ids,
                        MaterialTable,
                        Valid,
                        Volumes,
                        params,
                        aux,
                        spec,
                    )
                    prefetch_encoded(
                        kind,
                        step,
                        wp,
                        worlds,
                        Entries,
                        GWords,
                        PWords,
                        encoded,
                        prior,
                        spec,
                        words,
                    )
                    for v, w in T.Parallel(VERTICES, PACK):
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(3):
                            ff[k] = acc_f[k, v, w]
                            for j in T.unroll(3):
                                hh[k, j] = acc_h[k, j, v, w]
                        if enabled[v, w] != 0 and Entries[step, v] >= 0:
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
                            entry = T.alloc_var("int32", init=Entries[step, v])
                            degree = 3 if kind == 0 else 4
                            order = T.alloc_var("int32", init=entry % degree)
                            x = T.alloc_local((4, 3), "float32")
                            numbers = T.alloc_local((19, 1), "float32")
                            corners = T.alloc_local((4, 1), "int32")
                            for j in T.unroll(degree):
                                corners[j, 0] = T.if_then_else(
                                    j == order,
                                    Jobs[color, bx, v],
                                    Neighbors[
                                        step, T.min(j - T.int32(j > order), 2), v
                                    ],
                                )
                                for k in T.unroll(3):
                                    x[j, k] = T.if_then_else(
                                        j == order,
                                        center[k, v, w],
                                        coords[
                                            T.min(j - T.int32(j > order), 2), k, v, w
                                        ],
                                    )
                            decode_record(
                                kind,
                                params,
                                aux,
                                encoded,
                                prior,
                                v,
                                w,
                                spec,
                                low_precision,
                                numbers,
                            )
                            if kind == 0:
                                membrane(
                                    entry // 3,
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
                                )
                            elif kind == 1:
                                bending(
                                    entry // 4,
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
                                    stream_geometry=False,
                                )
                            else:
                                tet(
                                    entry // 4,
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
                                )
                        for k in T.unroll(3):
                            next_f[k, v, w] = ff[k]
                            for j in T.unroll(3):
                                next_h[k, j, v, w] = hh[k, j]
                    T.copy(next_f, acc_f)
                    T.copy(next_h, acc_h)
            for v, w in T.Parallel(VERTICES, PACK):
                vertex = Jobs[color, bx, v]
                if wp * PACK + w < worlds and vertex >= 0:
                    if enabled[v, w] != 0:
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
                            ff[a] = acc_f[a, v, w] + (
                                (
                                    F[layout[Field.inertia] + 3 * vertex + a]
                                    - center[a, v, w]
                                )
                                * (mass * invdt2)
                                + ff[a]
                            )
                            for b in T.unroll(3):
                                hh[a, b] = (
                                    acc_h[a, b, v, w]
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
