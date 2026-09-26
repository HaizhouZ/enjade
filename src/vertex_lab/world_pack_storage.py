# ruff: noqa: E741
"""Experimental numeric storage, retaining the original pipelined local schedule.

Independent world dictionaries; low precision affects storage only. The FP32
control uses the same dictionary/gradient reconstruction with exact geometry.
"""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import membrane, bending, tet, contact, determinant
from .world_pack_plan import PACK, VERTICES


@T.macro
def load_storage_numeric(
    kind,
    step,
    limit,
    wp,
    worlds,
    width,
    Entries,
    AllF,
    numeric,
    spec,
    low_precision,
    MaterialIds,
    MaterialTable,
    Geometry,
    Prior,
    Valid,
):
    for f, v, w in T.Parallel(width, VERTICES, PACK):
        numeric[f, v, w] = 0.0
        if step < limit and wp * PACK + w < worlds and Entries[step, v] >= 0:
            e = Entries[step, v] // (3 if kind == 0 else 4)
            if kind == 0:
                if f < 3:
                    mid = T.int32(MaterialIds[wp, e, w])
                    numeric[f, v, w] = MaterialTable[wp, mid * 3 + f, w]
                elif f < 7:
                    numeric[f, v, w] = T.float32(Geometry[wp, e * 4 + f - 3, w]) * (
                        spec[7] if low_precision else 1.0
                    )
                elif f == 7:
                    numeric[f, v, w] = T.float32(Geometry[wp, spec[0] * 4 + e, w]) * (
                        spec[8] if low_precision else 1.0
                    )
                elif f < 11:
                    numeric[f, v, w] = T.float32(Prior[wp, e * 3 + f - 8, w]) + (
                        T.float32(f == 8 or f == 10) if low_precision else 0.0
                    )
            elif kind == 1:
                if f < 2:
                    mid = T.int32(MaterialIds[wp, spec[0] + e, w])
                    numeric[f, v, w] = MaterialTable[wp, spec[3] * 3 + mid * 2 + f, w]
                elif f == 2:
                    numeric[f, v, w] = T.float32(Geometry[wp, spec[0] * 5 + e, w]) * (
                        spec[9] if low_precision else 1.0
                    )
                elif f == 3:
                    numeric[f, v, w] = T.float32(
                        Geometry[wp, spec[0] * 5 + spec[1] + e, w]
                    ) * (spec[10] if low_precision else 1.0)
                elif f == 4:
                    numeric[f, v, w] = T.float32(Prior[wp, spec[0] * 3 + e, w]) + (
                        T.float32(Geometry[wp, spec[0] * 5 + spec[1] + e, w]) * spec[10]
                        if low_precision
                        else 0.0
                    )
                elif f == 5:
                    numeric[f, v, w] = T.float32(Valid[wp, e, w])
            else:
                if f < 3:
                    mid = T.int32(MaterialIds[wp, spec[0] + spec[1] + e, w])
                    numeric[f, v, w] = MaterialTable[
                        wp, spec[3] * 3 + spec[4] * 2 + mid * 3 + f, w
                    ]
                else:
                    numeric[f, v, w] = T.float32(
                        Geometry[wp, spec[0] * 5 + spec[1] * 2 + e * 9 + f - 3, w]
                    ) * (spec[11] if low_precision else 1.0)


@jit
def make_storage_local(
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
            for kind in T.unroll(3, explicit=True):
                width = 12
                numeric = T.alloc_fragment((width, VERTICES, PACK), "float32")
                current_numeric = T.alloc_fragment((width, VERTICES, PACK), "float32")
                load_storage_numeric(
                    kind,
                    Ranges[color, bx, kind, 0],
                    Ranges[color, bx, kind, 1],
                    wp,
                    worlds,
                    width,
                    Entries,
                    AllF,
                    numeric,
                    spec,
                    low_precision,
                    MaterialIds,
                    MaterialTable,
                    Geometry,
                    Prior,
                    Valid,
                )
                for iteration in T.Pipelined(
                    Ranges[color, bx, kind, 1] - Ranges[color, bx, kind, 0],
                    stage=[0, 1, 1, 1, 1, 1],
                    order=[0, 1, 2, 3, 4, 5],
                ):
                    step = Ranges[color, bx, kind, 0] + iteration
                    # World lanes read adjacent floats for each shared corner.
                    for j, k, v, w in T.Parallel(
                        3, 3, VERTICES, PACK, prefer_async=True
                    ):
                        coords[j, k, v, w] = AllQ[wp, Neighbors[step, j, v] * 3 + k, w]
                    T.copy(numeric, current_numeric)
                    load_storage_numeric(
                        kind,
                        step + 1,
                        Ranges[color, bx, kind, 1],
                        wp,
                        worlds,
                        width,
                        Entries,
                        AllF,
                        numeric,
                        spec,
                        low_precision,
                        MaterialIds,
                        MaterialTable,
                        Geometry,
                        Prior,
                        Valid,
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
                            numbers = T.alloc_local((width, 1), "float32")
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
                            for f in T.unroll(width):
                                numbers[f, 0] = current_numeric[f, v, w]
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
                                    state_record=(
                                        Volumes,
                                        Prior,
                                        wp,
                                        w,
                                        nt * 3 + ne,
                                        low_precision,
                                    ),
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


@jit
def make_storage_encode(
    worlds: int, nf: int, layout: tuple, spec: tuple, low_precision: bool, stage: str,
    storage_pack: int = PACK,
):
    """GPU conversion: rest at setup/edit, prior once per physical substep.

    The diagnostic still retains the original AllF for comparison and prepare.
    Conversion has no CPU numerical fallback and no saturation/clamping.
    """
    if storage_pack <= 0:
        raise ValueError("Storage pack must be positive")
    assert stage in ("rest", "prior")
    packs = (worlds + storage_pack - 1) // storage_pack
    nt, ne, nz, ct, ce, cz, id_dtype = spec[:7]
    scales = spec[7:]
    ng, npv = nt * 5 + ne * 2 + nz * 9, nt * 3 + ne + nz * 6
    dtype = "float16" if low_precision else "float32"
    work = ng if stage == "rest" else max(npv, ne, nz)

    @T.prim_func
    def main(
        AllF: T.Tensor((packs, nf, storage_pack), "float32"),
        Geometry: T.Tensor((packs, max(1, ng), storage_pack), dtype),
        Prior: T.Tensor((packs, max(1, npv), storage_pack), dtype),
        Valid: T.Tensor((packs, max(1, ne), storage_pack), "uint8"),
        Volumes: T.Tensor((packs, max(1, nz), storage_pack), "float32"),
    ):
        with T.Kernel(T.ceildiv(max(1, work), VERTICES), packs) as (bx, wp):
            for v, w in T.Parallel(VERTICES, storage_pack):
                e = bx * VERTICES + v
                if wp * storage_pack + w < worlds:
                    if stage == "rest":
                        if e < nt * 4:
                            Geometry[wp, e, w] = AllF[
                                wp, layout[Field.tri_poses] + e, w
                            ] / (scales[0] if low_precision else 1.0)
                        elif e < nt * 5:
                            Geometry[wp, e, w] = AllF[
                                wp, layout[Field.tri_areas] + e - nt * 4, w
                            ] / (scales[1] if low_precision else 1.0)
                        elif e < nt * 5 + ne:
                            Geometry[wp, e, w] = AllF[
                                wp, layout[Field.edge_rest_length] + e - nt * 5, w
                            ] / (scales[2] if low_precision else 1.0)
                        elif e < nt * 5 + ne * 2:
                            Geometry[wp, e, w] = AllF[
                                wp, layout[Field.edge_rest_angle] + e - nt * 5 - ne, w
                            ] / (scales[3] if low_precision else 1.0)
                        elif e < ng:
                            Geometry[wp, e, w] = AllF[
                                wp, layout[Field.tet_poses] + e - nt * 5 - ne * 2, w
                            ] / (scales[4] if low_precision else 1.0)
                    else:
                        if e < nt * 3:
                            Prior[wp, e, w] = AllF[
                                wp, layout[Field.prior_tri_metric] + e, w
                            ] - (T.float32(e % 3 != 1) if low_precision else 0.0)
                        elif e < nt * 3 + ne:
                            edge = e - nt * 3
                            Prior[wp, e, w] = AllF[
                                wp, layout[Field.prior_edge_angle] + edge * 2, w
                            ] - (
                                T.float32(Geometry[wp, nt * 5 + ne + edge, w])
                                * scales[3]
                                if low_precision
                                else 0.0
                            )
                        elif e < npv:
                            item = e - nt * 3 - ne
                            Prior[wp, e, w] = AllF[
                                wp,
                                layout[Field.prior_tet_state]
                                + item // 6 * 19
                                + 13
                                + item % 6,
                                w,
                            ] - (
                                T.float32(
                                    item % 6 == 0 or item % 6 == 3 or item % 6 == 5
                                )
                                if low_precision
                                else 0.0
                            )
                        if e < ne:
                            Valid[wp, e, w] = T.uint8(
                                AllF[wp, layout[Field.prior_edge_angle] + e * 2 + 1, w]
                            )
                        if e < nz:
                            Volumes[wp, e, w] = AllF[
                                wp, layout[Field.prior_tet_state] + e * 19, w
                            ]

    return main


@jit
def make_storage_compare(
    worlds: int, count: int, storage_pack: int = PACK, reference_pack: int = PACK
):
    """GPU max/RMS difference and finite counts; no host physics validation."""
    if storage_pack <= 0 or reference_pack <= 0:
        raise ValueError("Storage packs must be positive")
    packs = (worlds + storage_pack - 1) // storage_pack
    reference_packs = (worlds + reference_pack - 1) // reference_pack

    @T.prim_func
    def main(
        A: T.Tensor((reference_packs, count, reference_pack), "float32"),
        B: T.Tensor((packs, count, storage_pack), "float32"),
        Error: T.Tensor((5,), "float32"),
    ):
        with T.Kernel(T.ceildiv(count * storage_pack, 128), packs) as (bx, wp):
            diff = T.alloc_fragment((128,), "float32")
            sq = T.alloc_fragment((128,), "float32")
            magnitude = T.alloc_fragment((128,), "float32")
            invalid = T.alloc_fragment((128,), "float32")
            zeros = T.alloc_fragment((128,), "float32")
            reduced = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(128):
                item = bx * 128 + lane
                diff[lane] = 0.0
                sq[lane] = 0.0
                magnitude[lane] = 0.0
                invalid[lane] = 0.0
                zeros[lane] = 0.0
                if item < count * storage_pack and wp * storage_pack + item % storage_pack < worlds:
                    a = A[
                        (wp * storage_pack + item % storage_pack) // reference_pack,
                        item // storage_pack,
                        (wp * storage_pack + item % storage_pack) % reference_pack,
                    ]
                    b = B[wp, item // storage_pack, item % storage_pack]
                    value = T.abs(a - b)
                    diff[lane] = T.if_then_else(value <= 3.402823466e38, value, 1e30)
                    sq[lane] = value * value
                    magnitude[lane] = T.abs(a)
                    invalid[lane] = T.if_then_else(value <= 3.402823466e38, 0.0, 1.0)
                    zeros[lane] = T.float32((a == 0.0) != (b == 0.0))
            T.reduce_max(diff, reduced, dim=0)
            for result in T.Parallel(1):
                T.atomic_max(Error[0], reduced[result])
            T.reduce_sum(sq, reduced, dim=0)
            for result in T.Parallel(1):
                T.atomic_add(Error[1], reduced[result])
            T.reduce_max(magnitude, reduced, dim=0)
            for result in T.Parallel(1):
                T.atomic_max(Error[2], reduced[result])
            T.reduce_sum(invalid, reduced, dim=0)
            for result in T.Parallel(1):
                T.atomic_add(Error[3], reduced[result])
            T.reduce_sum(zeros, reduced, dim=0)
            for result in T.Parallel(1):
                T.atomic_add(Error[4], reduced[result])

    return main
