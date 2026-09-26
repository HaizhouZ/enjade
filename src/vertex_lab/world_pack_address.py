# ruff: noqa: E741
"""Isolated pack-relative address experiment; original direct arithmetic/order."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import membrane, bending, tet, contact, determinant
from .world_pack_plan import PACK, VERTICES


@T.macro
def load_address_record(
    kind,
    step,
    v,
    wp,
    w,
    D,
    MaterialIds,
    Materials,
    Geometry,
    Prior,
    Valid,
    Volumes,
    spec,
    low_precision,
    numbers,
):
    e = D[step, 0, v]
    g = D[step, 3, v]
    aux = D[step, 4, v]
    prior = D[step, 5, v]
    material_offset = D[step, 2, v]
    T.assume(material_offset >= 0)
    T.assume(material_offset < spec[0] + spec[1] + spec[2])
    material = (
        0 if kind == 0 else spec[3] if kind == 1 else spec[3] + spec[4]
    ) + T.int32(MaterialIds[wp, material_offset, w])
    # Descriptor construction validates these ranges. TileLang otherwise
    # promotes indices loaded from memory because their ranges are unknown.
    T.assume(g >= 0)
    T.assume(g < spec[0] * 5 + spec[1] * 2 + spec[2] * 9)
    T.assume(aux >= 0)
    T.assume(aux < spec[0] * 5 + spec[1] * 2 + spec[2] * 9)
    T.assume(prior >= 0)
    T.assume(prior < spec[0] * 3 + spec[1] + spec[2] * 6)
    T.assume(e >= 0)
    T.assume(e < (spec[0] if kind == 0 else spec[1] if kind == 1 else spec[2]))
    coefficients = T.alloc_local((4,), "float32")
    for f in T.vectorized(2 if kind == 1 else 4):
        coefficients[f] = Materials[wp, material, w, f]
    for f in T.unroll(2 if kind == 1 else 3):
        numbers[f, 0] = coefficients[f]
    if kind != 1:
        numbers[19, 0] = coefficients[3]
        numbers[20, 0] = Materials[wp, material, w, 4]
    if kind == 0:
        for f in T.unroll(4):
            numbers[3 + f, 0] = T.float32(Geometry[wp, g + f, w]) * (
                spec[7] if low_precision else 1.0
            )
        numbers[7, 0] = T.float32(Geometry[wp, aux, w]) * (
            spec[8] if low_precision else 1.0
        )
        for f in T.unroll(3):
            numbers[8 + f, 0] = 0.0
        if numbers[2, 0] > 0:
            for f in T.unroll(3):
                numbers[8 + f, 0] = T.float32(Prior[wp, prior + f, w]) + (
                    T.float32(f != 1) if low_precision else 0.0
                )
    elif kind == 1:
        numbers[2, 0] = T.float32(Geometry[wp, g, w]) * (
            spec[9] if low_precision else 1.0
        )
        numbers[3, 0] = T.float32(Geometry[wp, aux, w]) * (
            spec[10] if low_precision else 1.0
        )
        numbers[4, 0] = 0.0
        numbers[5, 0] = 0.0
        if numbers[1, 0] > 0:
            numbers[4, 0] = T.float32(Prior[wp, prior, w]) + (
                numbers[3, 0] if low_precision else 0.0
            )
            numbers[5, 0] = T.float32(Valid[wp, e, w])
    else:
        for f in T.unroll(9):
            numbers[3 + f, 0] = T.float32(Geometry[wp, g + f, w]) * (
                spec[11] if low_precision else 1.0
            )
        numbers[12, 0] = Volumes[wp, e, w]
        for f in T.unroll(6):
            numbers[13 + f, 0] = 0.0
        if numbers[2, 0] > 0:
            for f in T.unroll(6):
                numbers[13 + f, 0] = T.float32(Prior[wp, prior + f, w]) + (
                    T.float32(f == 0 or f == 3 or f == 5) if low_precision else 0.0
                )


@jit
def make_address_local(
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
    local_sizes = (
        ni * PACK,
        nf * PACK,
        n * 3 * PACK,
        cap * 3 * PACK,
        (nt + ne + nz) * PACK,
        (ct + ce + cz) * PACK * 8,
        ng * PACK,
        npv * PACK,
        nc * blocks * vertices,
        nc * blocks * 6,
        packets * 10 * vertices,
    )
    if max(local_sizes) + 1024 >= 2**31:
        raise OverflowError("Pack-local/topology index exceeds signed32bit range")

    @T.macro
    def consume_kind(
        kind,
        color,
        bx,
        world_base,
        Ranges,
        Descriptors,
        PAllI,
        PAllF,
        PAllQ,
        PMaterialIds,
        PPreparedMaterials,
        PGeometry,
        PPrior,
        PValid,
        PVolumes,
        enabled,
        center,
        acc_f,
        acc_h,
        next_f,
        next_h,
    ):
        for step in T.serial(Ranges[color, bx, kind, 0], Ranges[color, bx, kind, 1]):
            T.assume(step >= 0)
            T.assume(step < packets)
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
                        PAllI.access_ptr("rw", offset=w),
                        (T.int32(ni),),
                        "int32",
                        strides=(T.int32(PACK),),
                    )
                    F = T.make_tensor(
                        PAllF.access_ptr("rw", offset=w),
                        (T.int32(nf),),
                        "float32",
                        strides=(T.int32(PACK),),
                    )
                    Q = T.make_tensor(
                        PAllQ.access_ptr("rw", offset=w),
                        (T.int32(n), 3),
                        "float32",
                        strides=(T.int32(3 * PACK), T.int32(PACK)),
                    )
                    element = T.alloc_var("int32", init=Descriptors[step, 0, v])
                    degree = 3 if kind == 0 else 4
                    order = T.alloc_var("int32", init=Descriptors[step, 1, v])
                    x = T.alloc_local((4, 3), "float32")
                    numbers = T.alloc_local((21, 1), "float32")
                    corners = T.alloc_local((4, 1), "int32")
                    load_address_record(
                        kind,
                        step,
                        v,
                        0,
                        w,
                        Descriptors,
                        PMaterialIds,
                        PPreparedMaterials,
                        PGeometry,
                        PPrior,
                        PValid,
                        PVolumes,
                        spec,
                        low_precision,
                        numbers,
                    )
                    for j in T.unroll(degree):
                        corner_vertex = Descriptors[step, 6 + j, v]
                        T.assume(corner_vertex >= 0)
                        T.assume(corner_vertex < n)
                        corners[j, 0] = corner_vertex
                        for k in T.unroll(3):
                            x[j, k] = T.if_then_else(
                                j == order,
                                center[k, v, lane],
                                PAllQ[0, corner_vertex * 3 + k, w],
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

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, PACK), "int32"),
        AllF: T.Tensor((packs, nf, PACK), "float32"),
        AllQ: T.Tensor((packs, n * 3, PACK), "float32"),
        AllD: T.Tensor((packs, n * 3, PACK), "float32"),
        Factors: T.Tensor((packs, n, PACK), "float32"),
        AllLam: T.Tensor((packs, cap * 3, PACK), "float32"),
        AllKs: T.Tensor((packs, cap, PACK), "float32"),
        Jobs: T.Tensor((T.int32(nc), blocks, vertices), "int32"),
        Ranges: T.Tensor((T.int32(nc), blocks, 3, 2), "int32"),
        Entries: T.Tensor((packets, vertices), "int32"),
        Descriptors: T.Tensor((T.int32(packets), 10, vertices), "int32"),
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
            T.assume(color >= 0)
            T.assume(color < nc)
            wp = world_group // slices
            world_base = (world_group % slices) * world_tile
            PAllI = T.make_tensor(
                AllI.access_ptr("rw", offset=T.int64(wp) * (ni) * PACK),
                (T.int32(1), ni, PACK),
                "int32",
            )
            PAllF = T.make_tensor(
                AllF.access_ptr("rw", offset=T.int64(wp) * (nf) * PACK),
                (T.int32(1), nf, PACK),
                "float32",
            )
            PAllQ = T.make_tensor(
                AllQ.access_ptr("rw", offset=T.int64(wp) * (n * 3) * PACK),
                (T.int32(1), n * 3, PACK),
                "float32",
            )
            PAllD = T.make_tensor(
                AllD.access_ptr("rw", offset=T.int64(wp) * (n * 3) * PACK),
                (T.int32(1), n * 3, PACK),
                "float32",
            )
            PFactors = T.make_tensor(
                Factors.access_ptr("rw", offset=T.int64(wp) * (n) * PACK),
                (T.int32(1), n, PACK),
                "float32",
            )
            PAllLam = T.make_tensor(
                AllLam.access_ptr("rw", offset=T.int64(wp) * (cap * 3) * PACK),
                (T.int32(1), cap * 3, PACK),
                "float32",
            )
            PAllKs = T.make_tensor(
                AllKs.access_ptr("rw", offset=T.int64(wp) * (cap) * PACK),
                (T.int32(1), cap, PACK),
                "float32",
            )
            PMaterialIds = T.make_tensor(
                MaterialIds.access_ptr(
                    "rw", offset=T.int64(wp) * (max(1, nt + ne + nz)) * PACK
                ),
                (T.int32(1), max(1, nt + ne + nz), PACK),
                id_dtype,
            )
            PPreparedMaterials = T.make_tensor(
                PreparedMaterials.access_ptr(
                    "rw", offset=T.int64(wp) * (ct + ce + cz) * PACK * 8
                ),
                (T.int32(1), ct + ce + cz, PACK, 8),
                "float32",
            )
            PGeometry = T.make_tensor(
                Geometry.access_ptr("rw", offset=T.int64(wp) * (max(1, ng)) * PACK),
                (T.int32(1), max(1, ng), PACK),
                dtype,
            )
            PPrior = T.make_tensor(
                Prior.access_ptr("rw", offset=T.int64(wp) * (max(1, npv)) * PACK),
                (T.int32(1), max(1, npv), PACK),
                dtype,
            )
            PValid = T.make_tensor(
                Valid.access_ptr("rw", offset=T.int64(wp) * (max(1, ne)) * PACK),
                (T.int32(1), max(1, ne), PACK),
                "uint8",
            )
            PVolumes = T.make_tensor(
                Volumes.access_ptr("rw", offset=T.int64(wp) * (max(1, nz)) * PACK),
                (T.int32(1), max(1, nz), PACK),
                "float32",
            )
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
                T.assume(vertex >= -1)
                T.assume(vertex < n)
                if wp * PACK + w < worlds and vertex >= 0:
                    enabled[v, lane] = T.int32(
                        (PAllI[0, layout[Field.particle_flags] + vertex, w] & 1) != 0
                        and PAllF[0, layout[Field.particle_mass] + vertex, w] != 0
                    )
                    for k in T.unroll(3):
                        center[k, v, lane] = PAllQ[0, 3 * vertex + k, w]
            # Reset every factor exactly once before the separate DAT dispatch.
            for t, lane in T.Parallel(T.ceildiv(n, blocks), world_tile):
                w = world_base + lane
                vertex = bx * T.ceildiv(n, blocks) + t
                if vertex < n and wp * PACK + w < worlds:
                    PFactors[0, vertex, w] = 1.0
            consume_kind(
                0,
                color,
                bx,
                world_base,
                Ranges,
                Descriptors,
                PAllI,
                PAllF,
                PAllQ,
                PMaterialIds,
                PPreparedMaterials,
                PGeometry,
                PPrior,
                PValid,
                PVolumes,
                enabled,
                center,
                acc_f,
                acc_h,
                next_f,
                next_h,
            )
            consume_kind(
                1,
                color,
                bx,
                world_base,
                Ranges,
                Descriptors,
                PAllI,
                PAllF,
                PAllQ,
                PMaterialIds,
                PPreparedMaterials,
                PGeometry,
                PPrior,
                PValid,
                PVolumes,
                enabled,
                center,
                acc_f,
                acc_h,
                next_f,
                next_h,
            )
            consume_kind(
                2,
                color,
                bx,
                world_base,
                Ranges,
                Descriptors,
                PAllI,
                PAllF,
                PAllQ,
                PMaterialIds,
                PPreparedMaterials,
                PGeometry,
                PPrior,
                PValid,
                PVolumes,
                enabled,
                center,
                acc_f,
                acc_h,
                next_f,
                next_h,
            )
            for v, lane in T.Parallel(vertices, world_tile):
                w = world_base + lane
                vertex = Jobs[color, bx, v]
                T.assume(vertex >= -1)
                T.assume(vertex < n)
                if wp * PACK + w < worlds and vertex >= 0:
                    if enabled[v, lane] != 0:
                        I = T.make_tensor(
                            PAllI.access_ptr("rw", offset=w),
                            (T.int32(ni),),
                            "int32",
                            strides=(T.int32(PACK),),
                        )
                        F = T.make_tensor(
                            PAllF.access_ptr("rw", offset=w),
                            (T.int32(nf),),
                            "float32",
                            strides=(T.int32(PACK),),
                        )
                        Q = T.make_tensor(
                            PAllQ.access_ptr("rw", offset=w),
                            (T.int32(n), 3),
                            "float32",
                            strides=(T.int32(3 * PACK), T.int32(PACK)),
                        )
                        L = T.make_tensor(
                            PAllLam.access_ptr("rw", offset=w),
                            (T.int32(cap), 3),
                            "float32",
                            strides=(T.int32(3 * PACK), T.int32(PACK)),
                        )
                        K = T.make_tensor(
                            PAllKs.access_ptr("rw", offset=w),
                            (T.int32(cap),),
                            "float32",
                            strides=(T.int32(PACK),),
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
                                PAllD[0, 3 * vertex + k, w] += (
                                    cof0 * ff[0] + cof1 * ff[1] + cof2 * ff[2]
                                ) * inv
                    else:
                        for k in T.unroll(3):
                            PAllD[0, 3 * vertex + k, w] = 0.0

    return main
