# ruff: noqa: E741
"""Experimental current-color contact response and incrementally maintained LHS."""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_math import dot
from .precompute_math import sym_index
from .fields import Field


@jit
def make_contact_cache(
    worlds, n, ni, nf, cap, incidences, nc, jobs, layout, stage, storage_pack=8
):
    packs = T.ceildiv(worlds, storage_pack)

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, storage_pack), "int32"),
        AllF: T.Tensor((packs, nf, storage_pack), "float32"),
        AllQ: T.Tensor((packs, n * 3, storage_pack), "float32"),
        AllLam: T.Tensor((packs, cap * 3, storage_pack), "float32"),
        AllKs: T.Tensor((packs, cap, storage_pack), "float32"),
        ContactData: T.Tensor((packs, cap, 16, storage_pack), "float32"),
        ContactResponse: T.Tensor((packs, cap, 5, storage_pack), "float32"),
        ContactH: T.Tensor((packs, n, 6, storage_pack), "float32"),
        ContactPrevious: T.Tensor((packs, incidences, 2, storage_pack), "float32"),
        ContactJobs: T.Tensor((nc, jobs), "int32"),
        ContactBranches: T.Tensor((packs, cap, 4, storage_pack), "int32"),
        color: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(max(cap, n, incidences) if stage == "prepare" else jobs, 16),
            packs,
        ) as (bx, wp):
            for v, w in T.Parallel(16, storage_pack):
                idx = bx * 16 + v
                if wp * storage_pack + w < worlds:
                    if stage == "prepare":
                        if idx < n:
                            for k in T.unroll(6):
                                ContactH[wp, idx, k, w] = 0.0
                        if idx < incidences:
                            for k in T.unroll(2):
                                ContactPrevious[wp, idx, k, w] = 0.0
                        if idx < cap:
                            old = T.alloc_local((3,), "float32")
                            normal = T.alloc_local((3,), "float32")
                            for k in T.unroll(3):
                                old[k] = 0.0
                            for j in T.unroll(4):
                                vertex = AllI[
                                    wp, layout[Field.contact_ids] + 4 * idx + j, w
                                ]
                                if vertex >= 0:
                                    weight = AllF[
                                        wp,
                                        layout[Field.contact_weights] + 4 * idx + j,
                                        w,
                                    ]
                                    for k in T.unroll(3):
                                        old[k] += (
                                            weight
                                            * AllF[
                                                wp,
                                                layout[Field.old_q] + 3 * vertex + k,
                                                w,
                                            ]
                                        )
                            for k in T.unroll(3):
                                ContactData[wp, idx, k, w] = old[k]
                                normal[k] = AllF[
                                    wp, layout[Field.contact_normals] + 3 * idx + k, w
                                ]
                                ContactData[wp, idx, 3 + k, w] = normal[k]
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    if b >= a:
                                        ContactData[
                                            wp, idx, 6 + sym_index(a, b, 3), w
                                        ] = normal[a] * normal[b]
                            ContactData[wp, idx, 12, w] = AllF[
                                wp, layout[Field.contact_params] + 7 * idx + 1, w
                            ]
                            ContactData[wp, idx, 13, w] = (
                                AllF[wp, layout[Field.contact_params] + 7 * idx + 2, w]
                                / AllF[wp, layout[Field.dt], w]
                            )
                            ContactData[wp, idx, 14, w] = (
                                AllF[wp, layout[Field.contact_params] + 7 * idx + 4, w]
                                * AllF[
                                    wp, layout[Field.contact_params] + 7 * idx + 3, w
                                ]
                            )
                            ContactData[wp, idx, 15, w] = AllF[
                                wp, layout[Field.contact_params] + 7 * idx + 5, w
                            ]
                    else:
                        if idx < jobs:
                            e = ContactJobs[color, idx]
                            if e >= 0:
                                x = T.alloc_local((3,), "float32")
                                slip = T.alloc_local((3,), "float32")
                                normal = T.alloc_local((3,), "float32")
                                lam = T.alloc_local((3,), "float32")
                                tangent = T.alloc_local((3,), "float32")
                                fc = T.alloc_local((3,), "float32")
                                for k in T.unroll(3):
                                    x[k] = 0.0
                                for j in T.unroll(4):
                                    vertex = AllI[
                                        wp, layout[Field.contact_ids] + 4 * e + j, w
                                    ]
                                    if vertex >= 0:
                                        weight = AllF[
                                            wp,
                                            layout[Field.contact_weights] + 4 * e + j,
                                            w,
                                        ]
                                        for k in T.unroll(3):
                                            x[k] += weight * AllQ[wp, 3 * vertex + k, w]
                                for k in T.unroll(3):
                                    slip[k] = (
                                        x[k]
                                        - ContactData[wp, e, k, w]
                                        - AllF[
                                            wp,
                                            layout[Field.contact_slip_offset]
                                            + 3 * e
                                            + k,
                                            w,
                                        ]
                                    )
                                    normal[k] = ContactData[wp, e, 3 + k, w]
                                    lam[k] = AllLam[wp, 3 * e + k, w]
                                depth = ContactData[wp, e, 15, w] - dot(normal, x)
                                kn = AllKs[wp, e, w]
                                mu = ContactData[wp, e, 12, w]
                                eta = ContactData[wp, e, 13, w]
                                eff = T.if_then_else(
                                    depth < 0, depth, depth - ContactData[wp, e, 14, w]
                                )
                                oldn = dot(lam, normal)
                                fn = T.max(0.0, oldn + kn * eff)
                                ns = dot(normal, slip)
                                for k in T.unroll(3):
                                    tangent[k] = (
                                        lam[k]
                                        - normal[k] * oldn
                                        - kn * (slip[k] - normal[k] * ns)
                                    )
                                length = T.sqrt(dot(tangent, tangent))
                                limit = mu * fn
                                if length > limit and length > 0:
                                    for k in T.unroll(3):
                                        tangent[k] *= limit / length
                                for k in T.unroll(3):
                                    fc[k] = normal[k] * fn + tangent[k]
                                active = dot(fc, normal) > 0
                                ContactResponse[wp, e, 3, w] = T.if_then_else(
                                    active and mu > 0, kn, 0.0
                                )
                                ContactResponse[wp, e, 4, w] = T.if_then_else(
                                    active,
                                    T.if_then_else(mu > 0, 0.0, kn)
                                    + T.if_then_else(ns < 0, eta, 0.0),
                                    0.0,
                                )
                                for k in T.unroll(3):
                                    if active and ns < 0:
                                        fc[k] += (-eta * ns) * normal[k]
                                    ContactResponse[wp, e, k, w] = fc[k]
                                ContactBranches[wp, e, 0, w] = T.int32(depth < 0)
                                ContactBranches[wp, e, 1, w] = T.int32(
                                    length > limit and length > 0
                                )
                                ContactBranches[wp, e, 2, w] = T.int32(active)
                                ContactBranches[wp, e, 3, w] = T.int32(ns < 0)

    return main


@T.macro
def cached_contact(e, slot, p, wp, w, F, layout, Data, Response, Previous, force, h):
    weight = F[layout[Field.contact_weights] + 4 * e + slot]
    for k in T.unroll(3):
        force[k] += weight * Response[wp, e, k, w]
    alpha = weight * weight * Response[wp, e, 3, w]
    beta = weight * weight * Response[wp, e, 4, w]
    da = alpha - Previous[wp, p, 0, w]
    db = beta - Previous[wp, p, 1, w]
    if da != 0.0:
        for a in T.unroll(3):
            h[a, a] += da
    if db != 0.0:
        for a in T.unroll(3):
            for b in T.unroll(3):
                if b >= a:
                    h[a, b] += db * Data[wp, e, 6 + sym_index(a, b, 3), w]
    if da != 0.0 or db != 0.0:
        Previous[wp, p, 0, w] = alpha
        Previous[wp, p, 1, w] = beta


@jit
def make_contact_cache_verify(worlds, n, ni, nf, cap, layout, storage_pack=8):
    from .tile_math import contact

    packs = T.ceildiv(worlds, storage_pack)

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, storage_pack), "int32"),
        AllF: T.Tensor((packs, nf, storage_pack), "float32"),
        AllQ: T.Tensor((packs, n * 3, storage_pack), "float32"),
        AllKs: T.Tensor((packs, cap, storage_pack), "float32"),
        AllLam: T.Tensor((packs, cap * 3, storage_pack), "float32"),
        ContactResponse: T.Tensor((packs, cap, 5, storage_pack), "float32"),
        ContactH: T.Tensor((packs, n, 6, storage_pack), "float32"),
        ContactBranches: T.Tensor((packs, cap, 4, storage_pack), "int32"),
        Error: T.Tensor((8,), "float32"),
        color: T.int32,
    ):
        with T.Kernel(T.ceildiv(n, 16), packs) as (bx, wp):
            for v, w in T.Parallel(16, storage_pack):
                vertex = bx * 16 + v
                if vertex < n and wp * storage_pack + w < worlds:
                    if (
                        AllI[wp, layout[Field.particle_colors] + vertex, w] == color
                        and (AllI[wp, layout[Field.particle_flags] + vertex, w] & 1)
                        != 0
                        and AllF[wp, layout[Field.particle_mass] + vertex, w] != 0
                    ):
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
                        f = T.alloc_local((3,), "float32")
                        g = T.alloc_local((3,), "float32")
                        h = T.alloc_local((3, 3), "float32")
                        branches = T.alloc_local((4,), "int32")

                        for a in T.unroll(3):
                            f[a] = 0.0
                            g[a] = 0.0
                            for b in T.unroll(3):
                                h[a, b] = 0.0
                        first = T.alloc_var(
                            "int32", init=I[layout[Field.contact_offsets] + vertex]
                        )
                        count = T.alloc_var(
                            "int32",
                            init=I[layout[Field.contact_offsets] + vertex + 1] - first,
                        )
                        for index in T.serial(0, count):
                            entry = I[layout[Field.contact_inc] + first + index]
                            e = entry // 4
                            slot = entry % 4
                            contact(
                                e,
                                slot,
                                I,
                                F,
                                Q,
                                L,
                                K,
                                F[layout[Field.dt]],
                                f,
                                h,
                                branches,
                                static_layout=layout,
                            )
                            weight = F[layout[Field.contact_weights] + 4 * e + slot]
                            for k in T.unroll(3):
                                g[k] += weight * ContactResponse[wp, e, k, w]
                            for k in T.unroll(4):
                                if branches[k] != ContactBranches[wp, e, k, w]:
                                    T.atomic_add(Error[4], 1.0)
                            T.atomic_add(Error[5], T.float32(branches[2]))
                            T.atomic_add(Error[6], T.float32(branches[3]))
                            T.atomic_add(Error[7], 1.0)
                        hs = T.alloc_var("float32", init=1.0)
                        fs = T.alloc_var("float32", init=1.0)
                        for a in T.unroll(3):
                            fs = T.max(fs, T.abs(f[a]))
                            for b in T.unroll(3):
                                hs = T.max(hs, T.abs(h[a, b]))
                        for a in T.unroll(3):
                            T.atomic_max(Error[0], T.abs(f[a] - g[a]))
                            T.atomic_max(Error[1], T.abs(f[a] - g[a]) / fs)
                            for b in T.unroll(3):
                                error = T.abs(
                                    h[a, b]
                                    - ContactH[wp, vertex, sym_index(a, b, 3), w]
                                )
                                T.atomic_max(Error[2], error)
                                T.atomic_max(Error[3], error / hs)

    return main
