"""GPU preparation; none of the raw parameter buffers are local-kernel inputs."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import determinant
from .precompute_math import sym_index


@T.macro
def prepare_fem(
    kind,
    dim,
    e,
    wp,
    w,
    row,
    nt,
    ne,
    Records,
    RecordFlags,
    Shear,
    Geometry,
    Prior,
    Volumes,
    PreparedMaterials,
    mu,
    lam,
    dt,
    offset,
    rb,
):
    ns = dim * (dim + 1) // 2
    g = 4 * e if kind == 0 else nt * 5 + ne * 2 + 9 * e
    prior = 3 * e if kind == 0 else nt * 3 + ne + 6 * e
    measure = T.alloc_var(
        "float32",
        init=Geometry[wp, nt * 4 + e, w] if kind == 0 else Volumes[wp, e, w],
    )
    damp = T.alloc_var("float32", init=PreparedMaterials[wp, row, w, 2])
    eta = T.alloc_var(
        "float32",
        init=T.if_then_else(damp > 0, measure * damp / dt, 0.0),
    )
    kappa = T.alloc_var("float32", init=measure * mu)
    enabled = T.alloc_var("int32", init=T.int32(mu > 0 or lam > 0))
    RecordFlags[wp, offset + e, w] = T.uint8(enabled + 2 * T.int32(damp > 0))
    P = T.alloc_local((dim, dim), "float32")
    M = T.alloc_local((dim, dim), "float32")
    C = T.alloc_local((dim, dim), "float32")
    PC = T.alloc_local((dim, dim), "float32")
    for a in T.unroll(dim):
        for b in T.unroll(dim):
            P[a, b] = Geometry[wp, g + a * dim + b, w]
            C[a, b] = Prior[wp, prior + sym_index(a, b, dim), w]
    for a in T.unroll(dim):
        for b in T.unroll(dim):
            M[a, b] = 0.0
            PC[a, b] = 0.0
            for k in T.unroll(dim):
                M[a, b] += P[a, k] * P[b, k]
                PC[a, b] += P[a, k] * C[k, b]
    total = T.alloc_var("float32", init=0.0)
    for a in T.unroll(dim):
        Shear[wp, (offset + e) * 4 + a + 1, w] = T.if_then_else(
            enabled != 0, kappa * M[a, a], 0.0
        )
        for b in T.unroll(dim):
            total += M[a, b]
            if b >= a:
                old = T.alloc_var("float32", init=0.0)
                for k in T.unroll(dim):
                    old += PC[a, k] * P[b, k]
                Records[wp, rb + sym_index(a, b, dim), w] = T.sqrt(2.0 * eta) * M[a, b]
                Records[wp, rb + ns + sym_index(a, b, dim), w] = (
                    kappa * M[a, b] - 2.0 * eta * old
                )
    Shear[wp, (offset + e) * 4, w] = T.if_then_else(enabled != 0, kappa * total, 0.0)
    ell = T.alloc_var("float32", init=PreparedMaterials[wp, row, w, 3])
    alpha = T.alloc_var("float32", init=PreparedMaterials[wp, row, w, 4])
    if kind == 0:
        delta = T.alloc_var(
            "float32",
            init=P[0, 0] * P[1, 1] - P[0, 1] * P[1, 0],
        )
        Records[wp, rb + 6, w] = delta * delta
        Records[wp, rb + 7, w] = measure * ell
        Records[wp, rb + 8, w] = measure * ell * alpha
    else:
        delta = T.alloc_var("float32", init=determinant(P))
        Records[wp, rb + 12, w] = measure * ell * delta * delta
        Records[wp, rb + 13, w] = measure * ell * alpha * delta


@jit
def make_precompute_prepare(worlds, n, ni, nf, cap, spec, layout, storage_pack=8):
    nt, ne, nz, ct, ce, cz, id_dtype = spec[:7]
    packs = T.ceildiv(worlds, storage_pack)
    ng, npv = nt * 5 + ne * 2 + nz * 9, nt * 3 + ne + nz * 6
    count = nt + ne + nz
    nr = nt * 9 + ne * 4 + nz * 14

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, storage_pack), "int32"),
        AllF: T.Tensor((packs, nf, storage_pack), "float32"),
        MaterialIds: T.Tensor((packs, count, storage_pack), id_dtype),
        PreparedMaterials: T.Tensor((packs, ct + ce + cz, storage_pack, 8), "float32"),
        Geometry: T.Tensor((packs, ng, storage_pack), "float32"),
        Prior: T.Tensor((packs, npv, storage_pack), "float32"),
        Valid: T.Tensor((packs, ne, storage_pack), "uint8"),
        Volumes: T.Tensor((packs, nz, storage_pack), "float32"),
        Records: T.Tensor((packs, nr, storage_pack), "float32"),
        RecordFlags: T.Tensor((packs, count, storage_pack), "uint8"),
        Shear: T.Tensor((packs, count * 4, storage_pack), "float32"),
        ContactPrior: T.Tensor((packs, cap * 3, storage_pack), "float32"),
    ):
        with T.Kernel(T.ceildiv(max(nt, ne, nz, cap), 4), packs) as (bx, wp):
            for v, w in T.Parallel(4, storage_pack):
                e = bx * 4 + v
                if wp * storage_pack + w < worlds:
                    for kind in T.unroll(3, explicit=True):
                        if e < (nt if kind == 0 else ne if kind == 1 else nz):
                            offset = 0 if kind == 0 else nt if kind == 1 else nt + ne
                            rb = (
                                9 * e
                                if kind == 0
                                else nt * 9 + 4 * e
                                if kind == 1
                                else nt * 9 + ne * 4 + 14 * e
                            )
                            row = (
                                0 if kind == 0 else ct if kind == 1 else ct + ce
                            ) + T.int32(MaterialIds[wp, offset + e, w])
                            mu = T.alloc_var(
                                "float32", init=PreparedMaterials[wp, row, w, 0]
                            )
                            lam = T.alloc_var(
                                "float32", init=PreparedMaterials[wp, row, w, 1]
                            )
                            dt = T.alloc_var(
                                "float32", init=AllF[wp, layout[Field.dt], w]
                            )
                            for k in T.unroll(4):
                                Shear[wp, (offset + e) * 4 + k, w] = 0.0
                            if kind == 1:
                                length = Geometry[wp, nt * 5 + e, w]
                                eta = T.alloc_var("float32", init=0.0)
                                if lam > 0 and Valid[wp, e, w] != 0:
                                    eta = lam * length / dt
                                RecordFlags[wp, offset + e, w] = T.uint8(
                                    T.int32(mu > 0)
                                    + 2 * T.int32(lam > 0 and Valid[wp, e, w] != 0)
                                )
                                Records[wp, rb, w] = mu * length
                                Records[wp, rb + 1, w] = eta
                                Records[wp, rb + 2, w] = Geometry[
                                    wp, nt * 5 + ne + e, w
                                ]
                                Records[wp, rb + 3, w] = Prior[wp, nt * 3 + e, w]
                            else:
                                if kind == 0:
                                    prepare_fem(
                                        0,
                                        2,
                                        e,
                                        wp,
                                        w,
                                        row,
                                        nt,
                                        ne,
                                        Records,
                                        RecordFlags,
                                        Shear,
                                        Geometry,
                                        Prior,
                                        Volumes,
                                        PreparedMaterials,
                                        mu,
                                        lam,
                                        dt,
                                        offset,
                                        rb,
                                    )
                                else:
                                    prepare_fem(
                                        2,
                                        3,
                                        e,
                                        wp,
                                        w,
                                        row,
                                        nt,
                                        ne,
                                        Records,
                                        RecordFlags,
                                        Shear,
                                        Geometry,
                                        Prior,
                                        Volumes,
                                        PreparedMaterials,
                                        mu,
                                        lam,
                                        dt,
                                        offset,
                                        rb,
                                    )
                    if e < cap:
                        for k in T.unroll(3):
                            old = T.alloc_var("float32", init=0.0)
                            for j in T.unroll(4):
                                vertex = AllI[
                                    wp, layout[Field.contact_ids] + 4 * e + j, w
                                ]
                                if vertex >= 0:
                                    old += (
                                        AllF[
                                            wp, layout[Field.old_q] + 3 * vertex + k, w
                                        ]
                                        * AllF[
                                            wp,
                                            layout[Field.contact_weights] + 4 * e + j,
                                            w,
                                        ]
                                    )
                            ContactPrior[wp, 3 * e + k, w] = (
                                old
                                + AllF[
                                    wp, layout[Field.contact_slip_offset] + 3 * e + k, w
                                ]
                            )

    return main


@jit
def make_precompute_base(
    worlds, n, nc, blocks, packets, nt, ne, nz, vertices=16, storage_pack=8
):
    packs = T.ceildiv(worlds, storage_pack)

    @T.prim_func
    def main(
        Jobs: T.Tensor((nc, blocks, vertices), "int32"),
        BaseRanges: T.Tensor((nc, blocks, 3, 2), "int32"),
        BaseEntries: T.Tensor((packets, vertices), "int32"),
        Shear: T.Tensor((packs, (nt + ne + nz) * 4, storage_pack), "float32"),
        Base: T.Tensor((packs, n, storage_pack), "float32"),
    ):
        with T.Kernel(blocks * nc, packs) as (bx, wp):
            for v, w in T.Parallel(vertices, storage_pack):
                c, b = bx // blocks, bx % blocks
                vertex = Jobs[c, b, v]
                if vertex >= 0 and wp * storage_pack + w < worlds:
                    value = T.alloc_var("float32", init=0.0)
                    for kind in T.unroll(3, explicit=True):
                        if kind != 1:
                            for step in T.serial(
                                BaseRanges[c, b, kind, 0], BaseRanges[c, b, kind, 1]
                            ):
                                entry = BaseEntries[step, v]
                                degree = 3 if kind == 0 else 4
                                if entry >= 0:
                                    e, corner = entry // degree, entry % degree
                                    value += Shear[
                                        wp,
                                        ((0 if kind == 0 else nt + ne) + e) * 4
                                        + corner,
                                        w,
                                    ]
                    Base[wp, vertex, w] = value

    return main
