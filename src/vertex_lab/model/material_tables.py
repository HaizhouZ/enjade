# ruff: noqa: E741
"""Per-world physical-prior quantities, prepared once per physical substep."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.math import prior_membrane_metric, prior_bending_angle, determinant
from vertex_lab.common.fields import Field
from vertex_lab.common.math import signed_floor


@variants((256,))
def material_state_program(tile=256):
    worlds, n, ni, nf = (T.dynamic(x) for x in ("worlds", "n", "ni", "nf"))

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        nt: T.int32,
        ne: T.int32,
        nz: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        with T.Kernel(T.ceildiv(T.max(T.max(nt, ne), T.max(nz, 1)), tile), worlds) as (
            bx,
            world,
        ):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            for j in T.Parallel(tile):
                e = bx * tile + j
                if e < nt:
                    metric = T.alloc_local((3,), "float32")
                    prior_membrane_metric(e, I, F, metric)
                    for k in T.unroll(3):
                        F[I[Field.prior_tri_metric] + 3 * e + k] = metric[k]
                if e < nz:
                    p = T.alloc_local((3, 3), "float32")
                    ep = T.alloc_local((3, 3), "float32")
                    fp = T.alloc_local((3, 3), "float32")
                    for i in T.unroll(3):
                        for k in T.unroll(3):
                            p[i, k] = F[I[Field.tet_poses] + 9 * e + 3 * i + k]
                            ep[i, k] = (
                                F[
                                    I[Field.old_q]
                                    + 3 * I[I[Field.tet_indices] + 4 * e + i + 1]
                                    + k
                                ]
                                - F[
                                    I[Field.old_q]
                                    + 3 * I[I[Field.tet_indices] + 4 * e]
                                    + k
                                ]
                            )
                    F[I[Field.prior_tet_state] + 19 * e] = 1.0 / (determinant(p) * 6.0)
                    for order in T.unroll(4):
                        for k in T.unroll(3):
                            F[I[Field.prior_tet_state] + 19 * e + 1 + 3 * order + k] = (
                                -(p[0, k] + p[1, k] + p[2, k])
                                if order == 0
                                else p[order - 1, k]
                            )
                    for i in T.unroll(3):
                        for k in T.unroll(3):
                            fp[i, k] = (
                                ep[0, k] * p[0, i]
                                + ep[1, k] * p[1, i]
                                + ep[2, k] * p[2, i]
                            )
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            if j >= i:
                                metric_index = i * 3 - i * (i - 1) // 2 + j - i
                                F[
                                    I[Field.prior_tet_state]
                                    + 19 * e
                                    + 13
                                    + metric_index
                                ] = (
                                    fp[i, 0] * fp[j, 0]
                                    + fp[i, 1] * fp[j, 1]
                                    + fp[i, 2] * fp[j, 2]
                                )
                if e < ne:
                    theta = T.alloc_local((1,), "float32")
                    valid = T.alloc_local((1,), "int32")
                    theta[0] = 0.0
                    valid[0] = 0
                    if (
                        I[I[Field.edge_indices] + 4 * e] >= 0
                        and I[I[Field.edge_indices] + 4 * e + 1] >= 0
                    ):
                        prior_bending_angle(e, I, F, theta, valid)
                    F[I[Field.prior_edge_angle] + 2 * e] = theta[0]
                    F[I[Field.prior_edge_angle] + 2 * e + 1] = T.float32(valid[0])

    return main


@T.macro
def checked_float(value, Error):
    encoded = T.alloc_var("float32", init=T.float32(value))
    if not T.abs(encoded) < T.infinity("float32"):
        T.atomic_max(Error[0], 1)
    return encoded


@variants(())
def material_tables_program():
    worlds, ni, nf = (T.dynamic(s) for s in ("worlds", "ni", "nf"))
    geo_counts = tuple(T.dynamic(f"ng{k}") for k in range(3))
    mat_counts = tuple(T.dynamic(f"nm{k}") for k in range(3))

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        Error: T.Tensor((1,), "int32"),
        Geo0: T.Tensor((geo_counts[0], worlds, 4), "float32"),
        Mat0: T.Tensor((mat_counts[0], worlds, 4), "float32"),
        Mat0Tail: T.Tensor((mat_counts[0], worlds, 2), "float32"),
        GRep0: T.Tensor((geo_counts[0],), "int32"),
        MRep0: T.Tensor((mat_counts[0],), "int32"),
        Geo0Tail: T.Tensor((geo_counts[0], worlds), "float32"),
        Geo1: T.Tensor((geo_counts[1], worlds, 2), "float32"),
        Mat1: T.Tensor((mat_counts[1], worlds, 2), "float32"),
        Mat1Tail: T.Tensor((mat_counts[1], worlds, 1), "uint32"),
        GRep1: T.Tensor((geo_counts[1],), "int32"),
        MRep1: T.Tensor((mat_counts[1],), "int32"),
        Geo2: T.Tensor((geo_counts[2], worlds, 8), "float32"),
        Mat2: T.Tensor((mat_counts[2], worlds, 4), "float32"),
        Mat2Tail: T.Tensor((mat_counts[2], worlds, 2), "float32"),
        GRep2: T.Tensor((geo_counts[2],), "int32"),
        MRep2: T.Tensor((mat_counts[2],), "int32"),
        Geo2Tail: T.Tensor((geo_counts[2], worlds), "float32"),
        MaterialCounts: T.Tensor((3, 3), "int32"),
        GeometryScale: T.Tensor((5,), "float32"),
        MaterialScale: T.Tensor((3, 6), "float32"),
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        total = T.max(
            T.max(geo_counts[0], geo_counts[1]),
            T.max(
                geo_counts[2], T.max(mat_counts[0], T.max(mat_counts[1], mat_counts[2]))
            ),
        )
        with T.Kernel(T.ceildiv(total, 128), worlds, threads=128) as (bx, w):
            for vv in T.Parallel(128):
                v = bx * 128 + vv
                if v < total:
                    if v < MaterialCounts[0, 0]:
                        e = GRep0[v]
                        for j in T.unroll(4):
                            Geo0[v, w, j] = checked_float(
                                AllF[w, layout[Field.tri_poses] + e * 4 + j]
                                / GeometryScale[0],
                                Error,
                            )
                        Geo0Tail[v, w] = checked_float(
                            AllF[w, layout[Field.tri_areas] + e] / GeometryScale[1],
                            Error,
                        )
                    if v < MaterialCounts[1, 0]:
                        e = MRep0[v]
                        m0 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tri_materials] + e * 5 + 0],
                        )
                        Mat0[v, w, 0] = checked_float(m0 / MaterialScale[0, 0], Error)
                        m1 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tri_materials] + e * 5 + 1],
                        )
                        Mat0[v, w, 1] = checked_float(m1 / MaterialScale[0, 1], Error)
                        m2 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tri_materials] + e * 5 + 2],
                        )
                        Mat0[v, w, 2] = checked_float(m2 / MaterialScale[0, 2], Error)
                        flags = T.uint32(
                            T.int32(m0 > 0 or m1 > 0) | T.int32(m2 > 0) << 1
                        )
                        ln = T.alloc_var("float32", init=m0 + m1)
                        Mat0[v, w, 3] = checked_float(ln / MaterialScale[0, 3], Error)
                        Mat0Tail[v, w, 0] = checked_float(
                            (1.0 + m0 / signed_floor(ln) - 1.0) / MaterialScale[0, 4],
                            Error,
                        )
                        Mat0Tail[v, w, 1] = T.reinterpret(flags, "float32")
                    if v < MaterialCounts[0, 1]:
                        e = GRep1[v]
                        Geo1[v, w, 0] = checked_float(
                            AllF[w, layout[Field.edge_rest_length] + e]
                            / GeometryScale[2],
                            Error,
                        )
                        Geo1[v, w, 1] = checked_float(
                            AllF[w, layout[Field.edge_rest_angle] + e]
                            / GeometryScale[3],
                            Error,
                        )
                    if v < MaterialCounts[1, 1]:
                        e = MRep1[v]
                        m0 = T.alloc_var(
                            "float32",
                            init=AllF[
                                w, layout[Field.edge_bending_properties] + e * 2 + 0
                            ],
                        )
                        Mat1[v, w, 0] = checked_float(m0 / MaterialScale[1, 0], Error)
                        m1 = T.alloc_var(
                            "float32",
                            init=AllF[
                                w, layout[Field.edge_bending_properties] + e * 2 + 1
                            ],
                        )
                        Mat1[v, w, 1] = checked_float(m1 / MaterialScale[1, 1], Error)
                        flags = T.uint32(T.int32(m0 > 0) | T.int32(m1 > 0) << 1)
                        Mat1Tail[v, w, 0] = flags
                    if v < MaterialCounts[0, 2]:
                        e = GRep2[v]
                        for j in T.unroll(8):
                            Geo2[v, w, j] = checked_float(
                                AllF[w, layout[Field.tet_poses] + e * 9 + j]
                                / GeometryScale[4],
                                Error,
                            )
                        Geo2Tail[v, w] = checked_float(
                            AllF[w, layout[Field.tet_poses] + e * 9 + 8]
                            / GeometryScale[4],
                            Error,
                        )
                    if v < MaterialCounts[1, 2]:
                        e = MRep2[v]
                        m0 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tet_materials] + e * 3 + 0],
                        )
                        Mat2[v, w, 0] = checked_float(m0 / MaterialScale[2, 0], Error)
                        m1 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tet_materials] + e * 3 + 1],
                        )
                        Mat2[v, w, 1] = checked_float(m1 / MaterialScale[2, 1], Error)
                        m2 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tet_materials] + e * 3 + 2],
                        )
                        Mat2[v, w, 2] = checked_float(m2 / MaterialScale[2, 2], Error)
                        flags = T.uint32(
                            T.int32(m0 > 0 or m1 > 0) | T.int32(m2 > 0) << 1
                        )
                        ln = T.alloc_var("float32", init=m0 + m1)
                        Mat2[v, w, 3] = checked_float(ln / MaterialScale[2, 3], Error)
                        Mat2Tail[v, w, 0] = checked_float(
                            (
                                1.0
                                + m0
                                / signed_floor(
                                    ln, 1e-6 / AllF[w, layout[Field.length_scale]]
                                )
                                - 1.0
                            )
                            / MaterialScale[2, 4],
                            Error,
                        )
                        Mat2Tail[v, w, 1] = T.reinterpret(flags, "float32")

    return main


@variants(("uint16",), ("uint32",))
def material_prior_program(id_dtype):
    n, worlds, ni, nf, ng = (T.dynamic(s) for s in ("n", "worlds", "ni", "nf", "ng"))
    geo_counts = (ng, ng, ng)
    element_counts = tuple(T.dynamic(f"ne{k}") for k in range(3))

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        Error: T.Tensor((1,), "int32"),
        Geo1: T.Tensor((geo_counts[1], worlds, 2), "float32"),
        Prior0: T.Tensor((element_counts[0], worlds, 4), "float32"),
        Prior1: T.Tensor((element_counts[1], worlds, 2), "float32"),
        Prior2: T.Tensor((element_counts[2], worlds, 4), "float32"),
        Prior2Tail: T.Tensor((element_counts[2], worlds, 2), "float32"),
        BendGeoIds: T.Tensor((element_counts[1],), id_dtype),
        MaterialCounts: T.Tensor((3, 3), "int32"),
        GeometryScale: T.Tensor((5,), "float32"),
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        total = T.max(element_counts[0], T.max(element_counts[1], element_counts[2]))
        with T.Kernel(T.ceildiv(total, 128), worlds, threads=128) as (bx, w):
            for vv in T.Parallel(128):
                v = bx * 128 + vv
                if v < total:
                    I = T.make_tensor(
                        AllI.access_ptr("rw", offset=w * ni),
                        (ni,),
                        "int32",
                        strides=(1,),
                    )
                    F = T.make_tensor(
                        AllF.access_ptr("rw", offset=w * nf),
                        (nf,),
                        "float32",
                        strides=(1,),
                    )
                    if v < MaterialCounts[2, 0]:
                        metric = T.alloc_local((3,), "float32")
                        prior_membrane_metric(v, I, F, metric)
                        for j in T.unroll(3):
                            AllF[w, layout[Field.prior_tri_metric] + 3 * v + j] = (
                                metric[j]
                            )
                        for j in T.unroll(3):
                            Prior0[v, w, j] = checked_float(
                                metric[j] - T.float32(j != 1), Error
                            )
                        Prior0[v, w, 3] = T.float32(0)
                    if v < MaterialCounts[2, 1]:
                        theta = T.alloc_local((1,), "float32")
                        valid = T.alloc_local((1,), "int32")
                        theta[0] = 0.0
                        valid[0] = 0
                        if (
                            I[I[Field.edge_indices] + v * 4] >= 0
                            and I[I[Field.edge_indices] + v * 4 + 1] >= 0
                        ):
                            prior_bending_angle(v, I, F, theta, valid)
                        AllF[w, layout[Field.prior_edge_angle] + v * 2] = theta[0]
                        AllF[w, layout[Field.prior_edge_angle] + v * 2 + 1] = T.float32(
                            valid[0]
                        )
                        Prior1[v, w, 0] = checked_float(
                            theta[0]
                            - T.float32(Geo1[T.int32(BendGeoIds[v]), w, 1])
                            * GeometryScale[3],
                            Error,
                        )
                        Prior1[v, w, 1] = T.reinterpret(T.uint32(valid[0]), "float32")
                    if v < MaterialCounts[2, 2]:
                        prepare_tet(v, I, F)
                        Prior2[v, w, 0] = checked_float(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 0]
                            - 1.0,
                            Error,
                        )
                        Prior2[v, w, 1] = checked_float(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 1]
                            - 0.0,
                            Error,
                        )
                        Prior2[v, w, 2] = checked_float(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 2]
                            - 0.0,
                            Error,
                        )
                        Prior2[v, w, 3] = checked_float(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 3]
                            - 1.0,
                            Error,
                        )
                        Prior2Tail[v, w, 0] = checked_float(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 4]
                            - 0.0,
                            Error,
                        )
                        Prior2Tail[v, w, 1] = checked_float(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 5]
                            - 1.0,
                            Error,
                        )

    return main


@T.macro
def prepare_tet(e, I, F):
    p = T.alloc_local((3, 3), "float32")
    ep = T.alloc_local((3, 3), "float32")
    fp = T.alloc_local((3, 3), "float32")
    for i in T.unroll(3):
        for k in T.unroll(3):
            p[i, k] = F[I[Field.tet_poses] + 9 * e + 3 * i + k]
            ep[i, k] = (
                F[I[Field.old_q] + 3 * I[I[Field.tet_indices] + 4 * e + i + 1] + k]
                - F[I[Field.old_q] + 3 * I[I[Field.tet_indices] + 4 * e] + k]
            )
    F[I[Field.prior_tet_state] + 19 * e] = 1.0 / (determinant(p) * 6.0)
    for order in T.unroll(4):
        for k in T.unroll(3):
            F[I[Field.prior_tet_state] + 19 * e + 1 + 3 * order + k] = (
                -(p[0, k] + p[1, k] + p[2, k]) if order == 0 else p[order - 1, k]
            )
    for i in T.unroll(3):
        for k in T.unroll(3):
            fp[i, k] = ep[0, k] * p[0, i] + ep[1, k] * p[1, i] + ep[2, k] * p[2, i]
    for i in T.unroll(3):
        for j in T.unroll(3):
            if j >= i:
                metric_index = i * 3 - i * (i - 1) // 2 + j - i
                F[I[Field.prior_tet_state] + 19 * e + 13 + metric_index] = (
                    fp[i, 0] * fp[j, 0] + fp[i, 1] * fp[j, 1] + fp[i, 2] * fp[j, 2]
                )
