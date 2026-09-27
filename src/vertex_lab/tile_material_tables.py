# ruff: noqa: E741
"""FP16 geometry, material and prior tables, prepared with FP32 arithmetic."""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_math import signed_floor
from .tile_math import prior_membrane_metric, bend_geometry
from .world_pack import prepare_tet
from .fields import Field


@T.macro
def checked_half(value, Error):
    encoded = T.alloc_var("float16", init=T.float16(value))
    if not T.abs(T.float32(encoded)) <= 65504.0:
        T.atomic_max(Error[0], 1)
    return encoded


@jit
def make_material_tables(
    worlds, nf, layout, geo_counts, mat_counts, geometry_scales, material_scales
):

    @T.prim_func
    def main(
        AllF: T.Tensor((worlds, nf), "float32"),
        Error: T.Tensor((1,), "int32"),
        Geo0: T.Tensor((max(1, geo_counts[0]), worlds, 4), "float16"),
        Mat0: T.Tensor((max(1, mat_counts[0]), worlds, 4), "float16"),
        Mat0Tail: T.Tensor((max(1, mat_counts[0]), worlds, 2), "float16"),
        GRep0: T.Tensor((max(1, geo_counts[0]),), "int32"),
        MRep0: T.Tensor((max(1, mat_counts[0]),), "int32"),
        Geo0Tail: T.Tensor((max(1, geo_counts[0]), worlds), "float16"),
        Geo1: T.Tensor((max(1, geo_counts[1]), worlds, 2), "float16"),
        Mat1: T.Tensor((max(1, mat_counts[1]), worlds, 2), "float16"),
        Mat1Tail: T.Tensor((max(1, mat_counts[1]), worlds, 1), "uint16"),
        GRep1: T.Tensor((max(1, geo_counts[1]),), "int32"),
        MRep1: T.Tensor((max(1, mat_counts[1]),), "int32"),
        Geo2: T.Tensor((max(1, geo_counts[2]), worlds, 8), "float16"),
        Mat2: T.Tensor((max(1, mat_counts[2]), worlds, 4), "float16"),
        Mat2Tail: T.Tensor((max(1, mat_counts[2]), worlds, 2), "float16"),
        GRep2: T.Tensor((max(1, geo_counts[2]),), "int32"),
        MRep2: T.Tensor((max(1, mat_counts[2]),), "int32"),
        Geo2Tail: T.Tensor((max(1, geo_counts[2]), worlds), "float16"),
    ):
        with T.Kernel(
            T.ceildiv(max(1, *geo_counts, *mat_counts), 16), threads=128
        ) as bx:
            for vv, w in T.Parallel(16, worlds):
                v = bx * 16 + vv
                if v < max(1, *geo_counts, *mat_counts):
                    if v < geo_counts[0]:
                        e = GRep0[v]
                        for j in T.unroll(4):
                            Geo0[v, w, j] = checked_half(
                                AllF[w, layout[Field.tri_poses] + e * 4 + j]
                                / geometry_scales[0],
                                Error,
                            )
                        Geo0Tail[v, w] = checked_half(
                            AllF[w, layout[Field.tri_areas] + e] / geometry_scales[1],
                            Error,
                        )
                    if v < mat_counts[0]:
                        e = MRep0[v]
                        m0 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tri_materials] + e * 3 + 0],
                        )
                        Mat0[v, w, 0] = checked_half(m0 / material_scales[0][0], Error)
                        m1 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tri_materials] + e * 3 + 1],
                        )
                        Mat0[v, w, 1] = checked_half(m1 / material_scales[0][1], Error)
                        m2 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tri_materials] + e * 3 + 2],
                        )
                        Mat0[v, w, 2] = checked_half(m2 / material_scales[0][2], Error)
                        flags = T.uint16(
                            T.int32(m0 > 0 or m1 > 0) | T.int32(m2 > 0) << 1
                        )
                        ln = T.alloc_var("float32", init=m0 + m1)
                        Mat0[v, w, 3] = checked_half(ln / material_scales[0][3], Error)
                        Mat0Tail[v, w, 0] = checked_half(
                            (1.0 + m0 / signed_floor(ln) - 1.0) / material_scales[0][4],
                            Error,
                        )
                        Mat0Tail[v, w, 1] = T.reinterpret(flags, "float16")
                    if v < geo_counts[1]:
                        e = GRep1[v]
                        Geo1[v, w, 0] = checked_half(
                            AllF[w, layout[Field.edge_rest_length] + e]
                            / geometry_scales[2],
                            Error,
                        )
                        Geo1[v, w, 1] = checked_half(
                            AllF[w, layout[Field.edge_rest_angle] + e]
                            / geometry_scales[3],
                            Error,
                        )
                    if v < mat_counts[1]:
                        e = MRep1[v]
                        m0 = T.alloc_var(
                            "float32",
                            init=AllF[
                                w, layout[Field.edge_bending_properties] + e * 2 + 0
                            ],
                        )
                        Mat1[v, w, 0] = checked_half(m0 / material_scales[1][0], Error)
                        m1 = T.alloc_var(
                            "float32",
                            init=AllF[
                                w, layout[Field.edge_bending_properties] + e * 2 + 1
                            ],
                        )
                        Mat1[v, w, 1] = checked_half(m1 / material_scales[1][1], Error)
                        flags = T.uint16(T.int32(m0 > 0) | T.int32(m1 > 0) << 1)
                        Mat1Tail[v, w, 0] = flags
                    if v < geo_counts[2]:
                        e = GRep2[v]
                        for j in T.unroll(8):
                            Geo2[v, w, j] = checked_half(
                                AllF[w, layout[Field.tet_poses] + e * 9 + j]
                                / geometry_scales[4],
                                Error,
                            )
                        Geo2Tail[v, w] = checked_half(
                            AllF[w, layout[Field.tet_poses] + e * 9 + 8]
                            / geometry_scales[4],
                            Error,
                        )
                    if v < mat_counts[2]:
                        e = MRep2[v]
                        m0 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tet_materials] + e * 3 + 0],
                        )
                        Mat2[v, w, 0] = checked_half(m0 / material_scales[2][0], Error)
                        m1 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tet_materials] + e * 3 + 1],
                        )
                        Mat2[v, w, 1] = checked_half(m1 / material_scales[2][1], Error)
                        m2 = T.alloc_var(
                            "float32",
                            init=AllF[w, layout[Field.tet_materials] + e * 3 + 2],
                        )
                        Mat2[v, w, 2] = checked_half(m2 / material_scales[2][2], Error)
                        flags = T.uint16(
                            T.int32(m0 > 0 or m1 > 0) | T.int32(m2 > 0) << 1
                        )
                        ln = T.alloc_var("float32", init=m0 + m1)
                        Mat2[v, w, 3] = checked_half(ln / material_scales[2][3], Error)
                        Mat2Tail[v, w, 0] = checked_half(
                            (1.0 + m0 / signed_floor(ln) - 1.0) / material_scales[2][4],
                            Error,
                        )
                        Mat2Tail[v, w, 1] = T.reinterpret(flags, "float16")

    return main


@jit
def make_material_prior(
    n, worlds, ni, nf, layout, geo_counts, element_counts, geometry_scales, id_dtype
):

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        Error: T.Tensor((1,), "int32"),
        Geo1: T.Tensor((max(1, geo_counts[1]), worlds, 2), "float16"),
        Prior0: T.Tensor((max(1, element_counts[0]), worlds, 4), "float16"),
        Prior1: T.Tensor((max(1, element_counts[1]), worlds, 2), "float16"),
        Prior2: T.Tensor((max(1, element_counts[2]), worlds, 4), "float16"),
        Prior2Tail: T.Tensor((max(1, element_counts[2]), worlds, 2), "float16"),
        BendGeoIds: T.Tensor((max(1, element_counts[1]),), id_dtype),
    ):
        with T.Kernel(T.ceildiv(max(1, *element_counts), 16), threads=128) as bx:
            for vv, w in T.Parallel(16, worlds):
                v = bx * 16 + vv
                if v < max(1, *element_counts):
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
                    Q = T.make_tensor(
                        AllQ.access_ptr("rw", offset=w * (3 * n)),
                        (n, 3),
                        "float32",
                        strides=(3, 1),
                    )
                    if v < element_counts[0]:
                        metric = T.alloc_local((3,), "float32")
                        prior_membrane_metric(v, I, F, metric)
                        for j in T.unroll(3):
                            AllF[w, layout[Field.prior_tri_metric] + 3 * v + j] = (
                                metric[j]
                            )
                        for j in T.unroll(3):
                            Prior0[v, w, j] = checked_half(
                                metric[j] - T.float32(j != 1), Error
                            )
                        Prior0[v, w, 3] = T.float16(0)
                    if v < element_counts[1]:
                        theta = T.alloc_local((1,), "float32")
                        valid = T.alloc_local((1,), "int32")
                        unused = T.alloc_local((3,), "float32")
                        theta[0] = 0.0
                        valid[0] = 0
                        if (
                            I[I[Field.edge_indices] + v * 4] >= 0
                            and I[I[Field.edge_indices] + v * 4 + 1] >= 0
                        ):
                            bend_geometry(
                                v, 0, I, F, Q, True, False, unused, theta, valid
                            )
                        AllF[w, layout[Field.prior_edge_angle] + v * 2] = theta[0]
                        AllF[w, layout[Field.prior_edge_angle] + v * 2 + 1] = T.float32(
                            valid[0]
                        )
                        Prior1[v, w, 0] = checked_half(
                            theta[0]
                            - T.float32(Geo1[T.int32(BendGeoIds[v]), w, 1])
                            * geometry_scales[3],
                            Error,
                        )
                        Prior1[v, w, 1] = T.reinterpret(T.uint16(valid[0]), "float16")
                    if v < element_counts[2]:
                        prepare_tet(v, I, F)
                        Prior2[v, w, 0] = checked_half(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 0]
                            - 1.0,
                            Error,
                        )
                        Prior2[v, w, 1] = checked_half(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 1]
                            - 0.0,
                            Error,
                        )
                        Prior2[v, w, 2] = checked_half(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 2]
                            - 0.0,
                            Error,
                        )
                        Prior2[v, w, 3] = checked_half(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 3]
                            - 1.0,
                            Error,
                        )
                        Prior2Tail[v, w, 0] = checked_half(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 4]
                            - 0.0,
                            Error,
                        )
                        Prior2Tail[v, w, 1] = checked_half(
                            AllF[w, layout[Field.prior_tet_state] + v * 19 + 13 + 5]
                            - 1.0,
                            Error,
                        )

    return main
