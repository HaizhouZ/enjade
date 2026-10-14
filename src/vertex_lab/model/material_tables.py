# ruff: noqa: E741
"""Per-world physical-prior quantities, prepared once per physical substep."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.common.math import (
    determinant,
    prior_bending_angle,
    prior_membrane_metric,
    signed_floor,
)
from vertex_lab.model.data import MaterialData, MaterialHistory


@variants((256,))
def material_state_program(tile=256):
    worlds, n, ni, nf = T.dynamic("worlds n ni nf")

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
                    prepare_tet(e, I, F)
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


@T.macro
def prepare_elastic_table(source, table, layout, e, v, w):
    field = Field.tri_materials if table.kind == 0 else Field.tet_materials
    width = 5 if table.kind == 0 else 3
    m0 = T.alloc_var(
        "float32",
        init=source.AllF[w, layout[field] + e * width + 0],
    )
    table.coefficients[v, w, 0] = checked_float(
        m0 / table.scales[table.kind, 0], source.Error
    )
    m1 = T.alloc_var(
        "float32",
        init=source.AllF[w, layout[field] + e * width + 1],
    )
    table.coefficients[v, w, 1] = checked_float(
        m1 / table.scales[table.kind, 1], source.Error
    )
    m2 = T.alloc_var(
        "float32",
        init=source.AllF[w, layout[field] + e * width + 2],
    )
    table.coefficients[v, w, 2] = checked_float(
        m2 / table.scales[table.kind, 2], source.Error
    )
    flags = T.uint32(T.int32(m0 > 0 or m1 > 0) | T.int32(m2 > 0) << 1)
    ln = T.alloc_var("float32", init=m0 + m1)
    table.coefficients[v, w, 3] = checked_float(
        ln / table.scales[table.kind, 3], source.Error
    )
    table.tail[v, w, 0] = checked_float(
        (
            1.0
            + m0
            / signed_floor(
                ln,
                1e-6 / source.AllF[w, layout[Field.length_scale]]
                if table.kind == 2
                else 1e-6,
            )
            - 1.0
        )
        / table.scales[table.kind, 4],
        source.Error,
    )
    table.tail[v, w, 1] = T.reinterpret(flags, "float32")


@variants(())
def material_tables_program():
    worlds, ni, nf = T.dynamic("worlds ni nf")
    geo_counts = tuple(T.dynamic(f"ng{k}") for k in range(3))
    mat_counts = tuple(T.dynamic(f"nm{k}") for k in range(3))

    dimensions = dict(worlds=worlds, geo_counts=geo_counts, mat_counts=mat_counts)

    @T.prim_func
    def main():
        inputs = arguments(
            AllI=T.Tensor((worlds, ni), "int32"),
            AllF=T.Tensor((worlds, nf), "float32"),
            Error=T.Tensor((1,), "int32"),
        )
        material = MaterialData.declare(
            dimensions,
        )
        layout = T.make_tensor(inputs.AllI.access_ptr("rw"), (ni,), "int32")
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
                    if v < material.counts[0, 0]:
                        e = material.membrane_geometry_ids[v]
                        for j in T.unroll(4):
                            material.membrane_geometry[v, w, j] = checked_float(
                                inputs.AllF[w, layout[Field.tri_poses] + e * 4 + j]
                                / material.geometry_scale[0],
                                inputs.Error,
                            )
                        material.membrane_area[v, w] = checked_float(
                            inputs.AllF[w, layout[Field.tri_areas] + e]
                            / material.geometry_scale[1],
                            inputs.Error,
                        )
                    if v < material.counts[1, 0]:
                        e = material.membrane_material_ids[v]
                        prepare_elastic_table(
                            inputs, material.elastic(0), layout, e, v, w
                        )
                    if v < material.counts[0, 1]:
                        e = material.bending_geometry_ids[v]
                        material.bending_geometry[v, w, 0] = checked_float(
                            inputs.AllF[w, layout[Field.edge_rest_length] + e]
                            / material.geometry_scale[2],
                            inputs.Error,
                        )
                        material.bending_geometry[v, w, 1] = checked_float(
                            inputs.AllF[w, layout[Field.edge_rest_angle] + e]
                            / material.geometry_scale[3],
                            inputs.Error,
                        )
                    if v < material.counts[1, 1]:
                        e = material.bending_material_ids[v]
                        m0 = T.alloc_var(
                            "float32",
                            init=inputs.AllF[
                                w, layout[Field.edge_bending_properties] + e * 2 + 0
                            ],
                        )
                        material.bending_coefficients[v, w, 0] = checked_float(
                            m0 / material.material_scale[1, 0], inputs.Error
                        )
                        m1 = T.alloc_var(
                            "float32",
                            init=inputs.AllF[
                                w, layout[Field.edge_bending_properties] + e * 2 + 1
                            ],
                        )
                        material.bending_coefficients[v, w, 1] = checked_float(
                            m1 / material.material_scale[1, 1], inputs.Error
                        )
                        flags = T.uint32(T.int32(m0 > 0) | T.int32(m1 > 0) << 1)
                        material.bending_tail[v, w, 0] = flags
                    if v < material.counts[0, 2]:
                        e = material.tet_geometry_ids[v]
                        for j in T.unroll(8):
                            material.tet_geometry[v, w, j] = checked_float(
                                inputs.AllF[w, layout[Field.tet_poses] + e * 9 + j]
                                / material.geometry_scale[4],
                                inputs.Error,
                            )
                        material.tet_volume[v, w] = checked_float(
                            inputs.AllF[w, layout[Field.tet_poses] + e * 9 + 8]
                            / material.geometry_scale[4],
                            inputs.Error,
                        )
                    if v < material.counts[1, 2]:
                        e = material.tet_material_ids[v]
                        prepare_elastic_table(
                            inputs, material.elastic(2), layout, e, v, w
                        )

    return main


@variants(("uint16",), ("uint32",))
def material_prior_program(id_dtype):
    n, worlds, ni, nf, ng = T.dynamic("n worlds ni nf ng")
    geo_counts = (ng, ng, ng)
    element_counts = tuple(T.dynamic(f"ne{k}") for k in range(3))

    dimensions = dict(
        worlds=worlds, geo_counts=geo_counts, element_counts=element_counts
    )

    @T.prim_func
    def main():
        inputs = arguments(
            AllI=T.Tensor((worlds, ni), "int32"),
            AllF=T.Tensor((worlds, nf), "float32"),
            AllQ=T.Tensor((worlds, 3 * n), "float32"),
            Error=T.Tensor((1,), "int32"),
        )
        material = MaterialData.declare(dimensions, ("bending_geometry",))
        history = MaterialHistory.declare(dimensions)
        inputs2 = arguments(BendGeoIds=T.Tensor((element_counts[1],), id_dtype))
        material2 = MaterialData.declare(
            dimensions,
            (
                "counts",
                "geometry_scale",
            ),
        )
        layout = T.make_tensor(inputs.AllI.access_ptr("rw"), (ni,), "int32")
        total = T.max(element_counts[0], T.max(element_counts[1], element_counts[2]))
        with T.Kernel(T.ceildiv(total, 128), worlds, threads=128) as (bx, w):
            for vv in T.Parallel(128):
                v = bx * 128 + vv
                if v < total:
                    I = T.make_tensor(
                        inputs.AllI.access_ptr("rw", offset=w * ni),
                        (ni,),
                        "int32",
                        strides=(1,),
                    )
                    F = T.make_tensor(
                        inputs.AllF.access_ptr("rw", offset=w * nf),
                        (nf,),
                        "float32",
                        strides=(1,),
                    )
                    if v < material2.counts[2, 0]:
                        metric = T.alloc_local((3,), "float32")
                        prior_membrane_metric(v, I, F, metric)
                        for j in T.unroll(3):
                            inputs.AllF[
                                w, layout[Field.prior_tri_metric] + 3 * v + j
                            ] = metric[j]
                        for j in T.unroll(3):
                            history.membrane[v, w, j] = checked_float(
                                metric[j] - T.float32(j != 1), inputs.Error
                            )
                        history.membrane[v, w, 3] = T.float32(0)
                    if v < material2.counts[2, 1]:
                        theta = T.alloc_local((1,), "float32")
                        valid = T.alloc_local((1,), "int32")
                        theta[0] = 0.0
                        valid[0] = 0
                        if (
                            I[I[Field.edge_indices] + v * 4] >= 0
                            and I[I[Field.edge_indices] + v * 4 + 1] >= 0
                        ):
                            prior_bending_angle(v, I, F, theta, valid)
                        inputs.AllF[w, layout[Field.prior_edge_angle] + v * 2] = theta[
                            0
                        ]
                        inputs.AllF[w, layout[Field.prior_edge_angle] + v * 2 + 1] = (
                            T.float32(valid[0])
                        )
                        history.bending[v, w, 0] = checked_float(
                            theta[0]
                            - T.float32(
                                material.bending_geometry[
                                    T.int32(inputs2.BendGeoIds[v]), w, 1
                                ]
                            )
                            * material2.geometry_scale[3],
                            inputs.Error,
                        )
                        history.bending[v, w, 1] = T.reinterpret(
                            T.uint32(valid[0]), "float32"
                        )
                    if v < material2.counts[2, 2]:
                        prepare_tet(v, I, F)
                        for component in T.unroll(4, explicit=True):
                            history.tet[v, w, component] = checked_float(
                                inputs.AllF[
                                    w,
                                    layout[Field.prior_tet_state]
                                    + v * 19
                                    + 13
                                    + component,
                                ]
                                - T.float32(component == 0 or component == 3),
                                inputs.Error,
                            )
                        for component in T.unroll(2, explicit=True):
                            history.tet_tail[v, w, component] = checked_float(
                                inputs.AllF[
                                    w,
                                    layout[Field.prior_tet_state]
                                    + v * 19
                                    + 17
                                    + component,
                                ]
                                - T.float32(component == 1),
                                inputs.Error,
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
