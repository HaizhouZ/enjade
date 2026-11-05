"""Device preparation of the unchanged compact material and BSR input ABI."""

from __future__ import annotations

from functools import partialmethod

import tilelang.language as T
from tvm.tirx import Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.common.math import signed_floor
from vertex_lab.common.preparation import unique_start



from vertex_lab.assembly.plan import (
    MaterialTopologyData,
    MaterialConnectivityData,
    CompactMaterialData,
)


material_keys_worlds, material_keys_ni, material_keys_nf, material_keys_n = T.dynamic(
    "material_keys_worlds material_keys_ni material_keys_nf material_keys_n"
)
material_elements = T.dynamic("material_elements")


topology_elements = T.dynamic("topology_elements")
pair_source_count = T.dynamic("pair_source_count")
capacity_soft = T.dynamic("capacity_soft")
pair_count = T.dynamic("pair_count")
material_columns = T.dynamic("material_columns")
source_storage_count = T.dynamic("source_storage_count")










class CompactMaterialPlanAlgo:

    def __init__(self):
        from vertex_lab.solver.data import IntegrationData

        self.data = CompactMaterialData.__new__(CompactMaterialData)
        self.integration = IntegrationData(
            integers=T.Tensor((material_keys_worlds, material_keys_ni), "int32"),
            scalars=T.Tensor((material_keys_worlds, material_keys_nf), "float32"),
        )

    @partialmethod
    @T.macro
    def validate_material(self, kind, e):
        for w in T.serial(self.integration.scalars.shape[0]):
            invalid = T.alloc_var("bool", init=False)
            for c in T.unroll(5 if kind == 0 else 2):
                value = T.alloc_var("float32", init=0)
                if kind == 0:
                    value = (
                        self.integration.scalars[
                            w,
                            self.integration.integers[0, Field.tri_poses]
                            + 4 * e
                            + c,
                        ]
                        / self.data.scales[0]
                        if c < 4
                        else self.integration.scalars[
                            w, self.integration.integers[0, Field.tri_areas] + e
                        ]
                        / self.data.scales[1]
                    )
                else:
                    value = (
                        self.integration.scalars[
                            w,
                            self.integration.integers[0, Field.edge_rest_length]
                            + e,
                        ]
                        / self.data.scales[2]
                        if c == 0
                        else self.integration.scalars[
                            w,
                            self.integration.integers[0, Field.edge_rest_angle]
                            + e,
                        ]
                        / self.data.scales[3]
                    )
                    if c == 1:
                        self.data.edge_angles[e, w] = value
                invalid = invalid or T.Not(T.isfinite(value))
            header = Field.tri_materials if kind == 0 else Field.edge_bending_properties
            stride = 5 if kind == 0 else 2
            base = self.integration.integers[0, header] + stride * e
            for c in T.unroll(3 if kind == 0 else 2):
                normalized = (
                    self.integration.scalars[w, base + c]
                    / self.data.scales[4 + kind * 6 + c]
                )
                invalid = invalid or T.Not(T.isfinite(normalized))
            if kind == 0:
                m0 = self.integration.scalars[w, base]
                ln = m0 + self.integration.scalars[w, base + 1]
                normalized_ln = ln / self.data.scales[7]
                normalized_ratio = (
                    1.0 + m0 / signed_floor(ln, 1e-6) - 1.0
                ) / self.data.scales[8]
                invalid = invalid or T.Not(T.isfinite(normalized_ln))
                invalid = invalid or T.Not(T.isfinite(normalized_ratio))
            if invalid:
                T.atomic_max(self.data.material_error[0], 1)

    @partialmethod
    @T.macro
    def write_element(self, kind, original, row):
        vertex_field = Field.tri_indices if kind == 0 else Field.edge_indices
        width = 3 if kind == 0 else 4
        field = Field.tri_materials if kind == 0 else Field.edge_bending_properties
        stride = 5 if kind == 0 else 2
        base = self.integration.integers[0, field] + stride * original
        m0 = self.integration.scalars[0, base]
        m1 = self.integration.scalars[0, base + 1]
        if kind == 1:
            for k in T.unroll(2):
                self.data.elements[row, 9 + k] = 0
                self.data.elements[row, 13 + k] = 0
            self.data.elements[row, 15] = 0
        for k in T.unroll(4):
            if kind == 0 and k == 3:
                self.data.elements[row, k] = 0
            else:
                self.data.elements[row, k] = T.Cast(
                    "uint32",
                    self.integration.integers[
                        0,
                        self.integration.integers[0, vertex_field]
                        + original * width
                        + k,
                    ],
                )
        self.data.elements[row, 4], self.data.elements[row, 5] = (
            T.uint32(kind),
            T.Cast("uint32", original),
        )
        flags = T.alloc_var("uint32", init=T.uint32(T.int32(m0 > 0)))
        if kind == 0:
            flags = T.uint32(
                T.int32(m0 > 0 or m1 > 0)
                | (T.int32(self.integration.scalars[0, base + 2] > 0) << 1)
            )
        else:
            flags = T.uint32(T.int32(m0 > 0) | (T.int32(m1 > 0) << 1))
        self.data.elements[row, 6] = flags
        for k in T.unroll(4 if kind == 0 else 2):
            geometry_raw = T.alloc_var("float32", init=0)
            if kind == 0:
                geometry_raw = self.integration.scalars[
                    0,
                    self.integration.integers[0, Field.tri_poses]
                    + 4 * original
                    + k,
                ]
            elif k == 0:
                geometry_raw = self.integration.scalars[
                    0,
                    self.integration.integers[0, Field.edge_rest_length]
                    + original,
                ]
            else:
                geometry_raw = self.integration.scalars[
                    0,
                    self.integration.integers[0, Field.edge_rest_angle]
                    + original,
                ]
            geometry_scale = self.data.scales[0 if kind == 0 else 2 + k]
            geometry_normalized = T.alloc_var(
                "float32", init=geometry_raw / geometry_scale
            )
            geometry_value = T.ieee_mul(geometry_normalized, geometry_scale)
            self.data.elements[row, 7 + k] = T.reinterpret(geometry_value, "uint32")
            raw = T.alloc_var("float32", init=0)
            if kind == 0 and k == 3:
                raw = m0 + m1
            else:
                raw = self.integration.scalars[0, base + k]
            normalized = T.alloc_var(
                "float32", init=raw / self.data.scales[4 + kind * 6 + k]
            )
            material_value = T.ieee_mul(normalized, self.data.scales[4 + kind * 6 + k])
            self.data.elements[row, 11 + k] = T.reinterpret(material_value, "uint32")
        measure = T.alloc_var("float32", init=1)
        if kind == 0:
            ln = T.alloc_var("float32", init=m0 + m1)
            normalized_ratio = T.alloc_var(
                "float32",
                init=(1.0 + m0 / signed_floor(ln, 1e-6) - 1.0) / self.data.scales[8],
            )
            ratio = T.ieee_mul(normalized_ratio, self.data.scales[8])
            self.data.elements[row, 15] = T.reinterpret(
                T.ieee_add(T.float32(1), ratio), "uint32"
            )
            normalized_area = T.alloc_var(
                "float32",
                init=self.integration.scalars[
                    0, self.integration.integers[0, Field.tri_areas] + original
                ]
                / self.data.scales[1],
            )
            measure = normalized_area * self.data.scales[1]
        self.data.elements[row, 16] = T.reinterpret(measure, "uint32")

    @partialmethod
    @T.macro
    def power_scale(self, value, clamp):
        exponent = T.alloc_var("int32", init=0)
        if value != 0:
            exponent = T.call_extern("int32", "ilogbf", T.float32(value)) + 1
            if clamp:
                exponent = T.min(127, T.max(-126, exponent))
        return T.float32(T.ldexp(T.float32(1), exponent))

    def scaled_state(self):
        self.data.scales = T.Tensor((16,), "float32")

    def triangle_count_state(self):
        self.data.tri_count = Var("triangles", "int32")

    def error_state(self):
        self.data.material_error = T.Tensor((1,), "int32")

    def element_state(self):
        self.data.elements = T.Tensor((material_elements, 17), "uint32")
        self.triangle_count_state()

    def edge_state(self):
        self.edge_flags = T.Tensor((material_keys_n,), "int32")

    def scales_state(self):
        self.scaled_state()
        self.triangle_count_state()
        self.edge_count = Var("edges", "int32")

    @variants((), state=scales_state, bind=True, selected=True)
    def scales(self):
        with T.Kernel(16, threads=128) as field:
            values = T.alloc_fragment((128,), "float32")
            second = T.alloc_fragment((128,), "float32")
            total = T.alloc_fragment((1,), "float32")
            other = T.alloc_fragment((1,), "float32")
            offset = T.alloc_var("int32", init=0)
            count = T.alloc_var("int32", init=0)
            stride = T.alloc_var("int32", init=1)
            column = T.alloc_var("int32", init=0)
            kind = T.alloc_var("int32", init=0)
            component = T.alloc_var("int32", init=0)
            if field < 4:
                header = T.if_then_else(
                    field == 0,
                    Field.tri_poses,
                    T.if_then_else(
                        field == 1,
                        Field.tri_areas,
                        T.if_then_else(
                            field == 2,
                            Field.edge_rest_length,
                            Field.edge_rest_angle,
                        ),
                    ),
                )
                offset = self.integration.integers[0, header]
                count = T.if_then_else(
                    field == 0,
                    self.data.tri_count * 4,
                    T.if_then_else(field == 1, self.data.tri_count, self.edge_count),
                )
            else:
                kind = (field - 4) // 6
                component = (field - 4) % 6
                column = T.if_then_else(component == 3, 0, component)
                stride = T.if_then_else(kind == 0, 5, 2)
                offset = self.integration.integers[
                    0,
                    T.if_then_else(
                        kind == 0, Field.tri_materials, Field.edge_bending_properties
                    ),
                ]
                if (kind == 0 and component < 4) or (kind == 1 and component < 2):
                    count = T.if_then_else(kind == 0, self.data.tri_count, self.edge_count)
            T.clear(values)
            if field == 7:
                T.clear(second)
            for block in T.serial(
                T.ceildiv(count * self.integration.scalars.shape[0], 128)
            ):
                for lane in T.Parallel(128):
                    index = block * 128 + lane
                    if index < count * self.integration.scalars.shape[0]:
                        at = offset + (index % count) * stride + column
                        value = T.float32(
                            self.integration.scalars[index // count, at]
                        )
                        values[lane] = T.max(values[lane], T.abs(value))
                        if field == 7:
                            value2 = T.float32(
                                self.integration.scalars[index // count, at + 1]
                            )
                            second[lane] = T.max(second[lane], T.abs(value2))
            T.reduce_max(values, total, dim=0)
            if field == 7:
                T.reduce_max(second, other, dim=0)
            for once in T.Parallel(1):
                value = T.alloc_var("float32", init=total[0])
                if field == 7:
                    value += other[0]
                elif field == 8:
                    value = 1
                self.data.scales[field] = self.power_scale(value, field < 4)

    def triangle_state(self):
        self.scaled_state()
        self.element_state()
        self.error_state()

    def edge_input_state(self):
        self.scaled_state()
        self.edge_state()
        self.error_state()
        self.data.edge_angles = T.Tensor((material_keys_n, material_keys_worlds), "float32")

    def edge_element_state(self):
        self.scaled_state()
        self.element_state()
        self.edge_state()

    def tetrahedron_state(self):
        self.element_state()
        self.valid_edge_count = Var("valid_edges", "int32")
        self.tetrahedra_count = Var("tetrahedra", "int32")

    @variants((), state=triangle_state, bind=True, selected=True)
    def triangle_elements(self):
        with T.Kernel(T.ceildiv(self.data.tri_count, 128), threads=128) as block:
            for lane in T.Parallel(128):
                e = block * 128 + lane
                if e < self.data.tri_count:
                    self.validate_material(0, e)
                    self.write_element(0, e, e)

    @variants((), state=edge_input_state, bind=True, selected=True)
    def edge_inputs(self):
        with T.Kernel(T.ceildiv(self.edge_flags.shape[0], 128), threads=128) as block:
            for lane in T.Parallel(128):
                e = block * 128 + lane
                if e < self.edge_flags.shape[0]:
                    valid = T.alloc_var("bool", init=True)
                    for k in T.unroll(4):
                        valid = (
                            valid
                            and self.integration.integers[
                                0,
                                self.integration.integers[0, Field.edge_indices]
                                + 4 * e
                                + k,
                            ]
                            >= 0
                        )
                    self.edge_flags[e] = T.Cast("int32", valid)
                    self.validate_material(1, e)

    @variants((), state=edge_element_state, bind=True, selected=True)
    def edge_elements(self):
        with T.Kernel(T.ceildiv(self.edge_flags.shape[0], 128), threads=128) as block:
            for lane in T.Parallel(128):
                e = block * 128 + lane
                if e < self.edge_flags.shape[0]:
                    if self.edge_flags[e] != T.if_then_else(
                        e > 0, self.edge_flags[T.max(0, e - 1)], 0
                    ):
                        self.write_element(
                            1, e, self.data.tri_count + self.edge_flags[e] - 1
                        )

    @variants((), state=tetrahedron_state, bind=True, selected=True)
    def tetrahedron_elements(self):
        with T.Kernel(T.ceildiv(self.tetrahedra_count, 128), threads=128) as block:
            for lane in T.Parallel(128):
                element = block * 128 + lane
                if element < self.tetrahedra_count:
                    row = self.data.tri_count + self.valid_edge_count + element
                    for corner in T.unroll(4):
                        self.data.elements[row, corner] = T.Cast(
                            "uint32",
                            self.integration.integers[
                                0,
                                self.integration.integers[0, Field.tet_indices]
                                + 4 * element
                                + corner,
                            ],
                        )
                    self.data.elements[row, 4] = T.uint32(2)
                    self.data.elements[row, 5] = T.Cast("uint32", element)


class MaterialPlanAlgo:

    def __init__(self):
        self.data = MaterialConnectivityData()
        self.keys = T.Tensor((pair_source_count, 2), "uint32")

    def material_state(self):
        self.material = MaterialTopologyData(
            T.Tensor((topology_elements, 17), "uint32"), Var("membranes", "int32")
        )

    def rows_state(self):
        self.data.rows = T.Tensor((capacity_soft + 2,), "int32")

    def flags_buffer(self):
        self.flags = T.Tensor((2, pair_source_count), "int32")

    def ordering_state(self):
        self.order = T.Tensor((pair_source_count,), "int32")
        self.flags_buffer()

    @partialmethod
    @T.macro
    def material_pair(self, job):
        membrane_pairs = 6 * self.material.tri_count
        triangle = job < membrane_pairs
        element = T.if_then_else(
            triangle, job // 6, self.material.tri_count + (job - membrane_pairs) // 10
        )
        pair = T.if_then_else(triangle, job % 6, (job - membrane_pairs) % 10)
        arity = T.if_then_else(triangle, 3, 4)
        first = T.alloc_var("int32", init=0)
        for row in T.unroll(1, 4):
            if pair >= row * arity - row * (row - 1) // 2:
                first = row
        second = first + pair - (first * arity - first * (first - 1) // 2)
        return element * 16 + first * 4 + second

    def topology_state(self):
        self.material_state()
        self.rows_state()

    def flags_state(self):
        self.ordering_state()
        self.rows_state()

    def publish_state(self):
        self.material_state()
        self.ordering_state()
        self.data.pairs = T.Tensor((pair_count, 2), "int32")
        self.data.contributions = T.Tensor((pair_count + 1,), "int32")
        self.data.columns = T.Tensor((material_columns,), "int32")
        self.data.offsets = T.Tensor((capacity_soft + 1,), "int32")
        self.source_storage = T.Tensor((source_storage_count,), "int32")
        self.rows_state()

    def capacity_state(self):
        self.keys = None
        self.flags_buffer()
        self.rows_state()
        self.metadata = T.Tensor((3,), "int32")

    @variants((), state=topology_state, bind=True, selected=True)
    def topology_keys(self):
        material_pairs = self.keys.shape[0] - (self.data.rows.shape[0] - 2)
        with T.Kernel(
            T.ceildiv(T.max(material_pairs, self.data.rows.shape[0]), 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                job = block * 128 + lane
                if job < self.data.rows.shape[0]:
                    self.data.rows[job] = 0
                if job < material_pairs:
                    code = self.material_pair(job)
                    e, a, b = code // 16, (code // 4) % 4, code % 4
                    v = T.Cast("int32", self.material.elements[e, a])
                    u = T.Cast("int32", self.material.elements[e, b])
                    self.keys[job, 0], self.keys[job, 1] = (
                        T.Cast("uint32", T.min(v, u)),
                        T.Cast("uint32", T.max(v, u)),
                    )
                if job < (self.data.rows.shape[0] - 2):
                    self.keys[material_pairs + job, 0] = T.Cast("uint32", job)
                    self.keys[material_pairs + job, 1] = T.Cast("uint32", job)

    @variants((), state=flags_state, bind=True, selected=True)
    def pair_source_flags(self):
        with T.Kernel(T.ceildiv(self.keys.shape[0], 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < self.keys.shape[0]:
                    raw = self.order[i]
                    first = unique_start(self.keys, self.order, i, raw)
                    material = raw < (self.keys.shape[0] - (self.data.rows.shape[0] - 2))
                    self.flags[0, i] = T.Cast("int32", first)
                    self.flags[1, i] = T.Cast(
                        "int32", material and self.keys[raw, 0] == self.keys[raw, 1]
                    )
                    if first and material:
                        a = T.Cast("int32", self.keys[raw, 0])
                        b = T.Cast("int32", self.keys[raw, 1])
                        T.atomic_add(self.data.rows[a + 2], 1)
                        if a != b:
                            T.atomic_add(self.data.rows[b + 2], 1)

    @variants((), state=publish_state, bind=True, selected=True)
    def pair_source_publish(self):
        source_capacity = self.keys.shape[0] - (self.data.rows.shape[0] - 2)
        incidence_count = self.source_storage.shape[0] - source_capacity
        with T.Kernel(T.ceildiv(self.keys.shape[0], 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < self.keys.shape[0]:
                    raw = self.order[i]
                    valid = raw < source_capacity
                    a = T.Cast("int32", self.keys[raw, 0])
                    b = T.Cast("int32", self.keys[raw, 1])
                    # Each earlier vertex has one synthetic diagonal; the current
                    # diagonal follows all material entries with the same key.
                    synthetic = a + T.Cast("int32", a != b or not valid)
                    material_prefix = i + 1 - synthetic
                    group = self.flags[0, i] - 1
                    if valid:
                        local_pair = self.material_pair(raw)
                        element = local_pair // 16
                        first, second = (local_pair // 4) % 4, local_pair % 4
                        code = T.if_then_else(
                            T.Cast("int32", self.material.elements[element, first])
                            != a,
                            element * 16 + second * 4 + first,
                            local_pair,
                        )
                        self.source_storage[incidence_count + material_prefix - 1] = (
                            code
                        )
                        if a == b:
                            self.source_storage[self.flags[1, i] - 1] = code // 4
                    if i == 0 or self.flags[0, T.max(0, i - 1)] != self.flags[0, i]:
                        if a == b:
                            self.data.offsets[a] = self.flags[1, i] - T.Cast("int32", valid)
                        if group <= self.data.pairs.shape[0]:
                            self.data.contributions[group] = material_prefix - T.Cast(
                                "int32", valid
                            )
                        if group < self.data.pairs.shape[0]:
                            for k in T.unroll(2):
                                self.data.pairs[group, k] = T.Cast(
                                    "int32", self.keys[raw, k]
                                )
                            if valid:
                                first_at = T.atomic_add(
                                    self.data.rows[a + 1], 1, return_prev=True
                                )
                                self.data.columns[first_at] = b
                                if a != b:
                                    second_at = T.atomic_add(
                                        self.data.rows[b + 1], 1, return_prev=True
                                    )
                                    self.data.columns[second_at] = a
                    if i == self.keys.shape[0] - 1:
                        self.data.contributions[self.data.pairs.shape[0]] = source_capacity
                        self.data.offsets[(self.data.rows.shape[0] - 2)] = self.flags[1, i]

    @variants((), state=capacity_state, bind=True, selected=True)
    def capacity(self):
        with T.Kernel(1, threads=128):
            totals = T.alloc_fragment((128,), "int32")
            reduced = T.alloc_fragment((1,), "int32")
            columns = T.alloc_fragment((128,), "int32")
            column_total = T.alloc_fragment((1,), "int32")
            T.clear(totals)
            T.clear(columns)
            for block in T.serial(T.ceildiv((self.data.rows.shape[0] - 2), 128)):
                for lane in T.Parallel(128):
                    row = block * 128 + lane
                    if row < (self.data.rows.shape[0] - 2):
                        columns[lane] += self.data.rows[row + 2]
                        degree = T.max(8, self.data.rows[row + 2])
                        shift = 32 - T.clz(T.uint32(degree - 1))
                        totals[lane] += T.int32(T.uint32(1) << shift)
            T.reduce_sum(totals, reduced, dim=0)
            T.reduce_sum(columns, column_total, dim=0)
            for once in T.Parallel(1):
                self.metadata[0] = self.flags[0, self.flags.shape[1] - 1]
                self.metadata[1] = column_total[0]
                self.metadata[2] = reduced[0]


globals().update(export_methods(CompactMaterialPlanAlgo, MaterialPlanAlgo))
