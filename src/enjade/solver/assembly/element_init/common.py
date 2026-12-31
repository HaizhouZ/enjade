"""Material element encoding and validation shared by preparation kernels."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float32, Int32, Uint32
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32

from enjade.backend.math.common import ilogbf, ldexp, signed_floor
from enjade.core.fields.spec import Field


@common_kernel
@cute.jit
def validate_material(
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    scales_data: GMemRead[F32],
    edge_angles: GMemWrite[F32],
    material_error: GMemWrite[I32],
    kind: Constexpr[int],
    e: Int32,
    scalars_extent0: Int32,
) -> None:
    for w in cutlass.range(scalars_extent0):
        invalid = cutlass.Boolean(False)
        for c in cutlass.range_constexpr(5 if kind == 0 else 2):
            value = cutlass.Float32(0)
            if kind == 0:
                value = (
                    cutlass.Float32(
                        scalars.load(
                            (
                                w,
                                cutlass.Int32(integers.load((0, Field.tri_poses)))
                                + 4 * e
                                + c,
                            )
                        )
                    )
                    / cutlass.Float32(scales_data.load(0))
                    if c < 4
                    else cutlass.Float32(
                        scalars.load(
                            (w, cutlass.Int32(integers.load((0, Field.tri_areas))) + e)
                        )
                    )
                    / cutlass.Float32(scales_data.load(1))
                )
            else:
                value = (
                    cutlass.Float32(
                        scalars.load(
                            (
                                w,
                                cutlass.Int32(
                                    integers.load((0, Field.edge_rest_length))
                                )
                                + e,
                            )
                        )
                    )
                    / cutlass.Float32(scales_data.load(2))
                    if c == 0
                    else cutlass.Float32(
                        scalars.load(
                            (
                                w,
                                cutlass.Int32(integers.load((0, Field.edge_rest_angle)))
                                + e,
                            )
                        )
                    )
                    / cutlass.Float32(scales_data.load(3))
                )
                if c == 1:
                    edge_angles.store(value, (e, w))
            invalid = invalid or not cute.math.isfinite(value)
        header = Field.tri_materials if kind == 0 else Field.edge_bending_properties
        stride = 5 if kind == 0 else 2
        base = cutlass.Int32(integers.load((0, header))) + stride * e
        for c in cutlass.range_constexpr(3 if kind == 0 else 2):
            normalized = cutlass.Float32(scalars.load((w, base + c))) / cutlass.Float32(
                scales_data.load(4 + kind * 6 + c)
            )
            invalid = invalid or not cute.math.isfinite(normalized)
        if kind == 0:
            m0 = cutlass.Float32(scalars.load((w, base)))
            ln = m0 + cutlass.Float32(scalars.load((w, base + 1)))
            normalized_ln = ln / cutlass.Float32(scales_data.load(7))
            normalized_ratio = (
                1.0 + m0 / signed_floor(ln, 1e-06) - 1.0
            ) / cutlass.Float32(scales_data.load(8))
            invalid = invalid or not cute.math.isfinite(normalized_ln)
            invalid = invalid or not cute.math.isfinite(normalized_ratio)
        if invalid:
            material_error.store(cutlass.Int32(1), 0)


@common_kernel
@cute.jit
def write_element(
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    scales_data: GMemRead[F32],
    elements: GMemWrite[U32],
    kind: Constexpr[int],
    original: Int32,
    row: Int32,
) -> None:
    vertex_field = Field.tri_indices if kind == 0 else Field.edge_indices
    width = 3 if kind == 0 else 4
    field = Field.tri_materials if kind == 0 else Field.edge_bending_properties
    stride = 5 if kind == 0 else 2
    base = cutlass.Int32(integers.load((0, field))) + stride * original
    m0 = cutlass.Float32(scalars.load((0, base)))
    m1 = cutlass.Float32(scalars.load((0, base + 1)))
    if kind == 1:
        for k in cutlass.range_constexpr(2):
            elements.store(0, (row, 9 + k))
            elements.store(0, (row, 13 + k))
        elements.store(0, (row, 15))
    for k in cutlass.range_constexpr(4):
        if kind == 0 and k == 3:
            elements.store(0, (row, k))
        else:
            elements.store(
                cutlass.Uint32(
                    cutlass.Int32(
                        integers.load(
                            (0, integers.load((0, vertex_field)) + original * width + k)
                        )
                    )
                ),
                (row, k),
            )
    elements.store(cutlass.Uint32(kind), (row, 4))
    elements.store(cutlass.Uint32(original), (row, 5))
    flags = cutlass.Uint32(cutlass.Uint32(cutlass.Int32(m0 > 0)))
    if kind == 0:
        reinforced = scalars.load((0, base + 3)) > 0 or scalars.load((0, base + 4)) > 0
        flags = cutlass.Uint32(
            cutlass.Int32(m0 > 0 or m1 > 0 or reinforced)
            | cutlass.Int32(reinforced) << 3
            | cutlass.Int32(cutlass.Float32(scalars.load((0, base + 2))) > 0) << 1
        )
    else:
        flags = cutlass.Uint32(cutlass.Int32(m0 > 0) | cutlass.Int32(m1 > 0) << 1)
    elements.store(flags, (row, 6))
    for k in cutlass.range_constexpr(4 if kind == 0 else 2):
        geometry_raw = cutlass.Float32(0)
        if kind == 0:
            geometry_raw = cutlass.Float32(
                scalars.load(
                    (
                        0,
                        cutlass.Int32(integers.load((0, Field.tri_poses)))
                        + 4 * original
                        + k,
                    )
                )
            )
        elif k == 0:
            geometry_raw = cutlass.Float32(
                scalars.load(
                    (
                        0,
                        cutlass.Int32(integers.load((0, Field.edge_rest_length)))
                        + original,
                    )
                )
            )
        else:
            geometry_raw = cutlass.Float32(
                scalars.load(
                    (
                        0,
                        cutlass.Int32(integers.load((0, Field.edge_rest_angle)))
                        + original,
                    )
                )
            )
        geometry_scale = cutlass.Float32(scales_data.load(0 if kind == 0 else 2 + k))
        geometry_normalized = cutlass.Float32(geometry_raw / geometry_scale)
        geometry_value = cute.math.mul(
            geometry_normalized,
            geometry_scale,
            rounding=cute.math.RoundingMode.NEAREST_EVEN,
        )
        elements.store(geometry_value.bitcast(cutlass.Uint32), (row, 7 + k))
        raw = cutlass.Float32(0)
        if kind == 0 and k == 3:
            raw = m0 + m1
        else:
            raw = cutlass.Float32(scalars.load((0, base + k)))
        normalized = cutlass.Float32(
            raw / cutlass.Float32(scales_data.load(4 + kind * 6 + k))
        )
        material_value = cute.math.mul(
            normalized,
            cutlass.Float32(scales_data.load(4 + kind * 6 + k)),
            rounding=cute.math.RoundingMode.NEAREST_EVEN,
        )
        elements.store(material_value.bitcast(cutlass.Uint32), (row, 11 + k))
    measure = cutlass.Float32(1)
    if kind == 0:
        ln = cutlass.Float32(m0 + m1)
        normalized_ratio = cutlass.Float32(
            (1.0 + m0 / signed_floor(ln, 1e-06) - 1.0)
            / cutlass.Float32(scales_data.load(8))
        )
        ratio = cute.math.mul(
            normalized_ratio,
            cutlass.Float32(scales_data.load(8)),
            rounding=cute.math.RoundingMode.NEAREST_EVEN,
        )
        elements.store((cutlass.Float32(1) + ratio).bitcast(cutlass.Uint32), (row, 15))
        normalized_area = cutlass.Float32(
            cutlass.Float32(
                scalars.load(
                    (0, cutlass.Int32(integers.load((0, Field.tri_areas))) + original)
                )
            )
            / cutlass.Float32(scales_data.load(1))
        )
        measure = normalized_area * cutlass.Float32(scales_data.load(1))
    elements.store(measure.bitcast(cutlass.Uint32), (row, 16))


@common_kernel
@cute.jit
def material_pair(tri_count: Int32, job: Int32) -> Int32:
    membrane_pairs = 6 * tri_count
    triangle = job < membrane_pairs
    element = job // 6 if triangle else tri_count + (job - membrane_pairs) // 10
    pair = job % 6 if triangle else (job - membrane_pairs) % 10
    arity = 3 if triangle else 4
    first = cutlass.Int32(0)
    for row in cutlass.range_constexpr(1, 4):
        if pair >= row * arity - row * (row - 1) // 2:
            first = row
    second = first + pair - (first * arity - first * (first - 1) // 2)
    return element * 16 + first * 4 + second


@common_kernel
@cute.jit
def material_key(
    elements: GMemRead[U32], tri_count: Int32, job: Int32
) -> tuple[Uint32, Uint32]:
    code = material_pair(tri_count, job)
    e, a, b = code // 16, (code // 4) % 4, code % 4
    v, u = elements.load((e, a)), elements.load((e, b))
    return min(v, u), max(v, u)


@common_kernel
@cute.jit
def power_scale(value: Float32, clamp: bool | Boolean) -> Float32:
    exponent = cutlass.Int32(0)
    if value != 0:
        exponent = ilogbf(cutlass.Float32(value)) + 1
        if clamp:
            exponent = min(127, max(-126, exponent))
    return cutlass.Float32(ldexp(cutlass.Float32(1), exponent))
