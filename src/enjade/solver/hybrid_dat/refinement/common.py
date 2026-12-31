"""Initialize one DAT owner or publish its accepted local step fraction."""

from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import shape_direction, vertex_shape
from enjade.core.geometry.features.components import ShapeStateData
from enjade.core.geometry.simplex.common import pair_fraction, rigid_support
from enjade.core.layout.body_math.common import curve_fraction
from enjade.solver.hybrid_dat.refinement.spec import DATPairData


@common_kernel
@cute.jit
def initialize_vertex(
    w: int | Integer,
    v: int | Integer,
    *,
    arg_candidates_ActiveCount: GMemWrite[I32],
    arg_integration_integers: GMemWrite[I32] | GMemReadWrite[I32],
    arg_integration_status: GMemWrite[I32],
    arg_iteration_Caps: GMemWrite[F32],
    arg_iteration_Next: GMemWrite[F32] | GMemReadWrite[F32],
    arg_iteration_Previous: GMemWrite[F32],
    arg_search_data_Sizes: GMemWrite[I32] | GMemReadWrite[I32],
    extent: int | Integer,
) -> None:
    if v < extent:
        arg_iteration_Previous.store(0.0, (w, v))
        arg_iteration_Next.store(1.0, (w, v))
        arg_iteration_Caps.store(1.0, (w, v))
    if v < 2:
        arg_integration_status.store(0, (w, v))
        arg_search_data_Sizes.store(0, (w, v))
    if v == 0:
        arg_integration_integers.store(0, (w, Field.candidate_count))
        arg_integration_integers.store(0, (w, Field.contact_count))
        arg_candidates_ActiveCount.store(0, w)


@common_kernel
@cute.jit
def publish_factors(
    w: int | Integer,
    v: int | Integer,
    *,
    arg_body_factor: GMemWrite[F32],
    arg_candidates_I: GMemRead[I32] | GMemReadWrite[I32],
    arg_integration_factors: GMemWrite[F32],
    arg_iteration_Next: GMemRead[F32] | GMemReadWrite[F32],
    extent: int | Integer,
) -> None:
    n = extent
    if v < n:
        group = arg_candidates_I.load((w, Field.dat_group))
        index = arg_candidates_I.load((w, group + v)) if group != 0 else v
        arg_integration_factors.store(arg_iteration_Next.load((w, index)), (w, v))
    else:
        arg_body_factor.store(arg_iteration_Next.load((w, v)), (w, v - n))


@common_kernel
@cute.jit
def owner_id(
    I: GMemRead[I32] | GMemReadWrite[I32],
    w: int | Integer,
    v: int | Integer,
    n: int | Integer,
    total: int | Integer,
) -> int | Integer:
    index = v
    if I.load((w, Field.dat_group)) != 0:
        index = I.load((w, I.load((w, Field.dat_group)) + v))
    if total > n:
        owner = I.load((w, I.load((w, Field.vertex_body)) + v))
        if owner >= 0:
            index = n + owner
    return index


@common_kernel
@cute.jit
def pair_bounds(
    w: int | Integer,
    pair: DATPairData,
    bounds: CuteTensorLike,
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    previous: GMemRead[F32],
) -> None:
    gamma = scalars.load((w, integers.load((w, Field.dat_gamma))))
    kind, c, gaps, owners = (pair.kind, pair.coefficients, pair.gaps, pair.owners)
    for h in cutlass.range_constexpr(4):
        bounds[h] = 1.0
    for h in cutlass.range_constexpr(4):
        if kind != 0 or h < 3:
            a = 0 if kind == 0 else h // 2
            b = h + 1 if kind == 0 else 2 + h % 2
            fraction = pair_fraction(
                c[a],
                c[b],
                gaps[h],
                previous.load((w, owners[a])),
                previous.load((w, owners[b])),
                gamma,
            )
            if c[a] < 0:
                bounds[a] = min(bounds[a], fraction)
            if c[b] < 0:
                bounds[b] = min(bounds[b], fraction)


@common_kernel
@cute.jit
def plane_accept_point(
    w: Integer,
    v: int | Integer,
    analytic: bool,
    plane_count: Integer,
    bodies: Integer,
    *,
    arg_body_anchor: GMemRead[F32],
    arg_body_curve: GMemRead[F32],
    arg_body_motion: GMemRead[F32],
    arg_candidates_I: GMemRead[I32] | GMemReadWrite[I32],
    arg_integration_displacement: GMemRead[F32],
    arg_integration_scalars: GMemRead[F32],
    arg_plane_data_table: GMemRead[F32],
    arg_iteration_Caps: GMemWrite[F32],
    arg_iteration_Next: GMemWrite[F32],
    n: int | Integer,
    total: int | Integer,
    pose_extent: int | Integer,
) -> None:
    I: GMemRead[I32] = GMemRead(arg_candidates_I.load((w, None)), alignment_bytes=4)
    F = arg_integration_scalars.slice((w, None))
    if v < n:
        enabled = (
            I.load(Field.rigid_dat_disabled) == 0
            or bodies == 0
            or v < I.load(Field.soft_vertex_count)
        )
        mask = I.load(Field.collision_vertex_mask)
        if mask != 0:
            enabled = enabled and I.load(mask + v) != 0
        if enabled:
            index = owner_id(arg_candidates_I, w, v, n, total)
            rigid = index >= n
            shape = cutlass.Int32(-1)
            if cutlass.const_expr(analytic):
                shape = vertex_shape(I, v)
            cap = cutlass.Float32(1)
            for plane in cutlass.range(plane_count):
                (normal,) = local_arrays(1, (3,))
                for k in cutlass.range_constexpr(3):
                    normal[k] = arg_plane_data_table.load((w, plane, k))
                budget = -arg_plane_data_table.load((w, plane, 7)) - F.load(
                    I.load(Field.collision_thickness) + v
                )
                closing, curvature = (cutlass.Float32(0), cutlass.Float32(0))
                if cutlass.const_expr(analytic):
                    shape_active = shape >= 0
                    if shape_active:
                        state = ShapeStateData.from_packed(
                            I, F, arg_body_anchor, pose_extent, motion=arg_body_motion
                        )
                        negative, origin, point = local_arrays(3)
                        for k in cutlass.range_constexpr(3):
                            negative[k], origin[k] = (-normal[k], 0.0)
                        rigid_support(state, w, shape, negative, origin, point)
                        closing = -shape_direction(state, w, shape, normal)
                        scale = F.load(I.load(Field.length_scale))
                        for k in cutlass.range_constexpr(3):
                            budget = cute.math.fma(
                                normal[k],
                                point[k],
                                budget,
                                rounding=cute.math.RoundingMode.DOWN,
                            )
                            scale = max(scale, abs(point[k]))
                        budget = max(
                            0.0,
                            cute.math.fma(
                                -8e-07,
                                scale,
                                budget,
                                rounding=cute.math.RoundingMode.DOWN,
                            ),
                        )
                if shape < 0:
                    if rigid:
                        curvature = arg_body_curve.load((w, v, 3))
                    for k in cutlass.range_constexpr(3):
                        x = F.load(I.load(Field.reference) + 3 * v + k)
                        velocity = (
                            arg_body_curve.load((w, v, k))
                            if rigid
                            else arg_integration_displacement.load((w, v, k))
                        )
                        budget = cute.math.fma(
                            normal[k], x, budget, rounding=cute.math.RoundingMode.DOWN
                        )
                        closing = cute.math.fma(
                            -normal[k],
                            velocity,
                            closing,
                            rounding=cute.math.RoundingMode.UP,
                        )
                (fraction,) = local_arrays(1, (1,))
                curve_fraction(
                    cutlass.Float32(closing),
                    curvature,
                    budget,
                    F.load(I.load(Field.dat_gamma)),
                    fraction,
                )
                cap = min(cap, fraction[0])
            arg_iteration_Caps.store(cap, (w, index))
            arg_iteration_Next.store(cap, (w, index))
