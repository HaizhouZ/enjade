"""Element material laws shared by assembly and refinement."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float32, Int32
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteTensorLike

from enjade.backend.math.common import cofactor as matrix_cofactor
from enjade.backend.math.common import cross, determinant, dot, signed_floor
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.solver.assembly.element_material.components import ElementFactors


@common_kernel
@cute.jit
def membrane_tangent_coefficients(
    geometry: CuteTensorLike, mu: Float32, s: Float32, correction: CuteTensorLike
):
    """Old normal approximation and corrected tangent-plane block.

    Tangent-plane base modes are mu +/- s; the area-gradient outer product
    is added separately. Normal block is mu I + max(s,0)/J cof(F.T F).
    Entries 0:3 adjust normal curvature relative to the isotropic base;
    entries 3:5 are its projected tangent base and cross-column coefficient.
    """
    aa, bb, ab = (geometry[6, 0], geometry[6, 1], geometry[6, 2])
    J = geometry[7, 0]
    positive = cutlass.Float32(max(0.0, mu + s))
    negative = cutlass.Float32(max(0.0, mu - s))
    correction[3] = 0.5 * (positive + negative)
    correction[4] = 0.5 * (positive - negative)
    scale = cutlass.Float32(max(0.0, s) / J)
    correction[0] = correction[3] - mu - scale * bb
    correction[1] = scale * ab
    correction[2] = correction[3] - mu - scale * aa


@common_kernel
@cute.jit
def membrane_geometry(x: CuteTensorLike, p: CuteTensorLike, geometry: CuteTensorLike):
    """Current membrane geometry shared by forces and BSR tangent factors."""
    for i in cutlass.range_constexpr(2):
        for k in cutlass.range_constexpr(3):
            geometry[i, k] = (x[1, k] - x[0, k]) * p[i] + (x[2, k] - x[0, k]) * p[2 + i]
    aa = cutlass.Float32(0)
    bb = cutlass.Float32(0)
    ab = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        aa += geometry[0, k] * geometry[0, k]
        bb += geometry[1, k] * geometry[1, k]
        ab += geometry[0, k] * geometry[1, k]
    geometry[6, 0] = aa
    geometry[6, 1] = bb
    geometry[6, 2] = ab
    normal = cute.make_rmem_tensor(
        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
    )
    for k in cutlass.range_constexpr(3):
        product = cutlass.Float32(
            cute.math.mul(
                geometry[0, (k + 2) % 3],
                geometry[1, (k + 1) % 3],
                rounding=cute.math.RoundingMode.NEAREST_EVEN,
            )
        )
        error = cutlass.Float32(
            cute.math.fma(
                -geometry[0, (k + 2) % 3],
                geometry[1, (k + 1) % 3],
                product,
                rounding=cute.math.RoundingMode.NEAREST_EVEN,
            )
        )
        normal[k] = (
            cute.math.fma(
                geometry[0, (k + 1) % 3],
                geometry[1, (k + 2) % 3],
                -product,
                rounding=cute.math.RoundingMode.NEAREST_EVEN,
            )
            + error
        )
    geometry[7, 0] = cute.math.sqrt(max(dot(normal, normal), 1e-20))
    for k in cutlass.range_constexpr(3):
        normal[k] /= geometry[7, 0]
        geometry[2, k] = normal[k]
    for k in cutlass.range_constexpr(3):
        geometry[3, k] = (
            geometry[1, (k + 1) % 3] * normal[(k + 2) % 3]
            - geometry[1, (k + 2) % 3] * normal[(k + 1) % 3]
        )
        geometry[4, k] = (
            normal[(k + 1) % 3] * geometry[0, (k + 2) % 3]
            - normal[(k + 2) % 3] * geometry[0, (k + 1) % 3]
        )


@common_kernel
@cute.jit
def nh_sigma_objective(
    p0: Float32,
    p1: Float32,
    s0: Float32,
    s1: Float32,
    ratio: Float32,
    value: CuteTensorLike,
):
    p0d, p1d = (cutlass.Float64(p0), cutlass.Float64(p1))
    s0d, s1d = (cutlass.Float64(s0), cutlass.Float64(s1))
    log_j = cute.math.log(p0d) + cute.math.log(p1d)
    value[0] = (
        0.5 * (p0d * p0d + p1d * p1d - 2.0 - 2.0 * log_j)
        + 0.5 * cutlass.Float64(ratio) * log_j * log_j
        + (p0d - s0d) * (p0d - s0d)
        + (p1d - s1d) * (p1d - s1d)
    )


@common_kernel
@cute.jit
def nh_sigma_projection(sigma: CuteTensorLike, ratio: Float32, result: CuteTensorLike):
    """Solve the two-value NH proximity problem without L-BFGS history.

    Inputs are nonnegative singular values and lambda/mu >= 0. The result
    contains projected values, relative gradient, iteration count and failure.
    Nonconvergence is explicit; callers must not silently publish that result.
    """
    s0, s1 = (sigma[0], sigma[1])
    p0 = cutlass.Float32(max(s0, 0.0001))
    p1 = cutlass.Float32(max(s1, 0.0001))
    done = cutlass.Boolean(False)
    iterations = cutlass.Int32(0)
    relative = cutlass.Float32(float("inf"))
    current = cute.make_rmem_tensor(
        cute.make_ordered_layout((1,), order=(0,)), cutlass.Float64
    )
    candidate = cute.make_rmem_tensor(
        cute.make_ordered_layout((1,), order=(0,)), cutlass.Float64
    )
    for _iteration in cutlass.range(50):
        if not done:
            log_j = cute.math.log(p0) + cute.math.log(p1)
            stress = ratio * log_j - 1.0
            g0 = 3.0 * p0 - 2.0 * s0 + stress / p0
            g1 = 3.0 * p1 - 2.0 * s1 + stress / p1
            relative = max(abs(g0), abs(g1)) / (1.0 + max(s0, s1))
            if relative <= 2e-06:
                done = True
            else:
                h0 = 3.0 + (ratio - stress) / (p0 * p0)
                h1 = 3.0 + (ratio - stress) / (p1 * p1)
                cross = ratio / (p0 * p1)
                determinant = h0 * h1 - cross * cross
                d0 = cutlass.Float32(-g0 / max(abs(h0), 1.0))
                d1 = cutlass.Float32(-g1 / max(abs(h1), 1.0))
                if h0 > 0 and determinant > 0 and cute.math.isfinite(determinant):
                    d0 = (cross * g1 - h1 * g0) / determinant
                    d1 = (cross * g0 - h0 * g1) / determinant
                slope = g0 * d0 + g1 * d1
                nh_sigma_objective(p0, p1, s0, s1, ratio, current)
                rate = cutlass.Float32(1.0)
                accepted = cutlass.Boolean(False)
                for _backtrack in cutlass.range(24):
                    if not accepted:
                        trial0, trial1 = (p0 + rate * d0, p1 + rate * d1)
                        if trial0 > 0 and trial1 > 0:
                            nh_sigma_objective(trial0, trial1, s0, s1, ratio, candidate)
                            if (
                                cute.math.isfinite(candidate[0])
                                and candidate[0] <= current[0] + 0.0001 * rate * slope
                            ):
                                p0, p1 = (trial0, trial1)
                                accepted = True
                        rate *= 0.5
                iterations += 1
                if not accepted:
                    done = True
    log_j = cute.math.log(p0) + cute.math.log(p1)
    stress = ratio * log_j - 1.0
    relative = max(
        abs(3.0 * p0 - 2.0 * s0 + stress / p0), abs(3.0 * p1 - 2.0 * s1 + stress / p1)
    ) / (1.0 + max(s0, s1))
    result[0], result[1] = (p0, p1)
    result[2], result[3] = (relative, cutlass.Float32(iterations))
    result[4] = cutlass.Float32(relative > 2e-06 or not cute.math.isfinite(relative))


@common_kernel
@cute.jit
def nh_membrane_projection(
    deformation: CuteTensorLike,
    ratio: Float32,
    projected: CuteTensorLike,
    diagnostic: CuteTensorLike,
):
    """3x2 spectral local step; columns are stored as two three-vectors."""
    aa = cutlass.Float32(0.0)
    bb = cutlass.Float32(0.0)
    ab = cutlass.Float32(0.0)
    area2 = cutlass.Float32(0.0)
    for axis in cutlass.range_constexpr(3):
        aa += deformation[0, axis] * deformation[0, axis]
        bb += deformation[1, axis] * deformation[1, axis]
        ab += deformation[0, axis] * deformation[1, axis]
        normal = (
            deformation[0, (axis + 1) % 3] * deformation[1, (axis + 2) % 3]
            - deformation[0, (axis + 2) % 3] * deformation[1, (axis + 1) % 3]
        )
        area2 += normal * normal
    angle = 0.5 * cute.math.atan2(2.0 * ab, aa - bb)
    cosine, sine = (cute.math.cos(angle), cute.math.sin(angle))
    frame = cute.make_rmem_tensor(
        cute.make_ordered_layout((2, 3), order=(1, 0)), cutlass.Float32
    )
    sigma = cute.make_rmem_tensor(
        cute.make_ordered_layout((2,), order=(0,)), cutlass.Float32
    )
    local = cute.make_rmem_tensor(
        cute.make_ordered_layout((5,), order=(0,)), cutlass.Float32
    )
    norm0 = cutlass.Float32(0.0)
    for axis in cutlass.range_constexpr(3):
        frame[0, axis] = cosine * deformation[0, axis] + sine * deformation[1, axis]
        norm0 += frame[0, axis] * frame[0, axis]
    sigma[0] = cute.math.sqrt(norm0)
    if sigma[0] > 0:
        for axis in cutlass.range_constexpr(3):
            frame[0, axis] /= sigma[0]
    else:
        for axis in cutlass.range_constexpr(3):
            frame[0, axis] = cutlass.Float32(axis == 0)
    overlap = cutlass.Float32(0.0)
    for axis in cutlass.range_constexpr(3):
        frame[1, axis] = -sine * deformation[0, axis] + cosine * deformation[1, axis]
        overlap += frame[0, axis] * frame[1, axis]
    norm1 = cutlass.Float32(0.0)
    for axis in cutlass.range_constexpr(3):
        frame[1, axis] -= overlap * frame[0, axis]
        norm1 += frame[1, axis] * frame[1, axis]
    sigma[1] = cute.math.sqrt(area2) / max(sigma[0], 1e-30) if sigma[0] > 0 else 0.0
    if norm1 > 0:
        for axis in cutlass.range_constexpr(3):
            frame[1, axis] /= cute.math.sqrt(norm1)
    else:
        basis = cutlass.Int32(0)
        if abs(frame[0, 1]) < abs(frame[0, 0]):
            basis = 1
        if abs(frame[0, 2]) < abs(frame[0, basis]):
            basis = 2
        norm1 = 0.0
        for axis in cutlass.range_constexpr(3):
            frame[1, axis] = (
                cutlass.Float32(axis == basis) - frame[0, basis] * frame[0, axis]
            )
            norm1 += frame[1, axis] * frame[1, axis]
        for axis in cutlass.range_constexpr(3):
            frame[1, axis] /= cute.math.sqrt(norm1)
    nh_sigma_projection(sigma, ratio, local)
    for axis in cutlass.range_constexpr(3):
        projected[0, axis] = (
            local[0] * frame[0, axis] * cosine - local[1] * frame[1, axis] * sine
        )
        projected[1, axis] = (
            local[0] * frame[0, axis] * sine + local[1] * frame[1, axis] * cosine
        )
    diagnostic[0], diagnostic[1] = (local[2], local[4])


@common_kernel
@cute.jit
def membrane_factors(
    factors_out: ElementFactors,
    forces: GMemWrite[F32],
    elements: GMemRead[U32],
    aligned: GMemRead[F32],
    prior0: GMemRead[F32],
    element: Int32,
    dt: Float32,
    fibers: tuple[Float32, Float32] | None,
):
    positions = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    rest = cute.make_rmem_tensor(
        cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32
    )
    coefficients = cute.make_rmem_tensor(
        cute.make_ordered_layout((5,), order=(0,)), cutlass.Float32
    )
    metric = cute.make_rmem_tensor(
        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
    )
    geometry = cute.make_rmem_tensor(
        cute.make_ordered_layout((8, 3), order=(1, 0)), cutlass.Float32
    )
    correction = cute.make_rmem_tensor(
        cute.make_ordered_layout((5,), order=(0,)), cutlass.Float32
    )
    packed = cute.make_rmem_tensor(
        cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32
    )
    flags = cutlass.Int32(elements.load((element, 6)))
    prior = cutlass.Int32(elements.load((element, 5)))
    for corner in cutlass.range_constexpr(3):
        vertex = cutlass.Int32(elements.load((element, corner)))
        for k in cutlass.range_constexpr(4):
            packed[k] = aligned.load((vertex, 0, k))
        for k in cutlass.range_constexpr(3):
            positions[corner, k] = packed[k]
    for k in cutlass.range_constexpr(4):
        rest[k] = elements.load((element, 7 + k)).bitcast(cutlass.Float32)
    for k in cutlass.range_constexpr(5):
        coefficients[k] = elements.load((element, 11 + k)).bitcast(cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        metric[k] = cutlass.Float32(0)
        if flags & 2 != 0:
            metric[k] = prior0.load((prior, 0, k)) + cutlass.Float32(k != 1)
    for i in cutlass.range_constexpr(8):
        for k in cutlass.range_constexpr(3):
            geometry[i, k] = cutlass.Float32(0)
    membrane_geometry(positions, rest, geometry)
    projected = cute.make_rmem_tensor(
        cute.make_ordered_layout((2, 3), order=(1, 0)), cutlass.Float32
    )
    diagnostic = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    if flags & 4:
        nh_membrane_projection(geometry, coefficients[4], projected, diagnostic)
        for k in cutlass.range_constexpr(5):
            correction[k] = coefficients[3] if k == 3 else 0.0
        if diagnostic[1] != 0:
            correction[3] = cutlass.Float32(float("nan"))
    else:
        membrane_tangent_coefficients(
            geometry,
            coefficients[0],
            coefficients[3] * (geometry[7, 0] - coefficients[4]),
            correction,
        )
    measure = elements.load((element, 16)).bitcast(cutlass.Float32)
    force = cute.make_rmem_tensor(
        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
    )
    for corner in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            force[k] = cutlass.Float32(0)
        ff = cute.make_rmem_tensor(
            cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
        )
        mu = cutlass.Float32(coefficients[0])
        damp = cutlass.Float32(coefficients[2])
        if flags & 1 != 0:
            aa = cutlass.Float32(geometry[6, 0])
            bb = cutlass.Float32(geometry[6, 1])
            ab = cutlass.Float32(geometry[6, 2])
            J = cutlass.Float32(geometry[7, 0])
            ln = cutlass.Float32(coefficients[3])
            alpha = cutlass.Float32(coefficients[4])
            stress = cutlass.Float32(ln * (J - alpha))
            m0 = cutlass.Float32(
                rest[0] * cutlass.Float32(corner == 1)
                - rest[0] * cutlass.Float32(corner == 0)
                + rest[2] * cutlass.Float32(corner == 2)
                - rest[2] * cutlass.Float32(corner == 0)
            )
            m1 = cutlass.Float32(
                rest[1] * cutlass.Float32(corner == 1)
                - rest[1] * cutlass.Float32(corner == 0)
                + rest[3] * cutlass.Float32(corner == 2)
                - rest[3] * cutlass.Float32(corner == 0)
            )
            for k in cutlass.range_constexpr(3):
                ff[k] = -(
                    (mu * geometry[0, k] + stress * geometry[3, k]) * m0
                    + (mu * geometry[1, k] + stress * geometry[4, k]) * m1
                )
                if flags & 4:
                    ff[k] = coefficients[3] * (
                        (projected[0, k] - geometry[0, k]) * m0
                        + (projected[1, k] - geometry[1, k]) * m1
                    )
                if cutlass.const_expr(fibers is not None):
                    assert fibers is not None
                    fiber0, fiber1 = fibers
                    if fiber0 > 0 or fiber1 > 0:
                        ff[k] -= 0.5 * (
                            fiber0 * (aa - 1.0) * m0 * geometry[0, k]
                            + fiber1 * (bb - 1.0) * m1 * geometry[1, k]
                        )
            if flags & 2 != 0:
                v0, v1, v2 = local_arrays(3)
                for k in cutlass.range_constexpr(3):
                    v0[k] = 2.0 * m0 * geometry[0, k]
                    v1[k] = m0 * geometry[1, k] + m1 * geometry[0, k]
                    v2[k] = 2.0 * m1 * geometry[1, k]
                r0 = cutlass.Float32((aa - metric[0]) / dt)
                r1 = cutlass.Float32((ab - metric[1]) / dt)
                r2 = cutlass.Float32((bb - metric[2]) / dt)
                for k in cutlass.range_constexpr(3):
                    ff[k] += -damp * (v0[k] * r0 + v1[k] * (2.0 * r1) + v2[k] * r2)
            for k in cutlass.range_constexpr(3):
                force[k] += ff[k] * measure
        for k in cutlass.range_constexpr(3):
            forces.store(force[k], (corner * 3 + k, element))
    for k in cutlass.range_constexpr(24):
        factors_out.store(geometry[k // 3, k % 3], k)
    for k in cutlass.range_constexpr(3):
        factors_out.store(geometry[2, k], 24 + k)
    for k in cutlass.range_constexpr(5):
        factors_out.store(correction[k], 27 + k)
    for k in cutlass.range_constexpr(3):
        factors_out.store(rest[k], 6 + k)
    factors_out.store(rest[3], 15)
    factors_out.store(0.0 if flags & 4 else coefficients[3], 16)
    factors_out.store(measure, 17)
    factors_out.store(2 * coefficients[2] / dt if flags & 2 != 0 else 0.0, 18)
    factors_out.store(cutlass.Float32(flags & 1 != 0), 19)
    if cutlass.const_expr(fibers is not None):
        assert fibers is not None
        _factor_values = fibers
        factors_out.store(_factor_values[0], 20)
        factors_out.store(_factor_values[1], 21)


@common_kernel
@cute.jit
def bending_factors(
    factors_out: ElementFactors,
    forces: GMemWrite[F32],
    elements: GMemRead[U32],
    aligned: GMemRead[F32],
    prior1: GMemRead[F32],
    element: Int32,
    dt: Float32,
    length_scale: Float32,
    tetrahedral: Boolean,
):
    factors_out.store(1.0, 31)
    x = cute.make_rmem_tensor(
        cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32
    )
    ids = cute.make_rmem_tensor(
        cute.make_ordered_layout((4, 1), order=(1, 0)), cutlass.Int32
    )
    packet = cute.make_rmem_tensor(
        cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32
    )
    edge, eh, a, b, c, d, n1, n2, cr = local_arrays(9)
    gradient = cute.make_rmem_tensor(
        cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32
    )
    theta = cute.make_rmem_tensor(
        cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
    )
    valid = cute.make_rmem_tensor(
        cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32
    )
    force = cute.make_rmem_tensor(
        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
    )
    flags = cutlass.Int32(elements.load((element, 6)))
    if tetrahedral:
        factors_out.store(1.0, 31)
    prior = cutlass.Int32(elements.load((element, 5)))
    stiffness = elements.load((element, 11)).bitcast(cutlass.Float32)
    damping = elements.load((element, 12)).bitcast(cutlass.Float32)
    rest_length = elements.load((element, 7)).bitcast(cutlass.Float32)
    rest_angle = elements.load((element, 8)).bitcast(cutlass.Float32)
    previous_valid = cutlass.Float32(prior1.load((prior, 0, 1)).bitcast(cutlass.Uint32))
    previous_angle = prior1.load((prior, 0, 0)) + rest_angle
    theta[0], valid[0] = (cutlass.Float32(0), 0)
    for corner in cutlass.range_constexpr(4):
        ids[corner, 0] = cutlass.Int32(elements.load((element, corner)))
        for k in cutlass.range_constexpr(4):
            packet[k] = aligned.load((ids[corner, 0], 0, k))
        for k in cutlass.range_constexpr(3):
            x[corner, k] = packet[k]
            gradient[corner, k] = cutlass.Float32(0)
    for k in cutlass.range_constexpr(13):
        factors_out.store(cutlass.Float32(0), k)
    if flags & 1 != 0 and ids[0, 0] >= 0 and (ids[1, 0] >= 0):
        for k in cutlass.range_constexpr(3):
            edge[k] = x[3, k] - x[2, k]
        le = cute.math.sqrt(dot(edge, edge))
        if le >= 1e-06 * length_scale:
            for k in cutlass.range_constexpr(3):
                eh[k] = edge[k] * (1.0 / le)
                a[k], b[k] = (x[2, k] - x[0, k], x[3, k] - x[0, k])
                c[k], d[k] = (x[3, k] - x[1, k], x[2, k] - x[1, k])
            cross(a, b, n1)
            cross(c, d, n2)
            l1, l2 = (cute.math.sqrt(dot(n1, n1)), cute.math.sqrt(dot(n2, n2)))
            if (
                l1 >= 1e-06 * length_scale * length_scale
                and l2 >= 1e-06 * length_scale * length_scale
            ):
                da, db, dc, dd = (dot(eh, a), dot(eh, b), dot(eh, c), dot(eh, d))
                for k in cutlass.range_constexpr(3):
                    n1[k] *= 1.0 / l1
                    n2[k] *= 1.0 / l2
                    factors_out.store(n1[k] * (-le * (1.0 / l1)), k)
                    factors_out.store(n2[k] * (-le * (1.0 / l2)), 3 + k)
                    factors_out.store(
                        n1[k] * (db * (1.0 / l1)) + n2[k] * (dc * (1.0 / l2)), 6 + k
                    )
                    factors_out.store(
                        n1[k] * (-da * (1.0 / l1)) + n2[k] * (-dd * (1.0 / l2)), 9 + k
                    )
                cross(n1, n2, cr)
                theta[0], valid[0] = (cute.math.atan2(dot(cr, eh), dot(n1, n2)), 1)
                for corner in cutlass.range_constexpr(4):
                    u = (
                        db * cutlass.Float32(corner == 2)
                        - da * cutlass.Float32(corner == 3)
                        - le * cutlass.Float32(corner == 0)
                    )
                    v = (
                        dc * cutlass.Float32(corner == 2)
                        - dd * cutlass.Float32(corner == 3)
                        - le * cutlass.Float32(corner == 1)
                    )
                    for k in cutlass.range_constexpr(3):
                        gradient[corner, k] = n1[k] * (u / l1) + n2[k] * (v / l2)
                factors_out.store(
                    rest_length
                    * (
                        stiffness
                        + (
                            damping / dt
                            if flags & 2 != 0 and cutlass.Int32(previous_valid) > 0
                            else 0.0
                        )
                    ),
                    12,
                )
    for corner in cutlass.range_constexpr(4):
        for k in cutlass.range_constexpr(3):
            force[k] = cutlass.Float32(0)
        if flags & 1 != 0 and ids[0, 0] >= 0 and (ids[1, 0] >= 0) and (valid[0] != 0):
            stiffness_scale = stiffness * rest_length
            for k in cutlass.range_constexpr(3):
                force[k] += (
                    -stiffness_scale * (theta[0] - rest_angle) * gradient[corner, k]
                )
            if flags & 2 != 0 and cutlass.Int32(previous_valid) != 0:
                delta = cutlass.Float32(theta[0] - previous_angle)
                if delta > 3.141592653589793:
                    delta -= 6.283185307179586
                elif delta < -3.141592653589793:
                    delta += 6.283185307179586
                for k in cutlass.range_constexpr(3):
                    force[k] += (
                        -damping * rest_length * (delta / dt) * gradient[corner, k]
                    )
        for k in cutlass.range_constexpr(3):
            forces.store(force[k], (corner * 3 + k, element))


@common_kernel
@cute.jit
def tetrahedron_factors(
    factors_out: ElementFactors,
    forces: GMemWrite[F32],
    elements: GMemRead[U32],
    aligned: GMemRead[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    element: Int32,
    dt: Float32,
):
    prior = cutlass.Int32(elements.load((element, 5)))
    pose = cutlass.Int32(integers.load((0, Field.tet_poses))) + 9 * prior
    properties = cutlass.Int32(integers.load((0, Field.tet_materials))) + 3 * prior
    mu = cutlass.Float32(scalars.load((0, properties)))
    lam = cutlass.Float32(scalars.load((0, properties + 1)))
    damping = cutlass.Float32(scalars.load((0, properties + 2)))
    active = mu > 0 or lam > 0
    rest = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    deformation = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    previous = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    cofactor = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    rates = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    vertices = cute.make_rmem_tensor(
        cute.make_ordered_layout((4,), order=(0,)), cutlass.Int32
    )
    for corner in cutlass.range_constexpr(4):
        vertices[corner] = cutlass.Int32(elements.load((element, corner)))
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            rest[i, j] = cutlass.Float32(scalars.load((0, pose + 3 * i + j)))
            deformation[i, j] = 0.0
            previous[i, j] = 0.0
    for axis in cutlass.range_constexpr(3):
        for column in cutlass.range_constexpr(3):
            for edge in cutlass.range_constexpr(3):
                deformation[axis, column] += (
                    aligned.load((vertices[edge + 1], 0, axis))
                    - aligned.load((vertices[0], 0, axis))
                ) * rest[edge, column]
    if damping > 0:
        for axis in cutlass.range_constexpr(3):
            for column in cutlass.range_constexpr(3):
                for edge in cutlass.range_constexpr(3):
                    previous[axis, column] += (
                        scalars.load(
                            (
                                0,
                                cutlass.Int32(integers.load((0, Field.old_q)))
                                + 3 * vertices[edge + 1]
                                + axis,
                            )
                        )
                        - scalars.load(
                            (
                                0,
                                cutlass.Int32(integers.load((0, Field.old_q)))
                                + 3 * vertices[0]
                                + axis,
                            )
                        )
                    ) * rest[edge, column]
        for j in cutlass.range_constexpr(3):
            for k in cutlass.range_constexpr(j, 3):
                rates[j, k] = 0.0
                for component in cutlass.range_constexpr(3):
                    rates[j, k] += (
                        deformation[component, j] * deformation[component, k]
                        - previous[component, j] * previous[component, k]
                    ) / dt
    for axis in cutlass.range_constexpr(3):
        for column in cutlass.range_constexpr(3):
            cofactor[axis, column] = matrix_cofactor(deformation, axis, column)
    volume = 1.0 / (6.0 * cutlass.Float32(determinant(rest)))
    bulk = lam + mu
    jacobian = cutlass.Float32(0.0)
    for axis in cutlass.range_constexpr(3):
        jacobian += deformation[axis, 0] * cofactor[axis, 0]
    stress = bulk * (jacobian - 1.0 - mu / signed_floor(bulk, 1e-06))
    for corner in cutlass.range_constexpr(4):
        shape = cute.make_rmem_tensor(
            cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
        )
        for column in cutlass.range_constexpr(3):
            shape[column] = (
                -(rest[0, column] + rest[1, column] + rest[2, column])
                if corner == 0
                else rest[max(0, corner - 1), column]
            )
        for axis in cutlass.range_constexpr(3):
            force = cutlass.Float32(0.0)
            for column in cutlass.range_constexpr(3):
                force -= (
                    volume
                    * shape[column]
                    * (mu * deformation[axis, column] + stress * cofactor[axis, column])
                )
            if damping > 0:
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(j, 3):
                        gradient = (
                            deformation[axis, k] * shape[j]
                            + deformation[axis, j] * shape[k]
                        )
                        force -= (
                            volume
                            * damping
                            * (1.0 if j == k else 2.0)
                            * rates[j, k]
                            * gradient
                        )
            forces.store(force if active else 0.0, (3 * corner + axis, element))
    for axis in cutlass.range_constexpr(3):
        for column in cutlass.range_constexpr(3):
            factors_out.store(deformation[axis, column], 3 * column + axis)
            factors_out.store(rest[axis, column], 9 + 3 * axis + column)
            cg = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(3):
                cg += cofactor[column, k] * rest[axis, k]
            factors_out.store(cg, 18 + 3 * axis + column)
    factors_out.store(volume * mu if active else 0.0, 27)
    factors_out.store(volume * bulk if active else 0.0, 28)
    factors_out.store(
        2.0 * volume * damping / dt if active and damping > 0 else 0.0, 29
    )
    factors_out.store(2.0, 31)


@common_kernel
@cute.jit
def element_factors(
    reinforced: Constexpr[bool],
    factors_out: ElementFactors,
    forces: GMemWrite[F32],
    elements: GMemRead[U32],
    aligned: GMemRead[F32],
    prior0: GMemRead[F32],
    prior1: GMemRead[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    tri_count: Int32,
    tetrahedral: Boolean,
    element: Int32,
    element_count: Int32,
):
    if element < element_count:
        dt = cutlass.Float32(
            scalars.load((0, cutlass.Int32(integers.load((0, Field.dt)))))
        )
        if element < tri_count:
            fibers = None
            if cutlass.const_expr(reinforced):
                base = cutlass.Int32(
                    integers.load((0, Field.tri_materials))
                ) + 5 * cutlass.Int32(elements.load((element, 5)))
                fibers = (scalars.load((0, base + 3)), scalars.load((0, base + 4)))
            membrane_factors(
                factors_out, forces, elements, aligned, prior0, element, dt, fibers
            )
        elif not tetrahedral or elements.load((element, 4)) == 1:
            if cutlass.Uint32(elements.load((element, 6))) & 4:
                origin = cutlass.Int32(elements.load((element, 0)))
                old = cutlass.Int32(integers.load((0, Field.old_q)))
                curvature, previous = local_arrays(2)
                for k in cutlass.range_constexpr(3):
                    curvature[k], previous[k] = (0.0, 0.0)
                for c in cutlass.range_constexpr(4):
                    vertex = cutlass.Int32(elements.load((element, c)))
                    weight = cutlass.Uint32(elements.load((element, 7 + c))).bitcast(
                        cutlass.Float32
                    )
                    factors_out.store(weight, c)
                    for k in cutlass.range_constexpr(3):
                        current_offset = cutlass.Float32(
                            aligned.load((vertex, 0, k))
                        ) - cutlass.Float32(aligned.load((origin, 0, k)))
                        old_offset = cutlass.Float32(
                            scalars.load((0, old + 3 * vertex + k))
                        ) - cutlass.Float32(scalars.load((0, old + 3 * origin + k)))
                        curvature[k] += weight * current_offset
                        previous[k] += weight * old_offset
                length = cute.math.sqrt(dot(curvature, curvature))
                stiffness = cutlass.Uint32(elements.load((element, 11))).bitcast(
                    cutlass.Float32
                )
                damping = (
                    cutlass.Uint32(elements.load((element, 12))).bitcast(
                        cutlass.Float32
                    )
                    / dt
                )
                rest_length = cutlass.Uint32(elements.load((element, 16))).bitcast(
                    cutlass.Float32
                )
                for k in cutlass.range_constexpr(3):
                    target = cutlass.Uint32(elements.load((element, 13 + k))).bitcast(
                        cutlass.Float32
                    )
                    if length > 0:
                        target = curvature[k] * rest_length / max(length, 1e-30)
                    force = stiffness * (target - curvature[k]) - damping * (
                        curvature[k] - previous[k]
                    )
                    for c in cutlass.range_constexpr(4):
                        forces.store(
                            cutlass.Float32(factors_out.load(c)) * force,
                            (3 * c + k, element),
                        )
                factors_out.store(stiffness + damping, 4)
                factors_out.store(3.0, 31)
            else:
                bending_factors(
                    factors_out,
                    forces,
                    elements,
                    aligned,
                    prior1,
                    element,
                    dt,
                    cutlass.Float32(
                        scalars.load(
                            (0, cutlass.Int32(integers.load((0, Field.length_scale))))
                        )
                    ),
                    tetrahedral,
                )
        else:
            tetrahedron_factors(
                factors_out, forces, elements, aligned, integers, scalars, element, dt
            )
