"""BSR assembly ownership and one-time binding of precompiled device stages."""

from __future__ import annotations

from typing import Optional



from dataclasses import dataclass
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import kernel_exports, variants
from enjade.contact.response import plane_width, plane_predictor, projected_force
from enjade.common.fields import Field
from enjade.common.math import (
    cofactor,
    cross,
    determinant,
    dot,
    packed_read,
    signed_floor,
    sym_index,
)
from enjade.common.math import cofactor as matrix_cofactor
from enjade.common.views import local_arrays



@cute.jit
def membrane_tangent_coefficients(geometry, mu, s, correction):
    """Old normal approximation and corrected tangent-plane block.

    Tangent-plane base modes are mu +/- s; the area-gradient outer product
    is added separately. Normal block is mu I + max(s,0)/J cof(F.T F).
    Entries 0:3 adjust normal curvature relative to the isotropic base;
    entries 3:5 are its projected tangent base and cross-column coefficient.
    """
    aa, bb, ab = geometry[6, 0], geometry[6, 1], geometry[6, 2]
    J = geometry[7, 0]
    positive = cutlass.Float32(max(0.0, mu + s))
    negative = cutlass.Float32(max(0.0, mu - s))
    correction[3] = 0.5 * (positive + negative)
    correction[4] = 0.5 * (positive - negative)
    scale = cutlass.Float32(max(0.0, s) / J)
    correction[0] = correction[3] - mu - scale * bb
    correction[1] = scale * ab
    correction[2] = correction[3] - mu - scale * aa


@cute.jit
def membrane_geometry(x, p, geometry):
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
    # The Gram difference loses the area of nearly collinear columns.
    # Cross products retain that area and provide the same analytic gradient.
    normal = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        # Compensated difference of products. A plain a*b-c*d contracts
        # asymmetrically under --fmad=true and invents area at collinearity.
        product = cutlass.Float32(cute.math.mul(geometry[0, (k + 2) % 3], geometry[1, (k + 1) % 3], rounding=cute.math.RoundingMode.NEAREST_EVEN),
        )
        error = cutlass.Float32(cute.math.fma(
                -geometry[0, (k + 2) % 3], geometry[1, (k + 1) % 3], product, rounding=cute.math.RoundingMode.NEAREST_EVEN),
        )
        normal[k] = (
            cute.math.fma(geometry[0, (k + 1) % 3], geometry[1, (k + 2) % 3], -product, rounding=cute.math.RoundingMode.NEAREST_EVEN)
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


@cute.jit
def nh_sigma_objective(p0, p1, s0, s1, ratio, value):
    p0d, p1d = cutlass.Float64(p0), cutlass.Float64(p1)
    s0d, s1d = cutlass.Float64(s0), cutlass.Float64(s1)
    log_j = cute.math.log(p0d) + cute.math.log(p1d)
    value[0] = (
        0.5 * (p0d * p0d + p1d * p1d - 2.0 - 2.0 * log_j)
        + 0.5 * cutlass.Float64(ratio) * log_j * log_j
        + (p0d - s0d) * (p0d - s0d)
        + (p1d - s1d) * (p1d - s1d)
    )


@cute.jit
def nh_sigma_projection(sigma, ratio, result):
    """Solve the two-value NH proximity problem without L-BFGS history.

    Inputs are nonnegative singular values and lambda/mu >= 0. The result
    contains projected values, relative gradient, iteration count and failure.
    Nonconvergence is explicit; callers must not silently publish that result.
    """
    s0, s1 = sigma[0], sigma[1]
    p0 = cutlass.Float32(max(s0, 1e-4))
    p1 = cutlass.Float32(max(s1, 1e-4))
    done = cutlass.Boolean(False)
    iterations = cutlass.Int32(0)
    relative = cutlass.Float32(float("inf"))
    current = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float64)
    candidate = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float64)
    for iteration in cutlass.range(50):
        if not done:
            log_j = cute.math.log(p0) + cute.math.log(p1)
            stress = ratio * log_j - 1.0
            g0 = 3.0 * p0 - 2.0 * s0 + stress / p0
            g1 = 3.0 * p1 - 2.0 * s1 + stress / p1
            relative = max(abs(g0), abs(g1)) / (1.0 + max(s0, s1))
            if relative <= 2e-6:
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
                for backtrack in cutlass.range(24):
                    if not accepted:
                        trial0, trial1 = p0 + rate * d0, p1 + rate * d1
                        if trial0 > 0 and trial1 > 0:
                            nh_sigma_objective(trial0, trial1, s0, s1, ratio, candidate)
                            if cute.math.isfinite(candidate[0]) and candidate[0] <= current[0] + 1e-4 * rate * slope:
                                p0, p1 = trial0, trial1
                                accepted = True
                        rate *= 0.5
                iterations += 1
                if not accepted:
                    done = True
    log_j = cute.math.log(p0) + cute.math.log(p1)
    stress = ratio * log_j - 1.0
    relative = max(
        abs(3.0 * p0 - 2.0 * s0 + stress / p0),
        abs(3.0 * p1 - 2.0 * s1 + stress / p1),
    ) / (1.0 + max(s0, s1))
    result[0], result[1] = p0, p1
    result[2], result[3] = relative, cutlass.Float32(iterations)
    result[4] = cutlass.Float32(relative > 2e-6 or not (cute.math.isfinite(relative)))


@cute.jit
def nh_membrane_projection(deformation, ratio, projected, diagnostic):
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
    cosine, sine = cute.math.cos(angle), cute.math.sin(angle)
    frame = cute.make_rmem_tensor(cute.make_ordered_layout((2, 3), order=(1, 0)), cutlass.Float32)
    sigma = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Float32)
    local = cute.make_rmem_tensor(cute.make_ordered_layout((5,), order=(0,)), cutlass.Float32)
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
        # A collapsed column has no defined orientation. Pick the canonical
        # axis least parallel to the surviving column, then orthogonalize it.
        basis = cutlass.Int32(0)
        if abs(frame[0, 1]) < abs(frame[0, 0]):
            basis = 1
        if abs(frame[0, 2]) < abs(frame[0, basis]):
            basis = 2
        norm1 = 0.0
        for axis in cutlass.range_constexpr(3):
            frame[1, axis] = cutlass.Float32(axis == basis) - frame[0, basis] * frame[0, axis]
            norm1 += frame[1, axis] * frame[1, axis]
        for axis in cutlass.range_constexpr(3):
            frame[1, axis] /= cute.math.sqrt(norm1)
    nh_sigma_projection(sigma, ratio, local)
    for axis in cutlass.range_constexpr(3):
        projected[0, axis] = local[0] * frame[0, axis] * cosine - local[1] * frame[1, axis] * sine
        projected[1, axis] = local[0] * frame[0, axis] * sine + local[1] * frame[1, axis] * cosine
    diagnostic[0], diagnostic[1] = local[2], local[4]


@cute.jit
def membrane_factors(factors_out, forces, elements, aligned, prior0, element, dt, factor_row=None):
    row = element if cutlass.const_expr(factor_row is None) else factor_row
    positions = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    rest = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
    coefficients = cute.make_rmem_tensor(cute.make_ordered_layout((5,), order=(0,)), cutlass.Float32)
    metric = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
    geometry = cute.make_rmem_tensor(cute.make_ordered_layout((8, 3), order=(1, 0)), cutlass.Float32)
    correction = cute.make_rmem_tensor(cute.make_ordered_layout((5,), order=(0,)), cutlass.Float32)
    packed = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
    flags = cutlass.Int32(elements[element, 6])
    prior = cutlass.Int32(elements[element, 5])
    for corner in cutlass.range_constexpr(3):
        vertex = cutlass.Int32(elements[element, corner])
        for k in cutlass.range_constexpr(4):
            packed[k] = aligned[vertex, 0, k]
        for k in cutlass.range_constexpr(3):
            positions[corner, k] = packed[k]
    for k in cutlass.range_constexpr(4):
        rest[k] = (elements[element, 7 + k]).bitcast(cutlass.Float32)
    for k in cutlass.range_constexpr(5):
        coefficients[k] = (
            elements[element, 11 + k]).bitcast(cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        metric[k] = cutlass.Float32(0)
        if flags & 2 != 0:
            metric[k] = prior0[prior, 0, k] + cutlass.Float32(k != 1)
    for i in cutlass.range_constexpr(8):
        for k in cutlass.range_constexpr(3):
            geometry[i, k] = cutlass.Float32(0)
    membrane_geometry(positions, rest, geometry)
    projected = cute.make_rmem_tensor(cute.make_ordered_layout((2,3), order=(1,0)), cutlass.Float32)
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
    measure = (elements[element, 16]).bitcast(cutlass.Float32)
    force = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
    for corner in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            force[k] = cutlass.Float32(0)
        ff = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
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
            m0 = cutlass.Float32((
                    rest[0] * cutlass.Float32(corner == 1)
                    - rest[0] * cutlass.Float32(corner == 0)
                    + rest[2] * cutlass.Float32(corner == 2)
                    - rest[2] * cutlass.Float32(corner == 0)
                ),
            )
            m1 = cutlass.Float32((
                    rest[1] * cutlass.Float32(corner == 1)
                    - rest[1] * cutlass.Float32(corner == 0)
                    + rest[3] * cutlass.Float32(corner == 2)
                    - rest[3] * cutlass.Float32(corner == 0)
                ),
            )
            for k in cutlass.range_constexpr(3):
                ff[k] = -(
                    (mu * geometry[0, k] + stress * geometry[3, k]) * m0
                    + (mu * geometry[1, k] + stress * geometry[4, k]) * m1
                )
                if flags & 4:
                    ff[k] = coefficients[3] * ((projected[0,k]-geometry[0,k])*m0+(projected[1,k]-geometry[1,k])*m1)
            if flags & 2 != 0:
                v0, v1, v2 = local_arrays(3)
                for k in cutlass.range_constexpr(3):
                    v0[k] = (2.0 * m0) * geometry[0, k]
                    v1[k] = m0 * geometry[1, k] + m1 * geometry[0, k]
                    v2[k] = (2.0 * m1) * geometry[1, k]
                r0 = cutlass.Float32((aa - metric[0]) / dt)
                r1 = cutlass.Float32((ab - metric[1]) / dt)
                r2 = cutlass.Float32((bb - metric[2]) / dt)
                for k in cutlass.range_constexpr(3):
                    ff[k] += -damp * (v0[k] * r0 + v1[k] * (2.0 * r1) + v2[k] * r2)
            for k in cutlass.range_constexpr(3):
                force[k] += ff[k] * measure
        for k in cutlass.range_constexpr(3):
            forces[corner * 3 + k, element] = force[k]
    for k in cutlass.range_constexpr(24):
        factors_out[row, k] = geometry[k // 3, k % 3]
    for k in cutlass.range_constexpr(3):
        factors_out[row, 24 + k] = geometry[2, k]
    for k in cutlass.range_constexpr(5):
        factors_out[row, 27 + k] = correction[k]
    for k in cutlass.range_constexpr(3):
        factors_out[row, 6 + k] = rest[k]
    factors_out[row, 15] = rest[3]
    factors_out[row, 16] = 0.0 if flags & 4 else coefficients[3]
    factors_out[row, 17] = measure
    factors_out[row, 18] = (2 * coefficients[2] / dt if flags & 2 != 0 else 0.0)
    factors_out[row, 19] = cutlass.Float32(flags & 1 != 0)


@cute.jit
def bending_factors(factors_out, forces, elements, aligned, prior1, element, dt, length_scale, tetrahedral=False, factor_row=None):
    row = element if cutlass.const_expr(factor_row is None) else factor_row
    factors_out[row, 31] = 1.0
    x = cute.make_rmem_tensor(cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32)
    ids = cute.make_rmem_tensor(cute.make_ordered_layout((4, 1), order=(1, 0)), cutlass.Int32)
    packet = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
    edge, eh, a, b, c, d, n1, n2, cr = local_arrays(9)
    gradient = cute.make_rmem_tensor(cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32)
    theta = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    valid = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
    force = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
    flags = cutlass.Int32(elements[element, 6])
    if tetrahedral:
        factors_out[row, 31] = 1.0
    prior = cutlass.Int32(elements[element, 5])
    stiffness = (elements[element, 11]).bitcast(cutlass.Float32)
    damping = (elements[element, 12]).bitcast(cutlass.Float32)
    rest_length = (elements[element, 7]).bitcast(cutlass.Float32)
    rest_angle = (elements[element, 8]).bitcast(cutlass.Float32)
    previous_valid = cutlass.Float32((prior1[prior, 0, 1]).bitcast(cutlass.Uint32))
    previous_angle = prior1[prior, 0, 0] + rest_angle
    theta[0], valid[0] = cutlass.Float32(0), 0
    for corner in cutlass.range_constexpr(4):
        ids[corner, 0] = cutlass.Int32(elements[element, corner])
        for k in cutlass.range_constexpr(4):
            packet[k] = aligned[ids[corner, 0], 0, k]
        for k in cutlass.range_constexpr(3):
            x[corner, k] = packet[k]
            gradient[corner, k] = cutlass.Float32(0)
    for k in cutlass.range_constexpr(13):
        factors_out[row, k] = cutlass.Float32(0)
    if flags & 1 != 0 and ids[0, 0] >= 0 and ids[1, 0] >= 0:
        for k in cutlass.range_constexpr(3):
            edge[k] = x[3, k] - x[2, k]
        le = cute.math.sqrt(dot(edge, edge))
        if le >= 1e-6 * length_scale:
            for k in cutlass.range_constexpr(3):
                eh[k] = edge[k] * (1.0 / le)
                a[k], b[k] = x[2, k] - x[0, k], x[3, k] - x[0, k]
                c[k], d[k] = x[3, k] - x[1, k], x[2, k] - x[1, k]
            cross(a, b, n1)
            cross(c, d, n2)
            l1, l2 = cute.math.sqrt(dot(n1, n1)), cute.math.sqrt(dot(n2, n2))
            if (
                l1 >= 1e-6 * length_scale * length_scale
                and l2 >= 1e-6 * length_scale * length_scale
            ):
                da, db, dc, dd = dot(eh, a), dot(eh, b), dot(eh, c), dot(eh, d)
                for k in cutlass.range_constexpr(3):
                    n1[k] *= 1.0 / l1
                    n2[k] *= 1.0 / l2
                    factors_out[row, k] = n1[k] * (-le * (1.0 / l1))
                    factors_out[row, 3 + k] = n2[k] * (-le * (1.0 / l2))
                    factors_out[row, 6 + k] = n1[k] * (db * (1.0 / l1)) + n2[k] * (
                        dc * (1.0 / l2)
                    )
                    factors_out[row, 9 + k] = n1[k] * (-da * (1.0 / l1)) + n2[k] * (
                        -dd * (1.0 / l2)
                    )
                cross(n1, n2, cr)
                theta[0], valid[0] = cute.math.atan2(dot(cr, eh), dot(n1, n2)), 1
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
                factors_out[row, 12] = rest_length * (
                    stiffness
                    + (damping / dt if flags & 2 != 0 and cutlass.Int32(previous_valid) > 0 else 0.0)
                )
    for corner in cutlass.range_constexpr(4):
        for k in cutlass.range_constexpr(3):
            force[k] = cutlass.Float32(0)
        if flags & 1 != 0 and ids[0, 0] >= 0 and ids[1, 0] >= 0 and valid[0] != 0:
            stiffness_scale = stiffness * rest_length
            for k in cutlass.range_constexpr(3):
                force[k] += (-stiffness_scale * (theta[0] - rest_angle)) * gradient[
                    corner, k
                ]
            if flags & 2 != 0 and cutlass.Int32(previous_valid) != 0:
                delta = cutlass.Float32(theta[0] - previous_angle)
                if delta > 3.141592653589793:
                    delta -= 6.283185307179586
                elif delta < -3.141592653589793:
                    delta += 6.283185307179586
                for k in cutlass.range_constexpr(3):
                    force[k] += (-damping * rest_length * (delta / dt)) * gradient[
                        corner, k
                    ]
        for k in cutlass.range_constexpr(3):
            forces[corner * 3 + k, element] = force[k]


@cute.jit
def tetrahedron_factors(factors_out, forces, elements, aligned, integers, scalars, element, dt, factor_row=None):
    row = element if cutlass.const_expr(factor_row is None) else factor_row
    prior = cutlass.Int32(elements[element, 5])
    pose = cutlass.Int32(integers[0, Field.tet_poses]) + 9 * prior
    properties = cutlass.Int32(integers[0, Field.tet_materials]) + 3 * prior
    mu = cutlass.Float32(scalars[0, properties])
    lam = cutlass.Float32(scalars[0, properties + 1])
    damping = cutlass.Float32(scalars[0, properties + 2])
    active = mu > 0 or lam > 0
    rest = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    deformation = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    previous = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    cofactor = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    rates = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    vertices = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Int32)
    for corner in cutlass.range_constexpr(4):
        vertices[corner] = cutlass.Int32(elements[element, corner])
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            rest[i, j] = cutlass.Float32(scalars[0, pose + 3 * i + j])
            deformation[i, j] = 0.0
            previous[i, j] = 0.0
    for axis in cutlass.range_constexpr(3):
        for column in cutlass.range_constexpr(3):
            for edge in cutlass.range_constexpr(3):
                deformation[axis, column] += (
                    aligned[vertices[edge + 1], 0, axis]
                    - aligned[vertices[0], 0, axis]
                ) * rest[edge, column]
    if damping > 0:
        for axis in cutlass.range_constexpr(3):
            for column in cutlass.range_constexpr(3):
                for edge in cutlass.range_constexpr(3):
                    previous[axis, column] += (
                        scalars[
                            0,
                            cutlass.Int32(integers[0, Field.old_q])
                            + 3 * vertices[edge + 1]
                            + axis,
                        ]
                        - scalars[
                            0, cutlass.Int32(integers[0, Field.old_q]) + 3 * vertices[0] + axis
                        ]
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
    volume = 1.0 / (6.0 * determinant(rest))
    bulk = lam + mu
    jacobian = cutlass.Float32(0.0)
    for axis in cutlass.range_constexpr(3):
        jacobian += deformation[axis, 0] * cofactor[axis, 0]
    stress = bulk * (jacobian - 1.0 - mu / signed_floor(bulk, 1e-6))
    for corner in cutlass.range_constexpr(4):
        shape = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
        for column in cutlass.range_constexpr(3):
            shape[column] = (-(rest[0, column] + rest[1, column] + rest[2, column]) if corner == 0 else rest[max(0, corner - 1), column])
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
            forces[3 * corner + axis, element] = (force if active else 0.0)
    for axis in cutlass.range_constexpr(3):
        for column in cutlass.range_constexpr(3):
            factors_out[row, 3 * column + axis] = deformation[axis, column]
            factors_out[row, 9 + 3 * axis + column] = rest[axis, column]
            cg = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(3):
                cg += cofactor[column, k] * rest[axis, k]
            factors_out[row, 18 + 3 * axis + column] = cg
    factors_out[row, 27] = (volume * mu if active else 0.0)
    factors_out[row, 28] = (volume * bulk if active else 0.0)
    factors_out[row, 29] = (2.0 * volume * damping / dt if active and damping > 0 else 0.0)
    factors_out[row, 31] = 2.0


def rest_gradient(f, element, corner):
    first = cutlass.Float32(corner == 1) - cutlass.Float32(corner == 0)
    second = cutlass.Float32(corner == 2) - cutlass.Float32(corner == 0)
    return (
        f[element, 6] * first + f[element, 8] * second,
        f[element, 7] * first + f[element, 15] * second,
    )


@cute.jit
def surface_factors(storage):
    # Surface elements are produced one per lane. Consecutive elements
    # share a contiguous component, viewed with the same [element, field]
    # indexing as the per-element volume layout.
    count = cute.size(storage, mode=[0])
    return cute.make_tensor(storage.iterator, cute.make_layout((count, 32), stride=(1, count)))


@cute.jit
def factor_add(storage, element, a, b, h, membranes, tetrahedral=False):
    f = storage if cutlass.const_expr(tetrahedral) else surface_factors(storage)
    if element < membranes:
        if f[element, 19] != 0:
            m0, m1 = rest_gradient(f, element, a)
            n0, n1 = rest_gradient(f, element, b)
            dp = m0 * n0 + m1 * n1
            nc = m0 * (f[element, 27] * n0 + f[element, 28] * n1) + m1 * (
                f[element, 28] * n0 + f[element, 29] * n1
            )
            cc = f[element, 31] * (m1 * n0 - m0 * n1)
            diagonal = f[element, 30] * dp
            fa, fb, ga, gb = local_arrays(4)
            for i in cutlass.range_constexpr(3):
                ga[i] = m0 * f[element, 9 + i] + m1 * f[element, 12 + i]
                gb[i] = n0 * f[element, 9 + i] + n1 * f[element, 12 + i]
                fa[i] = m0 * f[element, i] + m1 * f[element, 3 + i]
                fb[i] = n0 * f[element, i] + n1 * f[element, 3 + i]
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    value = cutlass.Float32(f[element, 16] * ga[i] * gb[j]
                        + diagonal * cutlass.Float32(i == j)
                        - f[element, 24 + i] * f[element, 24 + j] * nc,
                    )
                    value += cc * (
                        cutlass.Float32(j == (i + 2) % 3) * f[element, 24 + (i + 1) % 3]
                        - cutlass.Float32(j == (i + 1) % 3) * f[element, 24 + (i + 2) % 3]
                    )
                    value += f[element, 18] * (
                        dp
                        * (
                            f[element, i] * f[element, j]
                            + f[element, 3 + i] * f[element, 3 + j]
                        )
                        + fb[i] * fa[j]
                    )
                    h[i, j] += value * f[element, 17]
    else:
        kind = f[element, 31]
        if kind == 3.0:
            val = f[element, a] * f[element, b] * f[element, 4]
            for i in cutlass.range_constexpr(3):
                h[i, i] += val
        elif (kind == 1.0 if tetrahedral else True):
            k = f[element, 12]
            for i in cutlass.range_constexpr(3):
                fa_i = k * f[element, a * 3 + i]
                for j in cutlass.range_constexpr(3):
                    h[i, j] += fa_i * f[element, b * 3 + j]
        else:
            left = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            left_cofactor = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            f27 = f[element, 27]
            f28 = f[element, 28]
            f29 = f[element, 29]
            if a == b:
                tet_diagonal = cutlass.Float32(0.0)
                for column in cutlass.range_constexpr(3):
                    left[column] = (-(
                            f[element, 9 + column]
                            + f[element, 12 + column]
                            + f[element, 15 + column]
                        ) if a == 0 else f[element, 9 + 3 * max(0, a - 1) + column])
                    tet_diagonal += left[column] * left[column]
                for axis in cutlass.range_constexpr(3):
                    left_cofactor[axis] = (-(
                            f[element, 18 + axis]
                            + f[element, 21 + axis]
                            + f[element, 24 + axis]
                        ) if a == 0 else f[element, 18 + 3 * max(0, a - 1) + axis])
                diag_term = f27 * tet_diagonal
                for i in cutlass.range_constexpr(3):
                    lci = f28 * left_cofactor[i]
                    h[i, i] += diag_term + lci * left_cofactor[i]
                    for j in cutlass.range_constexpr(3):
                        if i != j:
                            h[i, j] += lci * left_cofactor[j]
                if f29 > 0:
                    fl = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
                    for i in cutlass.range_constexpr(3):
                        fl[i] = (
                            f[element, i] * left[0]
                            + f[element, 3 + i] * left[1]
                            + f[element, 6 + i] * left[2]
                        )
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            b_ij = (
                                f[element, i] * f[element, j]
                                + f[element, 3 + i] * f[element, 3 + j]
                                + f[element, 6 + i] * f[element, 6 + j]
                            )
                            h[i, j] += f29 * (tet_diagonal * b_ij + fl[i] * fl[j])
            else:
                right = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
                right_cofactor = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
                tet_diagonal = cutlass.Float32(0.0)
                for column in cutlass.range_constexpr(3):
                    left[column] = (-(
                            f[element, 9 + column]
                            + f[element, 12 + column]
                            + f[element, 15 + column]
                        ) if a == 0 else f[element, 9 + 3 * max(0, a - 1) + column])
                    right[column] = (-(
                            f[element, 9 + column]
                            + f[element, 12 + column]
                            + f[element, 15 + column]
                        ) if b == 0 else f[element, 9 + 3 * max(0, b - 1) + column])
                    tet_diagonal += left[column] * right[column]
                for axis in cutlass.range_constexpr(3):
                    left_cofactor[axis] = (-(
                            f[element, 18 + axis]
                            + f[element, 21 + axis]
                            + f[element, 24 + axis]
                        ) if a == 0 else f[element, 18 + 3 * max(0, a - 1) + axis])
                    right_cofactor[axis] = (-(
                            f[element, 18 + axis]
                            + f[element, 21 + axis]
                            + f[element, 24 + axis]
                        ) if b == 0 else f[element, 18 + 3 * max(0, b - 1) + axis])
                diag_term = f27 * tet_diagonal
                for i in cutlass.range_constexpr(3):
                    lci = f28 * left_cofactor[i]
                    for j in cutlass.range_constexpr(3):
                        h[i, j] += (
                            (diag_term if i == j else cutlass.Float32(0.0))
                            + lci * right_cofactor[j]
                        )
                if f29 > 0:
                    fl = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
                    fr = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
                    for i in cutlass.range_constexpr(3):
                        fi0 = f[element, i]
                        fi1 = f[element, 3 + i]
                        fi2 = f[element, 6 + i]
                        fl[i] = fi0 * left[0] + fi1 * left[1] + fi2 * left[2]
                        fr[i] = fi0 * right[0] + fi1 * right[1] + fi2 * right[2]
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            b_ij = (
                                f[element, i] * f[element, j]
                                + f[element, 3 + i] * f[element, 3 + j]
                                + f[element, 6 + i] * f[element, 6 + j]
                            )
                            h[i, j] += f29 * (tet_diagonal * b_ij + fr[i] * fl[j])


@cute.jit
def factor_add_diag(f, element, a, d, membranes, tetrahedral=False):
    if element < membranes:
        if f[element, 19] != 0:
            m0, m1 = rest_gradient(f, element, a)
            dp = m0 * m0 + m1 * m1
            nc = m0 * (f[element, 27] * m0 + f[element, 28] * m1) + m1 * (
                f[element, 28] * m0 + f[element, 29] * m1
            )
            diagonal = f[element, 30] * dp
            f16 = f[element, 16]
            f17 = f[element, 17]
            f18 = f[element, 18]
            for i in cutlass.range_constexpr(3):
                ga = m0 * f[element, 9 + i] + m1 * f[element, 12 + i]
                fi0 = f[element, i]
                fi3 = f[element, 3 + i]
                fa = m0 * fi0 + m1 * fi3
                f24 = f[element, 24 + i]
                value = (
                    f16 * ga * ga
                    + diagonal
                    - f24 * f24 * nc
                    + f18 * (dp * (fi0 * fi0 + fi3 * fi3) + fa * fa)
                )
                d[i] += value * f17
    else:
        kind = f[element, 31]
        if kind == 3.0:
            w = f[element, a]
            val = w * w * f[element, 4]
            for i in cutlass.range_constexpr(3):
                d[i] += val
        elif (kind == 1.0 if tetrahedral else True):
            k = f[element, 12]
            for i in cutlass.range_constexpr(3):
                v = f[element, a * 3 + i]
                d[i] += k * v * v
        else:
            left = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            tet_diagonal = cutlass.Float32(0.0)
            for column in cutlass.range_constexpr(3):
                val = (-(
                        f[element, 9 + column]
                        + f[element, 12 + column]
                        + f[element, 15 + column]
                    ) if a == 0 else f[element, 9 + 3 * max(0, a - 1) + column])
                left[column] = val
                tet_diagonal += val * val
            diag_term = f[element, 27] * tet_diagonal
            f28 = f[element, 28]
            f29 = f[element, 29]
            for axis in cutlass.range_constexpr(3):
                lc = (-(
                        f[element, 18 + axis]
                        + f[element, 21 + axis]
                        + f[element, 24 + axis]
                    ) if a == 0 else f[element, 18 + 3 * max(0, a - 1) + axis])
                d[axis] += diag_term + f28 * lc * lc
            if f29 > 0:
                for i in cutlass.range_constexpr(3):
                    fi0 = f[element, i]
                    fi1 = f[element, 3 + i]
                    fi2 = f[element, 6 + i]
                    fl_i = fi0 * left[0] + fi1 * left[1] + fi2 * left[2]
                    b_ii = fi0 * fi0 + fi1 * fi1 + fi2 * fi2
                    d[i] += f29 * (tet_diagonal * b_ii + fl_i * fl_i)


@dataclass(frozen=True)
class ContactLeverData:
    first: cute.Tensor
    present: cute.Tensor
    weight: cute.Tensor
    lever: cute.Tensor

    @classmethod
    def local(cls):
        return cls(
            first=cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32),
            present=cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32),
            weight=cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32),
            lever=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32),
        )



@dataclass(frozen=True)
class ContactTileData:
    ids: cute.Tensor
    weights: cute.Tensor
    response: cute.Tensor
    stiffness: cute.Tensor
    wa: cute.Tensor
    slots: cute.Tensor
    masks: cute.Tensor


@cute.jit
def contact_point(positions, history_data, trial, slot, corner, vertex, point, analytic):
    for k in cutlass.range_constexpr(3):
        point[k] = positions[0, vertex, k]
    if analytic:
        body = cutlass.Int32(history_data[0, 16 + corner, slot]) - 1
        if body >= 0:
            local, vector, first, second = local_arrays(4)
            for k in cutlass.range_constexpr(3):
                local[k] = history_data[0, 20 + 3 * corner + k, slot]
                vector[k] = trial[0, body, 4 + k]
            cross(vector, local, first)
            cross(vector, first, second)
            for k in cutlass.range_constexpr(3):
                point[k] = trial[0, body, k] + (
                    local[k] + 2 * (trial[0, body, 3] * first[k] + second[k])
                )


@cute.jit
def jacobian(lever, i, a):
    return (cutlass.Float32(i == a) if a < 3 else (lever[(i + 2) % 3] if a == 3 + (i + 1) % 3 else (-lever[(i + 1) % 3] if a == 3 + (i + 2) % 3 else 0.0)))


@cute.jit
def body_jacobian(basis, body, weight, material, axis, dof, body_dofs):
    value = cutlass.Float32(0.0)
    if cutlass.const_expr(body_dofs == 12):
        value = weight * basis[0, body, axis, dof]
        for part in cutlass.range_constexpr(3):
            value += material[part] * basis[0, body, 3 + 3 * part + axis, dof]
    else:
        value = (weight * cutlass.Float32(axis == dof) if dof < 3 else jacobian(material, axis, dof))
    return value


@cute.jit
def inverse_row(h, inverse, vertex, axis):
    det = determinant(h)
    for j in cutlass.range_constexpr(3):
        inverse[vertex * 3 + axis, j] = (cofactor(h, j, axis) / det if det > 0 else 0.0)


@cute.jit
def collect_lever(integers, positions, body_points, history_data, trial, lever_data, contact_ids, contact_weights, index, slot, body, analytic, body_dofs=6):
    point = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
    lever_data.weight[0], lever_data.first[0], lever_data.present[0] = cutlass.Float32(0), 4, 0
    for k in cutlass.range_constexpr(3):
        lever_data.lever[k] = cutlass.Float32(0)
    for corner in cutlass.range_constexpr(4):
        if cutlass.const_expr(cute.rank(contact_ids) == 3):
            vertex = contact_ids[0, corner, index]
            weight = contact_weights[0, corner, index]
        else:
            vertex = contact_ids[corner, index]
            weight = contact_weights[corner, index]
        if vertex >= 0:
            if (
                integers[
                    0, cutlass.Int32(integers[0, Field.vertex_body]) + vertex
                ]
                == body
            ):
                lever_data.weight[0] += weight
                lever_data.first[0] = min(lever_data.first[0], corner)
                lever_data.present[0] = 1
                if cutlass.const_expr(body_dofs == 12):
                    soft = cute.size(positions, mode=[1]) - cute.size(body_points, mode=[0])
                    for k in cutlass.range_constexpr(3):
                        point[k] = cutlass.Float32(body_points[vertex - soft, k, 0])
                        if analytic:
                            if cutlass.Float32(history_data[0, 16 + corner, slot]) > 0:
                                point[k] = history_data[
                                    0, 20 + 3 * corner + k, slot
                                ]
                        lever_data.lever[k] += point[k] * weight
                else:
                    contact_point(positions, history_data, trial, slot, corner, vertex, point, analytic)
                    for k in cutlass.range_constexpr(3):
                        lever_data.lever[k] += (
                            point[k] - cutlass.Float32(trial[0, body, k])
                        ) * weight






@cute.jit
def body_coefficient(
    body_mode, mass_matrix, body_ranges, body_partial, joint_offsets, joint_partial, joint_entries, joint_ids, joint_cross, contact_offsets, contact_ends, contact_sources, contact_ids, integers, contact_inputs, positions, history_data, trial, contact_weights, soft, body, a, peer, b, peers, result, analytic, contact_terms=True
):
    result[0] = cutlass.Float32(0)
    if body_mode[body] == 0:
        if body == peer:
            result[0] = (cutlass.Float32(a == b) * mass_matrix[body, 0, 0] if a < 3 else (0.0 if b < 3 else mass_matrix[body, 1 + (a - 3) * 3 + b - 3, 0]))
            channel = 6 + sym_index(a, b, 6)
            for k in range(body_ranges[body], body_ranges[body + 1]):
                result[0] += body_partial[0, k, channel]
            for k in range(joint_offsets[body], joint_offsets[body + 1]):
                result[0] += joint_partial[0, joint_entries[k], channel]
        else:
            for k in range(joint_offsets[body], joint_offsets[body + 1]):
                entry = joint_entries[k]
                joint, side = entry // 2, entry % 2
                if joint_ids[joint, 1 - side] == peer:
                    result[0] += (joint_cross[0, joint, a, b] if body < peer else joint_cross[0, joint, b, a])
            if contact_terms and peers[peer] != 0:
                ra, rb = ContactLeverData.local(), ContactLeverData.local()
                for vertex in range(
                    soft + body_ranges[body], soft + body_ranges[body + 1]
                ):
                    for at in range(
                        contact_offsets[0, vertex], contact_ends[0, vertex]
                    ):
                        code = contact_sources[0, at]
                        slot = code // 4
                        relevant = cutlass.Boolean(False)
                        for corner in cutlass.range_constexpr(4):
                            u = contact_ids[0, corner, slot]
                            if u >= 0:
                                relevant = (
                                    relevant
                                    or integers[
                                        0,
                                        integers[0, Field.vertex_body]
                                        + u,
                                    ]
                                    == peer
                                )
                        if relevant:
                            collect_lever(integers, positions, None, history_data, trial,
                                ra, contact_ids, contact_weights, slot, slot, body, analytic
                            )
                            collect_lever(integers, positions, None, history_data, trial,
                                rb, contact_ids, contact_weights, slot, slot, peer, analytic
                            )
                            if code % 4 == ra.first[0]:
                                for i in cutlass.range_constexpr(3):
                                    for j in cutlass.range_constexpr(3):
                                        left = body_jacobian(
                                            None, body, ra.weight[0], ra.lever, i, a, 6
                                        )
                                        right = body_jacobian(
                                            None, peer, rb.weight[0], rb.lever, j, b, 6
                                        )
                                        result[0] += (
                                            left
                                            * contact_inputs[
                                                0, slot, 11 + sym_index(i, j, 3)
                                            ]
                                            * right
                                        )


@cute.jit
def size_order(size):
    return (cutlass.Int32(0) if size <= 1 else cutlass.Int32(32 - cute.arch.clz(cutlass.Uint32(size - 1))))


@cute.jit
def arena_take(tree, pool, unit, length, result):
    want, height = size_order(cute.ceil_div(length, unit)), size_order(pool // unit)
    result[0] = -1
    if cutlass.Int32(tree[1]) >= want:
        level = cutlass.Int32(height)
        node = cutlass.Int32(1)
        base = cutlass.Int32(0)
        span = cutlass.Int32(pool)
        while level > want:
            if cutlass.Int32(tree[node]) == level:
                tree[2 * node] = cutlass.Int8(level - 1)
                tree[2 * node + 1] = cutlass.Int8(level - 1)
            span //= 2
            level -= 1
            if cutlass.Int32(tree[2 * node]) >= want:
                node *= 2
            else:
                node = 2 * node + 1
                base += span
        tree[node] = cutlass.Int8(-1)
        while node > 1:
            node //= 2
            tree[node] = max(tree[2 * node], tree[2 * node + 1])
        result[0] = base


@cute.jit
def arena_release(tree, pool, unit, base, size):
    node = cutlass.Int32(pool // size + base // size)
    level = cutlass.Int32(size_order(size // unit))
    tree[node] = cutlass.Int8(level)
    while node > 1:
        node //= 2
        level += 1
        left, right = cutlass.Int32(tree[2 * node]), cutlass.Int32(tree[2 * node + 1])
        tree[node] = cutlass.Int8(
            (level if left == level - 1 and right == level - 1 else max(left, right))
        )


@cute.jit
def block_scan(value, scratch, output, thread, tile):
    lane, warp = thread % 32, thread // 32
    inclusive = cutlass.Int32(value)
    for level in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_up(inclusive, 1 << level, mask_and_clamp=0)
        if lane >= 1 << level:
            inclusive += other
    if lane == 31:
        scratch[warp] = inclusive
    cute.arch.sync_threads()
    output[0] = inclusive - value
    output[1] = 0
    for k in cutlass.range_constexpr(tile // 32):
        if k < warp:
            output[0] += scratch[k]
        output[1] += scratch[k]
    cute.arch.sync_threads()


@cute.jit
def source_less(a, b, keys):
    sa, sb = a // 4, b // 4
    return keys[0, 0, sa] < keys[0, 0, sb] or (
        keys[0, 0, sa] == keys[0, 0, sb]
        and (
            keys[0, 1, sa] < keys[0, 1, sb]
            or (keys[0, 1, sa] == keys[0, 1, sb] and a % 4 < b % 4)
        )
    )


@cute.jit
def find_column(metadata, begin, end, column):
    low = cutlass.Int32(begin)
    high = cutlass.Int32(end)
    while low < high:
        middle = (low + high) // 2
        if metadata[middle, 0] < column:
            low = middle + 1
        else:
            high = middle
    return low


@cute.jit
def bit_positions(bits, row, index, words, scan, offsets, carry, thread):
    word = cutlass.Uint32((bits[row, index] if index < words else cutlass.Uint32(0))
    )
    block_scan(cutlass.Int32(cute.arch.popc(word)), scan, offsets, thread, 128)
    at = cutlass.Int32(carry[0] + offsets[0])
    return word, at


@cute.jit
def support_word(offsets, entries, ids, body, word, soft, body_parts=2):
    bits = cutlass.Uint32(0)
    for part in cutlass.range_constexpr(body_parts):
        column = soft + body_parts * body + part
        if column // 32 == word:
            bits |= cutlass.Uint32(1) << (column % 32)
    for at in range(cutlass.Int32(offsets[body + 1]) - cutlass.Int32(offsets[body])):
        entry = cutlass.Int32(entries[cutlass.Int32(offsets[body]) + at])
        peer = cutlass.Int32(ids[entry // 2, 1 - entry % 2])
        if peer >= 0:
            for part in cutlass.range_constexpr(body_parts):
                column = soft + body_parts * peer + part
                if column // 32 == word:
                    bits |= cutlass.Uint32(1) << (column % 32)
    return bits


@cute.jit
def order_sources(births, order_work, keys, begin, end, thread):
    # Each warp sorts a different number of incoming contacts.
    width = cutlass.Int32(1)
    parity = cutlass.Int32(0)
    while width < end - begin:
        for at in range(begin + thread, end, 32):
            relative = at - begin
            base = relative // (2 * width) * (2 * width)
            right = relative - base >= width
            start = begin + base + (0 if right else width)
            low = cutlass.Int32(start)
            high = cutlass.Int32(min(start + width, end))
            value = (cutlass.Int32(births[0, at]) if parity == 0 else cutlass.Int32(order_work[0, at]))
            while low < high:
                middle = (low + high) // 2
                other = (cutlass.Int32(births[0, middle]) if parity == 0 else cutlass.Int32(order_work[0, middle]))
                before = source_less(other, value, keys)
                if before:
                    low = middle + 1
                else:
                    high = middle
            destination = begin + base + (relative - base) % width + low - start
            if parity == 0:
                order_work[0, destination] = value
            else:
                births[0, destination] = value
        cute.arch.sync_warp()
        width *= 2
        parity = 1 - parity
    if parity != 0:
        for at in range(begin + thread, end, 32):
            births[0, at] = cutlass.Int32(order_work[0, at])
    cute.arch.sync_warp()


@cute.jit
def scan_strips(values, scratch, thread, carry, levels: cutlass.Constexpr):
    """Exclusive offsets in one block, four ordered strips per warp."""
    lane, warp = thread % 32, thread // 32
    total = cutlass.Int32(0)
    for j in cutlass.range_constexpr(4):
        n = cutlass.Int32(values[j])
        value = n
        for level in cutlass.range_constexpr(5):
            prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
            if lane >= 1 << level:
                value += prior
        values[j] = total + (value - n)
        total += cute.arch.shuffle_sync(value, 31)
    if lane == 31:
        scratch[warp] = total
    cute.arch.sync_threads()
    value = cutlass.Int32(0)
    if lane < (1 << levels):
        value = scratch[lane]
    cute.arch.sync_threads()
    for level in cutlass.range_constexpr(levels):
        prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
        if lane >= 1 << level:
            value += prior
    offset = carry + (cute.arch.shuffle_sync(value, warp) - total)
    for j in cutlass.range_constexpr(4):
        values[j] += offset
    return carry + cute.arch.shuffle_sync(value, (1 << levels) - 1)


@cute.jit
def balance_partitions(partition_prefix, bounds, degrees, integers, body_parts, thread):
    soft = cutlass.Int32(integers[0, Field.soft_vertex_count])
    nodes = soft + body_parts * cutlass.Int32(integers[0, Field.body_count])
    units = cute.size(partition_prefix, mode=[0]) - 1
    blocks = cute.size(bounds, mode=[0]) - 1
    scan = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)))
    # The first 384 bytes are reserved for votes and scan scratch.
    # Both reductions must leave the candidate boundaries intact.
    candidate = cute.make_tensor(
        cute.arch.get_dyn_smem(cutlass.Int32) + 96,
        cute.make_layout(cute.size(bounds, mode=[0])),
    )
    weights, = local_arrays(1, (4,), cutlass.Int32)
    carry = cutlass.Int32(0)
    for start in range(0, units, 4096):
        base = start + 128 * (thread // 32) + thread % 32
        for j in cutlass.range_constexpr(4):
            unit = base + 32 * j
            weight = cutlass.Int32(0)
            if unit < units:
                row = min(unit, soft) + body_parts * max(unit - soft, 0)
                weight = 1 + cutlass.Int32(degrees[row])
                if unit >= soft:
                    for part in cutlass.range_constexpr(1, body_parts):
                        weight += 1 + cutlass.Int32(degrees[row + part])
            weights[j] = weight
        carry = scan_strips(weights, scan, thread, carry, 5)
        for j in cutlass.range_constexpr(4):
            unit = base + 32 * j
            if unit < units:
                partition_prefix[unit] = weights[j]
    if thread == 0:
        partition_prefix[units] = carry
    cute.arch.sync_threads()
    old_max = cutlass.Int32(0)
    for part in range(thread, blocks, 1024):
        begin, end = cutlass.Int32(bounds[part]) // 3, cutlass.Int32(bounds[part + 1]) // 3
        a = min(begin, soft) + max(begin - soft, 0) // body_parts
        b = min(end, soft) + max(end - soft, 0) // body_parts
        old_max = max(old_max, cutlass.Int32(partition_prefix[b]) - cutlass.Int32(partition_prefix[a]))
    for level in cutlass.range_constexpr(5):
        old_max = max(old_max, cute.arch.shuffle_sync_down(old_max, 16 >> level))
    if thread % 32 == 0:
        scan[thread // 32] = old_max
    cute.arch.sync_threads()
    if thread == 0:
        for warp in cutlass.range_constexpr(32):
            old_max = max(old_max, scan[warp])
        scan[0] = old_max
    cute.arch.sync_threads()
    # No partition can beat the mean. Avoid boundary searches when even this
    # lower bound cannot cover the required improvement.
    old_max = cutlass.Int32(scan[0])
    cute.arch.sync_threads()
    if cutlass.Int64(old_max) * 7 * blocks >= cutlass.Int64(carry) * 8:
        # Search independently. The ordered clamp below enforces the previous
        # boundary as a lower bound just as a search starting there would.
        for part in range(thread + 1, blocks, 1024):
            target = cutlass.Int32(cutlass.Int64(carry) * part // blocks)
            low = cutlass.Int32(0)
            high = cutlass.Int32(units)
            while low < high:
                middle = (low + high) // 2
                if cutlass.Int32(partition_prefix[middle]) < target:
                    low = middle + 1
                else:
                    high = middle
            candidate[part] = low
        cute.arch.sync_threads()
        if thread == 0:
            candidate[0] = 0
            candidate[blocks] = units
        if nodes == soft:
            # With no rigid groups the raw targets are monotone. Subtract
            # 96*i from each boundary to turn the upper clamp into a prefix
            # minimum. The lower clamp in these coordinates is constant.
            if thread < 32:
                limit = cutlass.Int32(0)
                for start in range(1, blocks, 32):
                    part = start + thread
                    delta = cutlass.Int32(0)
                    if part < blocks:
                        delta = cutlass.Int32(candidate[part]) - 96 * part
                    delta = min(limit, delta)
                    for level in cutlass.range_constexpr(5):
                        prev = cute.arch.shuffle_sync_up(delta, 1 << level, mask_and_clamp=0)
                        if thread >= 1 << level:
                            delta = min(delta, prev)
                    limit = cute.arch.shuffle_sync(delta, 31)
                    if part < blocks:
                        candidate[part] = 96 * part + max(nodes - 96 * blocks, delta)
        elif thread == 0:
            previous = cutlass.Int32(0)
            for part in range(1, blocks):
                # Never split a rigid preconditioner or exceed 96 vertices.
                first = min(previous, soft) + body_parts * max(previous - soft, 0)
                lower = max(0, nodes - 96 * (blocks - part))
                upper = min(nodes, first + 96)
                lower_unit = min(lower, soft) + cute.ceil_div(max(lower - soft, 0), body_parts)
                upper_unit = min(upper, soft) + max(upper - soft, 0) // body_parts
                previous = max(max(previous, lower_unit), min(candidate[part], upper_unit))
                candidate[part] = previous
        cute.arch.sync_threads()
        new_max = cutlass.Int32(0)
        for part in range(thread, blocks, 1024):
            work = cutlass.Int32(partition_prefix[candidate[part + 1]]) - cutlass.Int32(partition_prefix[candidate[part]])
            new_max = max(new_max, work)
        for level in cutlass.range_constexpr(5):
            new_max = max(new_max, cute.arch.shuffle_sync_down(new_max, 16 >> level))
        if thread % 32 == 0:
            scan[thread // 32] = new_max
        cute.arch.sync_threads()
        if thread == 0:
            for warp in cutlass.range_constexpr(32):
                new_max = max(new_max, scan[warp])
            scan[0] = new_max
        cute.arch.sync_threads()
        if cutlass.Int64(scan[0]) * 8 <= cutlass.Int64(old_max) * 7:
            for part in range(thread + 1, blocks, 1024):
                unit = candidate[part]
                bounds[part] = 3 * (min(unit, soft) + body_parts * max(unit - soft, 0))



@cute.jit
def plane_axis_response(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, vertex, axis, diagonal, force):
    normal, x, slip, lam, fc = local_arrays(5)
    force[0] = cutlass.Float32(0)
    area = (cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.contact_area]) + vertex]) if cutlass.Int32(integers[0, Field.contact_area_enabled]) != 0 else 1.0)
    for plane in range(cute.size(plane_table, mode=[1])):
        if cutlass.Int32(plane_active[plane, vertex, 0]) != 0:
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(plane_table[0, plane, k])
                x[k] = cutlass.Float32(positions[0, vertex, k])
                slip[k] = (
                    x[k]
                    - scalars[
                        0, cutlass.Int32(integers[0, Field.old_q]) + vertex * 3 + k
                    ]
                )
                lam[k] = cutlass.Float32(plane_state[plane, vertex, k, 0])
            depth = (cutlass.Float32(plane_table[0, plane, 3]) + cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.collision_thickness]) + vertex])) - dot(normal, x)

            st = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Float32)
            hessian = cute.make_rmem_tensor(cute.make_ordered_layout((3,3), order=(1, 0)), cutlass.Float32)
            for j in cutlass.range_constexpr(2):
                st[j] = area*cutlass.Float32(plane_tangent[plane,vertex,j,0]) if plane_tangent is not None else 0.0
            fn, ns = projected_force(
                normal, slip, lam, depth,
                cutlass.Float32(plane_table[0, plane, 8]), fc,
                cutlass.Int32(integers[0, Field.contact_normal_form]),
                area * cutlass.Float32(plane_compliance[plane, vertex, 0]) if plane_compliance is not None else 0.0,
                st, hessian, plane_width(integers, 0, vertex), plane_predictor(plane_state, plane, vertex, 0),
            )
            active = fn > 0
            force[0] += area * (
                fc[axis]
                + (-cutlass.Float32(plane_table[0, plane, 9]) * ns * normal[axis] if active and ns < 0 else 0.0)
            )
            for k in cutlass.range_constexpr(3):
                increment = area * (
                    hessian[axis,k]
                    + (cutlass.Float32(plane_table[0,plane,9])*normal[axis]*normal[k] if active and ns < 0 else 0.0)
                )
                if cutlass.const_expr(cute.rank(diagonal) == 2):
                    diagonal[axis, k] += increment
                else:
                    diagonal[k] += increment


@cute.jit
def plane_diagonal(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, vertex, axis, diagonal, force, initial_dt: cutlass.Float32):
    plane_axis_response(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, vertex, axis, diagonal, force)
    dt = initial_dt
    mass = cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.particle_mass]) + vertex]) / (
        dt * dt
    )
    for k in cutlass.range_constexpr(3):
        if axis == k:
            if cutlass.const_expr(cute.rank(diagonal) == 2):
                diagonal[axis, k] += mass
            else:
                diagonal[k] += mass
    force[0] += mass * (
        cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.inertia]) + vertex * 3 + axis])
        - cutlass.Float32(positions[0, vertex, axis])
    )

@cute.jit
def finish_vertex(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, material_offsets, incidence, forces, rhs, inverse, vertex, h, initial_dt: cutlass.Float32):
    plane_force = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    total = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for axis in cutlass.range_constexpr(3):
        total[axis] = cutlass.Float32(0)
    for at in range(cutlass.Int32(material_offsets[vertex]), cutlass.Int32(material_offsets[vertex + 1])):
        code = cutlass.Int32(incidence[at])
        for axis in cutlass.range_constexpr(3):
            total[axis] += cutlass.Float32(forces[(code % 4) * 3 + axis, code // 4])
    for axis in cutlass.range_constexpr(3):
        force = cutlass.Float32(total[axis])
        plane_diagonal(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, vertex, axis, h, plane_force, initial_dt)
        force += plane_force[0]
        rhs[vertex * 3 + axis] = force
    for axis in cutlass.range_constexpr(3):
        for j in range(6, cute.size(inverse, mode=[1])):
            inverse[vertex * 3 + axis, j] = 0.0
        for j in cutlass.range_constexpr(3):
            inverse[vertex * 3 + axis, j + 3] = h[axis, j]
        inverse_row(h, inverse, vertex, axis)

@cute.jit
def contact_blocks(inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, reserve: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, numeric_counts: cute.Tensor, history_data: cute.Tensor, contact_inputs: cute.Tensor, births: cute.Tensor, body_basis: cute.Tensor, body_points: cute.Tensor, body_trial: cute.Tensor, tile, row, thread, h, force, diagonal, analytic, body_dofs=6):
    degree = cutlass.Int32(rows[4 * row + 1]) - cutlass.Int32(rows[4 * row])
    begin = cutlass.Int32(reserve[3 * cute.size(positions, mode=[1]) + row])
    end = begin + cutlass.Int32(numeric_counts[0, row + 1])
    result = ContactLeverData.local()
    packet = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
    # Only the upper triangle has a writer. Skip the lower prefix together.
    lower = cutlass.Int32(0)
    origin = cutlass.Int32(rows[4 * row])
    scan = cutlass.Int32(0)
    while scan < degree:
        at = scan + thread
        prior = cutlass.Boolean(False)
        if at < degree:
            prior = cutlass.Int32(metadata[origin + at, 0]) < row
        nprior = cutlass.Int32(cute.arch.popc(cute.arch.vote_ballot_sync(prior)))
        lower += nprior
        scan = scan + 32 if nprior == 32 else degree
    for base in range(lower, degree + 1, 32):
        k = base + thread
        column = (cutlass.Int32(metadata[cutlass.Int32(rows[4 * row]) + k, 0]) if k < degree else row)
        owns = k <= degree and column >= row
        reference = cutlass.Int32(0)
        if owns and k < degree:
            reference = cutlass.Int32(metadata[origin + k, 1])
        for a in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[a, j] = cutlass.Float32(0)
                if owns:
                    if k < degree:
                        if (reference & 2) == 0 and column < cutlass.Int32(integers[0, Field.soft_vertex_count]):
                            h[a, j] = packed_read(coefficients, reference, a, j)
                    else:
                        h[a, j] = cutlass.Float32(inverse[row * 3 + a, 3 + j])
        for start in range(begin, end,  32):
            tile.masks[thread] = cutlass.Uint32(0)
            if start + thread < end:
                code = cutlass.Int32(births[0, start + thread])
                slot = code // 4
                # Publication already excluded zero force/weight entries.
                for j in cutlass.range_constexpr(4):
                    packet[j] = contact_inputs[0, slot, 8 + j]
                for j in cutlass.range_constexpr(3):
                    tile.response[j, thread] = packet[j]
                tile.stiffness[0, thread] = packet[3]
                for j in cutlass.range_constexpr(4):
                    packet[j] = contact_inputs[0, slot, j]
                for j in cutlass.range_constexpr(4):
                    tile.ids[j, thread] = (packet[j]).bitcast(cutlass.Int32)
                for j in cutlass.range_constexpr(4):
                    packet[j] = contact_inputs[0, slot, 4 + j]
                for j in cutlass.range_constexpr(4):
                    tile.weights[j, thread] = packet[j]
                tile.wa[thread] = packet[code % 4]
                for j in cutlass.range_constexpr(4):
                    packet[j] = contact_inputs[0, slot, 12 + j]
                for j in cutlass.range_constexpr(4):
                    tile.stiffness[1 + j, thread] = packet[j]
                tile.stiffness[5, thread] = contact_inputs[0, slot, 16]
                tile.slots[thread] = slot
            else:
                tile.wa[thread] = cutlass.Float32(0)
                for j in cutlass.range_constexpr(3):
                    tile.response[j, thread] = cutlass.Float32(0)
            cute.arch.sync_warp()
            # Hash collisions add candidates only. Check exact IDs before accumulating.
            contributing = start + thread < end
            live_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(contributing))
            # One warp owns one row. A bit identifies a packet in this tile.
            # The separate rigid mask avoids visiting all soft packets for each body.
            soft_count = cutlass.Int32(integers[0, Field.soft_vertex_count])
            rigid_mask = cutlass.Boolean(False)
            if contributing:
                for corner in cutlass.range_constexpr(4):
                    vertex = cutlass.Int32(tile.ids[corner, thread])
                    rigid_mask = rigid_mask or vertex >= soft_count
                    if vertex > row and vertex < soft_count and tile.weights[corner, thread] != 0:
                        bucket = (vertex ^ (vertex >> 5)) & 31
                        cute.arch.atomic_or(
                            tile.masks.iterator + bucket,
                            cutlass.Uint32(1) << thread,
                        )
            rigid_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(rigid_mask))
            cute.arch.sync_warp()
            if base == lower and thread < 3:
                for j in range(min(32, end - start)):
                    force[0] += tile.wa[j] * tile.response[thread, j]
            if owns:
                bits = live_bits
                if k < degree:
                    if column < soft_count:
                        bits = cutlass.Uint32(tile.masks[(column ^ (column >> 5)) & 31])
                    else:
                        bits = rigid_bits
                while bits != 0:
                    local = cute.arch.clz(cute.arch.brev(bits))
                    bits &= bits - cutlass.Uint32(1)
                    slot, wa = tile.slots[local], tile.wa[local]
                    if column < cutlass.Int32(integers[0, Field.soft_vertex_count]):
                        w = cutlass.Float32(0)
                        for corner in cutlass.range_constexpr(4):
                            if tile.ids[corner, local] == column:
                                w += tile.weights[corner, local]
                        if w != 0:
                            scale = wa * w
                            for a in cutlass.range_constexpr(3):
                                for j in cutlass.range_constexpr(3):
                                    h[a, j] += (
                                        scale
                                        * tile.stiffness[
                                            sym_index(a, j, 3), local
                                        ]
                                    )
                    else:
                        body, part = (
                            (column - cutlass.Int32(integers[0, Field.soft_vertex_count])) // (body_dofs // 3),
                            (column - cutlass.Int32(integers[0, Field.soft_vertex_count])) % (body_dofs // 3),
                        )
                        collect_lever(integers, positions,
                            body_points if body_dofs == 12 else None, history_data, body_trial,
                            result,
                            tile.ids, tile.weights,
                            local,
                            slot,
                            body,
                            analytic,
                            body_dofs,
                        )
                        if result.present[0] != 0:
                            for a in cutlass.range_constexpr(3):
                                for j in cutlass.range_constexpr(3):
                                    value = cutlass.Float32(0)
                                    for b in cutlass.range_constexpr(3):
                                        jac = body_jacobian(
                                            body_basis if body_dofs == 12 else None,
                                            body,
                                            result.weight[0],
                                            result.lever,
                                            b,
                                            3 * part + j,
                                            body_dofs,
                                        )
                                        value += (
                                            wa
                                            * tile.stiffness[
                                                sym_index(a, b, 3), local
                                            ]
                                            * jac
                                        )
                                    h[a, j] += value
            cute.arch.sync_warp()
        if owns:
            for a in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    if k < degree:
                        if (reference & 2) == 0 or a <= j:
                            offset = (sym_index(a, j, 3) if (reference & 2) != 0 else a * 3 + j)
                            coefficients[(reference >> 2) + offset] = h[a, j]
                    else:
                        diagonal[a, j] = h[a, j]


@cute.jit
def body_cross_contacts(
    rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, history_data: cute.Tensor, history_ids: cute.Tensor, history_weights: cute.Tensor, contact_inputs: cute.Tensor, contact_offsets: cute.Tensor, body_ranges: cute.Tensor, body_basis: cute.Tensor, body_points: cute.Tensor, body_trial: cute.Tensor, body, peer, thread, records, valid, analytic, body_dofs=6
):
    """One shared contact record supplies every ordered cross coefficient."""
    total = cutlass.Float32(0)
    destination = cutlass.Int32(0)
    a, b = thread // body_dofs, thread % body_dofs
    if thread < body_dofs * body_dofs:
        node = cutlass.Int32(integers[0, Field.soft_vertex_count]) + (body_dofs // 3) * body + a // 3
        column = cutlass.Int32(integers[0, Field.soft_vertex_count]) + (body_dofs // 3) * peer + b // 3
        at = find_column(metadata, cutlass.Int32(rows[4 * node]), cutlass.Int32(rows[4 * node + 1]), column)
        destination = (cutlass.Int32(metadata[at, 1]) >> 2) + (a % 3) * 3 + b % 3
        total = cutlass.Float32(coefficients[destination])
    for vertex in range(
        cutlass.Int32(integers[0, Field.soft_vertex_count]) + cutlass.Int32(body_ranges[body]), cutlass.Int32(integers[0, Field.soft_vertex_count]) + cutlass.Int32(body_ranges[body + 1])
    ):
        begin, end = (
            cutlass.Int32(contact_offsets[0, vertex]),
            cutlass.Int32(contact_ends[0, vertex]),
        )
        for base in range(begin, end,  32):
            if thread < 32:
                valid[thread] = 0
                if base + thread < end:
                    code = cutlass.Int32(contact_sources[0, base + thread])
                    slot = code // 4
                    ra, rb = ContactLeverData.local(), ContactLeverData.local()
                    collect_lever(integers, positions,
                        body_points if body_dofs == 12 else None, history_data, body_trial,
                        ra,
                        history_ids, history_weights,
                        slot,
                        slot,
                        body,
                        analytic,
                        body_dofs,
                    )
                    collect_lever(integers, positions,
                        body_points if body_dofs == 12 else None, history_data, body_trial,
                        rb,
                        history_ids, history_weights,
                        slot,
                        slot,
                        peer,
                        analytic,
                        body_dofs,
                    )
                    if code % 4 == ra.first[0] and rb.present[0] != 0:
                        valid[thread] = 1
                        records[0, thread] = ra.weight[0]
                        records[1, thread] = rb.weight[0]
                        for k in cutlass.range_constexpr(3):
                            records[2 + k, thread] = ra.lever[k]
                            records[5 + k, thread] = rb.lever[k]
                        for k in cutlass.range_constexpr(6):
                            records[8 + k, thread] = contact_inputs[
                                0, slot, 11 + k
                            ]
            cute.arch.sync_threads()
            if thread < body_dofs * body_dofs:
                la, lb = local_arrays(2)
                for j in range(min(32, end - base)):
                    if valid[j] != 0:
                        for k in cutlass.range_constexpr(3):
                            la[k] = records[2 + k, j]
                            lb[k] = records[5 + k, j]
                        for i in cutlass.range_constexpr(3):
                            for k in cutlass.range_constexpr(3):
                                left = body_jacobian(
                                    body_basis if body_dofs == 12 else None, body, records[0, j], la, i, a, body_dofs
                                )
                                right = body_jacobian(
                                    body_basis if body_dofs == 12 else None, peer, records[1, j], lb, k, b, body_dofs
                                )
                                total += (
                                    left
                                    * records[8 + sym_index(i, k, 3), j]
                                    * right
                                )
            cute.arch.sync_threads()
    if thread < body_dofs * body_dofs:
        coefficients[destination] = total


@cute.jit
def joint_affine_cross(rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, integers: cute.Tensor, body_mode: cute.Tensor, body_basis: cute.Tensor, joint_offsets: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, joint_cross: cute.Tensor, body, thread):
    """Transform each joint cross block once, in shared memory, before contacts."""
    work = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((12, 12), order=(1, 0)))
    for at in range(cutlass.Int32(joint_offsets[body]), cutlass.Int32(joint_offsets[body + 1])):
        entry = cutlass.Int32(joint_entries[at])
        joint, side = entry // 2, entry % 2
        peer = cutlass.Int32(joint_ids[joint, 1 - side])
        peer_dynamic = cutlass.Boolean(False)
        if peer > body:
            peer_dynamic = cutlass.Int32(body_mode[body]) == 0 and cutlass.Int32(body_mode[peer]) == 0
        if peer_dynamic:
            if thread < 144:
                a, b = thread // 12, thread % 12
                value = cutlass.Float32(0.0)
                for k in cutlass.range_constexpr(12):
                    value += (
                        cutlass.Float32(joint_cross[0, joint, a, k])
                        * cutlass.Float32(body_basis[0, peer, k, b])
                    )
                work[a, b] = value
            cute.arch.sync_threads()
            if thread < 144:
                a, b = thread // 12, thread % 12
                value = cutlass.Float32(0.0)
                for k in cutlass.range_constexpr(12):
                    value += cutlass.Float32(body_basis[0, body, k, a]) * work[k, b]
                node, column = (
                    cutlass.Int32(integers[0, Field.soft_vertex_count]) + 4 * body + a // 3,
                    cutlass.Int32(integers[0, Field.soft_vertex_count]) + 4 * peer + b // 3,
                )
                destination = find_column(
                    metadata, cutlass.Int32(rows[4 * node]), cutlass.Int32(rows[4 * node + 1]), column
                )
                coefficients[
                    (cutlass.Int32(metadata[destination, 1]) >> 2) + (a % 3) * 3 + b % 3
                ] += value
            cute.arch.sync_threads()





@cute.jit
def prescribed_vertex(integers, scalars, vertex):
    flags = cutlass.Int32(integers[0, Field.particle_flags])
    mass = cutlass.Int32(integers[0, Field.particle_mass])
    return (
        cutlass.Int32(integers[0, flags + vertex]) & 1 == 0
        or cutlass.Float32(scalars[0, mass + vertex]) <= 0
    )


CONTACT_WARPS = 4


@cute.jit
def warp_tile(warp, dtype: cutlass.Constexpr, rows: cutlass.Constexpr):
    storage = SmemAllocator().allocate_tensor(
        dtype, cute.make_ordered_layout((CONTACT_WARPS, rows, 32), order=(2, 1, 0)))
    return storage[warp, None, None]


@cute.kernel
def _contact(diagnostic: cute.Tensor, active_rows: cute.Tensor, inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, forces: cute.Tensor, reserve: cute.Tensor, rhs: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, numeric_counts: cute.Tensor, history_data: cute.Tensor, contact_inputs: cute.Tensor, material_offsets: cute.Tensor, incidence: cute.Tensor, births: cute.Tensor, body_basis: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_tangent: Optional[cute.Tensor], plane_compliance: Optional[cute.Tensor], body_dofs: cutlass.Constexpr, analytic: cutlass.Boolean, initial_dt: cutlass.Float32):
    warp = cute.arch.thread_idx()[0] // 32
    task = cute.arch.block_idx()[0] * CONTACT_WARPS + warp
    thread = cute.arch.thread_idx()[0] % 32
    # The row owner uses its own packet tile until it writes the inverse.
    tile = ContactTileData(
        ids=warp_tile(warp, cutlass.Int32, 4),
        weights=warp_tile(warp, cutlass.Float32, 4),
        response=warp_tile(warp, cutlass.Float32, 3),
        stiffness=warp_tile(warp, cutlass.Float32, 6),
        wa=warp_tile(warp, cutlass.Float32, 1)[0, None],
        slots=warp_tile(warp, cutlass.Int32, 1)[0, None],
        masks=warp_tile(warp, cutlass.Uint32, 1)[0, None],
    )
    blocks = SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_ordered_layout((CONTACT_WARPS, 3, 3), order=(2, 1, 0)))
    diagonal = blocks[warp, None, None]
    h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    force = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    row_diagonal = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
    plane_force = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    if diagnostic[0, 0] == 0 and task < cutlass.Int32(active_rows[0]):
        vertex = cutlass.Int32(active_rows[task + 1])
        # The publisher masks prescribed rows, including their shared blocks.
        # Do not drop any contact packets used by free vertices or recovery.
        if not prescribed_vertex(integers, scalars, vertex):
            force[0] = cutlass.Float32(0)
            if cutlass.Int32(numeric_counts[0, vertex + 1]) != 0:
                contact_blocks(inverse, rows, metadata, coefficients, reserve, integers, positions, numeric_counts, history_data, contact_inputs, births, body_basis, body_points, body_trial,
                    tile,
                    vertex,
                    thread,
                    h,
                    force,
                    diagonal,
                    analytic,
                    body_dofs,
                )
            elif thread < 3:
                # An active row can have an empty numerical contact list.
                for j in cutlass.range_constexpr(3):
                    diagonal[thread, j] = inverse[vertex * 3 + thread, 3 + j]
            cute.arch.sync_warp()
            # Reuse the contact tile to gather one incidence per lane. The
            # three component owners still sum in the original incidence order.
            begin = cutlass.Int32(material_offsets[vertex])
            end = cutlass.Int32(material_offsets[vertex + 1])
            r = cutlass.Float32(0)
            for start in range(begin, end, 32):
                cute.arch.sync_warp()
                if start + thread < end:
                    code = cutlass.Int32(incidence[start + thread])
                    for j in cutlass.range_constexpr(3):
                        tile.response[j, thread] = forces[code % 4 * 3 + j, code // 4]
                cute.arch.sync_warp()
                if thread < 3:
                    for j in range(min(32, end - start)):
                        r += tile.response[thread, j]
            if thread < 3:
                r += force[0]
                for j in cutlass.range_constexpr(3):
                    row_diagonal[j] = diagonal[thread, j]
                plane_diagonal(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, vertex, thread, row_diagonal, plane_force, initial_dt)
                r += plane_force[0]
                rhs[vertex * 3 + thread] = r
                for j in range(6, cute.size(inverse, mode=[1])):
                    inverse[vertex * 3 + thread, j] = 0.0
                for j in cutlass.range_constexpr(3):
                    diagonal[thread, j] = row_diagonal[j]
                    inverse[vertex * 3 + thread, 3 + j] = row_diagonal[j]
            cute.arch.sync_warp()
            if thread < 3:
                inverse_row(diagonal, inverse, vertex, thread)


@variants((6,), (12,))
@cute.jit
def contact(body_dofs: cutlass.Constexpr, diagnostic: cute.Tensor, active_rows: cute.Tensor, inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, forces: cute.Tensor, reserve: cute.Tensor, rhs: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, numeric_counts: cute.Tensor, history_data: cute.Tensor, contact_inputs: cute.Tensor, material_offsets: cute.Tensor, incidence: cute.Tensor, births: cute.Tensor, body_basis: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_tangent: Optional[cute.Tensor], plane_compliance: Optional[cute.Tensor], analytic: cutlass.Boolean, initial_dt: cutlass.Float32, stream: cuda.CUstream):
    count = cute.size(active_rows, mode=[0]) - 1
    if count > 0:
        _contact(diagnostic, active_rows, inverse, rows, metadata, coefficients, forces, reserve, rhs, integers, scalars, positions, numeric_counts, history_data, contact_inputs, material_offsets, incidence, births, body_basis, body_points, body_trial, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, body_dofs, analytic, initial_dt).launch(grid=(cute.ceil_div(count, CONTACT_WARPS), 1, 1), block=(32 * CONTACT_WARPS, 1, 1), smem=3072 * CONTACT_WARPS, stream=stream)


@cute.kernel
def _body(diagnostic: cute.Tensor, inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, rhs: cute.Tensor, residual: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, history_data: cute.Tensor, history_ids: cute.Tensor, history_weights: cute.Tensor, contact_inputs: cute.Tensor, contact_offsets: cute.Tensor, body_mode: cute.Tensor, body_ranges: cute.Tensor, body_inverse: cute.Tensor, mass_matrix: Optional[cute.Tensor], body_partial: Optional[cute.Tensor], body_basis: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], body_diagonal: Optional[cute.Tensor], body_rhs: Optional[cute.Tensor], joint_offsets: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, joint_partial: cute.Tensor, joint_cross: cute.Tensor, body_dofs: cutlass.Constexpr, analytic: cutlass.Boolean):
    threads = 256 if body_dofs == 12 else 128
    body = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    soft = cutlass.Int32(integers[0, Field.soft_vertex_count])
    # Keep peer flags beyond the shared contact/joint work buffers.
    peers = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32) + 1024, cute.make_layout(cute.size(body_mode, mode=[0])))
    result = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    if diagnostic[0, 0] == 0:
        # _counts stores the sum of incidence lengths in the terminal
        # offset. Interior offsets are arena addresses, not a prefix sum.
        entries = cutlass.Int32(contact_offsets[0, cute.size(contact_ends, mode=[1])])
        if entries > 0:
            for j in range(thread, cute.size(body_mode, mode=[0]), threads):
                peers[j] = 0
            cute.arch.sync_threads()
            for vertex in range(
                soft + cutlass.Int32(body_ranges[body]) + thread // 32,
                soft + cutlass.Int32(body_ranges[body + 1]),
                 threads // 32,
            ):
                for at in range(
                    cutlass.Int32(contact_offsets[0, vertex]) + thread % 32,
                    cutlass.Int32(contact_ends[0, vertex]),
                     32,
                ):
                    slot = cutlass.Int32(contact_sources[0, at]) // 4
                    for corner in cutlass.range_constexpr(4):
                        u = cutlass.Int32(history_ids[0, corner, slot])
                        if u >= 0:
                            peer = cutlass.Int32(integers[
                                0,
                                cutlass.Int32(integers[0, Field.vertex_body]) + u,
                            ])
                            if peer > body:
                                cute.arch.atomic_or(peers.iterator + (peer) * 1, cutlass.Int32(1))
            cute.arch.sync_threads()
        for part in cutlass.range_constexpr(body_dofs // 3):
            node = soft + body * (body_dofs // 3) + part
            for j in range(
                thread,
                (cutlass.Int32(rows[4 * node + 1]) - cutlass.Int32(rows[4 * node])) * 9,
                 threads,
            ):
                at = cutlass.Int32(rows[4 * node]) + j // 9
                column = cutlass.Int32(metadata[at, 0])
                if column >= node:
                    row_dof, col_dof = (
                        node * 3 + j % 9 // 3,
                        column * 3 + j % 3,
                    )
                    if cutlass.const_expr(body_dofs == 12):
                        assert body_diagonal is not None
                        a = row_dof - soft * 3 - body * 12
                        peer = (col_dof - soft * 3) // 12
                        b = (col_dof - soft * 3) % 12
                        result[0] = 0.0
                        if body == peer:
                            result[0] = body_diagonal[
                                0, body, a // 3, b // 3, a % 3, b % 3
                            ]
                    else:
                        body_coefficient(
                            body_mode, mass_matrix, body_ranges, body_partial, joint_offsets, joint_partial, joint_entries, joint_ids, joint_cross, contact_offsets, contact_ends, contact_sources, history_ids, integers, contact_inputs, positions, history_data, body_trial, history_weights,
                            soft,
                            body,
                            row_dof - soft * 3 - body * 6,
                            (col_dof - soft * 3) // 6,
                            (col_dof - soft * 3) % 6,
                            peers,
                            result,
                            analytic,
                            contact_terms=False,
                        )
                    coefficients[(cutlass.Int32(metadata[at, 1]) >> 2) + j % 9] = (
                        result[0]
                    )
        cute.arch.sync_threads()
        if cutlass.const_expr(body_dofs == 12):
            joint_affine_cross(rows, metadata, coefficients, integers, body_mode, body_basis, joint_offsets, joint_entries, joint_ids, joint_cross, body, thread)
        records = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((14, 32), order=(1, 0)))
        valid = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)))
        if entries > 0 and cutlass.Int32(body_mode[body]) == 0:
            for peer in range(body + 1, cute.size(body_mode, mode=[0])):
                if peers[peer] != 0:
                    body_cross_contacts(rows, metadata, coefficients, contact_ends, contact_sources, integers, positions, history_data, history_ids, history_weights, contact_inputs, contact_offsets, body_ranges, body_basis, body_points, body_trial,
                        body,
                        peer,
                        thread,
                        records,
                        valid,
                        analytic,
                        body_dofs,
                    )
        if thread < body_dofs * body_dofs:
            row = soft * 3 + body * body_dofs + thread // body_dofs
            inverse[row, thread % body_dofs] = body_inverse[
                body, thread // body_dofs, thread % body_dofs, 0
            ]
            if thread % body_dofs == 0:
                if cutlass.const_expr(body_dofs == 12):
                    assert body_rhs is not None
                    rhs[row] = cutlass.Float32(body_rhs[0, body, thread // body_dofs])
                else:
                    rhs[row] = cutlass.Float32(residual[row // 3, row % 3, 0])


@variants((6,), (12,))
@cute.jit
def body(body_dofs: cutlass.Constexpr, diagnostic: cute.Tensor, inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, contact_ends: cute.Tensor, contact_sources: cute.Tensor, rhs: cute.Tensor, residual: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, history_data: cute.Tensor, history_ids: cute.Tensor, history_weights: cute.Tensor, contact_inputs: cute.Tensor, contact_offsets: cute.Tensor, body_mode: cute.Tensor, body_ranges: cute.Tensor, body_inverse: cute.Tensor, mass_matrix: Optional[cute.Tensor], body_partial: Optional[cute.Tensor], body_basis: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], body_diagonal: Optional[cute.Tensor], body_rhs: Optional[cute.Tensor], joint_offsets: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, joint_partial: cute.Tensor, joint_cross: cute.Tensor, analytic: cutlass.Boolean, stream: cuda.CUstream):
    count = cute.size(body_mode, mode=[0])
    threads = 256 if cutlass.const_expr(body_dofs == 12) else 128
    shared = cute.ceil_div(count * 4, 16) * 16 + 4096
    if count > 0:
        _body(diagnostic, inverse, rows, metadata, coefficients, contact_ends, contact_sources, rhs, residual, integers, positions, history_data, history_ids, history_weights, contact_inputs, contact_offsets, body_mode, body_ranges, body_inverse, mass_matrix, body_partial, body_basis, body_points, body_trial, body_diagonal, body_rhs, joint_offsets, joint_entries, joint_ids, joint_partial, joint_cross, body_dofs, analytic).launch(grid=(count, 1, 1), block=(threads, 1, 1), smem=shared, stream=stream)


@cute.jit
def clear_prescribed_block(vertex, at, integers, scalars, metadata, coefficients):
    # The lower endpoint owns fixed/fixed pairs. The only fixed endpoint
    # owns a mixed pair, including the transposed reference.
    col = cutlass.Int32(metadata[at, 0])
    clear = col >= vertex
    if col < vertex:
        clear = not prescribed_vertex(integers, scalars, col)
    if clear:
        ref = cutlass.Int32(metadata[at, 1])
        for k in cutlass.range_constexpr(9):
            if (ref & 2) == 0 or k < 6:
                coefficients[(ref >> 2) + k] = cutlass.Float32(0)


@cute.kernel
def _publish(inverse: cute.Tensor, diagnostic: cute.Tensor, residual: cute.Tensor, rhs: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor):
    block, thread = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    vertex, lane = block * 16 + thread // 8, thread % 8
    row = vertex * 3 + lane
    soft = cutlass.Int32(integers[0, Field.soft_vertex_count])
    tails = SmemAllocator().allocate_tensor(cutlass.Uint32, cute.make_layout((1,)))
    if thread == 0:
        tails[0] = cutlass.Uint32(0)
    cute.arch.sync_threads()
    if diagnostic[0, 0] == 0 and vertex < cute.size(residual, mode=[0]):
        fixed = cutlass.Boolean(False)
        if vertex < soft:
            fixed = prescribed_vertex(integers, scalars, vertex)
        if fixed:
            begin = cutlass.Int32(rows[4 * vertex])
            end = cutlass.Int32(rows[4 * vertex + 1])
            if lane == 0 and end > begin + 16:
                cute.arch.atomic_or(tails.iterator, cutlass.Uint32(1) << (thread // 8))
            for at in range(begin + lane, min(end, begin + 16), 8):
                clear_prescribed_block(vertex, at, integers, scalars, metadata, coefficients)
        if lane < 3:
            result = cutlass.Float32(0)
            if fixed:
                rhs[row] = cutlass.Float32(0)
                for j in range(cute.size(inverse, mode=[1])):
                    inverse[row, j] = cutlass.Float32(0)
            else:
                result = cutlass.Float32(rhs[row])
                valid = cutlass.Boolean(cute.math.isfinite(result))
                # Both 6- and 12-DOF layouts have these first six columns.
                for j in cutlass.range_constexpr(6):
                    entry = cutlass.Float32(inverse[row, j])
                    valid &= cute.math.isfinite(entry)
                    if j == lane and vertex < soft and entry <= 0:
                        valid = False
                for j in range(6, cute.size(inverse, mode=[1])):
                    valid &= cute.math.isfinite(cutlass.Float32(inverse[row, j]))
                if not valid:
                    cute.arch.atomic_add(diagnostic.iterator, cutlass.Int32(1))
            residual[vertex, lane, 0] = result
    # Keep the short rows distributed, then share each exceptional tail
    # across the entire block. Even out-of-range threads join this barrier.
    cute.arch.sync_threads()
    mask = cutlass.Uint32(tails[0])
    while mask != 0:
        owner = block * 16 + cute.arch.clz(cute.arch.brev(mask))
        mask &= mask - cutlass.Uint32(1)
        start = cutlass.Int32(rows[4 * owner]) + 16
        stop = cutlass.Int32(rows[4 * owner + 1])
        for at in range(start + thread, stop, 128):
            clear_prescribed_block(owner, at, integers, scalars, metadata, coefficients)


@variants(())
@cute.jit
def publish(inverse: cute.Tensor, diagnostic: cute.Tensor, residual: cute.Tensor, rhs: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, stream: cuda.CUstream):
    count = 8 * cute.size(residual, mode=[0])
    if count > 0:
        _publish(inverse, diagnostic, residual, rhs, integers, scalars, rows, metadata, coefficients).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _material(diagnostic: cute.Tensor, tiles: cute.Tensor, factors_out: cute.Tensor, contact_ends: cute.Tensor, active: cute.Tensor, coefficients: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, forces: cute.Tensor, contributions: cute.Tensor, sources: cute.Tensor, material_offsets: cute.Tensor, incidence: cute.Tensor, contact_offsets: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_tangent: Optional[cute.Tensor], plane_compliance: Optional[cute.Tensor], tri_count: cutlass.Int32, tetrahedral: cutlass.Constexpr, initial_dt: cutlass.Float32):
    _block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            h[i, j] = cutlass.Float32(0)
    if cutlass.const_expr(tetrahedral):
        lane = _block * 32 + thread // 4
        sublane = thread % 4
        task, vertex = cutlass.Int32(-1), cutlass.Int32(0)
        if lane < cute.size(tiles, mode=[1]):
            task = cutlass.Int32(tiles[0, lane])
            vertex = cutlass.Int32(tiles[1, lane])
        valid = diagnostic[0, 0] == 0 and task >= 0
        if valid:
            begin = cutlass.Int32(contributions[task])
            end = cutlass.Int32(contributions[task + 1])
            for at in range(begin + sublane, end, 4):
                code = cutlass.Int32(sources[at])
                factor_add(
                    factors_out,
                    code // 16,
                    code % 16 // 4,
                    code % 4,
                    h,
                    tri_count,
                    tetrahedral,
                )
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                val = cutlass.Float32(h[i, j])
                val += cute.arch.shuffle_sync_down(val, 2)
                val += cute.arch.shuffle_sync_down(val, 1)
                h[i, j] = val
        if valid and sublane == 0:
            diagonal = vertex >= 0
            direct = cutlass.Boolean(False)
            if diagonal:
                if (
                    cutlass.Int32(contact_offsets[0, vertex])
                    == cutlass.Int32(contact_ends[0, vertex])
                ):
                    finish_vertex(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, material_offsets, incidence, forces, rhs, inverse, vertex, h, initial_dt)
                    direct = True
                else:
                    at = cute.arch.atomic_add(active.iterator, cutlass.Int32(1))
                    active[1 + at] = vertex
            if not direct:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        if diagonal:
                            inverse[3 * vertex + i, 3 + j] = h[i, j]
                        else:
                            coefficients[9 * task + 3 * i + j] = h[i, j]
    else:
        lane = _block * 128 + thread
        task, vertex = cutlass.Int32(-1), cutlass.Int32(0)
        if lane < cute.size(tiles, mode=[1]):
            task = cutlass.Int32(tiles[0, lane])
            vertex = cutlass.Int32(tiles[1, lane])
        if diagnostic[0, 0] == 0 and task >= 0:
            diagonal = vertex >= 0
            for at in range(
                cutlass.Int32(contributions[task]),
                cutlass.Int32(contributions[task + 1]),
            ):
                code = cutlass.Int32(sources[at])
                factor_add(
                    factors_out,
                    code // 16,
                    code % 16 // 4,
                    code % 4,
                    h,
                    tri_count,
                    tetrahedral,
                )
            direct = cutlass.Boolean(False)
            if diagonal:
                if (
                    cutlass.Int32(contact_offsets[0, vertex])
                    == cutlass.Int32(contact_ends[0, vertex])
                ):
                    finish_vertex(integers, scalars, positions, plane_table, plane_active, plane_state, plane_tangent, plane_compliance, material_offsets, incidence, forces, rhs, inverse, vertex, h, initial_dt)
                    direct = True
                else:
                    at = cute.arch.atomic_add(active.iterator, cutlass.Int32(1))
                    active[1 + at] = vertex
            if not direct:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        if diagonal:
                            inverse[3 * vertex + i, 3 + j] = h[i, j]
                        else:
                            coefficients[9 * task + 3 * i + j] = h[i, j]



@variants((False,), (True,))
@cute.jit
def material(tetrahedral: cutlass.Constexpr, diagnostic: cute.Tensor, tiles: cute.Tensor, factors_out: cute.Tensor, contact_ends: cute.Tensor, active: cute.Tensor, coefficients: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, forces: cute.Tensor, contributions: cute.Tensor, sources: cute.Tensor, material_offsets: cute.Tensor, incidence: cute.Tensor, contact_offsets: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_tangent: Optional[cute.Tensor], plane_compliance: Optional[cute.Tensor], tri_count: cutlass.Int32, initial_dt: cutlass.Float32, stream: cuda.CUstream):
    count = cute.size(tiles, mode=[1])
    if count > 0:
        tasks_per_block = 32 if cutlass.const_expr(tetrahedral) else 128
        _material(diagnostic, tiles, factors_out, contact_ends, active, coefficients, inverse, rhs, forces, contributions, sources, material_offsets, incidence, contact_offsets, integers, scalars, positions, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, tri_count, tetrahedral, initial_dt).launch(grid=(cute.ceil_div(count, tasks_per_block), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _soft_bulk(integers: cute.Tensor, scalars: cute.Tensor, offsets: cute.Tensor, incidence: cute.Tensor, factors: cute.Tensor, diagnostic: cute.Tensor, bulk_diagonal: cute.Tensor, tri_count: cutlass.Int32, tetrahedral: cutlass.Constexpr):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    # Surface contact compliance is sensitive to FP32 accumulation order.
    # Keep one lane per surface vertex and stripe high-valence volume rows.
    width = 8 if cutlass.const_expr(tetrahedral) else 1
    vertex = (block * 128 + thread) // width
    sublane = thread % width
    valid = vertex < cute.size(offsets, mode=[0]) - 1 and diagnostic[0, 0] == 0
    mass = cutlass.Float32(0.0)
    movable = cutlass.Boolean(False)
    d = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
    for i in cutlass.range_constexpr(3):
        d[i] = cutlass.Float32(0.0)
    h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    if cutlass.const_expr(not tetrahedral):
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[i, j] = 0.0
    if valid:
        mass = cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.particle_mass]) + vertex])
        movable = (
            cutlass.Int32(integers[0, cutlass.Int32(integers[0, Field.particle_flags]) + vertex]) & 1
        ) != 0 and mass > 0
        if movable:
            begin = cutlass.Int32(offsets[vertex])
            end = cutlass.Int32(offsets[vertex + 1])
            for at in range(begin + sublane, end, width):
                code = cutlass.Int32(incidence[at])
                if cutlass.const_expr(tetrahedral):
                    factor_add_diag(factors, code // 4, code % 4, d, tri_count, tetrahedral)
                else:
                    factor_add(factors, code // 4, code % 4, code % 4, h, tri_count)
    if cutlass.const_expr(not tetrahedral):
        for i in cutlass.range_constexpr(3):
            d[i] = h[i, i]
    d0 = cutlass.Float32(d[0])
    d1 = cutlass.Float32(d[1])
    d2 = cutlass.Float32(d[2])
    for level in cutlass.range_constexpr(3 if tetrahedral else 0):
        step = 4 >> level
        d0 += cute.arch.shuffle_sync_down(d0, step)
        d1 += cute.arch.shuffle_sync_down(d1, step)
        d2 += cute.arch.shuffle_sync_down(d2, step)
    if valid and sublane == 0:
        dt = cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.dt])])
        inv_dt2 = mass / (dt * dt)
        vals = (d0, d1, d2)
        for axis in cutlass.range_constexpr(3):
            value = cutlass.Float32(0.0)
            if movable:
                value = vals[axis] + inv_dt2
                if value <= 0 or not cute.math.isfinite(value):
                    cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))
            bulk_diagonal[0, 3 * vertex + axis] = value



@variants((False,), (True,))
@cute.jit
def soft_bulk(tetrahedral: cutlass.Constexpr, integers: cute.Tensor, scalars: cute.Tensor, offsets: cute.Tensor, incidence: cute.Tensor, factors: cute.Tensor, diagnostic: cute.Tensor, bulk_diagonal: cute.Tensor, tri_count: cutlass.Int32, stream: cuda.CUstream):
    count = cute.size(offsets, mode=[0]) - 1
    if count > 0:
        vertices = 16 if cutlass.const_expr(tetrahedral) else 128
        _soft_bulk(integers, scalars, offsets, incidence, factors, diagnostic, bulk_diagonal, tri_count, tetrahedral).launch(grid=(cute.ceil_div(count, vertices), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _factors(factors_out: cute.Tensor, forces: cute.Tensor, elements: cute.Tensor, aligned: cute.Tensor, prior0: cute.Tensor, prior1: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, tri_count: cutlass.Int32, tetrahedral: cutlass.Boolean):
    if not tetrahedral:
        element = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        element_factors(surface_factors(factors_out), forces, elements, aligned, prior0,
                        prior1, integers, scalars, tri_count, tetrahedral, element)
    else:
        smem_factors = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((128, 33), order=(1, 0)))
        _block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        element = _block * 128 + tid
        count = cute.size(elements, mode=[0])
        element_factors(smem_factors, forces, elements, aligned, prior0, prior1, integers, scalars, tri_count, tetrahedral, element, factor_row=tid)
        cute.arch.sync_warp()
        warp_base = tid & ~31
        lane = tid & 31
        block_warp_elem = _block * 128 + warp_base
        limit = min(cutlass.Int32(32), count - block_warp_elem)
        for e in range(limit):
            factors_out[block_warp_elem + e, lane] = smem_factors[warp_base + e, lane]


@cute.jit
def element_factors(factors_out: cute.Tensor, forces: cute.Tensor, elements: cute.Tensor, aligned: cute.Tensor, prior0: cute.Tensor, prior1: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, tri_count: cutlass.Int32, tetrahedral: cutlass.Boolean, element: cutlass.Int32, factor_row=None):
    row = element if cutlass.const_expr(factor_row is None) else factor_row
    if element < cute.size(elements, mode=[0]):
        dt = cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.dt])])
        if element < tri_count:
            membrane_factors(factors_out, forces, elements, aligned, prior0, element, dt, factor_row=row)
        elif not tetrahedral or elements[element, 4] == 1:
            if cutlass.Uint32(elements[element, 6]) & 4:
                origin = cutlass.Int32(elements[element, 0])
                old = cutlass.Int32(integers[0, Field.old_q])
                curvature, previous = local_arrays(2)
                for k in cutlass.range_constexpr(3):
                    curvature[k], previous[k] = 0.0, 0.0
                for c in cutlass.range_constexpr(4):
                    vertex = cutlass.Int32(elements[element, c])
                    weight = cutlass.Uint32(elements[element, 7+c]).bitcast(cutlass.Float32)
                    factors_out[row, c] = weight
                    for k in cutlass.range_constexpr(3):
                        current_offset = cutlass.Float32(aligned[vertex, 0, k]) - cutlass.Float32(aligned[origin, 0, k])
                        old_offset = cutlass.Float32(scalars[0, old+3*vertex+k]) - cutlass.Float32(scalars[0, old+3*origin+k])
                        curvature[k] += weight * current_offset
                        previous[k] += weight * old_offset
                length = cute.math.sqrt(dot(curvature, curvature))
                stiffness = cutlass.Uint32(elements[element, 11]).bitcast(cutlass.Float32)
                damping = cutlass.Uint32(elements[element, 12]).bitcast(cutlass.Float32) / dt
                rest_length = cutlass.Uint32(elements[element, 16]).bitcast(cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    target = cutlass.Uint32(elements[element, 13+k]).bitcast(cutlass.Float32)
                    if length > 0:
                        target = curvature[k]*rest_length/max(length, 1e-30)
                    force = stiffness*(target-curvature[k]) - damping*(curvature[k]-previous[k])
                    for c in cutlass.range_constexpr(4):
                        forces[3*c+k, element] = cutlass.Float32(factors_out[row, c])*force
                factors_out[row, 4] = stiffness + damping
                factors_out[row, 31] = 3.0
            else:
                bending_factors(
                    factors_out, forces, elements, aligned, prior1,
                    element,
                    dt,
                    cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.length_scale])]),
                    tetrahedral,
                    factor_row=row,
                )
        else:
            tetrahedron_factors(factors_out, forces, elements, aligned, integers, scalars, element, dt, factor_row=row)



@variants(())
@cute.jit
def factors(factors_out: cute.Tensor, forces: cute.Tensor, elements: cute.Tensor, aligned: cute.Tensor, prior0: cute.Tensor, prior1: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, tri_count: cutlass.Int32, tetrahedral: cutlass.Boolean, stream: cuda.CUstream):
    count = cute.size(elements, mode=[0])
    if count > 0:
        _factors(factors_out, forces, elements, aligned, prior0, prior1, integers, scalars, tri_count, tetrahedral).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _order(status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, contact_ids: cute.Tensor, order_rank: cute.Tensor, keys: cute.Tensor, order_work: cute.Tensor, order_offsets: cute.Tensor, contact_ends: cute.Tensor, reserve: cute.Tensor, contact_sources: cute.Tensor, cursor: cute.Tensor, contact_offsets: cute.Tensor, births: cute.Tensor, material_rows: Optional[cute.Tensor], material_columns: Optional[cute.Tensor], support_bits: Optional[cute.Tensor], degrees: Optional[cute.Tensor], indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr):
    warp = cute.arch.thread_idx()[0] // 32
    row = cute.arch.block_idx()[0] * (cute.arch.block_dim()[0] // 32) + warp
    thread = cute.arch.thread_idx()[0] % 32
    # One private bitset per warp, including an incomplete final group.
    nodes = cutlass.Int32(0)
    if cutlass.const_expr(not indices_only):
        assert support_bits is not None
        nodes = cute.size(support_bits, mode=[0])
    pitch = max(1, cute.ceil_div(nodes, 32))
    bits = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Uint32) + warp * pitch, cute.make_layout(pitch))
    if (
        cutlass.Int32(control[0, 3]) != 0
        or cutlass.Int32(control[0, 0]) == 1
    ) and cutlass.Int32(status[0, 2]) == 0:
        changed = cutlass.Boolean(False)
        if row < cute.size(cursor, mode=[1]):
            changed = (
                cutlass.Int32(control[0, 0]) <= 1
                or cutlass.Int32(cursor[0, row]) > 0
                or cutlass.Int32(contact_ends[0, row]) - cutlass.Int32(contact_offsets[0, row])
                != cutlass.Int32(order_offsets[0, cute.size(cursor, mode=[1]) + row])
                - cutlass.Int32(order_offsets[0, row])
            )
        rebuild = not indices_only and row < cutlass.Int32(integers[0, Field.soft_vertex_count]) and changed
        if changed:
            begin, birth_count = (
                cutlass.Int32(contact_offsets[0, row]),
                cutlass.Int32(cursor[0, row]),
            )
            old_begin, old_end = (
                cutlass.Int32(order_offsets[0, row]),
                cutlass.Int32(order_offsets[0, cute.size(cursor, mode=[1]) + row]),
            )
            temporary = cutlass.Int32(reserve[3 * cute.size(cursor, mode=[1]) + row])
            total = old_end - old_begin + birth_count
            if total <= 32:
                # A warp can load the entire old row before replacing any entries.
                code = cutlass.Int32(-1)
                if thread < old_end - old_begin:
                    code = cutlass.Int32(contact_sources[0, old_begin + thread])
                elif thread < total:
                    code = cutlass.Int32(births[0, temporary + thread - (old_end - old_begin)])
                live = cutlass.Uint32(cute.arch.vote_ballot_sync(code >= 0))
                # Surviving entries retain their relative order on deletion.
                rank = cutlass.Int32(cute.arch.popc(live & ((cutlass.Uint32(1) << thread) - cutlass.Uint32(1))))
                if birth_count != 0:
                    first = cutlass.Int32(0)
                    second = cutlass.Int32(0)
                    if code >= 0:
                        first = cutlass.Int32(keys[0, 0, code // 4])
                        second = cutlass.Int32(keys[0, 1, code // 4])
                    rank = cutlass.Int32(0)
                    while live != 0:
                        lane = cute.arch.clz(cute.arch.brev(live))
                        live &= live - cutlass.Uint32(1)
                        x = cute.arch.shuffle_sync(first, lane)
                        y = cute.arch.shuffle_sync(second, lane)
                        z = cute.arch.shuffle_sync(code, lane)
                        prior = x < first or (x == first and (y < second or (y == second and z % 4 < code % 4)))
                        rank += cutlass.Int32(prior)
                cute.arch.sync_warp()
                if code >= 0:
                    contact_sources[0, begin + rank] = code
                    order_rank[0, code] = begin + rank
            else:
                kept = cutlass.Int32(0)
                for base in range(old_begin, old_end,  32):
                    code = (cutlass.Int32(contact_sources[0, base + thread]) if base + thread < old_end else -1)
                    mask = cute.arch.vote_ballot_sync(code >= 0)
                    rank = cute.arch.popc(mask & ((cutlass.Uint32(1) << thread) - cutlass.Uint32(1)))
                    if code >= 0:
                        order_work[
                            0, 4 * cute.size(contact_ids, mode=[2]) + temporary + kept + rank
                        ] = code
                    kept += cutlass.Int32(cute.arch.popc(mask))
                cute.arch.sync_warp()
                if birth_count > 0:
                    order_sources(births, order_work, keys, temporary, temporary + birth_count, thread)
                for j in range(thread, kept + birth_count,  32):
                    old = j < kept
                    own = (j if old else j - kept)
                    code = (order_work[
                            0, 4 * cute.size(contact_ids, mode=[2]) + temporary + own
                        ] if old else cutlass.Int32(births[0, temporary + own]))
                    low = cutlass.Int32(0)
                    high = cutlass.Int32((birth_count if old else kept)
                    )
                    while low < high:
                        middle = (low + high) // 2
                        other = (cutlass.Int32(births[0, temporary + middle]) if old else order_work[
                                0, 4 * cute.size(contact_ids, mode=[2]) + temporary + middle
                            ])
                        before = source_less(other, code, keys)
                        if before:
                            low = middle + 1
                        else:
                            high = middle
                    at = begin + own + low
                    contact_sources[0, at] = code
                    order_rank[0, code] = at
        if cutlass.const_expr(not indices_only):
            assert material_rows is not None and material_columns is not None
            assert support_bits is not None and degrees is not None
            if rebuild:
                for word in range(thread, cute.ceil_div((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), 32),  32):
                    bits[word] = cutlass.Uint32(0)
                cute.arch.sync_warp()
                for j in range(
                    cutlass.Int32(material_rows[row]) + thread,
                    cutlass.Int32(material_rows[row + 1]),
                     32,
                ):
                    column = cutlass.Int32(material_columns[j])
                    if column != row:
                        cute.arch.atomic_or(bits.iterator + (column // 32) * 1, cutlass.Uint32(1) << column % 32)
                for at in range(
                    cutlass.Int32(contact_offsets[0, row]) + thread,
                    cutlass.Int32(contact_ends[0, row]),
                     32,
                ):
                    slot = cutlass.Int32(contact_sources[0, at]) // 4
                    for corner in cutlass.range_constexpr(4):
                        vertex = cutlass.Int32(contact_ids[0, corner, slot])
                        if vertex >= 0:
                            body = (-1 if vertex < cutlass.Int32(integers[0, Field.soft_vertex_count]) else cutlass.Int32(integers[
                                    0,
                                    cutlass.Int32(integers[0, Field.vertex_body])
                                    + vertex,
                                ]))
                            if body < 0:
                                if vertex != row:
                                    cute.arch.atomic_or(bits.iterator + (vertex // 32) * 1,
                                        cutlass.Uint32(1) << vertex % 32,
                                    )
                            else:
                                for part in cutlass.range_constexpr(body_parts):
                                    column = (
                                        cutlass.Int32(integers[0, Field.soft_vertex_count])
                                        + body_parts * body
                                        + part
                                    )
                                    cute.arch.atomic_or(bits.iterator + (column // 32) * 1,
                                        cutlass.Uint32(1) << column % 32,
                                    )
                cute.arch.sync_warp()
            soft = cutlass.Int32(integers[0, Field.soft_vertex_count])
            nodes = soft + body_parts * cutlass.Int32(integers[0, Field.body_count])
            if rebuild or (row >= soft and row < nodes):
                count = cutlass.Int32(0)
                words = cute.ceil_div(nodes, 32)
                if rebuild and cute.size(support_bits, mode=[1]) > words:
                    # Each warp owns one soft row. Only live 1024-column tiles
                    # are materialized. All-zero tiles may retain stale storage.
                    mask = cutlass.Uint32(0)
                    for base in range(0, words, 32):
                        word = base + thread
                        value = cutlass.Uint32(bits[word] if word < words else 0)
                        count += cutlass.Int32(cute.arch.popc(value))
                        if cute.arch.vote_any_sync(value != 0):
                            mask |= cutlass.Uint32(1) << (base // 32)
                            if word < words:
                                support_bits[row, word] = value
                    if thread == 0:
                        support_bits[row, words] = mask
                else:
                    for word in range(thread, words, 32):
                        value = cutlass.Uint32(0)
                        if rebuild:
                            value = cutlass.Uint32(bits[word])
                            support_bits[row, word] = value
                        else:
                            value = cutlass.Uint32(support_bits[row, word])
                        count += cutlass.Int32(cute.arch.popc(value))
                for level in cutlass.range_constexpr(5):
                    count += cute.arch.shuffle_sync_down(count, 16 >> level)
                if thread == 0:
                    degrees[row] = ~count


@variants((False, 2), (False, 4), (True, 2))
@cute.jit
def order(indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr, status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, contact_ids: cute.Tensor, order_rank: cute.Tensor, keys: cute.Tensor, order_work: cute.Tensor, order_offsets: cute.Tensor, contact_ends: cute.Tensor, reserve: cute.Tensor, contact_sources: cute.Tensor, cursor: cute.Tensor, contact_offsets: cute.Tensor, births: cute.Tensor, material_rows: Optional[cute.Tensor], material_columns: Optional[cute.Tensor], support_bits: Optional[cute.Tensor], degrees: Optional[cute.Tensor], stream: cuda.CUstream):
    nodes = 0
    if cutlass.const_expr(not indices_only):
        assert support_bits is not None
        nodes = cute.size(support_bits, mode=[0])
    count = max(cute.size(cursor, mode=[1]), nodes)
    shared = cute.ceil_div(max(1, cute.ceil_div(nodes, 32)) * 4, 16) * 16
    # Keep one row per warp inside the portable 48 KiB shared budget.
    warps = max(1, min(4, (48 * 1024) // shared))
    if count > 0:
        _order(status, integers, control, contact_ids, order_rank, keys, order_work, order_offsets, contact_ends, reserve, contact_sources, cursor, contact_offsets, births, material_rows, material_columns, support_bits, degrees, indices_only, body_parts).launch(grid=(cute.ceil_div(count, warps), 1, 1), block=(32 * warps, 1, 1), smem=warps * shared, stream=stream)


@cute.kernel
def _emit(status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, history_rows: cute.Tensor, contact_ids: cute.Tensor, order_rank: cute.Tensor, reserve: cute.Tensor, cursor: cute.Tensor, births: cute.Tensor, support_bits: Optional[cute.Tensor], indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    if (
        cutlass.Int32(control[0, 3]) != 0
        or cutlass.Int32(control[0, 0]) == 1
    ) and cutlass.Int32(status[0, 2]) == 0:
        for row in range(
            block * 128 + thread,
            min(cutlass.Int32(status[0, 1]), cute.size(contact_ids, mode=[2])),
             128 * cute.arch.grid_dim()[0],
        ):
            slot = cutlass.Int32(history_rows[0, row])
            if slot >= 0:
                ids = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Int32)
                rigid = cutlass.Boolean(False)
                for corner in cutlass.range_constexpr(4):
                    ids[corner] = cutlass.Int32(contact_ids[0, corner, slot])
                    rigid = rigid or ids[corner] >= cutlass.Int32(integers[0, Field.soft_vertex_count])
                fresh = cutlass.Int32(order_rank[0, slot * 4]) < 0
                if fresh or rigid:
                    # Each corner maps to one contiguous run of one, two or four blocks.
                    soft = cutlass.Int32(integers[0, Field.soft_vertex_count])
                    targets = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                    targets.fill(-1)
                    for corner in cutlass.range_constexpr(4):
                        vertex = ids[corner]
                        if vertex >= 0:
                            code = 4 * slot + corner
                            if (
                                fresh
                                and cutlass.Int32(order_rank[0, code]) < 0
                            ):
                                at = reserve[
                                    3 * cute.size(cursor, mode=[1]) + vertex
                                ] + cute.arch.atomic_add(cursor.iterator + (0) * cutlass.Int32(cute.get(cursor.stride, mode=[0])) + (vertex) * 1,
                                    1
                                )
                                births[0, at] = code
                            if rigid and (not indices_only):
                                body = (-1 if vertex < cutlass.Int32(integers[0, Field.soft_vertex_count]) else cutlass.Int32(integers[
                                        0,
                                        cutlass.Int32(integers[
                                            0, Field.vertex_body
                                        ])
                                        + vertex,
                                    ]))
                                targets[corner] = vertex if body < 0 else soft + body_parts * body
                    if cutlass.const_expr(not indices_only):
                        assert support_bits is not None
                        stride = cutlass.Int32(cute.get(support_bits.stride, mode=[0]))
                        # Self blocks are already set by the static joint pattern.
                        for a in cutlass.range_constexpr(4):
                            own = targets[a]
                            first = cutlass.Boolean(own >= soft)
                            for prior in cutlass.range_constexpr(a):
                                first = first and targets[prior] != own
                            if first:
                                for b in cutlass.range_constexpr(4):
                                    peer = targets[b]
                                    if peer >= 0 and peer != own:
                                        word = peer // 32
                                        mask = cutlass.Uint32((1 << body_parts) - 1 if peer >= soft else 1)
                                        for part in cutlass.range_constexpr(body_parts):
                                            dst = support_bits.iterator + (own + part) * stride + word
                                            cute.arch.atomic_or(dst, mask << (peer % 32))
                                            if peer >= soft and peer % 32 + body_parts > 32:
                                                cute.arch.atomic_or(dst + 1, mask >> (32 - peer % 32))


@variants((False, 2), (False, 4), (True, 2))
@cute.jit
def emit(indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr, status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, history_rows: cute.Tensor, contact_ids: cute.Tensor, order_rank: cute.Tensor, reserve: cute.Tensor, cursor: cute.Tensor, births: cute.Tensor, support_bits: Optional[cute.Tensor], jobs: cutlass.Int32, stream: cuda.CUstream):
    _emit(status, integers, control, history_rows, contact_ids, order_rank, reserve, cursor, births, support_bits, indices_only, body_parts).launch(grid=(jobs, 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _columns(rows: cute.Tensor, metadata: cute.Tensor, bits: cute.Tensor, diagnostic: cute.Tensor, control: cute.Tensor, integers: cute.Tensor, pairs: cute.Tensor, pair_rows: cute.Tensor, body_parts: cutlass.Int32, tasks: cutlass.Int32):
    # Independent warps own complete rows, including their long tails.
    thread = cute.arch.thread_idx()[0] % 32
    row = (cute.arch.block_idx()[0] * cute.arch.block_dim()[0] + cute.arch.thread_idx()[0]) // 32
    if row < (cute.size(rows, mode=[0]) - 1) // 4:
        soft = cutlass.Int32(integers[0, Field.soft_vertex_count])
        nodes = soft + body_parts * cutlass.Int32(integers[0, Field.body_count])
        words = cute.ceil_div(nodes, 32)
        if (
            diagnostic[0, 0] == 0
            and (
                cutlass.Int32(control[0, 3]) != 0
                or cutlass.Int32(control[0, 0]) <= 1
            )
            and (cutlass.Int32(rows[4 * row + 3]) & 1 != 0)
        ):
            carry = cutlass.Int32(rows[4 * row])
            rigid = nodes - soft
            full_floats = 9 * (tasks + nodes * rigid) + 1 & ~1
            masked = row < soft and cute.size(bits, mode=[1]) > words
            mask = cutlass.Uint32(0)
            if masked:
                mask = cutlass.Uint32(bits[row, words])
            start = cutlass.Int32(0)
            # Extract tiles in increasing column order. Dense and rigid rows
            # traverse every word. Padding in the final tile is always ignored.
            while (mask != 0 if masked else start < words):
                base = start
                if masked:
                    base = 32 * cutlass.Int32(cute.arch.clz(cute.arch.brev(mask)))
                    mask &= mask - cutlass.Uint32(1)
                start = base + 32
                word = cutlass.Uint32(bits[row, base + thread] if base + thread < words else cutlass.Uint32(0))
                if cute.arch.vote_any_sync(word != 0):
                    count = cutlass.Int32(cute.arch.popc(word))
                    inclusive = count
                    for level in cutlass.range_constexpr(5):
                        prev = cute.arch.shuffle_sync_up(inclusive, 1 << level, mask_and_clamp=0)
                        if thread >= 1 << level:
                            inclusive += prev
                    at = carry + inclusive - count
                    carry += cute.arch.shuffle_sync(inclusive, 31)
                    while word != 0:
                        column = cutlass.Int32((base + thread) * 32 + cute.arch.clz(cute.arch.brev(word)))
                        word &= word - cutlass.Uint32(1)
                        metadata[at, 0] = column
                        if row < soft and column > row and (column < soft):
                            cute.arch.atomic_or(rows.iterator + (4 * column + 3) * 1, cutlass.Int32(2))
                        if column >= row:
                            full = column >= soft
                            offset = (9 * (tasks + row * rigid + column - soft) if full else full_floats + 6 * at)
                            metadata[at, 1] = offset << 2 | (0 if full else 2)
                        at += 1
            # Keep the material redirection in the warp that just wrote the row.
            # The next kernel can now resolve the transposed references directly.
            if row < soft and tasks > 0:
                cute.arch.sync_warp()
                begin = cutlass.Int32(rows[4 * row])
                end = cutlass.Int32(rows[4 * row + 1])
                for task in range(pair_rows[row] + thread, pair_rows[row + 1], 32):
                    peer = cutlass.Int32(pairs[task, 1])
                    if peer != row:
                        target = find_column(metadata, begin, end, peer)
                        missing = target == end
                        if not missing:
                            missing = cutlass.Int32(metadata[target, 0]) != peer
                        if missing:
                            cute.arch.atomic_add(diagnostic.iterator, cutlass.Int32(1))
                        else:
                            metadata[target, 1] = task * 9 << 2



@variants(())
@cute.jit
def columns(rows: cute.Tensor, metadata: cute.Tensor, bits: cute.Tensor, diagnostic: cute.Tensor, control: cute.Tensor, integers: cute.Tensor, pairs: cute.Tensor, pair_rows: cute.Tensor, body_parts: cutlass.Int32, tasks: cutlass.Int32, stream: cuda.CUstream):
    nodes = cute.size(bits, mode=[0])
    if nodes > 0:
        _columns(rows, metadata, bits, diagnostic, control, integers, pairs, pair_rows, body_parts, tasks).launch(grid=(cute.ceil_div(nodes, 4), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _prefix(rows: cute.Tensor, degrees: cute.Tensor, row_arena: cute.Tensor, active: cute.Tensor, bounds: cute.Tensor, partition_prefix: cute.Tensor, diagnostic: cute.Tensor, status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, body_parts: cutlass.Constexpr, row_pool: cutlass.Int32):
    thread = cute.arch.thread_idx()[0]
    if thread == 0:
        active[0] = 0
    if cutlass.Int32(status[0, 2]) != 0:
        if thread == 0:
            cute.arch.atomic_add(diagnostic.iterator + (0) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(1))
    elif (
        cutlass.Int32(control[0, 3]) != 0
        or cutlass.Int32(control[0, 0]) <= 1
    ):
        grow = cutlass.Boolean(False)
        changed = cutlass.Boolean(False)
        row_count = cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])
        for row in range(thread, row_count, 1024):
            dirty = (
                cutlass.Int32(degrees[row]) < 0 or cutlass.Int32(control[0, 0]) <= 1
            )
            rows[4 * row + 3] = cutlass.Int32(dirty)
            if cutlass.Int32(degrees[row]) < 0:
                degrees[row] = ~cutlass.Int32(degrees[row])
            if cute.size(bounds, mode=[0]) > 2:
                changed = (
                    changed
                    or cutlass.Int32(degrees[row])
                    != cutlass.Int32(rows[4 * row + 1]) - cutlass.Int32(rows[4 * row])
                )
            grow = grow or cutlass.Int32(degrees[row]) > cutlass.Int32(rows[4 * row + 2])
            rows[4 * row + 1] = cutlass.Int32(rows[4 * row]) + cutlass.Int32(degrees[row])
        votes = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((2,), order=(0,)))
        if thread == 0:
            votes[0], votes[1] = 0, 0
        cute.arch.sync_threads()
        if changed:
            cute.arch.atomic_or(votes.iterator, cutlass.Int32(1))
        if grow:
            cute.arch.atomic_or(votes.iterator + 1, cutlass.Int32(1))
        cute.arch.sync_threads()
        changing, growing = votes[0], votes[1]
        if growing != 0:
            # Append only the rows that outgrew their slots. The trailing
            # entry of rows, zeroed by intervals, tracks the high-water mark.
            # A tight parallel repack reclaims old slots when the pool fills.
            nodes = (cute.size(rows, mode=[0]) - 1) // 4
            scratch = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)))
            offsets = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32)
            tail = cutlass.Int32(rows[4 * nodes])
            for mode in cutlass.range_constexpr(2):
                if tail > row_pool or mode == 0:
                    if cutlass.const_expr(mode == 1):
                        tail = cutlass.Int32(0)
                    for base in range(0, nodes, 1024):
                        row = base + thread
                        count = cutlass.Int32(0)
                        size = cutlass.Int32(0)
                        if row < nodes:
                            count = cutlass.Int32(degrees[row])
                            if cutlass.const_expr(mode == 0):
                                if count > cutlass.Int32(rows[4 * row + 2]):
                                    size = max(32, (2 * count + 7) & ~7)
                            else:
                                size = count
                        block_scan(size, scratch, offsets, thread, 1024)
                        if row < nodes and (size != 0 or mode == 1):
                            start = tail + offsets[0]
                            rows[4 * row] = start
                            rows[4 * row + 1] = start + count
                            rows[4 * row + 2] = size
                            rows[4 * row + 3] = 1
                        tail += offsets[1]
            if thread == 0:
                rows[4 * nodes] = tail
                if tail > row_pool:
                    cute.arch.atomic_add(diagnostic.iterator, cutlass.Int32(1))
            cute.arch.sync_threads()
        if cute.size(bounds, mode=[0]) > 2 and changing != 0:
            balance_partitions(partition_prefix, bounds, degrees, integers, body_parts, thread)



@variants((2,), (4,))
@cute.jit
def prefix(body_parts: cutlass.Constexpr, rows: cute.Tensor, degrees: cute.Tensor, row_arena: cute.Tensor, active: cute.Tensor, bounds: cute.Tensor, partition_prefix: cute.Tensor, diagnostic: cute.Tensor, status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, row_pool: cutlass.Int32, stream: cuda.CUstream):
    shared = cute.ceil_div(cute.size(bounds, mode=[0]) * 4, 16) * 16 + 384
    _prefix(rows, degrees, row_arena, active, bounds, partition_prefix, diagnostic, status, integers, control, body_parts, row_pool).launch(grid=(1, 1, 1), block=(1024, 1, 1), smem=shared, stream=stream)


@cute.kernel
def _references(contact_ends: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, control: cute.Tensor, numeric_counts: cute.Tensor, contact_sources: cute.Tensor, corner_masks: cute.Tensor, reserve: cute.Tensor, rows: cute.Tensor, diagnostic: cute.Tensor, integers: cute.Tensor, cursor: cute.Tensor, births: cute.Tensor, contact_offsets: cute.Tensor):
    # Independent warps own complete rows, including their long tails.
    thread = cute.arch.thread_idx()[0] % 32
    row = (cute.arch.block_idx()[0] * cute.arch.block_dim()[0] + cute.arch.thread_idx()[0]) // 32
    if row < (cute.size(rows, mode=[0]) - 1) // 4:
        soft_row = row < cutlass.Int32(integers[0, Field.soft_vertex_count])
        # Source codes are already sorted. Preserve this order while filtering
        # the four-bit numerical support of each slot, even across warp tiles.
        kept = cutlass.Int32(0)
        empty = cutlass.Boolean(False)
        if soft_row and diagnostic[0, 0] == 0:
            begin = cutlass.Int32(reserve[3 * cute.size(cursor, mode=[1]) + row])
            end = cutlass.Int32(contact_ends[0, row])
            first = cutlass.Int32(contact_offsets[0, row])
            for start in range(first, end, 32):
                code = cutlass.Int32(-1)
                active = cutlass.Boolean(False)
                if start + thread < end:
                    code = cutlass.Int32(contact_sources[0, start + thread])
                    if code >= 0:
                        active = (corner_masks[0, code // 4] & (1 << (code % 4))) != 0
                mask = cutlass.Uint32(cute.arch.vote_ballot_sync(active))
                if active:
                    rank = cutlass.Int32(cute.arch.popc(mask & ((cutlass.Uint32(1) << thread) - cutlass.Uint32(1))))
                    births[0, begin + kept + rank] = code
                kept += cutlass.Int32(cute.arch.popc(mask))
            empty = kept == 0 and first != end
            if thread == 0:
                numeric_counts[0, row + 1] = kept
        changed = (
            cutlass.Int32(control[0, 3]) != 0
            or cutlass.Int32(control[0, 0]) <= 1
        ) and cutlass.Int32(rows[4 * row + 3]) & 3 != 0
        if diagnostic[0, 0] == 0 and (changed or empty):
            for at in range(
                cutlass.Int32(rows[4 * row]) + thread,
                cutlass.Int32(rows[4 * row + 1]),
                32,
            ):
                column = cutlass.Int32(metadata[at, 0])
                if empty and column > row:
                    reference = cutlass.Int32(metadata[at, 1])
                    if reference & 2 != 0 or column >= cutlass.Int32(integers[0, Field.soft_vertex_count]):
                        for k in range((6 if reference & 2 != 0 else 9)):
                            coefficients[(reference >> 2) + k] = cutlass.Float32(0)
                if changed and column < row:
                    destination = find_column(
                        metadata,
                        cutlass.Int32(rows[4 * column]),
                        cutlass.Int32(rows[4 * column + 1]),
                        row,
                    )
                    missing = destination == cutlass.Int32(rows[4 * column + 1])
                    if not missing:
                        missing = cutlass.Int32(metadata[destination, 0]) != row
                    if missing:
                        cute.arch.atomic_add(diagnostic.iterator + (0) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(1))
                        metadata[at, 1] = 0
                    else:
                        metadata[at, 1] = cutlass.Int32(metadata[destination, 1]) | 1



@variants(())
@cute.jit
def references(contact_ends: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, control: cute.Tensor, numeric_counts: cute.Tensor, contact_sources: cute.Tensor, corner_masks: cute.Tensor, reserve: cute.Tensor, rows: cute.Tensor, diagnostic: cute.Tensor, integers: cute.Tensor, cursor: cute.Tensor, births: cute.Tensor, contact_offsets: cute.Tensor, stream: cuda.CUstream):
    nodes = (cute.size(rows, mode=[0]) - 1) // 4
    if nodes > 0:
        _references(contact_ends, metadata, coefficients, control, numeric_counts, contact_sources, corner_masks, reserve, rows, diagnostic, integers, cursor, births, contact_offsets).launch(grid=(cute.ceil_div(nodes, 4), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _support_bits(bits: cute.Tensor, pairs: cute.Tensor, pair_rows: cute.Tensor, material_rows: cute.Tensor, material_columns: cute.Tensor, joint_offsets: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, body_parts: cutlass.Constexpr):
    from enjade.assembly.preparation import _row_start
    soft = cute.size(material_rows, mode=[0]) - 1
    nodes = cute.size(bits, mode=[0])
    words = cute.ceil_div(nodes, 32)
    block = cute.arch.block_idx()[0]
    row = block * 128 + cute.arch.thread_idx()[0]
    if row < nodes:
        for word in range(words):
            bits[row, word] = 0
        if cute.size(bits, mode=[1]) > words:
            # Before the first contact update all material words are valid.
            bits[row, words] = cutlass.Uint32(0xffffffff) >> (32 - cute.ceil_div(words, 32))
        if row == 0:
            pair_rows[soft] = cute.size(pairs, mode=[0])
        if row < soft:
            pair_rows[row] = _row_start(pairs, row)
            for entry in range(
                cutlass.Int32(material_rows[row]), cutlass.Int32(material_rows[row + 1])
            ):
                col = cutlass.Int32(material_columns[entry])
                if col != row:
                    bits[row, col // 32] = cutlass.Uint32(bits[row, col // 32]) | (
                        cutlass.Uint32(1) << cutlass.Uint32(col % 32)
                    )
        else:
            for word in range(words):
                bits[row, word] = support_word(
                    joint_offsets, joint_entries, joint_ids,
                    (row - soft) // body_parts,
                    word,
                    soft,
                    body_parts,
                )



@variants((2,), (4,))
@cute.jit
def support_bits(body_parts: cutlass.Constexpr, bits: cute.Tensor, pairs: cute.Tensor, pair_rows: cute.Tensor, material_rows: cute.Tensor, material_columns: cute.Tensor, joint_offsets: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, stream: cuda.CUstream):
    nodes = cute.size(bits, mode=[0])
    if nodes > 0:
        _support_bits(bits, pairs, pair_rows, material_rows, material_columns, joint_offsets, joint_entries, joint_ids, body_parts).launch(grid=(cute.ceil_div(nodes, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _support_degrees(bits: cute.Tensor, degrees: cute.Tensor):
    nodes = cute.size(bits, mode=[0])
    words = cute.ceil_div(nodes, 32)
    block = cute.arch.block_idx()[0]
    row = block * 128 + cute.arch.thread_idx()[0]
    if row < nodes:
        count = cutlass.Int32(0)
        for word in range(words):
            count += cutlass.Int32(cute.arch.popc(cutlass.Uint32(bits[row, word])))
        degrees[row] = ~count


@variants(())
@cute.jit
def support_degrees(bits: cute.Tensor, degrees: cute.Tensor, stream: cuda.CUstream):
    nodes = cute.size(bits, mode=[0])
    if nodes > 0:
        _support_degrees(bits, degrees).launch(grid=(cute.ceil_div(nodes, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _reset(control: cute.Tensor, order_offsets: cute.Tensor, contact_ends: cute.Tensor, contact_offsets: cute.Tensor, integers: cute.Tensor, cursor: cute.Tensor, bits: Optional[cute.Tensor], pattern: Optional[cute.Tensor], indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    if (
        cutlass.Int32(control[0, 3]) != 0
        or cutlass.Int32(control[0, 0]) == 1
    ):
        at = block * 128 + thread
        if at < cute.size(cursor, mode=[1]):
            cursor[0, at] = 0
            order_offsets[0, at] = (
                cutlass.Int32(contact_offsets[0, at])
            )
            order_offsets[0, cute.size(cursor, mode=[1]) + at] = (
                cutlass.Int32(contact_ends[0, at])
            )
        if cutlass.const_expr(not indices_only):
            assert bits is not None
            assert pattern is not None
            words = cute.size(bits, mode=[1])
            if at < cute.size(pattern, mode=[0]) * words:
                row = cutlass.Int32(integers[0, Field.soft_vertex_count]) + at // words
                bits[row, at % words] = pattern[at // words, at % words]


@variants((False, 2), (False, 4), (True, 2))
@cute.jit
def reset(indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr, control: cute.Tensor, order_offsets: cute.Tensor, contact_ends: cute.Tensor, contact_offsets: cute.Tensor, integers: cute.Tensor, cursor: cute.Tensor, bits: Optional[cute.Tensor], pattern: Optional[cute.Tensor], stream: cuda.CUstream):
    count = cute.size(cursor, mode=[1])
    if cutlass.const_expr(not indices_only):
        assert bits is not None and pattern is not None
        count = max(count, cute.size(pattern, mode=[0]) * cute.size(bits, mode=[1]))
    if count > 0:
        _reset(control, order_offsets, contact_ends, contact_offsets, integers, cursor, bits, pattern, indices_only, body_parts).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _counts(integers: cute.Tensor, status: cute.Tensor, contact_ends: cute.Tensor, reserve: cute.Tensor, arena: cute.Tensor, control: cute.Tensor, ids: cute.Tensor, order_work: cute.Tensor, plane_counts: cute.Tensor, cursor: cute.Tensor, vertex_degrees: cute.Tensor, contact_offsets: cute.Tensor):
    thread = cute.arch.thread_idx()[0]
    scan = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)))
    carry = cutlass.Int32(0)
    requests = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    offsets, = local_arrays(1, (4,), cutlass.Int32)
    allocated = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
    if thread == 0:
        integers[0, 2] = min(
            cutlass.Int32(status[0, 0]), cute.size(ids, mode=[2])
        )
        integers[0, 3] = min(
            cutlass.Int32(status[0, 1]), cute.size(ids, mode=[2])
        )
        if (
            cutlass.Int32(status[0, 1]) + cutlass.Int32(plane_counts[0])
            > cute.size(ids, mode=[2])
        ):
            cute.arch.atomic_or(cute.recast_ptr(status.iterator, dtype=cutlass.Int32) + 2 * cutlass.Int32(cute.get(status.stride, mode=[1])), cutlass.Int32(1))
    cute.arch.sync_threads()
    if (
        cutlass.Int32(control[0, 3]) != 0
        or cutlass.Int32(control[0, 0]) == 1
    ) and cutlass.Int32(status[0, 2]) == 0:
        if thread == 0:
            requests[0] = 0
        cute.arch.sync_threads()
        count = cute.size(cursor, mode=[1])
        for first in range(0, count, 4096):
            base_vertex = first + 128 * (thread // 32) + thread % 32
            for j in cutlass.range_constexpr(4):
                vertex = base_vertex + 32 * j
                value = cutlass.Int32(0)
                resize = cutlass.Boolean(False)
                if vertex < count:
                    value = cutlass.Int32(vertex_degrees[0, vertex + 1])
                    contact_ends[0, vertex] = cutlass.Int32(contact_offsets[0, vertex]) + value
                    resize = cutlass.Int32(reserve[2 * count + vertex]) > 0 or value > cutlass.Int32(reserve[vertex])
                offsets[j] = value
                mask = cutlass.Uint32(cute.arch.vote_ballot_sync(cutlass.Boolean(resize)))
                start = cutlass.Int32(0)
                if thread % 32 == 0 and mask != 0:
                    start = cute.arch.atomic_add(requests.iterator + (0) * 1, cutlass.Int32(cute.arch.popc(mask)))
                start = cute.arch.shuffle_sync(start, 0)
                if resize:
                    at = start + cutlass.Int32(
                        cute.arch.popc(
                            mask & (cutlass.Uint32(1) << thread % 32) - cutlass.Uint32(1)
                        )
                    )
                    if at < 8 * cute.size(ids, mode=[2]):
                        order_work[0, at] = vertex
                    else:
                        cute.arch.atomic_or(cute.recast_ptr(status.iterator, dtype=cutlass.Int32) + 2 * cutlass.Int32(cute.get(status.stride, mode=[1])), cutlass.Int32(1))
            carry = scan_strips(offsets, scan, thread, carry, 5)
            for j in cutlass.range_constexpr(4):
                vertex = base_vertex + 32 * j
                if vertex < count:
                    reserve[3 * count + vertex] = offsets[j]
        if thread == 0:
            contact_offsets[0, cute.size(cursor, mode=[1])] = carry
            if carry > 4 * cute.size(ids, mode=[2]):
                cute.arch.atomic_or(cute.recast_ptr(status.iterator, dtype=cutlass.Int32) + 2 * cutlass.Int32(cute.get(status.stride, mode=[1])), cutlass.Int32(1))
        cute.arch.sync_threads()
        if cutlass.Int32(status[0, 2]) == 0 and thread < 32:
            for first in range(0, requests[0],  32):
                vertex = (cutlass.Int32(order_work[0, first + thread]) if first + thread < requests[0] else cute.size(cursor, mode=[1]))
                size = (cutlass.Int32(reserve[2 * cute.size(cursor, mode=[1]) + vertex]) if vertex < cute.size(cursor, mode=[1]) else 0)
                pending = cutlass.Uint32(cutlass.Uint32(cute.arch.vote_ballot_sync(cutlass.Boolean(size > 0)))
                )
                while pending != 0:
                    lane = cute.arch.clz(cute.arch.brev(pending))
                    pending &= pending - cutlass.Uint32(1)
                    base = cute.arch.shuffle_sync(
                        (cutlass.Int32(reserve[cute.size(cursor, mode=[1]) + vertex]) if vertex < cute.size(cursor, mode=[1]) else 0),
                        lane,
                    )
                    count = cute.arch.shuffle_sync(size, lane)
                    if thread == 0:
                        arena_release(
                            arena, 4 * cute.size(arena, mode=[0]), 8, base, count
                        )
                if size > 0:
                    reserve[2 * cute.size(cursor, mode=[1]) + vertex] = 0
            for first in range(0, requests[0],  32):
                vertex = (cutlass.Int32(order_work[0, first + thread]) if first + thread < requests[0] else cute.size(cursor, mode=[1]))
                length = (cutlass.Int32(vertex_degrees[0, vertex + 1]) if vertex < cute.size(cursor, mode=[1]) else 0)
                capacity = (cutlass.Int32(reserve[vertex]) if vertex < cute.size(cursor, mode=[1]) else 0)
                resize = vertex < cute.size(cursor, mode=[1]) and length > capacity
                pending = cutlass.Uint32(cutlass.Uint32(cute.arch.vote_ballot_sync(cutlass.Boolean(resize)))
                )
                while pending != 0:
                    lane = cute.arch.clz(cute.arch.brev(pending))
                    pending &= pending - cutlass.Uint32(1)
                    requested = cute.arch.shuffle_sync(length, lane)
                    allocated[0] = 0
                    if thread == 0 and requested != 0:
                        arena_take(
                            arena,
                            4 * cute.size(arena, mode=[0]),
                            8,
                            requested,
                            allocated,
                        )
                    base = cute.arch.shuffle_sync(allocated[0], 0)
                    if thread == lane:
                        if base < 0:
                            cute.arch.atomic_or(cute.recast_ptr(status.iterator, dtype=cutlass.Int32) + 2 * cutlass.Int32(cute.get(status.stride, mode=[1])), cutlass.Int32(1))
                        else:
                            reserve[cute.size(cursor, mode=[1]) + vertex] = (
                                cutlass.Int32(contact_offsets[0, vertex])
                            )
                            reserve[2 * cute.size(cursor, mode=[1]) + vertex] = capacity
                            reserve[vertex] = (8 << size_order(cute.ceil_div(requested, 8)) if requested != 0 else 0)
                            contact_offsets[0, vertex] = base
                if vertex < cute.size(cursor, mode=[1]):
                    contact_ends[0, vertex] = (
                        cutlass.Int32(contact_offsets[0, vertex]) + length
                    )



@variants(())
@cute.jit
def counts(integers: cute.Tensor, status: cute.Tensor, contact_ends: cute.Tensor, reserve: cute.Tensor, arena: cute.Tensor, control: cute.Tensor, ids: cute.Tensor, order_work: cute.Tensor, plane_counts: cute.Tensor, cursor: cute.Tensor, vertex_degrees: cute.Tensor, contact_offsets: cute.Tensor, stream: cuda.CUstream):
    _counts(integers, status, contact_ends, reserve, arena, control, ids, order_work, plane_counts, cursor, vertex_degrees, contact_offsets).launch(grid=(1, 1, 1), block=(1024, 1, 1), stream=stream)


@cute.kernel
def _retire(contact_sources: cute.Tensor, status: cute.Tensor, control: cute.Tensor, order_rank: cute.Tensor, previous: cute.Tensor, seen: cute.Tensor, free: cute.Tensor, free_count: cute.Tensor, ids: cute.Tensor):
    _retire_rows(contact_sources, status, control, order_rank, previous, seen, free, free_count, ids)


@cute.jit
def _retire_rows(contact_sources: cute.Tensor, status: cute.Tensor, control: cute.Tensor, order_rank: cute.Tensor, previous: cute.Tensor, seen: cute.Tensor, free: cute.Tensor, free_count: cute.Tensor, ids: cute.Tensor):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    for row in range(
        block * 128 + thread,
        cutlass.Int32(control[0, 1]),
         cute.arch.grid_dim()[0] * 128,
    ):
        slot = cutlass.Int32(previous[0, row])
        if (
            cutlass.Int32(seen[0, slot])
            != cutlass.Int32(control[0, 0])
        ):
            rekey = (
                cutlass.Int32(seen[0, slot])
                == -cutlass.Int32(control[0, 0])
            )
            for corner in cutlass.range_constexpr(4):
                at = cutlass.Int32(order_rank[0, 4 * slot + corner])
                if at >= 0:
                    contact_sources[0, at] = -1
                order_rank[0, 4 * slot + corner] = -1
            if rekey:
                seen[0, slot] = (
                    cutlass.Int32(control[0, 0])
                )
            else:
                at = cute.arch.atomic_add(free_count.iterator, cutlass.Int32(1))
                if at < cute.size(ids, mode=[2]):
                    free[0, at] = slot
                else:
                    cute.arch.atomic_or(status.iterator + (0) * cutlass.Int32(cute.get(status.stride, mode=[0])) + (2) * 1, cutlass.Int32(1))
            cute.arch.atomic_or(control.iterator + (0) * cutlass.Int32(cute.get(control.stride, mode=[0])) + (3) * 1, cutlass.Int32(1))


@variants(())
@cute.jit
def retire(contact_sources: cute.Tensor, status: cute.Tensor, control: cute.Tensor, order_rank: cute.Tensor, previous: cute.Tensor, seen: cute.Tensor, free: cute.Tensor, free_count: cute.Tensor, ids: cute.Tensor, stream: cuda.CUstream):
    rows = cute.size(previous, mode=[1])
    if rows > 0:
        _retire(contact_sources, status, control, order_rank, previous, seen, free, free_count, ids).launch(grid=(cute.ceil_div(rows, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _work_plan(bounds: cute.Tensor, start: cute.Tensor, size: cute.Tensor,
               body_dofs: cutlass.Int32, solver_soft: cutlass.Int32):
    dofs = cute.size(start, mode=[0])
    blocks = cute.size(bounds, mode=[0]) - 1
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        i = block * 128 + lane
        if i < dofs:
            width = 3 if i < 3 * solver_soft else body_dofs
            base = 0 if i < 3 * solver_soft else 3 * solver_soft
            start[i] = base + (i - base) // width * width
            size[i] = width
        if i <= blocks:
            units = solver_soft + (dofs - 3 * solver_soft) // body_dofs
            unit = cutlass.Int32(cutlass.Int64(i) * units // blocks)
            bounds[i] = max(min(unit, solver_soft) * 3 + max(unit - solver_soft, 0) * body_dofs,
                            dofs - 288 * (blocks - i))
            if i == blocks:
                bounds[i] = dofs


@variants(())
@cute.jit
def work_plan(bounds: cute.Tensor, start: cute.Tensor, size: cute.Tensor,
              body_dofs: cutlass.Int32, solver_soft: cutlass.Int32, stream: cuda.CUstream):
    count = max(cute.size(start, mode=[0]), cute.size(bounds, mode=[0]))
    if count > 0:
        _work_plan(bounds, start, size, body_dofs, solver_soft).launch(
            grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _arena(tree: cute.Tensor, row_arena: cutlass.Boolean, occupied: cutlass.Int32, pool: cutlass.Int32):
    unit = min(8, pool) if row_arena else 8
    n = cute.size(tree, mode=[0])
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        node = block * 128 + lane
        if node < n:
            value = cutlass.Int32(-1)
            if node > 0:
                depth = 31 - cute.arch.clz(node)
                span = cutlass.Int32(pool >> depth)
                base = cutlass.Int32((node - (1 << depth)) * span)
                parent_base = (base // (span * 2)) * (span * 2)
                if node == 1 or (parent_base < occupied and parent_base + 2 * span > occupied):
                    free = cutlass.Int32(min(span, max(0, base + span - occupied)) // unit)
                    if free > 0:
                        value = cutlass.Int32(31 - cute.arch.clz(cutlass.Uint32(free)))
            tree[node] = cutlass.Int8(value)


@variants(())
@cute.jit
def arena(tree: cute.Tensor, row_arena: cutlass.Boolean, occupied: cutlass.Int32,
          pool: cutlass.Int32, stream: cuda.CUstream):
    n = cute.size(tree, mode=[0])
    if n > 0:
        _arena(tree, row_arena, occupied, pool).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _intervals(rows: cute.Tensor, contact_ends: cute.Tensor, reservations: cute.Tensor,
               contact_offsets: cute.Tensor, reserve: cutlass.Int32, dense: cutlass.Int32):
    geometry = cute.size(contact_ends, mode=[1])
    nodes = (cute.size(rows, mode=[0]) - 1) // 4
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        i = block * 128 + lane
        if i < 4 * geometry:
            reservations[i] = reserve if i < geometry else 0
        if i <= geometry:
            contact_offsets[0, i] = i * reserve if i < geometry else 0
        if i < geometry:
            contact_ends[0, i] = i * reserve
        if i < 4 * nodes + 1:
            rows[i] = 0
            if dense != 0 and i < 4 * nodes:
                if i % 4 < 2:
                    rows[i] = (i // 4) * nodes
                elif i % 4 == 2:
                    rows[i] = nodes


@variants(())
@cute.jit
def intervals(rows: cute.Tensor, contact_ends: cute.Tensor, reservations: cute.Tensor,
              contact_offsets: cute.Tensor, reserve: cutlass.Int32, dense: cutlass.Int32,
              stream: cuda.CUstream):
    count = max(cute.size(rows, mode=[0]), 4 * cute.size(contact_ends, mode=[1]), cute.size(contact_ends, mode=[1]) + 1)
    if count > 0:
        _intervals(rows, contact_ends, reservations, contact_offsets, reserve, dense).launch(
            grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)



from cutlass.runtime import make_fake_stream

_AOT_ENTRIES = (
    (arena, (('tree', 'Int8', 1), cutlass.Boolean, cutlass.Int32, cutlass.Int32,)),
    (intervals, (('rows', 'Int32', 1), ('contact_ends', 'Int32', 2), ('reservations', 'Int32', 1), ('contact_offsets', 'Int32', 2), cutlass.Int32, cutlass.Int32,)),
    (work_plan, (('bounds', 'Int32', 1), ('start', 'Int32', 1), ('size', 'Int32', 1), cutlass.Int32, cutlass.Int32,)),
    (retire, (('contact_sources', 'Int32', 2), ('status', 'Int32', 2), ('control', 'Int32', 2), ('order_rank', 'Int32', 2), ('previous', 'Int32', 2), ('seen', 'Int32', 2), ('free', 'Int32', 2), ('free_count', 'Int32', 1), ('ids', 'Int32', 3),)),
    (counts, (('integers', 'Int32', 2), ('status', 'Int32', 2), ('contact_ends', 'Int32', 2), ('reserve', 'Int32', 1), ('arena', 'Int8', 1), ('control', 'Int32', 2), ('ids', 'Int32', 3), ('order_work', 'Int32', 2), ('plane_counts', 'Int32', 1), ('cursor', 'Int32', 2), ('vertex_degrees', 'Int32', 2), ('contact_offsets', 'Int32', 2),)),
    (reset, (('control', 'Int32', 2), ('order_offsets', 'Int32', 2), ('contact_ends', 'Int32', 2), ('contact_offsets', 'Int32', 2), ('integers', 'Int32', 2), ('cursor', 'Int32', 2), ('bits', 'Uint32', 2), ('pattern', 'Uint32', 2),)),
    (emit, (('status', 'Int32', 2), ('integers', 'Int32', 2), ('control', 'Int32', 2), ('history_rows', 'Int32', 2), ('contact_ids', 'Int32', 3), ('order_rank', 'Int32', 2), ('reserve', 'Int32', 1), ('cursor', 'Int32', 2), ('births', 'Int32', 2), ('support_bits', 'Uint32', 2), cutlass.Int32,)),
    (order, (('status', 'Int32', 2), ('integers', 'Int32', 2), ('control', 'Int32', 2), ('contact_ids', 'Int32', 3), ('order_rank', 'Int32', 2), ('keys', 'Int32', 3), ('order_work', 'Int32', 2), ('order_offsets', 'Int32', 2), ('contact_ends', 'Int32', 2), ('reserve', 'Int32', 1), ('contact_sources', 'Int32', 2), ('cursor', 'Int32', 2), ('contact_offsets', 'Int32', 2), ('births', 'Int32', 2), ('material_rows', 'Int32', 1), ('material_columns', 'Int32', 1), ('support_bits', 'Uint32', 2), ('degrees', 'Int32', 1),)),
    (prefix, (('rows', 'Int32', 1), ('degrees', 'Int32', 1), ('row_arena', 'Int8', 1), ('active', 'Int32', 1), ('bounds', 'Int32', 1), ('partition_prefix', 'Int32', 1), ('diagnostic', 'Int32', 2), ('status', 'Int32', 2), ('integers', 'Int32', 2), ('control', 'Int32', 2), cutlass.Int32,)),
    (columns, (('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('bits', 'Uint32', 2), ('diagnostic', 'Int32', 2), ('control', 'Int32', 2), ('integers', 'Int32', 2), ('pairs', 'Int32', 2), ('pair_rows', 'Int32', 1), cutlass.Int32, cutlass.Int32,)),
    (references, (('contact_ends', 'Int32', 2), ('metadata', 'Int32', 2), ('coefficients', 'Float32', 1), ('control', 'Int32', 2), ('numeric_counts', 'Int32', 2), ('contact_sources', 'Int32', 2), ('corner_masks', 'Int32', 2), ('reserve', 'Int32', 1), ('rows', 'Int32', 1), ('diagnostic', 'Int32', 2), ('integers', 'Int32', 2), ('cursor', 'Int32', 2), ('births', 'Int32', 2), ('contact_offsets', 'Int32', 2),)),
    (factors, (('factors_out', 'Float32', 2), ('forces', 'Float32', 2), ('elements', 'Uint32', 2), ('aligned', 'Float32', 3), ('prior0', 'Float32', 3), ('prior1', 'Float32', 3), ('integers', 'Int32', 2), ('scalars', 'Float32', 2), cutlass.Int32, cutlass.Boolean,)),
    (soft_bulk, (('integers', 'Int32', 2), ('scalars', 'Float32', 2), ('offsets', 'Int32', 1), ('incidence', 'Int32', 1), ('factors', 'Float32', 2), ('diagnostic', 'Int32', 2), ('bulk_diagonal', 'Float32', 2), cutlass.Int32,)),
    (material, (('diagnostic', 'Int32', 2), ('tiles', 'Int32', 2), ('factors_out', 'Float32', 2), ('contact_ends', 'Int32', 2), ('active', 'Int32', 1), ('coefficients', 'Float32', 1), ('inverse', 'Float32', 2), ('rhs', 'Float32', 1), ('forces', 'Float32', 2), ('contributions', 'Int32', 1), ('sources', 'Int32', 1), ('material_offsets', 'Int32', 1), ('incidence', 'Int32', 1), ('contact_offsets', 'Int32', 2), ('integers', 'Int32', 2), ('scalars', 'Float32', 2), ('positions', 'Float32', 3), ('plane_table', 'Float32', 3), ('plane_active', 'Int32', 3), ('plane_state', 'Float32', 4), ('plane_depth', 'Float32', 3), ('plane_tangent', 'Float32', 4), ('plane_compliance', 'Float32', 3), cutlass.Int32, cutlass.Float32,)),
    (contact, (('diagnostic', 'Int32', 2), ('active_rows', 'Int32', 1), ('inverse', 'Float32', 2), ('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('coefficients', 'Float32', 1), ('forces', 'Float32', 2), ('reserve', 'Int32', 1), ('rhs', 'Float32', 1), ('integers', 'Int32', 2), ('scalars', 'Float32', 2), ('positions', 'Float32', 3), ('numeric_counts', 'Int32', 2), ('history_data', 'Float32', 3), ('contact_inputs', 'Float32', 3), ('material_offsets', 'Int32', 1), ('incidence', 'Int32', 1), ('births', 'Int32', 2), ('body_basis', 'Float32', 4), ('body_points', 'Float32', 3), ('body_trial', 'Float32', 3), ('plane_table', 'Float32', 3), ('plane_active', 'Int32', 3), ('plane_state', 'Float32', 4), ('plane_depth', 'Float32', 3), ('plane_tangent', 'Float32', 4), ('plane_compliance', 'Float32', 3), cutlass.Boolean, cutlass.Float32,)),
    (body, (('diagnostic', 'Int32', 2), ('inverse', 'Float32', 2), ('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('coefficients', 'Float32', 1), ('contact_ends', 'Int32', 2), ('contact_sources', 'Int32', 2), ('rhs', 'Float32', 1), ('residual', 'Float32', 3), ('integers', 'Int32', 2), ('positions', 'Float32', 3), ('history_data', 'Float32', 3), ('history_ids', 'Int32', 3), ('history_weights', 'Float32', 3), ('contact_inputs', 'Float32', 3), ('contact_offsets', 'Int32', 2), ('body_mode', 'Int32', 1), ('body_ranges', 'Int32', 1), ('body_inverse', 'Float32', 4), ('mass_matrix', 'Float32', 3), ('body_partial', 'Float32', 3), ('body_basis', 'Float32', 4), ('body_points', 'Float32', 3), ('body_trial', 'Float32', 3), ('body_diagonal', 'Float32', 6), ('body_rhs', 'Float32', 3), ('joint_offsets', 'Int32', 1), ('joint_entries', 'Int32', 1), ('joint_ids', 'Int32', 2), ('joint_partial', 'Float32', 3), ('joint_cross', 'Float32', 4), cutlass.Boolean,)),
    (publish, (('inverse', 'Float32', 2), ('diagnostic', 'Int32', 2), ('residual', 'Float32', 3), ('rhs', 'Float32', 1), ('integers', 'Int32', 2), ('scalars', 'Float32', 2), ('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('coefficients', 'Float32', 1),)),
    (support_bits, (('bits', 'Uint32', 2), ('pairs', 'Int32', 2), ('pair_rows', 'Int32', 1), ('material_rows', 'Int32', 1), ('material_columns', 'Int32', 1), ('joint_offsets', 'Int32', 1), ('joint_entries', 'Int32', 1), ('joint_ids', 'Int32', 2),)),
    (support_degrees, (('bits', 'Uint32', 2), ('degrees', 'Int32', 1),)),
)


def aot_exports():
    return kernel_exports("assembly_bsr_runtime", *(function for function, _ in _AOT_ENTRIES))


def aot_arguments(function, choices):
    dtypes = {"Int8": cutlass.Int8, "Int32": cutlass.Int32, "Uint32": cutlass.Uint32, "Float32": cutlass.Float32}
    values = []
    for descriptor in dict(_AOT_ENTRIES)[function]:
        if isinstance(descriptor, tuple):
            name, dtype, rank = descriptor
            if (function in (reset, emit, order) and choices[0] and
                    name in ("pattern", "bits", "support_bits", "joint_offsets", "joint_entries", "joint_ids", "material_rows", "material_columns", "degrees")):
                values.append(None)
                continue
            if function in (contact, body):
                if choices[0] == 6 and name in ("body_basis", "body_points", "body_diagonal", "body_rhs"):
                    values.append(None)
                    continue
                if choices[0] == 12 and name in ("body_trial", "mass_matrix", "body_partial"):
                    values.append(None)
                    continue
            shape = tuple(cute.sym_int32() for _ in range(rank))
            strides = tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,)
            values.append(cute.runtime.make_fake_tensor(dtypes[dtype], shape, strides))
        else:
            values.append(descriptor(0))
    return (*choices, *values, make_fake_stream())
