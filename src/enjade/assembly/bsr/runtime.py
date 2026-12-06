"""BSR assembly ownership and one-time binding of precompiled device stages."""

from __future__ import annotations

from typing import Optional



from dataclasses import dataclass
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import variants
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
def membrane_factors(factors_out, forces, elements, aligned, prior0, prior1, integers, scalars, element, dt):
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
        factors_out[k, element] = geometry[k // 3, k % 3]
    for k in cutlass.range_constexpr(3):
        factors_out[24 + k, element] = geometry[2, k]
    for k in cutlass.range_constexpr(5):
        factors_out[27 + k, element] = correction[k]
    for k in cutlass.range_constexpr(3):
        factors_out[6 + k, element] = rest[k]
    factors_out[15, element] = rest[3]
    factors_out[16, element] = 0.0 if flags & 4 else coefficients[3]
    factors_out[17, element] = measure
    factors_out[18, element] = (2 * coefficients[2] / dt if flags & 2 != 0 else 0.0)
    factors_out[19, element] = cutlass.Float32(flags & 1 != 0)


@cute.jit
def bending_factors(factors_out, forces, elements, aligned, prior0, prior1, integers, scalars, element, dt, length_scale, tetrahedral=False):
    factors_out[31, element] = 1.0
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
        factors_out[31, element] = 1.0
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
        factors_out[k, element] = cutlass.Float32(0)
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
                    factors_out[k, element] = n1[k] * (-le * (1.0 / l1))
                    factors_out[3 + k, element] = n2[k] * (-le * (1.0 / l2))
                    factors_out[6 + k, element] = n1[k] * (db * (1.0 / l1)) + n2[k] * (
                        dc * (1.0 / l2)
                    )
                    factors_out[9 + k, element] = n1[k] * (-da * (1.0 / l1)) + n2[k] * (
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
                factors_out[12, element] = rest_length * (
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
def tetrahedron_factors(factors_out, forces, elements, aligned, prior0, prior1, integers, scalars, element, dt):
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
            factors_out[3 * column + axis, element] = deformation[axis, column]
            factors_out[9 + 3 * axis + column, element] = rest[axis, column]
            factors_out[18 + 3 * column + axis, element] = cofactor[axis, column]
    factors_out[27, element] = (volume * mu if active else 0.0)
    factors_out[28, element] = (volume * bulk if active else 0.0)
    factors_out[29, element] = (volume * damping / dt if active and damping > 0 else 0.0)
    factors_out[31, element] = 2.0


def rest_gradient(f, element, corner):
    first = cutlass.Float32(corner == 1) - cutlass.Float32(corner == 0)
    second = cutlass.Float32(corner == 2) - cutlass.Float32(corner == 0)
    return (
        f[6, element] * first + f[8, element] * second,
        f[7, element] * first + f[15, element] * second,
    )


@cute.jit
def factor_add(f, element, a, b, h, membranes, tetrahedral=False):
    if element < membranes:
        if f[19, element] != 0:
            m0, m1 = rest_gradient(f, element, a)
            n0, n1 = rest_gradient(f, element, b)
            dp = m0 * n0 + m1 * n1
            nc = m0 * (f[27, element] * n0 + f[28, element] * n1) + m1 * (
                f[28, element] * n0 + f[29, element] * n1
            )
            cc = f[31, element] * (m1 * n0 - m0 * n1)
            diagonal = f[30, element] * dp
            fa, fb, ga, gb = local_arrays(4)
            for i in cutlass.range_constexpr(3):
                ga[i] = m0 * f[9 + i, element] + m1 * f[12 + i, element]
                gb[i] = n0 * f[9 + i, element] + n1 * f[12 + i, element]
                fa[i] = m0 * f[i, element] + m1 * f[3 + i, element]
                fb[i] = n0 * f[i, element] + n1 * f[3 + i, element]
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    value = cutlass.Float32(f[16, element] * ga[i] * gb[j]
                        + diagonal * cutlass.Float32(i == j)
                        - f[24 + i, element] * f[24 + j, element] * nc,
                    )
                    value += cc * (
                        cutlass.Float32(j == (i + 2) % 3) * f[24 + (i + 1) % 3, element]
                        - cutlass.Float32(j == (i + 1) % 3) * f[24 + (i + 2) % 3, element]
                    )
                    value += f[18, element] * (
                        dp
                        * (
                            f[i, element] * f[j, element]
                            + f[3 + i, element] * f[3 + j, element]
                        )
                        + fb[i] * fa[j]
                    )
                    h[i, j] += value * f[17, element]
    elif f[31, element] == 3.0:
        for i in cutlass.range_constexpr(3):
            h[i,i] += f[a,element]*f[b,element]*f[4,element]
    elif (f[31, element] == 1.0 if tetrahedral else True):
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[i, j] += (
                    f[12, element] * f[a * 3 + i, element] * f[b * 3 + j, element]
                )
    else:
        left = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
        right = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
        left_cofactor = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
        right_cofactor = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
        tet_diagonal = cutlass.Float32(0.0)
        for column in cutlass.range_constexpr(3):
            left[column] = (-(
                    f[9 + column, element]
                    + f[12 + column, element]
                    + f[15 + column, element]
                ) if a == 0 else f[9 + 3 * max(0, a - 1) + column, element])
            right[column] = (-(
                    f[9 + column, element]
                    + f[12 + column, element]
                    + f[15 + column, element]
                ) if b == 0 else f[9 + 3 * max(0, b - 1) + column, element])
            tet_diagonal += left[column] * right[column]
        for axis in cutlass.range_constexpr(3):
            left_cofactor[axis] = 0.0
            right_cofactor[axis] = 0.0
            for column in cutlass.range_constexpr(3):
                cofactor_value = f[18 + 3 * column + axis, element]
                left_cofactor[axis] += cofactor_value * left[column]
                right_cofactor[axis] += cofactor_value * right[column]
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[i, j] += (
                    f[27, element] * tet_diagonal * cutlass.Float32(i == j)
                    + f[28, element] * left_cofactor[i] * right_cofactor[j]
                )
                if f[29, element] > 0:
                    for u in cutlass.range_constexpr(3):
                        for v in cutlass.range_constexpr(u, 3):
                            gl = (
                                f[3 * v + i, element] * left[u]
                                + f[3 * u + i, element] * left[v]
                            )
                            gr = (
                                f[3 * v + j, element] * right[u]
                                + f[3 * u + j, element] * right[v]
                            )
                            h[i, j] += (
                                f[29, element] * (1.0 if u == v else 2.0) * gl * gr
                            )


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
    live: cute.Tensor
    columns: cute.Tensor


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
def order_sources(births, order_work, order_rank, keys, begin, end, thread, numeric=False):
    width = cutlass.Int32(1)
    parity = cutlass.Int32(0)
    while width < end - begin:
        for at in range(begin + thread, end, cute.arch.block_dim()[0]):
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
                before = (
                    cutlass.Int32(order_rank[0, other]) < cutlass.Int32(order_rank[0, value])
                    if numeric
                    else source_less(other, value, keys)
                )
                if before:
                    low = middle + 1
                else:
                    high = middle
            destination = begin + base + (relative - base) % width + low - start
            if parity == 0:
                order_work[0, destination] = value
            else:
                births[0, destination] = value
        cute.arch.sync_threads()
        width *= 2
        parity = 1 - parity
    if parity != 0:
        for at in range(begin + thread, end, cute.arch.block_dim()[0]):
            births[0, at] = cutlass.Int32(order_work[0, at])
    cute.arch.sync_threads()


@cute.jit
def balance_partitions(partition_prefix, bounds, degrees, integers, body_parts, thread):
    soft, nodes, body_parts = cutlass.Int32(integers[0, Field.soft_vertex_count]), (cutlass.Int32(0) if False else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), body_parts
    units = cute.size(partition_prefix, mode=[0]) - 1
    blocks = cute.size(bounds, mode=[0]) - 1
    scan = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((8,), order=(0,)))
    candidate = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32), cute.make_layout(cute.size(bounds, mode=[0])))
    offsets = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32)
    carry = cutlass.Int32(0)
    for start in range(0, units,  256):
        unit = start + thread
        weight = cutlass.Int32(0)
        if unit < units:
            row = min(unit, soft) + body_parts * max(unit - soft, 0)
            weight = 1 + cutlass.Int32(degrees[row])
            if unit >= soft:
                for part in cutlass.range_constexpr(1, body_parts):
                    weight += 1 + cutlass.Int32(degrees[row + part])
        block_scan(weight, scan, offsets, thread, 256)
        if unit < units:
            partition_prefix[unit] = carry + offsets[0]
        carry += offsets[1]
    if thread == 0:
        partition_prefix[units] = carry
    cute.arch.sync_threads()
    old_max = cutlass.Int32(0)
    for part in range(thread, blocks,  256):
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
        for warp in cutlass.range_constexpr(8):
            old_max = max(old_max, scan[warp])
        scan[0] = old_max
    cute.arch.sync_threads()
    # No partition can beat the mean. Avoid boundary searches when even this
    # lower bound cannot cover the required improvement.
    if thread == 0 and cutlass.Int64(scan[0]) * 7 * blocks >= cutlass.Int64(carry) * 8:
        candidate[0] = 0
        candidate[blocks] = units
        previous = cutlass.Int32(0)
        new_max = cutlass.Int32(0)
        for part in range(1, blocks + 1):
            boundary = cutlass.Int32(units)
            if part < blocks:
                target = cutlass.Int32(cutlass.Int64(carry) * part // blocks)
                low = cutlass.Int32(previous)
                high = cutlass.Int32(units)
                while low < high:
                    middle = (low + high) // 2
                    if cutlass.Int32(partition_prefix[middle]) < target:
                        low = middle + 1
                    else:
                        high = middle
                        # Keep complete body preconditioners within each resident block.
                first = min(previous, soft) + body_parts * max(
                    previous - soft, 0
                )
                lower = max(0, nodes - 96 * (blocks - part))
                upper = min(nodes, first + 96)
                lower_unit = min(lower, soft) + cute.ceil_div(
                    max(lower - soft, 0), body_parts
                )
                upper_unit = (
                    min(upper, soft) + max(upper - soft, 0) // body_parts
                )
                boundary = max(
                    max(previous, lower_unit), min(low, upper_unit)
                )
                candidate[part] = boundary
            new_max = max(
                new_max, cutlass.Int32(partition_prefix[boundary]) - cutlass.Int32(partition_prefix[previous])
            )
            previous = boundary
        if cutlass.Int64(new_max) * 8 <= cutlass.Int64(old_max) * 7:
            for part in range(1, blocks):
                unit = candidate[part]
                bounds[part] = 3 * (
                    min(unit, soft) + body_parts * max(unit - soft, 0)
                )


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
def plane_diagonal(integers, scalars, positions, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, vertex, axis, diagonal, force, initial_dt: cutlass.Float32):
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
def finish_vertex(integers, scalars, positions, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, material_offsets, incidence, forces, rhs, inverse, vertex, h, initial_dt: cutlass.Float32):
    plane_force = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    for axis in cutlass.range_constexpr(3):
        force = cutlass.Float32(0)
        for at in range(
            cutlass.Int32(material_offsets[vertex]), cutlass.Int32(material_offsets[vertex + 1])
        ):
            code = cutlass.Int32(incidence[at])
            force += cutlass.Float32(forces[(code % 4) * 3 + axis, code // 4])
        plane_diagonal(integers, scalars, positions, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, vertex, axis, h, plane_force, initial_dt)
        force += plane_force[0]
        rhs[vertex * 3 + axis] = force
    for axis in cutlass.range_constexpr(3):
        for j in range(6, cute.size(inverse, mode=[1])):
            inverse[vertex * 3 + axis, j] = 0.0
        for j in cutlass.range_constexpr(3):
            inverse[vertex * 3 + axis, j + 3] = h[axis, j]
        inverse_row(h, inverse, vertex, axis)

@cute.jit
def contact_blocks(inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, reserve: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, numeric_counts: cute.Tensor, history_data: cute.Tensor, contact_inputs: cute.Tensor, births: cute.Tensor, body_basis: cute.Tensor, body_points: cute.Tensor, body_trial: cute.Tensor, tile, row, thread, h, force, analytic, body_dofs=6):
    degree = cutlass.Int32(rows[4 * row + 1]) - cutlass.Int32(rows[4 * row])
    begin = cutlass.Int32(reserve[3 * cute.size(positions, mode=[1]) + row])
    end = begin + cutlass.Int32(numeric_counts[0, row + 1])
    result = ContactLeverData.local()
    packet = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
    for base in range(0, degree + 1,  32):
        k = base + thread
        column = (cutlass.Int32(metadata[cutlass.Int32(rows[4 * row]) + k, 0]) if k < degree else row)
        owns = k <= degree and column >= row
        for a in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[a, j] = cutlass.Float32(0)
                if owns:
                    if k < degree:
                        reference = cutlass.Int32(metadata[cutlass.Int32(rows[4 * row]) + k, 1])
                        if (reference & 2) == 0 and column < cutlass.Int32(integers[0, Field.soft_vertex_count]):
                            h[a, j] = packed_read(coefficients, reference, a, j)
                    else:
                        h[a, j] = cutlass.Float32(inverse[row * 3 + a, 3 + j])
        tile.columns[thread] = (column if k < degree else 0x7FFFFFFF)
        for start in range(begin, end,  32):
            tile.masks[thread, 0] = cutlass.Uint32(0)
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
            cute.arch.sync_threads()
            # Keep history/support intact; only route nonzero soft contributions.
            contributing = start + thread < end
            mask = cute.arch.vote_ballot_sync(contributing)
            if thread % 32 == 0:
                tile.live[thread // 32] = mask
            if contributing:
                for corner in cutlass.range_constexpr(4):
                    vertex = cutlass.Int32(tile.ids[corner, thread])
                    if vertex >= 0:
                        body = (-1 if vertex < cutlass.Int32(integers[0, Field.soft_vertex_count]) else cutlass.Int32(integers[
                                0,
                                cutlass.Int32(integers[0, Field.vertex_body])
                                + vertex,
                            ]))
                        for part in range(
                            (1 if body < 0 else body_dofs // 3)
                        ):
                            target = (vertex if body < 0 else cutlass.Int32(integers[0, Field.soft_vertex_count]) + (body_dofs // 3) * body + part)
                            if target > row:
                                low = cutlass.Int32(0)
                                high = cutlass.Int32(max(0, min(32, degree - base))
                                )
                                while low < high:
                                    middle = (low + high) // 2
                                    if tile.columns[middle] < target:
                                        low = middle + 1
                                    else:
                                        high = middle
                                if low < max(0, min(32, degree - base)):
                                    if tile.columns[low] == target:
                                        cute.arch.atomic_or(tile.masks.iterator + (low) * cutlass.Int32(cute.get(tile.masks.stride, mode=[0])) + (thread // 32) * 1,
                                            cutlass.Uint32(1) << (thread % 32),
                                        )
            cute.arch.sync_threads()
            if base == 0 and thread < 3:
                for j in range(min(32, end - start)):
                    force[0] += tile.wa[j] * tile.response[thread, j]
            if owns:
                for word in cutlass.range_constexpr(1):
                    bits = cutlass.Uint32((tile.masks[thread, word] if k < degree else tile.live[word]),
                    )
                    while bits != 0:
                        local = 32 * word + cute.arch.clz(cute.arch.brev(bits))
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
            cute.arch.sync_threads()
        if owns:
            for a in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    if k < degree:
                        reference = cutlass.Int32(metadata[cutlass.Int32(rows[4 * row]) + k, 1])
                        if (reference & 2) == 0 or a <= j:
                            offset = (sym_index(a, j, 3) if (reference & 2) != 0 else a * 3 + j)
                            coefficients[(reference >> 2) + offset] = h[a, j]
                    else:
                        inverse[row * 3 + a, 3 + j] = h[a, j]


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





@cute.kernel
def _contact(diagnostic: cute.Tensor, active_rows: cute.Tensor, inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, forces: cute.Tensor, reserve: cute.Tensor, rhs: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, numeric_counts: cute.Tensor, history_data: cute.Tensor, contact_inputs: cute.Tensor, material_offsets: cute.Tensor, incidence: cute.Tensor, births: cute.Tensor, body_basis: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_tangent: Optional[cute.Tensor], plane_compliance: Optional[cute.Tensor], body_dofs: cutlass.Constexpr, analytic: cutlass.Boolean, initial_dt: cutlass.Float32):
    task = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    tile = ContactTileData(
        ids=SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((4, 32), order=(1, 0))),
        weights=SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 32), order=(1, 0))),
        response=SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 32), order=(1, 0))),
        stiffness=SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((6, 32), order=(1, 0))),
        wa=SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((32,), order=(0,))),
        slots=SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((32,), order=(0,))),
        masks=SmemAllocator().allocate_tensor(cutlass.Uint32, cute.make_ordered_layout((32, 1), order=(1, 0))),
        live=SmemAllocator().allocate_tensor(cutlass.Uint32, cute.make_ordered_layout((1,), order=(0,))),
        columns=SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((32,), order=(0,))),
    )
    diagonal = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 3), order=(1, 0)))
    h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    force = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    row_diagonal = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
    plane_force = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
    if diagnostic[0, 0] == 0 and task < cutlass.Int32(active_rows[0]):
        vertex = cutlass.Int32(active_rows[task + 1])
        force[0] = cutlass.Float32(0)
        if cutlass.Int32(numeric_counts[0, vertex + 1]) != 0:
            contact_blocks(inverse, rows, metadata, coefficients, reserve, integers, positions, numeric_counts, history_data, contact_inputs, births, body_basis, body_points, body_trial,
                tile,
                vertex,
                thread,
                h,
                force,
                analytic,
                body_dofs,
            )
        cute.arch.sync_threads()
        if thread < 3:
            r = cutlass.Float32(0)
            for at in range(
                cutlass.Int32(material_offsets[vertex]), cutlass.Int32(material_offsets[vertex + 1])
            ):
                code = cutlass.Int32(incidence[at])
                r += cutlass.Float32(forces[code % 4 * 3 + thread, code // 4])
            r += force[0]
            for j in cutlass.range_constexpr(3):
                row_diagonal[j] = cutlass.Float32(inverse[vertex * 3 + thread, 3 + j])
            plane_diagonal(integers, scalars, positions, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, vertex, thread, row_diagonal, plane_force, initial_dt)
            r += plane_force[0]
            rhs[vertex * 3 + thread] = r
            for j in range(6, cute.size(inverse, mode=[1])):
                inverse[vertex * 3 + thread, j] = 0.0
            for j in cutlass.range_constexpr(3):
                diagonal[thread, j] = row_diagonal[j]
                inverse[vertex * 3 + thread, 3 + j] = row_diagonal[j]
        cute.arch.sync_threads()
        if thread < 3:
            inverse_row(diagonal, inverse, vertex, thread)


@variants((6,), (12,))
@cute.jit
def contact(body_dofs: cutlass.Constexpr, diagnostic: cute.Tensor, active_rows: cute.Tensor, inverse: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, forces: cute.Tensor, reserve: cute.Tensor, rhs: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, numeric_counts: cute.Tensor, history_data: cute.Tensor, contact_inputs: cute.Tensor, material_offsets: cute.Tensor, incidence: cute.Tensor, births: cute.Tensor, body_basis: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_tangent: Optional[cute.Tensor], plane_compliance: Optional[cute.Tensor], analytic: cutlass.Boolean, initial_dt: cutlass.Float32, stream: cuda.CUstream):
    count = cute.size(active_rows, mode=[0]) - 1
    if count > 0:
        _contact(diagnostic, active_rows, inverse, rows, metadata, coefficients, forces, reserve, rhs, integers, scalars, positions, numeric_counts, history_data, contact_inputs, material_offsets, incidence, births, body_basis, body_points, body_trial, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, body_dofs, analytic, initial_dt).launch(grid=(count, 1, 1), block=(32, 1, 1), smem=3072, stream=stream)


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
        if cutlass.Int32(body_mode[body]) == 0:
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


@cute.kernel
def _publish(inverse: cute.Tensor, diagnostic: cute.Tensor, residual: cute.Tensor, rhs: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    row = _block * 128 + cute.arch.thread_idx()[0]
    if diagnostic[0, 0] == 0 and row < 3 * cute.size(residual, mode=[0]):
        fixed = cutlass.Boolean(False)
        if row < 3 * cutlass.Int32(integers[0, Field.soft_vertex_count]):
            fixed = (
                cutlass.Int32(integers[0, cutlass.Int32(integers[0, Field.particle_flags]) + row // 3]) & 1 == 0
                or cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.particle_mass]) + row // 3]) <= 0
            )
        if fixed:
            # Both orientations share one packed block. If both ends are
            # prescribed, only the lower-index vertex clears the storage.
            vertex = row // 3
            if row % 3 == 0:
                for at in range(cutlass.Int32(rows[4 * vertex]), cutlass.Int32(rows[4 * vertex + 1])):
                    col = cutlass.Int32(metadata[at, 0])
                    clear = col >= vertex
                    if col < vertex:
                        clear = (
                            cutlass.Int32(integers[0, cutlass.Int32(integers[0, Field.particle_flags]) + col]) & 1 != 0
                            and cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.particle_mass]) + col]) > 0
                        )
                    if clear:
                        ref = cutlass.Int32(metadata[at, 1])
                        for k in range((6 if ref & 2 != 0 else 9)):
                            coefficients[(ref >> 2) + k] = cutlass.Float32(0)
            rhs[row] = cutlass.Float32(0)
            for j in range(cute.size(inverse, mode=[1])):
                inverse[row, j] = cutlass.Float32(0)
        valid = cutlass.Boolean(cute.math.isfinite(cutlass.Float32(rhs[row])))
        for j in range(cute.size(inverse, mode=[1])):
            valid = valid and cute.math.isfinite(cutlass.Float32(inverse[row, j]))
        if (
            row < 3 * cutlass.Int32(integers[0, Field.soft_vertex_count])
            and (not fixed)
            and (cutlass.Float32(inverse[row, row % 3]) <= 0)
        ):
            valid = False
        if not valid:
            cute.arch.atomic_add(diagnostic.iterator + (0) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(1))
        residual[row // 3, row % 3, 0] = cutlass.Float32(rhs[row])





@variants(())
@cute.jit
def publish(inverse: cute.Tensor, diagnostic: cute.Tensor, residual: cute.Tensor, rhs: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, stream: cuda.CUstream):
    count = 3 * cute.size(residual, mode=[0])
    if count > 0:
        _publish(inverse, diagnostic, residual, rhs, integers, scalars, rows, metadata, coefficients).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _material(diagnostic: cute.Tensor, destinations: cute.Tensor, factors_out: cute.Tensor, contact_ends: cute.Tensor, active: cute.Tensor, coefficients: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, forces: cute.Tensor, contributions: cute.Tensor, sources: cute.Tensor, material_offsets: cute.Tensor, incidence: cute.Tensor, contact_offsets: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_tangent: Optional[cute.Tensor], plane_compliance: Optional[cute.Tensor], tri_count: cutlass.Int32, tetrahedral: cutlass.Constexpr, initial_dt: cutlass.Float32):
    _block = cute.arch.block_idx()[0]
    task = _block * 128 + cute.arch.thread_idx()[0]
    if diagnostic[0, 0] == 0 and task < cute.size(destinations, mode=[1]):
        task = cutlass.Int32(destinations[3, task])
        h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[i, j] = cutlass.Float32(0)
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
        destination = cutlass.Int32(destinations[0, task])
        direct = cutlass.Boolean(False)
        if destination < 0:
            vertex = (-destination - 1) // 3
            if (
                cutlass.Int32(contact_offsets[0, vertex])
                == cutlass.Int32(contact_ends[0, vertex])
            ):
                finish_vertex(integers, scalars, positions, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, material_offsets, incidence, forces, rhs, inverse, vertex, h, initial_dt)
                direct = True
            else:
                at = cute.arch.atomic_add(active.iterator, cutlass.Int32(1))
                active[1 + at] = vertex
        if not direct:
            for i in cutlass.range_constexpr(3):
                at = cutlass.Int32(destinations[i, task])
                for j in cutlass.range_constexpr(3):
                    if at >= 0:
                        coefficients[at + j] = h[i, j]
                    else:
                        inverse[-at - 1, 3 + j] = h[i, j]



@variants((False,), (True,))
@cute.jit
def material(tetrahedral: cutlass.Constexpr, diagnostic: cute.Tensor, destinations: cute.Tensor, factors_out: cute.Tensor, contact_ends: cute.Tensor, active: cute.Tensor, coefficients: cute.Tensor, inverse: cute.Tensor, rhs: cute.Tensor, forces: cute.Tensor, contributions: cute.Tensor, sources: cute.Tensor, material_offsets: cute.Tensor, incidence: cute.Tensor, contact_offsets: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_tangent: Optional[cute.Tensor], plane_compliance: Optional[cute.Tensor], tri_count: cutlass.Int32, initial_dt: cutlass.Float32, stream: cuda.CUstream):
    count = cute.size(destinations, mode=[1])
    if count > 0:
        _material(diagnostic, destinations, factors_out, contact_ends, active, coefficients, inverse, rhs, forces, contributions, sources, material_offsets, incidence, contact_offsets, integers, scalars, positions, plane_table, plane_active, plane_state, plane_depth, plane_tangent, plane_compliance, tri_count, tetrahedral, initial_dt).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _soft_bulk(integers: cute.Tensor, scalars: cute.Tensor, offsets: cute.Tensor, incidence: cute.Tensor, factors: cute.Tensor, diagnostic: cute.Tensor, bulk_diagonal: cute.Tensor, tri_count: cutlass.Int32, tetrahedral: cutlass.Constexpr):
    block = cute.arch.block_idx()[0]
    vertex = block * 128 + cute.arch.thread_idx()[0]
    if vertex < cute.size(offsets, mode=[0]) - 1 and diagnostic[0, 0] == 0:
        mass = cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.particle_mass]) + vertex])
        movable = (
            cutlass.Int32(integers[0, cutlass.Int32(integers[0, Field.particle_flags]) + vertex]) & 1
        ) != 0 and mass > 0
        h = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[i, j] = 0.0
        if movable:
            for at in range(cutlass.Int32(offsets[vertex]), cutlass.Int32(offsets[vertex + 1])):
                code = cutlass.Int32(incidence[at])
                factor_add(
                    factors, code // 4, code % 4, code % 4, h,
                    tri_count, tetrahedral,
                )
        dt = cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.dt])])
        for axis in cutlass.range_constexpr(3):
            value = cutlass.Float32(0.0)
            if movable:
                value = h[axis, axis] + mass / (dt * dt)
                if value <= 0 or not cute.math.isfinite(value):
                    cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))
            bulk_diagonal[0, 3 * vertex + axis] = value



@variants((False,), (True,))
@cute.jit
def soft_bulk(tetrahedral: cutlass.Constexpr, integers: cute.Tensor, scalars: cute.Tensor, offsets: cute.Tensor, incidence: cute.Tensor, factors: cute.Tensor, diagnostic: cute.Tensor, bulk_diagonal: cute.Tensor, tri_count: cutlass.Int32, stream: cuda.CUstream):
    count = cute.size(offsets, mode=[0]) - 1
    if count > 0:
        _soft_bulk(integers, scalars, offsets, incidence, factors, diagnostic, bulk_diagonal, tri_count, tetrahedral).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _factors(factors_out: cute.Tensor, forces: cute.Tensor, elements: cute.Tensor, aligned: cute.Tensor, prior0: cute.Tensor, prior1: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, tri_count: cutlass.Int32, tetrahedral: cutlass.Boolean):
    _block = cute.arch.block_idx()[0]
    element = _block * 128 + cute.arch.thread_idx()[0]
    element_factors(factors_out, forces, elements, aligned, prior0, prior1, integers, scalars, tri_count, tetrahedral, element)


@cute.jit
def element_factors(factors_out: cute.Tensor, forces: cute.Tensor, elements: cute.Tensor, aligned: cute.Tensor, prior0: cute.Tensor, prior1: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, tri_count: cutlass.Int32, tetrahedral: cutlass.Boolean, element: cutlass.Int32):
    if element < cute.size(elements, mode=[0]):
        dt = cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.dt])])
        if element < tri_count:
            membrane_factors(factors_out, forces, elements, aligned, prior0, prior1, integers, scalars, element, dt)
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
                    factors_out[c, element] = weight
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
                        forces[3*c+k, element] = cutlass.Float32(factors_out[c, element])*force
                factors_out[4, element] = stiffness + damping
                factors_out[31, element] = 3.0
            else:
                bending_factors(
                    factors_out, forces, elements, aligned, prior0, prior1, integers, scalars,
                    element,
                    dt,
                    cutlass.Float32(scalars[0, cutlass.Int32(integers[0, Field.length_scale])]),
                    tetrahedral,
                )
        else:
            tetrahedron_factors(factors_out, forces, elements, aligned, prior0, prior1, integers, scalars, element, dt)



@variants(())
@cute.jit
def factors(factors_out: cute.Tensor, forces: cute.Tensor, elements: cute.Tensor, aligned: cute.Tensor, prior0: cute.Tensor, prior1: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, tri_count: cutlass.Int32, tetrahedral: cutlass.Boolean, stream: cuda.CUstream):
    count = cute.size(elements, mode=[0])
    if count > 0:
        _factors(factors_out, forces, elements, aligned, prior0, prior1, integers, scalars, tri_count, tetrahedral).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _order(status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, contact_ids: cute.Tensor, order_rank: cute.Tensor, keys: cute.Tensor, order_work: cute.Tensor, order_offsets: cute.Tensor, contact_ends: cute.Tensor, reserve: cute.Tensor, contact_sources: cute.Tensor, cursor: cute.Tensor, contact_offsets: cute.Tensor, births: cute.Tensor, material_rows: Optional[cute.Tensor], material_columns: Optional[cute.Tensor], support_bits: Optional[cute.Tensor], degrees: Optional[cute.Tensor], indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    # The native allocator uses the same shared base: reserve scratch + kept (20 B).
    bits = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Uint32) + 8, cute.make_layout(max(1, cute.ceil_div((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), 32))))
    scratch = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)))
    kept = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    scan = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32)
    if (
        cutlass.Int32(control[0, 3]) != 0
        or cutlass.Int32(control[0, 0]) == 1
    ) and cutlass.Int32(status[0, 2]) == 0:
        row = block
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
            if thread == 0:
                kept[0] = 0
            cute.arch.sync_threads()
            for base in range(old_begin, old_end,  128):
                code = (cutlass.Int32(contact_sources[0, base + thread]) if base + thread < old_end else -1)
                block_scan(cutlass.Int32(code >= 0), scratch, scan, thread, 128)
                if code >= 0:
                    order_work[
                        0, 4 * cute.size(contact_ids, mode=[2]) + temporary + kept[0] + scan[0]
                    ] = code
                cute.arch.sync_threads()
                if thread == 0:
                    kept[0] += scan[1]
                cute.arch.sync_threads()
            if birth_count > 0:
                order_sources(births, order_work, order_rank, keys, temporary, temporary + birth_count, thread)
            for j in range(thread, kept[0] + birth_count,  128):
                old = j < kept[0]
                own = (j if old else j - kept[0])
                code = (order_work[
                        0, 4 * cute.size(contact_ids, mode=[2]) + temporary + own
                    ] if old else cutlass.Int32(births[0, temporary + own]))
                low = cutlass.Int32(0)
                high = cutlass.Int32((birth_count if old else kept[0])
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
                for word in range(thread, cute.ceil_div((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), 32),  128):
                    bits[word] = cutlass.Uint32(0)
                cute.arch.sync_threads()
                for j in range(
                    cutlass.Int32(material_rows[row]) + thread,
                    cutlass.Int32(material_rows[row + 1]),
                     128,
                ):
                    column = cutlass.Int32(material_columns[j])
                    if column != row:
                        cute.arch.atomic_or(bits.iterator + (column // 32) * 1, cutlass.Uint32(1) << column % 32)
                for at in range(
                    cutlass.Int32(contact_offsets[0, row]) + thread,
                    cutlass.Int32(contact_ends[0, row]),
                     128,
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
                cute.arch.sync_threads()
                for word in range(thread, cute.ceil_div((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), 32),  128):
                    support_bits[row, word] = bits[word]
            if not indices_only and (
                rebuild or (row >= cutlass.Int32(integers[0, Field.soft_vertex_count]) and row < (cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])))
            ):
                count = cutlass.Int32(0)
                for word in range(thread, cute.ceil_div((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), 32),  128):
                    count += cutlass.Int32(cute.arch.popc(cutlass.Uint32(support_bits[row, word])))
                for level in cutlass.range_constexpr(5):
                    count += cute.arch.shuffle_sync_down(count, 16 >> level)
                if thread % 32 == 0:
                    scratch[thread // 32] = count
                cute.arch.sync_threads()
                if thread == 0:
                    degrees[row] = ~(
                        scratch[0] + scratch[1] + scratch[2] + scratch[3]
                    )



@variants((False, 2), (False, 4), (True, 2))
@cute.jit
def order(indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr, status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, contact_ids: cute.Tensor, order_rank: cute.Tensor, keys: cute.Tensor, order_work: cute.Tensor, order_offsets: cute.Tensor, contact_ends: cute.Tensor, reserve: cute.Tensor, contact_sources: cute.Tensor, cursor: cute.Tensor, contact_offsets: cute.Tensor, births: cute.Tensor, material_rows: Optional[cute.Tensor], material_columns: Optional[cute.Tensor], support_bits: Optional[cute.Tensor], degrees: Optional[cute.Tensor], stream: cuda.CUstream):
    nodes = 0
    if cutlass.const_expr(not indices_only):
        assert support_bits is not None
        nodes = cute.size(support_bits, mode=[0])
    count = max(cute.size(cursor, mode=[1]), nodes)
    shared = cute.ceil_div(max(1, cute.ceil_div(nodes, 32)) * 4, 16) * 16 + 32
    if count > 0:
        _order(status, integers, control, contact_ids, order_rank, keys, order_work, order_offsets, contact_ends, reserve, contact_sources, cursor, contact_offsets, births, material_rows, material_columns, support_bits, degrees, indices_only, body_parts).launch(grid=(count, 1, 1), block=(128, 1, 1), smem=shared, stream=stream)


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
                    targets = cute.make_rmem_tensor(cute.make_ordered_layout((4 * body_parts,), order=(0,)), cutlass.Int32)
                    count = cutlass.Int32(0)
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
                                for part in range(
                                    (1 if body < 0 else body_parts)
                                ):
                                    targets[count] = (vertex if body < 0 else cutlass.Int32(integers[0, Field.soft_vertex_count])
                                        + body_parts * body
                                        + part)
                                    count += 1
                    if cutlass.const_expr(not indices_only):
                        assert support_bits is not None
                        for a in range(count):
                            node = targets[a]
                            duplicate = cutlass.Boolean(False)
                            for k in range(a):
                                duplicate = duplicate or targets[k] == node
                            if node >= cutlass.Int32(integers[0, Field.soft_vertex_count]) and (not duplicate):
                                for b in range(count):
                                    column = targets[b]
                                    word = column // 32
                                    if column != node:
                                        prior = cutlass.Boolean(False)
                                        for k in range(b):
                                            prior = prior or (
                                                targets[k] // 32 == word
                                                and targets[k] != node
                                            )
                                        if not prior:
                                            bits = cutlass.Uint32(0)
                                            for k in range(b, count):
                                                if (
                                                    targets[k] // 32 == word
                                                    and targets[k] != node
                                                ):
                                                    bits |= (
                                                        cutlass.Uint32(1)
                                                        << targets[k] % 32
                                                    )
                                            cute.arch.atomic_or(support_bits.iterator + (node) * cutlass.Int32(cute.get(support_bits.stride, mode=[0])) + (word) * 1, bits)



@variants((False, 2), (False, 4), (True, 2))
@cute.jit
def emit(indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr, status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, history_rows: cute.Tensor, contact_ids: cute.Tensor, order_rank: cute.Tensor, reserve: cute.Tensor, cursor: cute.Tensor, births: cute.Tensor, support_bits: Optional[cute.Tensor], jobs: cutlass.Int32, stream: cuda.CUstream):
    _emit(status, integers, control, history_rows, contact_ids, order_rank, reserve, cursor, births, support_bits, indices_only, body_parts).launch(grid=(jobs, 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _columns(rows: cute.Tensor, metadata: cute.Tensor, reserve: cute.Tensor, bits: cute.Tensor, diagnostic: cute.Tensor, control: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, numeric_slots: cute.Tensor, numeric_counts: cute.Tensor, integers: cute.Tensor, births: cute.Tensor, cursor: cute.Tensor, body_parts: cutlass.Int32, tasks: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    scan = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)))
    carry = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    offsets = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32)
    row = block
    soft = cutlass.Int32(integers[0, Field.soft_vertex_count])
    nodes = soft + body_parts * cutlass.Int32(integers[0, Field.body_count])
    words = cute.ceil_div(nodes, 32)
    if diagnostic[0, 0] == 0:
        for at in range(
            block * 128 + thread,
            cutlass.Int32(numeric_slots[0, cute.size(ids, mode=[2])]),
             nodes * 128,
        ):
            slot = cutlass.Int32(numeric_slots[0, at])
            for corner in cutlass.range_constexpr(4):
                vertex = cutlass.Int32(ids[0, corner, slot])
                if (
                    vertex >= 0
                    and vertex < soft
                    and (cutlass.Float32(weights[0, corner, slot]) != 0)
                ):
                    offset = cute.arch.atomic_add(numeric_counts.iterator + (0) * cutlass.Int32(cute.get(numeric_counts.stride, mode=[0])) + (vertex + 1) * 1,
                        1
                    )
                    births[
                        0, cutlass.Int32(reserve[3 * cute.size(cursor, mode=[1]) + vertex]) + offset
                    ] = 4 * slot + corner
    if (
        diagnostic[0, 0] == 0
        and (
            cutlass.Int32(control[0, 3]) != 0
            or cutlass.Int32(control[0, 0]) <= 1
        )
        and (cutlass.Int32(rows[4 * row + 3]) & 1 != 0)
    ):
        if thread == 0:
            carry[0] = cutlass.Int32(rows[4 * row])
        cute.arch.sync_threads()
        rigid = nodes - soft
        full_floats = 9 * (tasks + nodes * rigid) + 1 & ~1
        for base in range(0, words,  128):
            initial_word, initial_at = bit_positions(
                bits,
                row,
                base + thread,
                words,
                scan,
                offsets,
                carry,
                thread,
            )
            word = cutlass.Uint32(initial_word)
            at = cutlass.Int32(initial_at)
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
            cute.arch.sync_threads()
            if thread == 0:
                carry[0] += offsets[1]
            cute.arch.sync_threads()



@variants(())
@cute.jit
def columns(rows: cute.Tensor, metadata: cute.Tensor, reserve: cute.Tensor, bits: cute.Tensor, diagnostic: cute.Tensor, control: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, numeric_slots: cute.Tensor, numeric_counts: cute.Tensor, integers: cute.Tensor, births: cute.Tensor, cursor: cute.Tensor, body_parts: cutlass.Int32, tasks: cutlass.Int32, stream: cuda.CUstream):
    nodes = cute.size(bits, mode=[0])
    if nodes > 0:
        _columns(rows, metadata, reserve, bits, diagnostic, control, ids, weights, numeric_slots, numeric_counts, integers, births, cursor, body_parts, tasks).launch(grid=(nodes, 1, 1), block=(128, 1, 1), smem=32, stream=stream)


@cute.kernel
def _prefix(rows: cute.Tensor, degrees: cute.Tensor, row_arena: cute.Tensor, active: cute.Tensor, bounds: cute.Tensor, partition_prefix: cute.Tensor, diagnostic: cute.Tensor, status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, body_parts: cutlass.Constexpr, row_pool: cutlass.Int32):
    thread = cute.arch.thread_idx()[0]
    if thread == 0:
        active[0] = 0
    allocated = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
    if cutlass.Int32(status[0, 2]) != 0:
        if thread == 0:
            cute.arch.atomic_add(diagnostic.iterator + (0) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(1))
    elif (
        cutlass.Int32(control[0, 3]) != 0
        or cutlass.Int32(control[0, 0]) <= 1
    ):
        grow = cutlass.Boolean(False)
        changed = cutlass.Boolean(False)
        for row in range(thread, (cutlass.Int32(0) if False else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])),  256):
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
        if growing != 0 and thread < 32:
            for first in range(0, (cutlass.Int32(0) if False else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])),  32):
                row = first + thread
                count = (cutlass.Int32(degrees[row]) if row < (cutlass.Int32(0) if False else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])) else 0)
                capacity = (cutlass.Int32(rows[4 * row + 2]) if row < (cutlass.Int32(0) if False else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])) else 0)
                pending = cutlass.Uint32(cutlass.Uint32(
                        cute.arch.vote_ballot_sync(
                            cutlass.Boolean(row < (cutlass.Int32(0) if False else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])) and count > capacity)
                        )
                    ),
                )
                while pending != 0:
                    lane = cute.arch.clz(cute.arch.brev(pending))
                    pending &= pending - cutlass.Uint32(1)
                    target, size, old = (
                        cute.arch.shuffle_sync(row, lane),
                        cute.arch.shuffle_sync(count, lane),
                        cute.arch.shuffle_sync(capacity, lane),
                    )
                    if thread == 0:
                        unit = min(8, row_pool)
                        if old != 0:
                            arena_release(
                                row_arena,
                                row_pool,
                                unit,
                                cutlass.Int32(rows[4 * target]),
                                old,
                            )
                        allocated[0] = 0
                        if size != 0:
                            arena_take(
                                row_arena,
                                row_pool,
                                unit,
                                size,
                                allocated,
                            )
                        if allocated[0] < 0:
                            cute.arch.atomic_add(diagnostic.iterator + (0) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(1))
                        else:
                            rows[4 * target] = allocated[0]
                            rows[4 * target + 2] = (unit << size_order(cute.ceil_div(size, unit)) if size != 0 else 0)
                cute.arch.sync_warp()
                if row < (cutlass.Int32(0) if False else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])):
                    rows[4 * row + 1] = cutlass.Int32(rows[4 * row]) + count
        if cute.size(bounds, mode=[0]) > 2 and changing != 0:
            balance_partitions(partition_prefix, bounds, degrees, integers, body_parts, thread)



@variants((2,), (4,))
@cute.jit
def prefix(body_parts: cutlass.Constexpr, rows: cute.Tensor, degrees: cute.Tensor, row_arena: cute.Tensor, active: cute.Tensor, bounds: cute.Tensor, partition_prefix: cute.Tensor, diagnostic: cute.Tensor, status: cute.Tensor, integers: cute.Tensor, control: cute.Tensor, row_pool: cutlass.Int32, stream: cuda.CUstream):
    shared = cute.ceil_div(cute.size(bounds, mode=[0]) * 4, 16) * 16 + 64
    _prefix(rows, degrees, row_arena, active, bounds, partition_prefix, diagnostic, status, integers, control, body_parts, row_pool).launch(grid=(1, 1, 1), block=(256, 1, 1), smem=shared, stream=stream)


@cute.kernel
def _references(contact_ends: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, control: cute.Tensor, numeric_counts: cute.Tensor, order_work: cute.Tensor, order_rank: cute.Tensor, reserve: cute.Tensor, rows: cute.Tensor, diagnostic: cute.Tensor, integers: cute.Tensor, cursor: cute.Tensor, births: cute.Tensor, contact_offsets: cute.Tensor):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    row = block
    soft_row = row < cutlass.Int32(integers[0, Field.soft_vertex_count])
    many = cutlass.Boolean(False)
    if soft_row:
        many = cutlass.Int32(numeric_counts[0, row + 1]) > 1
    if diagnostic[0, 0] == 0 and many:
        begin = cutlass.Int32(reserve[3 * cute.size(cursor, mode=[1]) + row])
        order_sources(
            births, order_work, order_rank, None,
            begin,
            begin + cutlass.Int32(numeric_counts[0, row + 1]),
            thread,
            numeric=True,
        )
    changed = (
        cutlass.Int32(control[0, 3]) != 0
        or cutlass.Int32(control[0, 0]) <= 1
    ) and cutlass.Int32(rows[4 * row + 3]) & 3 != 0
    empty = cutlass.Boolean(False)
    if soft_row:
        empty = (cutlass.Int32(numeric_counts[0, row + 1]) == 0
                 and cutlass.Int32(contact_offsets[0, row]) != cutlass.Int32(contact_ends[0, row]))
    if diagnostic[0, 0] == 0 and (changed or empty):
        for at in range(
            cutlass.Int32(rows[4 * row]) + thread,
            cutlass.Int32(rows[4 * row + 1]),
             cute.arch.block_dim()[0],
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
def references(contact_ends: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor, control: cute.Tensor, numeric_counts: cute.Tensor, order_work: cute.Tensor, order_rank: cute.Tensor, reserve: cute.Tensor, rows: cute.Tensor, diagnostic: cute.Tensor, integers: cute.Tensor, cursor: cute.Tensor, births: cute.Tensor, contact_offsets: cute.Tensor, stream: cuda.CUstream):
    nodes = (cute.size(rows, mode=[0]) - 1) // 4
    if nodes > 0:
        _references(contact_ends, metadata, coefficients, control, numeric_counts, order_work, order_rank, reserve, rows, diagnostic, integers, cursor, births, contact_offsets).launch(grid=(nodes, 1, 1), block=(32, 1, 1), stream=stream)


@cute.kernel
def _support_bits(bits: cute.Tensor, material_rows: cute.Tensor, material_columns: cute.Tensor, joint_offsets: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, body_parts: cutlass.Constexpr):
    soft = cute.size(material_rows, mode=[0]) - 1
    nodes = cute.size(bits, mode=[0])
    words = cute.size(bits, mode=[1])
    block = cute.arch.block_idx()[0]
    row = block * 128 + cute.arch.thread_idx()[0]
    if row < nodes:
        for word in range(words):
            bits[row, word] = 0
        if row < soft:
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
def support_bits(body_parts: cutlass.Constexpr, bits: cute.Tensor, material_rows: cute.Tensor, material_columns: cute.Tensor, joint_offsets: cute.Tensor, joint_entries: cute.Tensor, joint_ids: cute.Tensor, stream: cuda.CUstream):
    nodes = cute.size(bits, mode=[0])
    if nodes > 0:
        _support_bits(bits, material_rows, material_columns, joint_offsets, joint_entries, joint_ids, body_parts).launch(grid=(cute.ceil_div(nodes, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _support_degrees(bits: cute.Tensor, degrees: cute.Tensor):
    nodes = cute.size(bits, mode=[0])
    words = cute.size(bits, mode=[1])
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
def _destinations(rows: cute.Tensor, metadata: cute.Tensor, destinations: cute.Tensor, diagnostic: cute.Tensor, control: cute.Tensor, pairs: cute.Tensor):
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    k = block * 128 + thread
    if (
        diagnostic[0, 0] == 0
        and (
            cutlass.Int32(control[0, 3]) != 0
            or cutlass.Int32(control[0, 0]) <= 1
        )
        and (k < cute.size(destinations, mode=[1]))
    ):
        vertex, peer = (cutlass.Int32(pairs[k, 0]), cutlass.Int32(pairs[k, 1]))
        # Sorted upper triangle with one diagonal per vertex. Pack diagonals
        # first and off-diagonals from the end, keeping source indices intact.
        slot = vertex if vertex == peer else cute.size(destinations, mode=[1]) - k + vertex
        destinations[3, slot] = k
        if cutlass.Int32(rows[4 * vertex + 3]) & 1 != 0:
            at = cutlass.Int32(-1)
            if vertex != peer:
                at = find_column(
                    metadata,
                    cutlass.Int32(rows[4 * vertex]),
                    cutlass.Int32(rows[4 * vertex + 1]),
                    peer,
                )
            missing = cutlass.Boolean(False)
            if vertex != peer:
                missing = at == cutlass.Int32(rows[4 * vertex + 1])
                if not missing:
                    missing = cutlass.Int32(metadata[at, 0]) != peer
            if missing:
                cute.arch.atomic_add(diagnostic.iterator + (0) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(1))
            else:
                if vertex != peer:
                    metadata[at, 1] = k * 9 << 2
                for axis in cutlass.range_constexpr(3):
                    destinations[axis, k] = (-(vertex * 3 + axis) - 1 if vertex == peer else (cutlass.Int32(metadata[at, 1]) >> 2) + axis * 3)



@variants(())
@cute.jit
def destinations(rows: cute.Tensor, metadata: cute.Tensor, destinations: cute.Tensor, diagnostic: cute.Tensor, control: cute.Tensor, pairs: cute.Tensor, stream: cuda.CUstream):
    count = cute.size(destinations, mode=[1])
    if count > 0:
        _destinations(rows, metadata, destinations, diagnostic, control, pairs).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _reset(control: cute.Tensor, order_offsets: cute.Tensor, contact_ends: cute.Tensor, contact_offsets: cute.Tensor, integers: cute.Tensor, cursor: cute.Tensor, bits: Optional[cute.Tensor], joint_offsets: Optional[cute.Tensor], joint_entries: Optional[cute.Tensor], joint_ids: Optional[cute.Tensor], indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr):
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
            assert joint_offsets is not None and joint_entries is not None and joint_ids is not None
            if (
                at < ((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])) - cutlass.Int32(integers[0, Field.soft_vertex_count])) * cute.ceil_div((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), 32)
            ):
                word = at % cute.ceil_div((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), 32)
                row = cutlass.Int32(integers[0, Field.soft_vertex_count]) + at // cute.ceil_div((cutlass.Int32(0) if indices_only else cutlass.Int32(integers[0, Field.soft_vertex_count]) + body_parts * cutlass.Int32(integers[0, Field.body_count])), 32)
                bits[row, word] = support_word(joint_offsets, joint_entries, joint_ids,
                    (row - cutlass.Int32(integers[0, Field.soft_vertex_count])) // body_parts,
                    word,
                    cutlass.Int32(integers[0, Field.soft_vertex_count]),
                    body_parts,
                )


@variants((False, 2), (False, 4), (True, 2))
@cute.jit
def reset(indices_only: cutlass.Constexpr, body_parts: cutlass.Constexpr, control: cute.Tensor, order_offsets: cute.Tensor, contact_ends: cute.Tensor, contact_offsets: cute.Tensor, integers: cute.Tensor, cursor: cute.Tensor, bits: Optional[cute.Tensor], joint_offsets: Optional[cute.Tensor], joint_entries: Optional[cute.Tensor], joint_ids: Optional[cute.Tensor], stream: cuda.CUstream):
    count = cute.size(cursor, mode=[1])
    if cutlass.const_expr(not indices_only):
        assert bits is not None and joint_offsets is not None
        count = max(count, (cute.size(joint_offsets, mode=[0]) - 1) * body_parts * cute.size(bits, mode=[1]))
    if count > 0:
        _reset(control, order_offsets, contact_ends, contact_offsets, integers, cursor, bits, joint_offsets, joint_entries, joint_ids, indices_only, body_parts).launch(grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _counts(integers: cute.Tensor, status: cute.Tensor, contact_ends: cute.Tensor, reserve: cute.Tensor, arena: cute.Tensor, control: cute.Tensor, ids: cute.Tensor, order_work: cute.Tensor, plane_counts: cute.Tensor, cursor: cute.Tensor, vertex_degrees: cute.Tensor, contact_offsets: cute.Tensor):
    thread = cute.arch.thread_idx()[0]
    scan = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((8,), order=(0,)))
    carry = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    requests = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    offsets = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32)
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
            carry[0], requests[0] = (0, 0)
        cute.arch.sync_threads()
        for first in range(0, cute.size(cursor, mode=[1]),  256):
            vertex = first + thread
            value = (cutlass.Int32(vertex_degrees[0, vertex + 1]) if vertex < cute.size(cursor, mode=[1]) else 0)
            block_scan(value, scan, offsets, thread, 256)
            if vertex < cute.size(cursor, mode=[1]):
                reserve[3 * cute.size(cursor, mode=[1]) + vertex] = (
                    carry[0] + offsets[0]
                )
                contact_ends[0, vertex] = (
                    cutlass.Int32(contact_offsets[0, vertex]) + value
                )
            resize = cutlass.Boolean(False)
            if vertex < cute.size(cursor, mode=[1]):
                resize = (
                    cutlass.Int32(reserve[2 * cute.size(cursor, mode=[1]) + vertex]) > 0
                    or value > cutlass.Int32(reserve[vertex])
                )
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
            cute.arch.sync_threads()
            if thread == 0:
                carry[0] += offsets[1]
            cute.arch.sync_threads()
        if thread == 0:
            contact_offsets[0, cute.size(cursor, mode=[1])] = carry[0]
            if carry[0] > 4 * cute.size(ids, mode=[2]):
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
    _counts(integers, status, contact_ends, reserve, arena, control, ids, order_work, plane_counts, cursor, vertex_degrees, contact_offsets).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)


@cute.kernel
def _retire(contact_sources: cute.Tensor, status: cute.Tensor, control: cute.Tensor, order_rank: cute.Tensor, previous: cute.Tensor, seen: cute.Tensor, free: cute.Tensor, free_count: cute.Tensor, ids: cute.Tensor):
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
    (reset, (('control', 'Int32', 2), ('order_offsets', 'Int32', 2), ('contact_ends', 'Int32', 2), ('contact_offsets', 'Int32', 2), ('integers', 'Int32', 2), ('cursor', 'Int32', 2), ('bits', 'Uint32', 2), ('joint_offsets', 'Int32', 1), ('joint_entries', 'Int32', 1), ('joint_ids', 'Int32', 2),)),
    (emit, (('status', 'Int32', 2), ('integers', 'Int32', 2), ('control', 'Int32', 2), ('history_rows', 'Int32', 2), ('contact_ids', 'Int32', 3), ('order_rank', 'Int32', 2), ('reserve', 'Int32', 1), ('cursor', 'Int32', 2), ('births', 'Int32', 2), ('support_bits', 'Uint32', 2), cutlass.Int32,)),
    (order, (('status', 'Int32', 2), ('integers', 'Int32', 2), ('control', 'Int32', 2), ('contact_ids', 'Int32', 3), ('order_rank', 'Int32', 2), ('keys', 'Int32', 3), ('order_work', 'Int32', 2), ('order_offsets', 'Int32', 2), ('contact_ends', 'Int32', 2), ('reserve', 'Int32', 1), ('contact_sources', 'Int32', 2), ('cursor', 'Int32', 2), ('contact_offsets', 'Int32', 2), ('births', 'Int32', 2), ('material_rows', 'Int32', 1), ('material_columns', 'Int32', 1), ('support_bits', 'Uint32', 2), ('degrees', 'Int32', 1),)),
    (prefix, (('rows', 'Int32', 1), ('degrees', 'Int32', 1), ('row_arena', 'Int8', 1), ('active', 'Int32', 1), ('bounds', 'Int32', 1), ('partition_prefix', 'Int32', 1), ('diagnostic', 'Int32', 2), ('status', 'Int32', 2), ('integers', 'Int32', 2), ('control', 'Int32', 2), cutlass.Int32,)),
    (columns, (('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('reserve', 'Int32', 1), ('bits', 'Uint32', 2), ('diagnostic', 'Int32', 2), ('control', 'Int32', 2), ('ids', 'Int32', 3), ('weights', 'Float32', 3), ('numeric_slots', 'Int32', 2), ('numeric_counts', 'Int32', 2), ('integers', 'Int32', 2), ('births', 'Int32', 2), ('cursor', 'Int32', 2), cutlass.Int32, cutlass.Int32,)),
    (destinations, (('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('destinations', 'Int32', 2), ('diagnostic', 'Int32', 2), ('control', 'Int32', 2), ('pairs', 'Int32', 2),)),
    (references, (('contact_ends', 'Int32', 2), ('metadata', 'Int32', 2), ('coefficients', 'Float32', 1), ('control', 'Int32', 2), ('numeric_counts', 'Int32', 2), ('order_work', 'Int32', 2), ('order_rank', 'Int32', 2), ('reserve', 'Int32', 1), ('rows', 'Int32', 1), ('diagnostic', 'Int32', 2), ('integers', 'Int32', 2), ('cursor', 'Int32', 2), ('births', 'Int32', 2), ('contact_offsets', 'Int32', 2),)),
    (factors, (('factors_out', 'Float32', 2), ('forces', 'Float32', 2), ('elements', 'Uint32', 2), ('aligned', 'Float32', 3), ('prior0', 'Float32', 3), ('prior1', 'Float32', 3), ('integers', 'Int32', 2), ('scalars', 'Float32', 2), cutlass.Int32, cutlass.Boolean,)),
    (soft_bulk, (('integers', 'Int32', 2), ('scalars', 'Float32', 2), ('offsets', 'Int32', 1), ('incidence', 'Int32', 1), ('factors', 'Float32', 2), ('diagnostic', 'Int32', 2), ('bulk_diagonal', 'Float32', 2), cutlass.Int32,)),
    (material, (('diagnostic', 'Int32', 2), ('destinations', 'Int32', 2), ('factors_out', 'Float32', 2), ('contact_ends', 'Int32', 2), ('active', 'Int32', 1), ('coefficients', 'Float32', 1), ('inverse', 'Float32', 2), ('rhs', 'Float32', 1), ('forces', 'Float32', 2), ('contributions', 'Int32', 1), ('sources', 'Int32', 1), ('material_offsets', 'Int32', 1), ('incidence', 'Int32', 1), ('contact_offsets', 'Int32', 2), ('integers', 'Int32', 2), ('scalars', 'Float32', 2), ('positions', 'Float32', 3), ('plane_table', 'Float32', 3), ('plane_active', 'Int32', 3), ('plane_state', 'Float32', 4), ('plane_depth', 'Float32', 3), ('plane_tangent', 'Float32', 4), ('plane_compliance', 'Float32', 3), cutlass.Int32, cutlass.Float32,)),
    (contact, (('diagnostic', 'Int32', 2), ('active_rows', 'Int32', 1), ('inverse', 'Float32', 2), ('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('coefficients', 'Float32', 1), ('forces', 'Float32', 2), ('reserve', 'Int32', 1), ('rhs', 'Float32', 1), ('integers', 'Int32', 2), ('scalars', 'Float32', 2), ('positions', 'Float32', 3), ('numeric_counts', 'Int32', 2), ('history_data', 'Float32', 3), ('contact_inputs', 'Float32', 3), ('material_offsets', 'Int32', 1), ('incidence', 'Int32', 1), ('births', 'Int32', 2), ('body_basis', 'Float32', 4), ('body_points', 'Float32', 3), ('body_trial', 'Float32', 3), ('plane_table', 'Float32', 3), ('plane_active', 'Int32', 3), ('plane_state', 'Float32', 4), ('plane_depth', 'Float32', 3), ('plane_tangent', 'Float32', 4), ('plane_compliance', 'Float32', 3), cutlass.Boolean, cutlass.Float32,)),
    (body, (('diagnostic', 'Int32', 2), ('inverse', 'Float32', 2), ('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('coefficients', 'Float32', 1), ('contact_ends', 'Int32', 2), ('contact_sources', 'Int32', 2), ('rhs', 'Float32', 1), ('residual', 'Float32', 3), ('integers', 'Int32', 2), ('positions', 'Float32', 3), ('history_data', 'Float32', 3), ('history_ids', 'Int32', 3), ('history_weights', 'Float32', 3), ('contact_inputs', 'Float32', 3), ('contact_offsets', 'Int32', 2), ('body_mode', 'Int32', 1), ('body_ranges', 'Int32', 1), ('body_inverse', 'Float32', 4), ('mass_matrix', 'Float32', 3), ('body_partial', 'Float32', 3), ('body_basis', 'Float32', 4), ('body_points', 'Float32', 3), ('body_trial', 'Float32', 3), ('body_diagonal', 'Float32', 6), ('body_rhs', 'Float32', 3), ('joint_offsets', 'Int32', 1), ('joint_entries', 'Int32', 1), ('joint_ids', 'Int32', 2), ('joint_partial', 'Float32', 3), ('joint_cross', 'Float32', 4), cutlass.Boolean,)),
    (publish, (('inverse', 'Float32', 2), ('diagnostic', 'Int32', 2), ('residual', 'Float32', 3), ('rhs', 'Float32', 1), ('integers', 'Int32', 2), ('scalars', 'Float32', 2), ('rows', 'Int32', 1), ('metadata', 'Int32', 2), ('coefficients', 'Float32', 1),)),
    (support_bits, (('bits', 'Uint32', 2), ('material_rows', 'Int32', 1), ('material_columns', 'Int32', 1), ('joint_offsets', 'Int32', 1), ('joint_entries', 'Int32', 1), ('joint_ids', 'Int32', 2),)),
    (support_degrees, (('bits', 'Uint32', 2), ('degrees', 'Int32', 1),)),
)


def aot_exports():
    for function, _ in _AOT_ENTRIES:
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "assembly_bsr_runtime_" + function.__name__ + ("_" + suffix if suffix else "")


def aot_arguments(function, choices):
    dtypes = {"Int8": cutlass.Int8, "Int32": cutlass.Int32, "Uint32": cutlass.Uint32, "Float32": cutlass.Float32}
    values = []
    for descriptor in dict(_AOT_ENTRIES)[function]:
        if isinstance(descriptor, tuple):
            name, dtype, rank = descriptor
            if (function in (reset, emit, order) and choices[0] and
                    name in ("bits", "support_bits", "joint_offsets", "joint_entries", "joint_ids", "material_rows", "material_columns", "degrees")):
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
