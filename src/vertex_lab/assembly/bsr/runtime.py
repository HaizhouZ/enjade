"""BSR assembly ownership and one-time binding of precompiled device stages."""

from __future__ import annotations

from enum import Enum, auto


from functools import partialmethod

from dataclasses import dataclass
import tilelang.language as T
from tvm.tirx import Buffer, PrimExpr, Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.assembly.local_step import CompactLocalData
from vertex_lab.assembly.plan import (
    CompactMaterialData,
    MaterialConnectivityData,
    MaterialTopologyData,
)
from vertex_lab.contact.data import ContactHistoryData
from vertex_lab.contact.response import projected_force
from vertex_lab.model.joint import JointData
from vertex_lab.solver.data import AssemblyData, IntegrationData
from vertex_lab.common.fields import Field
from vertex_lab.common.math import (
    cofactor,
    cross,
    determinant,
    dot,
    packed_read,
    signed_floor,
    sym_index,
)
from vertex_lab.common.math import cofactor as matrix_cofactor
from vertex_lab.common.views import local_arrays



@T.macro
def membrane_tangent_coefficients(geometry, mu, s, correction):
    """Old normal approximation and corrected tangent-plane block.

    Tangent-plane base modes are mu +/- s; the area-gradient outer product
    is added separately. Normal block is mu I + max(s,0)/J cof(F.T F).
    Entries 0:3 adjust normal curvature relative to the isotropic base;
    entries 3:5 are its projected tangent base and cross-column coefficient.
    """
    aa, bb, ab = geometry[6, 0], geometry[6, 1], geometry[6, 2]
    J = geometry[7, 0]
    positive = T.alloc_var("float32", init=T.max(0.0, mu + s))
    negative = T.alloc_var("float32", init=T.max(0.0, mu - s))
    correction[3] = 0.5 * (positive + negative)
    correction[4] = 0.5 * (positive - negative)
    scale = T.alloc_var("float32", init=T.max(0.0, s) / J)
    correction[0] = correction[3] - mu - scale * bb
    correction[1] = scale * ab
    correction[2] = correction[3] - mu - scale * aa


@T.macro
def membrane_geometry(x, p, geometry):
    """Current membrane geometry shared by forces and BSR tangent factors."""
    for i in T.unroll(2):
        for k in T.unroll(3):
            geometry[i, k] = (x[1, k] - x[0, k]) * p[i] + (x[2, k] - x[0, k]) * p[2 + i]
    aa = T.alloc_var("float32", init=0)
    bb = T.alloc_var("float32", init=0)
    ab = T.alloc_var("float32", init=0)
    for k in T.unroll(3):
        aa += geometry[0, k] * geometry[0, k]
        bb += geometry[1, k] * geometry[1, k]
        ab += geometry[0, k] * geometry[1, k]
    geometry[6, 0] = aa
    geometry[6, 1] = bb
    geometry[6, 2] = ab
    # The Gram difference loses the area of nearly collinear columns.
    # Cross products retain that area and provide the same analytic gradient.
    normal = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        # Compensated difference of products. A plain a*b-c*d contracts
        # asymmetrically under --fmad=true and invents area at collinearity.
        product = T.alloc_var(
            "float32",
            init=T.ieee_mul(geometry[0, (k + 2) % 3], geometry[1, (k + 1) % 3]),
        )
        error = T.alloc_var(
            "float32",
            init=T.ieee_fmaf(
                -geometry[0, (k + 2) % 3], geometry[1, (k + 1) % 3], product
            ),
        )
        normal[k] = (
            T.ieee_fmaf(geometry[0, (k + 1) % 3], geometry[1, (k + 2) % 3], -product)
            + error
        )
    geometry[7, 0] = T.sqrt(T.max(dot(normal, normal), 1e-20))
    for k in T.unroll(3):
        normal[k] /= geometry[7, 0]
        geometry[2, k] = normal[k]
    for k in T.unroll(3):
        geometry[3, k] = (
            geometry[1, (k + 1) % 3] * normal[(k + 2) % 3]
            - geometry[1, (k + 2) % 3] * normal[(k + 1) % 3]
        )
        geometry[4, k] = (
            normal[(k + 1) % 3] * geometry[0, (k + 2) % 3]
            - normal[(k + 2) % 3] * geometry[0, (k + 1) % 3]
        )


@T.macro
def membrane_factors(s, history, element, dt):
    positions = T.alloc_local((3, 3), "float32")
    rest = T.alloc_local((4,), "float32")
    coefficients = T.alloc_local((5,), "float32")
    metric = T.alloc_local((3,), "float32")
    geometry = T.alloc_local((8, 3), "float32")
    correction = T.alloc_local((5,), "float32")
    packed = T.alloc_local((4,), "float32")
    flags = T.int32(history.plan.elements[element, 6])
    prior = T.int32(history.plan.elements[element, 5])
    for corner in T.unroll(3):
        vertex = T.int32(history.plan.elements[element, corner])
        for k in T.vectorized(4):
            packed[k] = history.integration.aligned[vertex, 0, k]
        for k in T.unroll(3):
            positions[corner, k] = packed[k]
    for k in T.unroll(4):
        rest[k] = T.reinterpret(history.plan.elements[element, 7 + k], "float32")
    for k in T.unroll(5):
        coefficients[k] = T.reinterpret(
            history.plan.elements[element, 11 + k], "float32"
        )
    for k in T.unroll(3):
        metric[k] = T.float32(0)
        if flags & 2 != 0:
            metric[k] = history.prior0[prior, 0, k] + T.float32(k != 1)
    for i in T.unroll(8):
        for k in T.unroll(3):
            geometry[i, k] = 0
    membrane_geometry(positions, rest, geometry)
    membrane_tangent_coefficients(
        geometry,
        coefficients[0],
        coefficients[3] * (geometry[7, 0] - coefficients[4]),
        correction,
    )
    measure = T.reinterpret(history.plan.elements[element, 16], "float32")
    force = T.alloc_local((3,), "float32")
    for corner in T.unroll(3):
        for k in T.unroll(3):
            force[k] = 0
        ff = T.alloc_local((3,), "float32")
        mu = T.alloc_var("float32", init=coefficients[0])
        damp = T.alloc_var("float32", init=coefficients[2])
        if flags & 1 != 0:
            aa = T.alloc_var("float32", init=geometry[6, 0])
            bb = T.alloc_var("float32", init=geometry[6, 1])
            ab = T.alloc_var("float32", init=geometry[6, 2])
            J = T.alloc_var("float32", init=geometry[7, 0])
            ln = T.alloc_var("float32", init=coefficients[3])
            alpha = T.alloc_var("float32", init=coefficients[4])
            stress = T.alloc_var("float32", init=ln * (J - alpha))
            m0 = T.alloc_var(
                "float32",
                init=(
                    rest[0] * T.float32(corner == 1)
                    - rest[0] * T.float32(corner == 0)
                    + rest[2] * T.float32(corner == 2)
                    - rest[2] * T.float32(corner == 0)
                ),
            )
            m1 = T.alloc_var(
                "float32",
                init=(
                    rest[1] * T.float32(corner == 1)
                    - rest[1] * T.float32(corner == 0)
                    + rest[3] * T.float32(corner == 2)
                    - rest[3] * T.float32(corner == 0)
                ),
            )
            for k in T.unroll(3):
                ff[k] = -(
                    (mu * geometry[0, k] + stress * geometry[3, k]) * m0
                    + (mu * geometry[1, k] + stress * geometry[4, k]) * m1
                )
            if flags & 2 != 0:
                v0, v1, v2 = local_arrays(3)
                for k in T.unroll(3):
                    v0[k] = (2.0 * m0) * geometry[0, k]
                    v1[k] = m0 * geometry[1, k] + m1 * geometry[0, k]
                    v2[k] = (2.0 * m1) * geometry[1, k]
                r0 = T.alloc_var("float32", init=(aa - metric[0]) / dt)
                r1 = T.alloc_var("float32", init=(ab - metric[1]) / dt)
                r2 = T.alloc_var("float32", init=(bb - metric[2]) / dt)
                for k in T.unroll(3):
                    ff[k] += -damp * (v0[k] * r0 + v1[k] * (2.0 * r1) + v2[k] * r2)
            for k in T.unroll(3):
                force[k] += ff[k] * measure
        for k in T.unroll(3):
            s.forces[corner * 3 + k, element] = force[k]
    for k in T.unroll(24):
        s.factors[k, element] = geometry[k // 3, k % 3]
    for k in T.unroll(3):
        s.factors[24 + k, element] = geometry[2, k]
    for k in T.unroll(5):
        s.factors[27 + k, element] = correction[k]
    for k in T.unroll(3):
        s.factors[6 + k, element] = rest[k]
    s.factors[15, element] = rest[3]
    s.factors[16, element] = coefficients[3]
    s.factors[17, element] = measure
    s.factors[18, element] = T.if_then_else(
        flags & 2 != 0, 2 * coefficients[2] / dt, 0.0
    )
    s.factors[19, element] = T.float32(flags & 1 != 0)


@T.macro
def bending_factors(s, history, element, dt, length_scale, tetrahedral=False):
    x = T.alloc_local((4, 3), "float32")
    ids = T.alloc_local((4, 1), "int32")
    packet = T.alloc_local((4,), "float32")
    edge, eh, a, b, c, d, n1, n2, cr = local_arrays(9)
    gradient = T.alloc_local((4, 3), "float32")
    theta = T.alloc_local((1,), "float32")
    valid = T.alloc_local((1,), "int32")
    force = T.alloc_local((3,), "float32")
    flags = T.int32(history.plan.elements[element, 6])
    if tetrahedral:
        s.factors[31, element] = 1.0
    prior = T.int32(history.plan.elements[element, 5])
    stiffness = T.reinterpret(history.plan.elements[element, 11], "float32")
    damping = T.reinterpret(history.plan.elements[element, 12], "float32")
    rest_length = T.reinterpret(history.plan.elements[element, 7], "float32")
    rest_angle = T.reinterpret(history.plan.elements[element, 8], "float32")
    previous_valid = T.float32(T.reinterpret(history.prior1[prior, 0, 1], "uint32"))
    previous_angle = history.prior1[prior, 0, 0] + rest_angle
    theta[0], valid[0] = 0, 0
    for corner in T.unroll(4):
        ids[corner, 0] = T.int32(history.plan.elements[element, corner])
        for k in T.vectorized(4):
            packet[k] = history.integration.aligned[ids[corner, 0], 0, k]
        for k in T.unroll(3):
            x[corner, k] = packet[k]
            gradient[corner, k] = 0
    for k in T.unroll(13):
        s.factors[k, element] = 0
    if flags & 1 != 0 and ids[0, 0] >= 0 and ids[1, 0] >= 0:
        for k in T.unroll(3):
            edge[k] = x[3, k] - x[2, k]
        le = T.sqrt(dot(edge, edge))
        if le >= 1e-6 * length_scale:
            for k in T.unroll(3):
                eh[k] = edge[k] * (1.0 / le)
                a[k], b[k] = x[2, k] - x[0, k], x[3, k] - x[0, k]
                c[k], d[k] = x[3, k] - x[1, k], x[2, k] - x[1, k]
            cross(a, b, n1)
            cross(c, d, n2)
            l1, l2 = T.sqrt(dot(n1, n1)), T.sqrt(dot(n2, n2))
            if (
                l1 >= 1e-6 * length_scale * length_scale
                and l2 >= 1e-6 * length_scale * length_scale
            ):
                da, db, dc, dd = dot(eh, a), dot(eh, b), dot(eh, c), dot(eh, d)
                for k in T.unroll(3):
                    n1[k] *= 1.0 / l1
                    n2[k] *= 1.0 / l2
                    s.factors[k, element] = n1[k] * (-le * (1.0 / l1))
                    s.factors[3 + k, element] = n2[k] * (-le * (1.0 / l2))
                    s.factors[6 + k, element] = n1[k] * (db * (1.0 / l1)) + n2[k] * (
                        dc * (1.0 / l2)
                    )
                    s.factors[9 + k, element] = n1[k] * (-da * (1.0 / l1)) + n2[k] * (
                        -dd * (1.0 / l2)
                    )
                cross(n1, n2, cr)
                theta[0], valid[0] = T.atan2(dot(cr, eh), dot(n1, n2)), 1
                for corner in T.unroll(4):
                    u = (
                        db * T.float32(corner == 2)
                        - da * T.float32(corner == 3)
                        - le * T.float32(corner == 0)
                    )
                    v = (
                        dc * T.float32(corner == 2)
                        - dd * T.float32(corner == 3)
                        - le * T.float32(corner == 1)
                    )
                    for k in T.unroll(3):
                        gradient[corner, k] = n1[k] * (u / l1) + n2[k] * (v / l2)
                s.factors[12, element] = rest_length * (
                    stiffness
                    + T.if_then_else(
                        flags & 2 != 0 and T.int32(previous_valid) > 0,
                        damping / dt,
                        0.0,
                    )
                )
    for corner in T.unroll(4):
        for k in T.unroll(3):
            force[k] = 0
        if flags & 1 != 0 and ids[0, 0] >= 0 and ids[1, 0] >= 0 and valid[0] != 0:
            stiffness_scale = stiffness * rest_length
            for k in T.unroll(3):
                force[k] += (-stiffness_scale * (theta[0] - rest_angle)) * gradient[
                    corner, k
                ]
            if flags & 2 != 0 and T.int32(previous_valid) != 0:
                delta = T.alloc_var("float32", init=theta[0] - previous_angle)
                if delta > 3.141592653589793:
                    delta -= 6.283185307179586
                elif delta < -3.141592653589793:
                    delta += 6.283185307179586
                for k in T.unroll(3):
                    force[k] += (-damping * rest_length * (delta / dt)) * gradient[
                        corner, k
                    ]
        for k in T.unroll(3):
            s.forces[corner * 3 + k, element] = force[k]


@T.macro
def tetrahedron_factors(s, history, element, dt):
    state = history.integration
    prior = T.int32(history.plan.elements[element, 5])
    pose = state.integers[0, Field.tet_poses] + 9 * prior
    properties = state.integers[0, Field.tet_materials] + 3 * prior
    mu = state.scalars[0, properties]
    lam = state.scalars[0, properties + 1]
    damping = state.scalars[0, properties + 2]
    active = mu > 0 or lam > 0
    rest = T.alloc_local((3, 3), "float32")
    deformation = T.alloc_local((3, 3), "float32")
    previous = T.alloc_local((3, 3), "float32")
    cofactor = T.alloc_local((3, 3), "float32")
    rates = T.alloc_local((3, 3), "float32")
    vertices = T.alloc_local((4,), "int32")
    for corner in T.unroll(4):
        vertices[corner] = T.int32(history.plan.elements[element, corner])
    for i in T.unroll(3):
        for j in T.unroll(3):
            rest[i, j] = state.scalars[0, pose + 3 * i + j]
            deformation[i, j] = 0.0
            previous[i, j] = 0.0
    for axis in T.unroll(3):
        for column in T.unroll(3):
            for edge in T.unroll(3):
                deformation[axis, column] += (
                    history.integration.aligned[vertices[edge + 1], 0, axis]
                    - history.integration.aligned[vertices[0], 0, axis]
                ) * rest[edge, column]
    if damping > 0:
        for axis in T.unroll(3):
            for column in T.unroll(3):
                for edge in T.unroll(3):
                    previous[axis, column] += (
                        state.scalars[
                            0,
                            state.integers[0, Field.old_q]
                            + 3 * vertices[edge + 1]
                            + axis,
                        ]
                        - state.scalars[
                            0, state.integers[0, Field.old_q] + 3 * vertices[0] + axis
                        ]
                    ) * rest[edge, column]
        for j in T.unroll(3):
            for k in T.unroll(j, 3):
                rates[j, k] = 0.0
                for component in T.unroll(3):
                    rates[j, k] += (
                        deformation[component, j] * deformation[component, k]
                        - previous[component, j] * previous[component, k]
                    ) / dt
    for axis in T.unroll(3):
        for column in T.unroll(3):
            cofactor[axis, column] = matrix_cofactor(deformation, axis, column)
    volume = 1.0 / (6.0 * determinant(rest))
    bulk = lam + mu
    jacobian = T.alloc_var("float32", init=0.0)
    for axis in T.unroll(3):
        jacobian += deformation[axis, 0] * cofactor[axis, 0]
    stress = bulk * (jacobian - 1.0 - mu / signed_floor(bulk, 1e-6))
    for corner in T.unroll(4):
        shape = T.alloc_local((3,), "float32")
        for column in T.unroll(3):
            shape[column] = T.if_then_else(
                corner == 0,
                -(rest[0, column] + rest[1, column] + rest[2, column]),
                rest[T.max(0, corner - 1), column],
            )
        for axis in T.unroll(3):
            force = T.alloc_var("float32", init=0.0)
            for column in T.unroll(3):
                force -= (
                    volume
                    * shape[column]
                    * (mu * deformation[axis, column] + stress * cofactor[axis, column])
                )
            if damping > 0:
                for j in T.unroll(3):
                    for k in T.unroll(j, 3):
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
            s.forces[3 * corner + axis, element] = T.if_then_else(active, force, 0.0)
    for axis in T.unroll(3):
        for column in T.unroll(3):
            s.factors[3 * column + axis, element] = deformation[axis, column]
            s.factors[9 + 3 * axis + column, element] = rest[axis, column]
            s.factors[18 + 3 * column + axis, element] = cofactor[axis, column]
    s.factors[27, element] = T.if_then_else(active, volume * mu, 0.0)
    s.factors[28, element] = T.if_then_else(active, volume * bulk, 0.0)
    s.factors[29, element] = T.if_then_else(
        active and damping > 0, volume * damping / dt, 0.0
    )
    s.factors[31, element] = 2.0


def rest_gradient(f, element, corner):
    first = T.float32(corner == 1) - T.float32(corner == 0)
    second = T.float32(corner == 2) - T.float32(corner == 0)
    return (
        f[6, element] * first + f[8, element] * second,
        f[7, element] * first + f[15, element] * second,
    )


@T.macro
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
            for i in T.unroll(3):
                ga[i] = m0 * f[9 + i, element] + m1 * f[12 + i, element]
                gb[i] = n0 * f[9 + i, element] + n1 * f[12 + i, element]
                fa[i] = m0 * f[i, element] + m1 * f[3 + i, element]
                fb[i] = n0 * f[i, element] + n1 * f[3 + i, element]
            for i in T.unroll(3):
                for j in T.unroll(3):
                    value = T.alloc_var(
                        "float32",
                        init=f[16, element] * ga[i] * gb[j]
                        + diagonal * T.float32(i == j)
                        - f[24 + i, element] * f[24 + j, element] * nc,
                    )
                    value += cc * (
                        T.float32(j == (i + 2) % 3) * f[24 + (i + 1) % 3, element]
                        - T.float32(j == (i + 1) % 3) * f[24 + (i + 2) % 3, element]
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
    elif not tetrahedral or f[31, element] == 1.0:
        for i in T.unroll(3):
            for j in T.unroll(3):
                h[i, j] += (
                    f[12, element] * f[a * 3 + i, element] * f[b * 3 + j, element]
                )
    else:
        left = T.alloc_local((3,), "float32")
        right = T.alloc_local((3,), "float32")
        left_cofactor = T.alloc_local((3,), "float32")
        right_cofactor = T.alloc_local((3,), "float32")
        tet_diagonal = T.alloc_var("float32", init=0.0)
        for column in T.unroll(3):
            left[column] = T.if_then_else(
                a == 0,
                -(
                    f[9 + column, element]
                    + f[12 + column, element]
                    + f[15 + column, element]
                ),
                f[9 + 3 * T.max(0, a - 1) + column, element],
            )
            right[column] = T.if_then_else(
                b == 0,
                -(
                    f[9 + column, element]
                    + f[12 + column, element]
                    + f[15 + column, element]
                ),
                f[9 + 3 * T.max(0, b - 1) + column, element],
            )
            tet_diagonal += left[column] * right[column]
        for axis in T.unroll(3):
            left_cofactor[axis] = 0.0
            right_cofactor[axis] = 0.0
            for column in T.unroll(3):
                cofactor_value = f[18 + 3 * column + axis, element]
                left_cofactor[axis] += cofactor_value * left[column]
                right_cofactor[axis] += cofactor_value * right[column]
        for i in T.unroll(3):
            for j in T.unroll(3):
                h[i, j] += (
                    f[27, element] * tet_diagonal * T.float32(i == j)
                    + f[28, element] * left_cofactor[i] * right_cofactor[j]
                )
                if f[29, element] > 0:
                    for u in T.unroll(3):
                        for v in T.unroll(u, 3):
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
    first: Buffer
    present: Buffer
    weight: Buffer
    lever: Buffer

    @classmethod
    def local(cls):
        return cls(
            first=T.alloc_local((1,), "int32"),
            present=T.alloc_local((1,), "int32"),
            weight=T.alloc_local((1,), "float32"),
            lever=T.alloc_local((3,), "float32"),
        )



@dataclass(frozen=True)
class ContactTileData:
    ids: Buffer
    weights: Buffer
    response: Buffer
    stiffness: Buffer
    wa: Buffer
    slots: Buffer
    masks: Buffer
    live: Buffer
    columns: Buffer


@T.macro
def contact_point(p, slot, corner, vertex, point, analytic):
    for k in T.unroll(3):
        point[k] = p.integration.positions[0, vertex, k]
    if analytic:
        body = T.int32(p.contact_history.data[0, 16 + corner, slot]) - 1
        if body >= 0:
            local, vector, first, second = local_arrays(4)
            for k in T.unroll(3):
                local[k] = p.contact_history.data[0, 20 + 3 * corner + k, slot]
                vector[k] = p.body.trial[0, body, 4 + k]
            cross(vector, local, first)
            cross(vector, first, second)
            for k in T.unroll(3):
                point[k] = p.body.trial[0, body, k] + (
                    local[k] + 2 * (p.body.trial[0, body, 3] * first[k] + second[k])
                )


@T.macro
def jacobian(lever, i, a):
    return T.if_then_else(
        a < 3,
        T.float32(i == a),
        T.if_then_else(
            a == 3 + (i + 1) % 3,
            lever[(i + 2) % 3],
            T.if_then_else(a == 3 + (i + 2) % 3, -lever[(i + 1) % 3], 0.0),
        ),
    )


@T.macro
def body_jacobian(p, body, weight, material, axis, dof, body_dofs):
    value = T.alloc_var("float32", init=0.0)
    if body_dofs == 12:
        value = weight * p.body.basis[0, body, axis, dof]
        for part in T.unroll(3):
            value += material[part] * p.body.basis[0, body, 3 + 3 * part + axis, dof]
    else:
        value = T.if_then_else(
            dof < 3, weight * T.float32(axis == dof), jacobian(material, axis, dof)
        )
    return value


@T.macro
def inverse_row(h, inverse, vertex, axis):
    det = determinant(h)
    for j in T.unroll(3):
        inverse[vertex * 3 + axis, j] = T.if_then_else(
            det > 0, cofactor(h, j, axis) / det, 0.0
        )


@T.macro
def body_coefficient(
    p, soft, body, a, peer, b, peers, result, analytic, contact_terms=True
):
    result[0] = 0
    if p.body.mode[body] == 0:
        if body == peer:
            result[0] = T.if_then_else(
                a < 3,
                T.float32(a == b) * p.body.mass_matrix[body, 0, 0],
                T.if_then_else(
                    b < 3, 0.0, p.body.mass_matrix[body, 1 + (a - 3) * 3 + b - 3, 0]
                ),
            )
            channel = 6 + sym_index(a, b, 6)
            for k in T.serial(p.body.ranges[body], p.body.ranges[body + 1]):
                result[0] += p.body.partial[0, k, channel]
            for k in T.serial(p.joints.offsets[body], p.joints.offsets[body + 1]):
                result[0] += p.joints.partial[0, p.joints.entries[k], channel]
        else:
            for k in T.serial(p.joints.offsets[body], p.joints.offsets[body + 1]):
                entry = p.joints.entries[k]
                joint, side = entry // 2, entry % 2
                if p.joints.ids[joint, 1 - side] == peer:
                    result[0] += T.if_then_else(
                        body < peer,
                        p.joints.cross[0, joint, a, b],
                        p.joints.cross[0, joint, b, a],
                    )
            if contact_terms and peers[peer] != 0:
                ra, rb = ContactLeverData.local(), ContactLeverData.local()
                for vertex in T.serial(
                    soft + p.body.ranges[body], soft + p.body.ranges[body + 1]
                ):
                    for at in T.serial(
                        p.local.contact_offsets[0, vertex], p.data.contact_ends[0, vertex]
                    ):
                        code = p.data.contact_sources[0, at]
                        slot = code // 4
                        relevant = T.alloc_var("bool", init=False)
                        for corner in T.unroll(4):
                            u = p.contact_history.ids[0, corner, slot]
                            if u >= 0:
                                relevant = (
                                    relevant
                                    or p.integration.integers[
                                        0,
                                        p.integration.integers[0, Field.vertex_body]
                                        + u,
                                    ]
                                    == peer
                                )
                        if relevant:
                            p.collect_lever(
                                ra, p.contact_history, slot, slot, body, analytic
                            )
                            p.collect_lever(
                                rb, p.contact_history, slot, slot, peer, analytic
                            )
                            if code % 4 == ra.first[0]:
                                for i in T.unroll(3):
                                    for j in T.unroll(3):
                                        left = body_jacobian(
                                            p, body, ra.weight[0], ra.lever, i, a, 6
                                        )
                                        right = body_jacobian(
                                            p, peer, rb.weight[0], rb.lever, j, b, 6
                                        )
                                        result[0] += (
                                            left
                                            * p.contact_inputs[
                                                0, slot, 11 + sym_index(i, j, 3)
                                            ]
                                            * right
                                        )


@T.macro
def size_order(size):
    return T.if_then_else(size <= 1, 0, 32 - T.clz(T.uint32(size - 1)))


@T.macro
def arena_take(tree, pool, unit, length, result):
    want, height = size_order(T.ceildiv(length, unit)), size_order(pool // unit)
    result[0] = -1
    if T.int32(tree[1]) >= want:
        level = T.alloc_var("int32", init=height)
        node = T.alloc_var("int32", init=1)
        base = T.alloc_var("int32", init=0)
        span = T.alloc_var("int32", init=pool)
        while level > want:
            if T.int32(tree[node]) == level:
                tree[2 * node] = T.int8(level - 1)
                tree[2 * node + 1] = T.int8(level - 1)
            span //= 2
            level -= 1
            if T.int32(tree[2 * node]) >= want:
                node *= 2
            else:
                node = 2 * node + 1
                base += span
        tree[node] = T.int8(-1)
        while node > 1:
            node //= 2
            tree[node] = T.max(tree[2 * node], tree[2 * node + 1])
        result[0] = base


@T.macro
def arena_release(tree, pool, unit, base, size):
    node = T.alloc_var("int32", init=pool // size + base // size)
    level = T.alloc_var("int32", init=size_order(size // unit))
    tree[node] = T.int8(level)
    while node > 1:
        node //= 2
        level += 1
        left, right = T.int32(tree[2 * node]), T.int32(tree[2 * node + 1])
        tree[node] = T.int8(
            T.if_then_else(
                left == level - 1 and right == level - 1, level, T.max(left, right)
            )
        )


@T.macro
def block_scan(value, scratch, output, thread, tile):
    lane, warp = thread % 32, thread // 32
    inclusive = T.alloc_var("int32", init=value)
    for level in T.unroll(5):
        other = T.shfl_up(inclusive, 1 << level)
        if lane >= 1 << level:
            inclusive += other
    if lane == 31:
        scratch[warp] = inclusive
    T.sync_threads()
    output[0] = inclusive - value
    output[1] = 0
    for k in T.unroll(tile // 32):
        if k < warp:
            output[0] += scratch[k]
        output[1] += scratch[k]
    T.sync_threads()


@T.macro
def source_less(a, b, keys):
    sa, sb = a // 4, b // 4
    return keys[0, 0, sa] < keys[0, 0, sb] or (
        keys[0, 0, sa] == keys[0, 0, sb]
        and (
            keys[0, 1, sa] < keys[0, 1, sb]
            or (keys[0, 1, sa] == keys[0, 1, sb] and a % 4 < b % 4)
        )
    )


@T.macro
def find_column(metadata, begin, end, column):
    low = T.alloc_var("int32", init=begin)
    high = T.alloc_var("int32", init=end)
    while low < high:
        middle = (low + high) // 2
        if metadata[middle, 0] < column:
            low = middle + 1
        else:
            high = middle
    return low


@T.macro
def bit_positions(bits, row, index, words, scan, offsets, carry, thread):
    word = T.alloc_var(
        "uint32", init=T.if_then_else(index < words, bits[row, index], T.uint32(0))
    )
    block_scan(T.int32(T.popcount(word)), scan, offsets, thread, 128)
    at = T.alloc_var("int32", init=carry[0] + offsets[0])
    return word, at


(
    dim_arena,
    dim_bodies,
    dim_cap,
    dim_capacity,
    dim_coefficients,
    dim_geometry_n,
    dim_joint_entries,
    dim_joints,
    dim_material_column_count,
    dim_ni,
    dim_nodes,
    dim_partitions,
    dim_row_arena,
    dim_soft,
    dim_tasks,
    dim_units,
) = T.dynamic(
    "arena_size bodies cap capacity coefficient_count geometry_n joint_entries joints material_column_count ni nodes partitions row_arena_size soft tasks units"
)
n, nodes, cap = dim_geometry_n, dim_nodes, dim_cap


(
    numeric_dim_bodies,
    numeric_dim_cap,
    numeric_dim_capacity,
    numeric_dim_chunks,
    numeric_dim_coefficients,
    numeric_dim_contact_fields,
    numeric_dim_elements,
    numeric_dim_geometry_n,
    numeric_dim_incidence,
    numeric_dim_joint_entries,
    numeric_dim_joint_rows,
    numeric_dim_joints,
    numeric_dim_nf,
    numeric_dim_ni,
    numeric_dim_nodes,
    numeric_dim_planes,
    numeric_dim_proxies,
    numeric_dim_soft,
    numeric_dim_sources,
    numeric_dim_tasks,
) = T.dynamic(
    "bodies cap capacity chunks coefficient_count contact_fields elements geometry_n incidence joint_entries joint_rows joints nf ni nodes planes proxies soft sources tasks"
)


membrane_history, bending_history = T.dynamic("membrane_history bending_history")


@dataclass(frozen=True)
class SupportLayoutData:
    body_parts: int
    n: PrimExpr
    nodes: int | PrimExpr
    cap: PrimExpr
    words: int | PrimExpr
    jobs: int | PrimExpr
    tasks: PrimExpr
    indices_only: bool


class AssemblyStage(Enum):
    numeric_enabled = auto()
    tasks_enabled = auto()
    factors_enabled = auto()
    contact_enabled = auto()
    body_enabled = auto()




class AssemblyAlgo:
    _aot_prune_unused = True

    def __init__(self):
        self.data = AssemblyData()

    @partialmethod
    @T.macro
    def support_word(self, body, word, soft, body_parts=2):
        bits = T.alloc_var("uint32", init=0)
        for part in T.unroll(body_parts):
            column = soft + body_parts * body + part
            if column // 32 == word:
                bits |= T.uint32(1) << (column % 32)
        for at in T.serial(self.joints.offsets[body + 1] - self.joints.offsets[body]):
            entry = self.joints.entries[self.joints.offsets[body] + at]
            peer = self.joints.ids[entry // 2, 1 - entry % 2]
            if peer >= 0:
                for part in T.unroll(body_parts):
                    column = soft + body_parts * peer + part
                    if column // 32 == word:
                        bits |= T.uint32(1) << (column % 32)
        return bits

    @partialmethod
    @T.macro
    def collect_lever(self, lever_data, contact, index, slot, body, analytic, body_dofs=6):
        point = T.alloc_local((3,), "float32")
        lever_data.weight[0], lever_data.first[0], lever_data.present[0] = 0, 4, 0
        for k in T.unroll(3):
            lever_data.lever[k] = 0
        for corner in T.unroll(4):
            if len(contact.ids.shape) == 3:
                vertex = contact.ids[0, corner, index]
                weight = contact.weights[0, corner, index]
            else:
                vertex = contact.ids[corner, index]
                weight = contact.weights[corner, index]
            if vertex >= 0:
                if (
                    self.integration.integers[
                        0, self.integration.integers[0, Field.vertex_body] + vertex
                    ]
                    == body
                ):
                    lever_data.weight[0] += weight
                    lever_data.first[0] = T.min(lever_data.first[0], corner)
                    lever_data.present[0] = 1
                    if body_dofs == 12:
                        soft = self.integration.positions.shape[1] - self.body.points.shape[0]
                        for k in T.unroll(3):
                            point[k] = self.body.points[vertex - soft, k, 0]
                            if analytic:
                                if self.contact_history.data[0, 16 + corner, slot] > 0:
                                    point[k] = self.contact_history.data[
                                        0, 20 + 3 * corner + k, slot
                                    ]
                            lever_data.lever[k] += point[k] * weight
                    else:
                        contact_point(self, slot, corner, vertex, point, analytic)
                        for k in T.unroll(3):
                            lever_data.lever[k] += (
                                point[k] - self.body.trial[0, body, k]
                            ) * weight






    @partialmethod
    @T.macro
    def order_sources(owner, begin, end, thread, numeric=False):
        contacts = owner.contact_history
        width = T.alloc_var("int32", init=1)
        parity = T.alloc_var("int32", init=0)
        while width < end - begin:
            for at in T.serial(begin + thread, end, step=128):
                relative = at - begin
                base = relative // (2 * width) * (2 * width)
                right = relative - base >= width
                start = begin + base + T.if_then_else(right, 0, width)
                low = T.alloc_var("int32", init=start)
                high = T.alloc_var("int32", init=T.min(start + width, end))
                value = T.if_then_else(
                    parity == 0, owner.local.births[0, at], contacts.order_work[0, at]
                )
                while low < high:
                    middle = (low + high) // 2
                    other = T.if_then_else(
                        parity == 0,
                        owner.local.births[0, middle],
                        contacts.order_work[0, middle],
                    )
                    before = (
                        contacts.order_rank[0, other] < contacts.order_rank[0, value]
                        if numeric
                        else source_less(other, value, contacts.keys)
                    )
                    if before:
                        low = middle + 1
                    else:
                        high = middle
                destination = begin + base + (relative - base) % width + low - start
                if parity == 0:
                    contacts.order_work[0, destination] = value
                else:
                    owner.local.births[0, destination] = value
            T.sync_threads()
            width *= 2
            parity = 1 - parity
        if parity != 0:
            for at in T.serial(begin + thread, end, step=128):
                owner.local.births[0, at] = contacts.order_work[0, at]
        T.sync_threads()

    @partialmethod
    @T.macro
    def balance_partitions(self, thread):
        s = self.data
        soft, nodes, body_parts = self.data.soft, self._layout.nodes, self._layout.body_parts
        units = s.partition_prefix.shape[0] - 1
        blocks = s.bounds.shape[0] - 1
        scan = T.alloc_shared((8,), "int32")
        candidate = T.alloc_shared((s.bounds.shape[0],), "int32")
        offsets = T.alloc_local((2,), "int32")
        carry = T.alloc_var("int32", init=0)
        for start in T.serial(0, units, step=256):
            unit = start + thread
            weight = T.alloc_var("int32", init=0)
            if unit < units:
                row = T.min(unit, soft) + body_parts * T.max(unit - soft, 0)
                weight = 1 + s.degrees[row]
                if unit >= soft:
                    for part in T.unroll(1, body_parts):
                        weight += 1 + s.degrees[row + part]
            block_scan(weight, scan, offsets, thread, 256)
            if unit < units:
                s.partition_prefix[unit] = carry + offsets[0]
            carry += offsets[1]
        if thread == 0:
            s.partition_prefix[units] = carry
        T.sync_threads()
        old_max = T.alloc_var("int32", init=0)
        for part in T.serial(thread, blocks, step=256):
            begin, end = s.bounds[part] // 3, s.bounds[part + 1] // 3
            a = T.min(begin, soft) + T.max(begin - soft, 0) // body_parts
            b = T.min(end, soft) + T.max(end - soft, 0) // body_parts
            old_max = T.max(old_max, s.partition_prefix[b] - s.partition_prefix[a])
        for level in T.unroll(5):
            old_max = T.max(old_max, T.shfl_down(old_max, 16 >> level))
        if thread % 32 == 0:
            scan[thread // 32] = old_max
        T.sync_threads()
        if thread == 0:
            for warp in T.unroll(8):
                old_max = T.max(old_max, scan[warp])
            scan[0] = old_max
        T.sync_threads()
        # No partition can beat the mean. Avoid boundary searches when even this
        # lower bound cannot cover the required improvement.
        if thread == 0 and T.int64(scan[0]) * 7 * blocks >= T.int64(carry) * 8:
            candidate[0] = 0
            candidate[blocks] = units
            previous = T.alloc_var("int32", init=0)
            new_max = T.alloc_var("int32", init=0)
            for part in T.serial(1, blocks + 1):
                boundary = T.alloc_var("int32", init=units)
                if part < blocks:
                    target = T.int32(T.int64(carry) * part // blocks)
                    low = T.alloc_var("int32", init=previous)
                    high = T.alloc_var("int32", init=units)
                    while low < high:
                        middle = (low + high) // 2
                        if s.partition_prefix[middle] < target:
                            low = middle + 1
                        else:
                            high = middle
                            # Keep complete body preconditioners within each resident block.
                    first = T.min(previous, soft) + body_parts * T.max(
                        previous - soft, 0
                    )
                    lower = T.max(0, nodes - 96 * (blocks - part))
                    upper = T.min(nodes, first + 96)
                    lower_unit = T.min(lower, soft) + T.ceildiv(
                        T.max(lower - soft, 0), body_parts
                    )
                    upper_unit = (
                        T.min(upper, soft) + T.max(upper - soft, 0) // body_parts
                    )
                    boundary = T.max(
                        T.max(previous, lower_unit), T.min(low, upper_unit)
                    )
                    candidate[part] = boundary
                new_max = T.max(
                    new_max, s.partition_prefix[boundary] - s.partition_prefix[previous]
                )
                previous = boundary
            if T.int64(new_max) * 8 <= T.int64(old_max) * 7:
                for part in T.serial(1, blocks):
                    unit = candidate[part]
                    s.bounds[part] = 3 * (
                        T.min(unit, soft) + body_parts * T.max(unit - soft, 0)
                    )

    def configure(self, indices_only, body_dofs, jobs):

        self.integration = IntegrationData.native(1, n, 0, ni=dim_ni, status=True)
        self.cursor = T.Tensor((1, n), "int32")
        self.vertex_degrees = T.Tensor((1, n + 1), "int32")
        self.contact_history = ContactHistoryData.__new__(ContactHistoryData)
        self.contact_history.control = T.Tensor((1, 4), "int32")
        self._layout = SupportLayoutData(
            body_parts=body_dofs // 3,
            n=n,
            nodes=0 if indices_only else nodes,
            cap=cap,
            words=T.ceildiv(0 if indices_only else nodes, 32),
            jobs=jobs,
            tasks=dim_tasks,
            indices_only=indices_only,
        )

    def _configure_retire(self, indices_only=False, body_dofs=6):
        self.configure(indices_only, body_dofs, T.min(128, T.ceildiv(cap, 128)))
        self.data.contact_sources = T.Tensor((1, 8 * cap), 'int32')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.contact_history.order_rank = T.Tensor((1, 4 * cap), "int32")
        self.contact_history.previous = T.Tensor((1, cap), "int32")
        self.contact_history.seen = T.Tensor((1, cap), "int32")
        self.contact_history.free = T.Tensor((1, cap), "int32")
        self.contact_history.free_count = T.Tensor((1,), "int32")

    @variants(
        (False, 6),
        (False, 12),
        (True,),
        policy="grouped_jit",
        state=_configure_retire,
        bind=True,
        selected=True,
    )
    def retire(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=128) as block:
            thread = T.get_thread_binding()
            for row in T.serial(
                block * 128 + thread,
                self.contact_history.control[0, 1],
                step=self._layout.jobs * 128,
            ):
                slot = self.contact_history.previous[0, row]
                if (
                    self.contact_history.seen[0, slot]
                    != self.contact_history.control[0, 0]
                ):
                    rekey = (
                        self.contact_history.seen[0, slot]
                        == -self.contact_history.control[0, 0]
                    )
                    for corner in T.unroll(4):
                        at = self.contact_history.order_rank[0, 4 * slot + corner]
                        if at >= 0:
                            self.data.contact_sources[0, at] = -1
                        self.contact_history.order_rank[0, 4 * slot + corner] = -1
                    if rekey:
                        self.contact_history.seen[0, slot] = (
                            self.contact_history.control[0, 0]
                        )
                    else:
                        at = T.atomic_add(
                            self.contact_history.free_count[0], 1, return_prev=True
                        )
                        if at < self._layout.cap:
                            self.contact_history.free[0, at] = slot
                        else:
                            T.atomic_or(self.integration.status[0, 2], 1)
                    T.atomic_or(self.contact_history.control[0, 3], 1)

    def _configure_reset(self, indices_only=False, body_dofs=6):
        soft = Var("soft", "int32")
        self.configure(
            indices_only,
            body_dofs,
            T.ceildiv(
                T.max(
                    n,
                    ((0 if indices_only else nodes) - soft)
                    * T.ceildiv(0 if indices_only else nodes, 32),
                ),
                128,
            ),
        )
        self.data.soft = soft
        self.contact_history.order_offsets = T.Tensor((1, 2 * n), "int32")
        self.local = CompactLocalData.native_contact(1, n)
        self.data.contact_ends = T.Tensor((1, n), 'int32')
        self.data.bits = T.Tensor((nodes, (nodes + 31) // 32), 'uint32')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        if not indices_only:
            self.joints = JointData.native_topology(
                dim_bodies, dim_joints, dim_joint_entries
            )
        if indices_only:
            self.data.bits = None

    @variants(
        (False, 6),
        (False, 12),
        (True,),
        policy="grouped_jit",
        state=_configure_reset,
        bind=True,
        selected=True,
    )
    def reset(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=128) as block:
            thread = T.get_thread_binding()
            if (
                self.contact_history.control[0, 3] != 0
                or self.contact_history.control[0, 0] == 1
            ):
                at = block * 128 + thread
                if at < self._layout.n:
                    self.cursor[0, at] = 0
                    self.contact_history.order_offsets[0, at] = (
                        self.local.contact_offsets[0, at]
                    )
                    self.contact_history.order_offsets[0, self._layout.n + at] = (
                        self.data.contact_ends[0, at]
                    )
                if (
                    not self._layout.indices_only
                    and at < (self._layout.nodes - self.data.soft) * self._layout.words
                ):
                    word = at % self._layout.words
                    row = self.data.soft + at // self._layout.words
                    self.data.bits[row, word] = self.support_word(
                        (row - self.data.soft) // self._layout.body_parts,
                        word,
                        self.data.soft,
                        self._layout.body_parts,
                    )

    def _configure_counts(self, indices_only=False, body_dofs=6):
        self.configure(indices_only, body_dofs, 1)
        self.data.contact_ends = T.Tensor((1, n), 'int32')
        self.data.reserve = T.Tensor((4 * n,), 'int32')
        self.data.arena = T.Tensor((dim_arena,), 'int8')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.data.contact_pool = Var("pool", "int32")
        self.contact_history.order_work = T.Tensor((1, 8 * cap), "int32")
        self.local = CompactLocalData.native_contact(1, n)
        self.plane = PlaneStateData(counts=T.Tensor((1,), "int32"))

    @variants(
        (False, 6),
        (False, 12),
        (True,),
        policy="grouped_jit",
        state=_configure_counts,
        bind=True,
        selected=True,
    )
    def counts(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=256) as block:
            thread = T.get_thread_binding()
            scan = T.alloc_shared((8,), "int32")
            carry = T.alloc_shared((1,), "int32")
            requests = T.alloc_shared((1,), "int32")
            offsets = T.alloc_local((2,), "int32")
            allocated = T.alloc_local((1,), "int32")
            if thread == 0:
                self.integration.integers[0, 2] = T.min(
                    self.integration.status[0, 0], self._layout.cap
                )
                self.integration.integers[0, 3] = T.min(
                    self.integration.status[0, 1], self._layout.cap
                )
                if (
                    self.integration.status[0, 1] + self.plane.counts[0]
                    > self._layout.cap
                ):
                    T.atomic_or(self.integration.status[0, 2], 1)
            if (
                self.contact_history.control[0, 3] != 0
                or self.contact_history.control[0, 0] == 1
            ) and self.integration.status[0, 2] == 0:
                if thread == 0:
                    carry[0], requests[0] = (0, 0)
                T.sync_threads()
                for first in T.serial(0, self._layout.n, step=256):
                    vertex = first + thread
                    value = T.if_then_else(
                        vertex < self._layout.n, self.vertex_degrees[0, vertex + 1], 0
                    )
                    block_scan(value, scan, offsets, thread, 256)
                    if vertex < self._layout.n:
                        self.data.reserve[3 * self._layout.n + vertex] = (
                            carry[0] + offsets[0]
                        )
                        self.data.contact_ends[0, vertex] = (
                            self.local.contact_offsets[0, vertex] + value
                        )
                    resize = vertex < self._layout.n and (
                        self.data.reserve[2 * self._layout.n + vertex] > 0
                        or value > self.data.reserve[vertex]
                    )
                    mask = T.uint32(T.ballot_sync(resize))
                    start = T.alloc_var("int32", init=0)
                    if thread % 32 == 0 and mask != 0:
                        start = T.atomic_add(
                            requests[0], T.int32(T.popcount(mask)), return_prev=True
                        )
                    start = T.shfl_sync(start, 0)
                    if resize:
                        at = start + T.int32(
                            T.popcount(
                                mask & (T.uint32(1) << thread % 32) - T.uint32(1)
                            )
                        )
                        if at < 8 * self._layout.cap:
                            self.contact_history.order_work[0, at] = vertex
                        else:
                            T.atomic_or(self.integration.status[0, 2], 1)
                    T.sync_threads()
                    if thread == 0:
                        carry[0] += offsets[1]
                    T.sync_threads()
                if thread == 0:
                    self.local.contact_offsets[0, self._layout.n] = carry[0]
                    if carry[0] > 4 * self._layout.cap:
                        T.atomic_or(self.integration.status[0, 2], 1)
                T.sync_threads()
                if self.integration.status[0, 2] == 0 and thread < 32:
                    for first in T.serial(0, requests[0], step=32):
                        vertex = T.if_then_else(
                            first + thread < requests[0],
                            self.contact_history.order_work[0, first + thread],
                            self._layout.n,
                        )
                        size = T.if_then_else(
                            vertex < self._layout.n,
                            self.data.reserve[2 * self._layout.n + vertex],
                            0,
                        )
                        pending = T.alloc_var(
                            "uint32", init=T.uint32(T.ballot_sync(size > 0))
                        )
                        while pending != 0:
                            lane = T.__ffs(pending) - 1
                            pending &= pending - T.uint32(1)
                            base = T.shfl_sync(
                                T.if_then_else(
                                    vertex < self._layout.n,
                                    self.data.reserve[self._layout.n + vertex],
                                    0,
                                ),
                                lane,
                            )
                            count = T.shfl_sync(size, lane)
                            if thread == 0:
                                arena_release(
                                    self.data.arena, self.data.contact_pool, 8, base, count
                                )
                        if size > 0:
                            self.data.reserve[2 * self._layout.n + vertex] = 0
                    for first in T.serial(0, requests[0], step=32):
                        vertex = T.if_then_else(
                            first + thread < requests[0],
                            self.contact_history.order_work[0, first + thread],
                            self._layout.n,
                        )
                        length = T.if_then_else(
                            vertex < self._layout.n,
                            self.vertex_degrees[0, vertex + 1],
                            0,
                        )
                        capacity = T.if_then_else(
                            vertex < self._layout.n, self.data.reserve[vertex], 0
                        )
                        resize = vertex < self._layout.n and length > capacity
                        pending = T.alloc_var(
                            "uint32", init=T.uint32(T.ballot_sync(resize))
                        )
                        while pending != 0:
                            lane = T.__ffs(pending) - 1
                            pending &= pending - T.uint32(1)
                            requested = T.shfl_sync(length, lane)
                            allocated[0] = 0
                            if thread == 0 and requested != 0:
                                arena_take(
                                    self.data.arena,
                                    self.data.contact_pool,
                                    8,
                                    requested,
                                    allocated,
                                )
                            base = T.shfl_sync(allocated[0], 0)
                            if thread == lane:
                                if base < 0:
                                    T.atomic_or(self.integration.status[0, 2], 1)
                                else:
                                    self.data.reserve[self._layout.n + vertex] = (
                                        self.local.contact_offsets[0, vertex]
                                    )
                                    self.data.reserve[2 * self._layout.n + vertex] = capacity
                                    self.data.reserve[vertex] = T.if_then_else(
                                        requested != 0,
                                        8 << size_order(T.ceildiv(requested, 8)),
                                        0,
                                    )
                                    self.local.contact_offsets[0, vertex] = base
                        if vertex < self._layout.n:
                            self.data.contact_ends[0, vertex] = (
                                self.local.contact_offsets[0, vertex] + length
                            )

    def _configure_emit(self, indices_only=False, body_dofs=6):
        self.configure(indices_only, body_dofs, 128)
        self.data.soft = Var("soft", "int32")
        self.contact_history.rows = T.Tensor((1, cap), "int32")
        self.contact_history.ids = T.Tensor((1, 4, cap), "int32")
        self.contact_history.order_rank = T.Tensor((1, 4 * cap), "int32")
        self.local = CompactLocalData.native_contact(1, n, cap, offsets=False)
        self.data.reserve = T.Tensor((4 * n,), 'int32')
        self.data.bits = T.Tensor((nodes, (nodes + 31) // 32), 'uint32')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        if indices_only:
            self.data.bits = None

    @variants(
        (False, 6),
        (False, 12),
        (True,),
        policy="grouped_jit",
        state=_configure_emit,
        bind=True,
        selected=True,
    )
    def emit(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=128) as block:
            thread = T.get_thread_binding()
            self.write_emit_rows(block, thread)

    @partialmethod
    @T.macro
    def write_emit_rows(self, block, thread):
        if (
            self.contact_history.control[0, 3] != 0
            or self.contact_history.control[0, 0] == 1
        ) and self.integration.status[0, 2] == 0:
            for row in T.serial(
                block * 128 + thread,
                T.min(self.integration.status[0, 1], self._layout.cap),
                step=128 * 128,
            ):
                slot = self.contact_history.rows[0, row]
                if slot >= 0:
                    ids = T.alloc_local((4,), "int32")
                    rigid = T.alloc_var("bool", init=False)
                    for corner in T.unroll(4):
                        ids[corner] = self.contact_history.ids[0, corner, slot]
                        rigid = rigid or ids[corner] >= self.data.soft
                    fresh = self.contact_history.order_rank[0, slot * 4] < 0
                    if fresh or rigid:
                        targets = T.alloc_local((4 * self._layout.body_parts,), "int32")
                        count = T.alloc_var("int32", init=0)
                        for corner in T.unroll(4):
                            vertex = ids[corner]
                            if vertex >= 0:
                                code = 4 * slot + corner
                                if (
                                    fresh
                                    and self.contact_history.order_rank[0, code] < 0
                                ):
                                    at = self.data.reserve[
                                        3 * self._layout.n + vertex
                                    ] + T.atomic_add(
                                        self.cursor[0, vertex],
                                        1,
                                        return_prev=True,
                                    )
                                    self.local.births[0, at] = code
                                if rigid and (not self._layout.indices_only):
                                    body = T.if_then_else(
                                        vertex < self.data.soft,
                                        -1,
                                        self.integration.integers[
                                            0,
                                            self.integration.integers[
                                                0, Field.vertex_body
                                            ]
                                            + vertex,
                                        ],
                                    )
                                    for part in T.serial(
                                        T.if_then_else(
                                            body < 0, 1, self._layout.body_parts
                                        )
                                    ):
                                        targets[count] = T.if_then_else(
                                            body < 0,
                                            vertex,
                                            self.data.soft
                                            + self._layout.body_parts * body
                                            + part,
                                        )
                                        count += 1
                        if not self._layout.indices_only:
                            for a in T.serial(count):
                                node = targets[a]
                                duplicate = T.alloc_var("bool", init=False)
                                for k in T.serial(a):
                                    duplicate = duplicate or targets[k] == node
                                if node >= self.data.soft and (not duplicate):
                                    for b in T.serial(count):
                                        column = targets[b]
                                        word = column // 32
                                        if column != node:
                                            prior = T.alloc_var("bool", init=False)
                                            for k in T.serial(b):
                                                prior = prior or (
                                                    targets[k] // 32 == word
                                                    and targets[k] != node
                                                )
                                            if not prior:
                                                bits = T.alloc_var("uint32", init=0)
                                                for k in T.serial(b, count):
                                                    if (
                                                        targets[k] // 32 == word
                                                        and targets[k] != node
                                                    ):
                                                        bits |= (
                                                            T.uint32(1)
                                                            << targets[k] % 32
                                                        )
                                                T.atomic_or(self.data.bits[node, word], bits)

    def _configure_order(self, indices_only=False, body_dofs=6):
        self.configure(indices_only, body_dofs, T.max(n, 0 if indices_only else nodes))
        self.data.soft = Var("soft", "int32")
        self.local = CompactLocalData.native_contact(1, n, cap)
        self.data.contact_ends = T.Tensor((1, n), 'int32')
        self.data.reserve = T.Tensor((4 * n,), 'int32')
        self.data.degrees = T.Tensor((nodes,), 'int32')
        self.data.contact_sources = T.Tensor((1, 8 * cap), 'int32')
        self.data.bits = T.Tensor((nodes, (nodes + 31) // 32), 'uint32')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.contact_history.ids = T.Tensor((1, 4, cap), "int32")
        self.contact_history.order_rank = T.Tensor((1, 4 * cap), "int32")
        self.contact_history.keys = T.Tensor((1, 2, cap), "int32")
        self.contact_history.order_work = T.Tensor((1, 8 * cap), "int32")
        self.contact_history.order_offsets = T.Tensor((1, 2 * n), "int32")
        self.material = (
            None
            if indices_only
            else MaterialConnectivityData(
                rows=T.Tensor((dim_soft + 1,), "int32"),
                columns=T.Tensor((dim_material_column_count,), "int32"),
            )
        )
        if indices_only:
            self.data.degrees = None
            self.data.bits = None

    @variants(
        (False, 6),
        (False, 12),
        (True,),
        policy="grouped_jit",
        state=_configure_order,
        bind=True,
        selected=True,
    )
    def order(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=128) as block:
            thread = T.get_thread_binding()
            self.write_order_rows(block, thread)

    @partialmethod
    @T.macro
    def write_order_rows(self, block, thread):
        bits = T.alloc_shared((T.max(1, self._layout.words),), "uint32")
        scratch = T.alloc_shared((4,), "int32")
        kept = T.alloc_shared((1,), "int32")
        scan = T.alloc_local((2,), "int32")
        if (
            self.contact_history.control[0, 3] != 0
            or self.contact_history.control[0, 0] == 1
        ) and self.integration.status[0, 2] == 0:
            row = block
            changed = row < self._layout.n and (
                self.contact_history.control[0, 0] <= 1
                or self.cursor[0, row] > 0
                or self.data.contact_ends[0, row] - self.local.contact_offsets[0, row]
                != self.contact_history.order_offsets[0, self._layout.n + row]
                - self.contact_history.order_offsets[0, row]
            )
            rebuild = not self._layout.indices_only and row < self.data.soft and changed
            if changed:
                begin, births = (
                    self.local.contact_offsets[0, row],
                    self.cursor[0, row],
                )
                old_begin, old_end = (
                    self.contact_history.order_offsets[0, row],
                    self.contact_history.order_offsets[0, self._layout.n + row],
                )
                temporary = self.data.reserve[3 * self._layout.n + row]
                if thread == 0:
                    kept[0] = 0
                T.sync_threads()
                for base in T.serial(old_begin, old_end, step=128):
                    code = T.if_then_else(
                        base + thread < old_end,
                        self.data.contact_sources[0, base + thread],
                        -1,
                    )
                    block_scan(T.int32(code >= 0), scratch, scan, thread, 128)
                    if code >= 0:
                        self.contact_history.order_work[
                            0, 4 * self._layout.cap + temporary + kept[0] + scan[0]
                        ] = code
                    T.sync_threads()
                    if thread == 0:
                        kept[0] += scan[1]
                    T.sync_threads()
                if births > 0:
                    self.order_sources(temporary, temporary + births, thread)
                for j in T.serial(thread, kept[0] + births, step=128):
                    old = j < kept[0]
                    own = T.if_then_else(old, j, j - kept[0])
                    code = T.if_then_else(
                        old,
                        self.contact_history.order_work[
                            0, 4 * self._layout.cap + temporary + own
                        ],
                        self.local.births[0, temporary + own],
                    )
                    low = T.alloc_var("int32", init=0)
                    high = T.alloc_var(
                        "int32", init=T.if_then_else(old, births, kept[0])
                    )
                    while low < high:
                        middle = (low + high) // 2
                        other = T.if_then_else(
                            old,
                            self.local.births[0, temporary + middle],
                            self.contact_history.order_work[
                                0, 4 * self._layout.cap + temporary + middle
                            ],
                        )
                        before = source_less(other, code, self.contact_history.keys)
                        if before:
                            low = middle + 1
                        else:
                            high = middle
                    at = begin + own + low
                    self.data.contact_sources[0, at] = code
                    self.contact_history.order_rank[0, code] = at
            if not self._layout.indices_only:
                if rebuild:
                    for word in T.serial(thread, self._layout.words, step=128):
                        bits[word] = T.uint32(0)
                    T.sync_threads()
                    for j in T.serial(
                        self.material.rows[row] + thread,
                        self.material.rows[row + 1],
                        step=128,
                    ):
                        column = self.material.columns[j]
                        if column != row:
                            T.atomic_or(bits[column // 32], T.uint32(1) << column % 32)
                    for at in T.serial(
                        self.local.contact_offsets[0, row] + thread,
                        self.data.contact_ends[0, row],
                        step=128,
                    ):
                        slot = self.data.contact_sources[0, at] // 4
                        for corner in T.unroll(4):
                            vertex = self.contact_history.ids[0, corner, slot]
                            if vertex >= 0:
                                body = T.if_then_else(
                                    vertex < self.data.soft,
                                    -1,
                                    self.integration.integers[
                                        0,
                                        self.integration.integers[0, Field.vertex_body]
                                        + vertex,
                                    ],
                                )
                                if body < 0:
                                    if vertex != row:
                                        T.atomic_or(
                                            bits[vertex // 32],
                                            T.uint32(1) << vertex % 32,
                                        )
                                else:
                                    for part in T.unroll(self._layout.body_parts):
                                        column = (
                                            self.data.soft
                                            + self._layout.body_parts * body
                                            + part
                                        )
                                        T.atomic_or(
                                            bits[column // 32],
                                            T.uint32(1) << column % 32,
                                        )
                    T.sync_threads()
                    for word in T.serial(thread, self._layout.words, step=128):
                        self.data.bits[row, word] = bits[word]
                if not self._layout.indices_only and (
                    rebuild or (row >= self.data.soft and row < self._layout.nodes)
                ):
                    count = T.alloc_var("int32", init=0)
                    for word in T.serial(thread, self._layout.words, step=128):
                        count += T.int32(T.popcount(self.data.bits[row, word]))
                    for level in T.unroll(5):
                        count += T.shfl_down(count, 16 >> level)
                    if thread % 32 == 0:
                        scratch[thread // 32] = count
                    T.sync_threads()
                    if thread == 0:
                        self.data.degrees[row] = ~(
                            scratch[0] + scratch[1] + scratch[2] + scratch[3]
                        )

    def _configure_prefix(self, indices_only=False, body_dofs=6):
        self.configure(indices_only, body_dofs, 1)
        self.data.rows = T.Tensor((4 * nodes + 1,), 'int32')
        self.data.degrees = T.Tensor((nodes,), 'int32')
        self.data.row_arena = T.Tensor((dim_row_arena,), 'int8')
        self.data.active = T.Tensor((dim_soft + 1,), 'int32')
        self.data.bounds = T.Tensor((dim_partitions + 1,), 'int32')
        self.data.partition_prefix = T.Tensor((dim_units + 1,), 'int32')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.data.row_pool = Var("pool", "int32")
        self.data.soft = Var("soft", "int32")

    @variants(
        (False, 6),
        (False, 12),
        policy="grouped_jit",
        state=_configure_prefix,
        bind=AssemblyStage.numeric_enabled,
        selected=True,
    )
    def prefix(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=256) as block:
            thread = T.get_thread_binding()
            if thread == 0:
                self.data.active[0] = 0
            allocated = T.alloc_local((1,), "int32")
            if self.integration.status[0, 2] != 0:
                if thread == 0:
                    T.atomic_add(self.data.diagnostic[0, 0], 1)
            elif (
                self.contact_history.control[0, 3] != 0
                or self.contact_history.control[0, 0] <= 1
            ):
                grow = T.alloc_var("bool", init=False)
                changed = T.alloc_var("bool", init=False)
                for row in T.serial(thread, self._layout.nodes, step=256):
                    dirty = (
                        self.data.degrees[row] < 0 or self.contact_history.control[0, 0] <= 1
                    )
                    self.data.rows[4 * row + 3] = T.int32(dirty)
                    if self.data.degrees[row] < 0:
                        self.data.degrees[row] = ~self.data.degrees[row]
                    if self.data.bounds.shape[0] > 2:
                        changed = (
                            changed
                            or self.data.degrees[row]
                            != self.data.rows[4 * row + 1] - self.data.rows[4 * row]
                        )
                    grow = grow or self.data.degrees[row] > self.data.rows[4 * row + 2]
                    self.data.rows[4 * row + 1] = self.data.rows[4 * row] + self.data.degrees[row]
                changing = T.alloc_var("int32", init=0)
                if self.data.bounds.shape[0] > 2:
                    changing = T.syncthreads_or(changed)
                growing = T.syncthreads_or(grow)
                if growing != 0 and thread < 32:
                    for first in T.serial(0, self._layout.nodes, step=32):
                        row = first + thread
                        count = T.if_then_else(
                            row < self._layout.nodes, self.data.degrees[row], 0
                        )
                        capacity = T.if_then_else(
                            row < self._layout.nodes, self.data.rows[4 * row + 2], 0
                        )
                        pending = T.alloc_var(
                            "uint32",
                            init=T.uint32(
                                T.ballot_sync(
                                    row < self._layout.nodes and count > capacity
                                )
                            ),
                        )
                        while pending != 0:
                            lane = T.__ffs(pending) - 1
                            pending &= pending - T.uint32(1)
                            target, size, old = (
                                T.shfl_sync(row, lane),
                                T.shfl_sync(count, lane),
                                T.shfl_sync(capacity, lane),
                            )
                            if thread == 0:
                                unit = T.min(8, self.data.row_pool)
                                if old != 0:
                                    arena_release(
                                        self.data.row_arena,
                                        self.data.row_pool,
                                        unit,
                                        self.data.rows[4 * target],
                                        old,
                                    )
                                allocated[0] = 0
                                if size != 0:
                                    arena_take(
                                        self.data.row_arena,
                                        self.data.row_pool,
                                        unit,
                                        size,
                                        allocated,
                                    )
                                if allocated[0] < 0:
                                    T.atomic_add(self.data.diagnostic[0, 0], 1)
                                else:
                                    self.data.rows[4 * target] = allocated[0]
                                    self.data.rows[4 * target + 2] = T.if_then_else(
                                        size != 0,
                                        unit << size_order(T.ceildiv(size, unit)),
                                        0,
                                    )
                        T.sync_warp()
                        if row < self._layout.nodes:
                            self.data.rows[4 * row + 1] = self.data.rows[4 * row] + count
                if self.data.bounds.shape[0] > 2 and changing != 0:
                    self.balance_partitions(thread)

    def _configure_columns(self, indices_only=False, body_dofs=6):
        self.configure(indices_only, body_dofs, nodes)
        self.data.rows = T.Tensor((4 * nodes + 1,), 'int32')
        self.data.metadata = T.Tensor((dim_capacity, 2), 'int32')
        self.data.reserve = T.Tensor((4 * n,), 'int32')
        self.data.bits = T.Tensor((nodes, (nodes + 31) // 32), 'uint32')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.data.soft = Var("soft", "int32")
        self.data.tasks = Var("tasks", "int32")
        self.local = CompactLocalData.native_contact(1, n, cap, offsets=False)
        self.contact_history.ids = T.Tensor((1, 4, cap), "int32")
        self.contact_history.weights = T.Tensor((1, 4, cap), "float32")
        self.contact_history.numeric_slots = T.Tensor((1, cap + 1), "int32")
        self.contact_history.numeric_counts = T.Tensor((1, n + 1), "int32")

    @variants(
        (False, 6),
        (False, 12),
        policy="grouped_jit",
        state=_configure_columns,
        bind=AssemblyStage.numeric_enabled,
        selected=True,
    )
    def columns(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=128) as block:
            thread = T.get_thread_binding()
            scan = T.alloc_shared((4,), "int32")
            carry = T.alloc_shared((1,), "int32")
            offsets = T.alloc_local((2,), "int32")
            row = block
            if self.data.diagnostic[0, 0] == 0:
                for at in T.serial(
                    block * 128 + thread,
                    self.contact_history.numeric_slots[0, self._layout.cap],
                    step=self._layout.nodes * 128,
                ):
                    slot = self.contact_history.numeric_slots[0, at]
                    for corner in T.unroll(4):
                        vertex = self.contact_history.ids[0, corner, slot]
                        if (
                            vertex >= 0
                            and vertex < self.data.soft
                            and (self.contact_history.weights[0, corner, slot] != 0)
                        ):
                            offset = T.atomic_add(
                                self.contact_history.numeric_counts[0, vertex + 1],
                                1,
                                return_prev=True,
                            )
                            self.local.births[
                                0, self.data.reserve[3 * self._layout.n + vertex] + offset
                            ] = 4 * slot + corner
            if (
                self.data.diagnostic[0, 0] == 0
                and (
                    self.contact_history.control[0, 3] != 0
                    or self.contact_history.control[0, 0] <= 1
                )
                and (self.data.rows[4 * row + 3] & 1 != 0)
            ):
                if thread == 0:
                    carry[0] = self.data.rows[4 * row]
                T.sync_threads()
                rigid = self._layout.nodes - self.data.soft
                full_floats = 9 * (self.data.tasks + self._layout.nodes * rigid) + 1 & ~1
                for base in T.serial(0, self._layout.words, step=128):
                    initial_word, initial_at = bit_positions(
                        self.data.bits,
                        row,
                        base + thread,
                        self._layout.words,
                        scan,
                        offsets,
                        carry,
                        thread,
                    )
                    word = T.alloc_var("uint32", init=initial_word)
                    at = T.alloc_var("int32", init=initial_at)
                    while word != 0:
                        column = (base + thread) * 32 + T.__ffs(word) - 1
                        word &= word - T.uint32(1)
                        self.data.metadata[at, 0] = column
                        if row < self.data.soft and column > row and (column < self.data.soft):
                            T.atomic_or(self.data.rows[4 * column + 3], 2)
                        if column >= row:
                            full = column >= self.data.soft
                            offset = T.if_then_else(
                                full,
                                9 * (self.data.tasks + row * rigid + column - self.data.soft),
                                full_floats + 6 * at,
                            )
                            self.data.metadata[at, 1] = offset << 2 | T.if_then_else(
                                full, 0, 2
                            )
                        at += 1
                    T.sync_threads()
                    if thread == 0:
                        carry[0] += offsets[1]
                    T.sync_threads()

    def _configure_destinations(self, indices_only=False, body_dofs=6):
        self.configure(indices_only, body_dofs, T.ceildiv(dim_tasks, 128))
        self.data.rows = T.Tensor((4 * nodes + 1,), 'int32')
        self.data.metadata = T.Tensor((dim_capacity, 2), 'int32')
        self.data.destinations = T.Tensor((dim_tasks, 6), 'int32')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.material = MaterialConnectivityData(
            pairs=T.Tensor((dim_tasks, 2), "int32")
        )

    @variants(
        (False, 6),
        (False, 12),
        policy="grouped_jit",
        state=_configure_destinations,
        bind=AssemblyStage.tasks_enabled,
        selected=True,
    )
    def destinations(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=128) as block:
            thread = T.get_thread_binding()
            k = block * 128 + thread
            if (
                self.data.diagnostic[0, 0] == 0
                and (
                    self.contact_history.control[0, 3] != 0
                    or self.contact_history.control[0, 0] <= 1
                )
                and (k < self._layout.tasks)
            ):
                vertex, peer = (self.material.pairs[k, 0], self.material.pairs[k, 1])
                if self.data.rows[4 * vertex + 3] & 1 != 0:
                    at = T.alloc_var("int32", init=-1)
                    if vertex != peer:
                        at = find_column(
                            self.data.metadata,
                            self.data.rows[4 * vertex],
                            self.data.rows[4 * vertex + 1],
                            peer,
                        )
                    if vertex != peer and (
                        at == self.data.rows[4 * vertex + 1] or self.data.metadata[at, 0] != peer
                    ):
                        T.atomic_add(self.data.diagnostic[0, 0], 1)
                    else:
                        if vertex != peer:
                            self.data.metadata[at, 1] = k * 9 << 2
                        for axis in T.unroll(3):
                            self.data.destinations[k, axis] = T.if_then_else(
                                vertex == peer,
                                -(vertex * 3 + axis) - 1,
                                (self.data.metadata[at, 1] >> 2) + axis * 3,
                            )
                            self.data.destinations[k, axis + 3] = -1

    def _configure_references(self, indices_only=False, body_dofs=6):
        self.configure(indices_only, body_dofs, nodes)
        self.data.rows = T.Tensor((4 * nodes + 1,), 'int32')
        self.data.metadata = T.Tensor((dim_capacity, 2), 'int32')
        self.data.coefficients = T.Tensor((dim_coefficients,), 'float32')
        self.data.contact_ends = T.Tensor((1, n), 'int32')
        self.data.reserve = T.Tensor((4 * n,), 'int32')
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.data.soft = Var("soft", "int32")
        self.local = CompactLocalData.native_contact(1, n, cap)
        self.contact_history.numeric_counts = T.Tensor((1, n + 1), "int32")
        self.contact_history.order_work = T.Tensor((1, 8 * cap), "int32")
        self.contact_history.order_rank = T.Tensor((1, 4 * cap), "int32")

    @variants(
        (False, 6),
        (False, 12),
        policy="grouped_jit",
        state=_configure_references,
        bind=AssemblyStage.numeric_enabled,
        selected=True,
    )
    def references(self, indices_only=False, body_dofs=6):
        with T.Kernel(self._layout.jobs, threads=128) as block:
            thread = T.get_thread_binding()
            row = block
            if (
                self.data.diagnostic[0, 0] == 0
                and row < self.data.soft
                and (self.contact_history.numeric_counts[0, row + 1] > 1)
            ):
                begin = self.data.reserve[3 * self._layout.n + row]
                self.order_sources(
                    begin,
                    begin + self.contact_history.numeric_counts[0, row + 1],
                    thread,
                    numeric=True,
                )
            changed = (
                self.contact_history.control[0, 3] != 0
                or self.contact_history.control[0, 0] <= 1
            ) and self.data.rows[4 * row + 3] & 3 != 0
            empty = (
                row < self.data.soft
                and self.contact_history.numeric_counts[0, row + 1] == 0
                and (self.local.contact_offsets[0, row] != self.data.contact_ends[0, row])
            )
            if self.data.diagnostic[0, 0] == 0 and (changed or empty):
                for at in T.serial(
                    self.data.rows[4 * row] + thread,
                    self.data.rows[4 * row + 1],
                    step=128,
                ):
                    column = self.data.metadata[at, 0]
                    if empty and column > row:
                        reference = self.data.metadata[at, 1]
                        if reference & 2 != 0 or column >= self.data.soft:
                            for k in T.serial(T.if_then_else(reference & 2 != 0, 6, 9)):
                                self.data.coefficients[(reference >> 2) + k] = 0
                    if changed and column < row:
                        destination = find_column(
                            self.data.metadata,
                            self.data.rows[4 * column],
                            self.data.rows[4 * column + 1],
                            row,
                        )
                        if (
                            destination == self.data.rows[4 * column + 1]
                            or self.data.metadata[destination, 0] != row
                        ):
                            T.atomic_add(self.data.diagnostic[0, 0], 1)
                            self.data.metadata[at, 1] = 0
                        else:
                            self.data.metadata[at, 1] = self.data.metadata[destination, 1] | 1

    def _factors_native(self, tetrahedral=False):

        self._aot_prune_unused = False
        self.data.factors = T.Tensor((32, numeric_dim_elements), 'float32')
        self.data.forces = T.Tensor((12, numeric_dim_elements), 'float32')
        self.integration = IntegrationData.native(
            1, numeric_dim_geometry_n, numeric_dim_nf, ni=numeric_dim_ni, scalars=True
        )
        self.integration.aligned = T.Tensor((numeric_dim_geometry_n, 1, 4), "float32")
        self.local = CompactLocalData()
        self.local.prior0 = T.Tensor((membrane_history, 1, 4), "float32")
        self.local.prior1 = T.Tensor((bending_history, 1, 2), "float32")
        self.local.integration = self.integration
        self.local.plan = MaterialTopologyData(
            T.Tensor((numeric_dim_elements, 17), "uint32"), Var("membranes", "int32")
        )

    @variants(
        (False,),
        (True,),
        state=_factors_native,
        bind=AssemblyStage.factors_enabled,
        selected=True,
    )
    def factors(self, tetrahedral=False):
        state = self.local.integration
        with T.Kernel(T.ceildiv(numeric_dim_elements, 128), threads=128) as _block:
            element = _block * 128 + T.get_thread_binding()
            if element < numeric_dim_elements:
                dt = state.scalars[0, state.integers[0, Field.dt]]
                if element < self.local.plan.tri_count:
                    membrane_factors(self.data, self.local, element, dt)
                elif not tetrahedral or self.local.plan.elements[element, 4] == 1:
                    bending_factors(
                        self.data,
                        self.local,
                        element,
                        dt,
                        state.scalars[0, state.integers[0, Field.length_scale]],
                        tetrahedral,
                    )
                else:
                    tetrahedron_factors(self.data, self.local, element, dt)

    def _soft_bulk_native(self, tetrahedral=False):
        self.data.bulk_diagonal = T.Tensor((1, 3 * numeric_dim_nodes), "float32")
        self.data.factors = T.Tensor((32, numeric_dim_elements), "float32")
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.integration = IntegrationData.native(
            1, numeric_dim_geometry_n, numeric_dim_nf,
            ni=numeric_dim_ni, scalars=True,
        )
        self.material = MaterialConnectivityData(
            offsets=T.Tensor((numeric_dim_soft + 1,), "int32"),
            incidence=T.Tensor((numeric_dim_incidence,), "int32"),
        )
        self.local = CompactLocalData()
        self.local.plan = CompactMaterialData.__new__(CompactMaterialData)
        self.local.plan.tri_count = Var("membranes", "int32")

    @partialmethod
    @T.macro
    def soft_bulk_diagonal(self, vertex, tetrahedral=False):
        state = self.integration
        mass = state.scalars[0, state.integers[0, Field.particle_mass] + vertex]
        movable = (
            state.integers[0, state.integers[0, Field.particle_flags] + vertex] & 1
        ) != 0 and mass > 0
        h = T.alloc_local((3, 3), "float32")
        for i in T.unroll(3):
            for j in T.unroll(3):
                h[i, j] = 0.0
        if movable:
            for at in T.serial(self.material.offsets[vertex], self.material.offsets[vertex + 1]):
                code = self.material.incidence[at]
                factor_add(
                    self.data.factors, code // 4, code % 4, code % 4, h,
                    self.local.plan.tri_count, tetrahedral,
                )
        dt = state.scalars[0, state.integers[0, Field.dt]]
        for axis in T.unroll(3):
            value = T.alloc_var("float32", init=0.0)
            if movable:
                value = h[axis, axis] + mass / (dt * dt)
                if value <= 0 or not T.isfinite(value):
                    T.atomic_or(self.data.diagnostic[0, 0], 1)
            self.data.bulk_diagonal[0, 3 * vertex + axis] = value

    @variants((False,), (True,), state=_soft_bulk_native, bind=True, selected=True)
    def soft_bulk(self, tetrahedral=False):
        with T.Kernel(T.ceildiv(numeric_dim_soft, 128), threads=128) as block:
            vertex = block * 128 + T.get_thread_binding()
            if vertex < numeric_dim_soft and self.data.diagnostic[0, 0] == 0:
                self.soft_bulk_diagonal(vertex, tetrahedral)

    def _numeric_inputs(self):
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.data.rhs = T.Tensor((3 * numeric_dim_nodes,), "float32")
        self.integration = IntegrationData.native(
            1,
            numeric_dim_geometry_n,
            numeric_dim_nf,
            ni=numeric_dim_ni,
            scalars=True,
            positions=True,
        )

    def _numeric_body_data(self, body_dofs):
        from vertex_lab.model.body import RigidBodyStateData

        self.body = RigidBodyStateData.__new__(RigidBodyStateData)
        if body_dofs == 12:
            self.body.basis = T.Tensor((1, numeric_dim_bodies, 12, 12), "float32")
            self.body.points = T.Tensor((numeric_dim_proxies, 3, 1), "float32")
        else:
            self.body.trial = T.Tensor((1, numeric_dim_bodies, 7), "float32")

    def _numeric_material_native(self, analytic=False, body_dofs=6, tetrahedral=False):

        self._aot_prune_unused = False
        self.data.inverse = T.Tensor((3 * numeric_dim_nodes, body_dofs), 'float32')
        self.data.factors = T.Tensor((32, numeric_dim_elements), 'float32')
        self.data.forces = T.Tensor((12, numeric_dim_elements), 'float32')
        self.data.contact_ends = T.Tensor((1, numeric_dim_geometry_n), 'int32')
        self.data.destinations = T.Tensor((numeric_dim_tasks, 6), 'int32')
        self.data.coefficients = T.Tensor((numeric_dim_coefficients,), 'float32')
        self.data.active = T.Tensor((numeric_dim_soft + 1,), 'int32')
        self.initial_dt = Var("dt", "float32")
        self._numeric_inputs()
        self.local = CompactLocalData.native_contact(1, numeric_dim_geometry_n)
        self.local.plan = CompactMaterialData.__new__(CompactMaterialData)
        self.local.plan.tri_count = Var("membranes", "int32")
        self.material = MaterialConnectivityData(
            offsets=T.Tensor((numeric_dim_soft + 1,), "int32"),
            incidence=T.Tensor((numeric_dim_incidence,), "int32"),
            contributions=T.Tensor((numeric_dim_tasks + 1,), "int32"),
            sources=T.Tensor((numeric_dim_sources,), "int32"),
        )
        self.plane = PlaneStateData.native(
            1, numeric_dim_geometry_n, numeric_dim_planes, analytic, previous=False
        )

    @variants(
        (False, 6, False),
        (True, 6, False),
        (False, 12, False),
        (True, 12, False),
        (False, 6, True),
        (True, 6, True),
        (False, 12, True),
        (True, 12, True),
        policy="grouped_jit",
        state=_numeric_material_native,
        bind=AssemblyStage.tasks_enabled,
        selected=True,
    )
    def material(self, analytic=False, body_dofs=6, tetrahedral=False):
        with T.Kernel(T.ceildiv(numeric_dim_tasks, 128), threads=128) as _block:
            task = _block * 128 + T.get_thread_binding()
            if self.data.diagnostic[0, 0] == 0 and task < numeric_dim_tasks:
                h = T.alloc_local((3, 3), "float32")
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        h[i, j] = 0
                for at in T.serial(
                    self.material.contributions[task],
                    self.material.contributions[task + 1],
                ):
                    code = self.material.sources[at]
                    factor_add(
                        self.data.factors,
                        code // 16,
                        code % 16 // 4,
                        code % 4,
                        h,
                        self.local.plan.tri_count,
                        tetrahedral,
                    )
                destination = self.data.destinations[task, 0]
                direct = T.alloc_var("bool", init=False)
                if destination < 0:
                    vertex = (-destination - 1) // 3
                    if (
                        self.local.contact_offsets[0, vertex]
                        == self.data.contact_ends[0, vertex]
                    ):
                        self.finish_vertex(vertex, h)
                        direct = True
                    else:
                        at = T.atomic_add(self.data.active[0], 1, return_prev=True)
                        self.data.active[1 + at] = vertex
                if not direct:
                    for i in T.unroll(3):
                        at = self.data.destinations[task, i]
                        for j in T.unroll(3):
                            if at >= 0:
                                self.data.coefficients[at + j] = h[i, j]
                            else:
                                self.data.inverse[-at - 1, 3 + j] = h[i, j]

    def _numeric_contact_native(self, analytic=False, body_dofs=6):
        self.initial_dt = Var("dt", "float32")
        self.contact_inputs = T.Tensor((1, numeric_dim_cap, 20), "float32")
        self.data.inverse = T.Tensor((3 * numeric_dim_nodes, body_dofs), 'float32')
        self.data.rows = T.Tensor((4 * numeric_dim_nodes + 1,), 'int32')
        self.data.metadata = T.Tensor((numeric_dim_capacity, 2), 'int32')
        self.data.coefficients = T.Tensor((numeric_dim_coefficients,), 'float32')
        self.data.active = T.Tensor((numeric_dim_soft + 1,), 'int32')
        self.data.forces = T.Tensor((12, numeric_dim_elements), 'float32')
        self.data.reserve = T.Tensor((4 * numeric_dim_geometry_n,), 'int32')
        self.data.soft = Var("soft", "int32")
        self._numeric_inputs()
        self.local = CompactLocalData.native_contact(
            1, numeric_dim_geometry_n, numeric_dim_cap, offsets=False
        )
        self._numeric_body_data(body_dofs)
        self.material = MaterialConnectivityData(
            offsets=T.Tensor((numeric_dim_soft + 1,), "int32"),
            incidence=T.Tensor((numeric_dim_incidence,), "int32"),
        )
        self.plane = PlaneStateData.native(
            1, numeric_dim_geometry_n, numeric_dim_planes, analytic, previous=False
        )
        self.contact_history = ContactHistoryData.__new__(ContactHistoryData)
        if analytic:
            self.contact_history.data = T.Tensor(
                (1, numeric_dim_contact_fields, numeric_dim_cap), "float32"
            )
        self.contact_history.numeric_counts = T.Tensor(
            (1, numeric_dim_geometry_n + 1), "int32"
        )

    @variants(
        (False, 6),
        (True, 6),
        (False, 12),
        (True, 12),
        policy="grouped_jit",
        state=_numeric_contact_native,
        bind=AssemblyStage.contact_enabled,
        selected=True,
    )
    def contact(self, analytic=False, body_dofs=6):
        with T.Kernel(numeric_dim_soft, threads=64) as task:
            thread = T.get_thread_binding()
            tile = ContactTileData(
                ids=T.alloc_shared((4, 64), "int32"),
                weights=T.alloc_shared((4, 64), "float32"),
                response=T.alloc_shared((3, 64), "float32"),
                stiffness=T.alloc_shared((6, 64), "float32"),
                wa=T.alloc_shared((64,), "float32"),
                slots=T.alloc_shared((64,), "int32"),
                masks=T.alloc_shared((64, 2), "uint32"),
                live=T.alloc_shared((2,), "uint32"),
                columns=T.alloc_shared((64,), "int32"),
            )
            diagonal = T.alloc_shared((3, 3), "float32")
            h = T.alloc_local((3, 3), "float32")
            force = T.alloc_local((1,), "float32")
            row_diagonal = T.alloc_local((3,), "float32")
            plane_force = T.alloc_local((1,), "float32")
            if self.data.diagnostic[0, 0] == 0 and task < self.data.active[0]:
                vertex = self.data.active[task + 1]
                force[0] = 0
                if self.contact_history.numeric_counts[0, vertex + 1] != 0:
                    self.contact_blocks(
                        tile,
                        vertex,
                        thread,
                        h,
                        force,
                        analytic,
                        body_dofs,
                    )
                T.sync_threads()
                if thread < 3:
                    r = T.alloc_var("float32", init=0)
                    for at in T.serial(
                        self.material.offsets[vertex], self.material.offsets[vertex + 1]
                    ):
                        code = self.material.incidence[at]
                        r += self.data.forces[code % 4 * 3 + thread, code // 4]
                    r += force[0]
                    for j in T.unroll(3):
                        row_diagonal[j] = self.data.inverse[vertex * 3 + thread, 3 + j]
                    self.plane_diagonal(vertex, thread, row_diagonal, plane_force)
                    r += plane_force[0]
                    self.data.rhs[vertex * 3 + thread] = r
                    for j in T.serial(6, self.data.inverse.shape[1]):
                        self.data.inverse[vertex * 3 + thread, j] = 0.0
                    for j in T.unroll(3):
                        diagonal[thread, j] = row_diagonal[j]
                        self.data.inverse[vertex * 3 + thread, 3 + j] = row_diagonal[j]
                T.sync_threads()
                if thread < 3:
                    inverse_row(diagonal, self.data.inverse, vertex, thread)

    def _numeric_body_native(self, analytic=False, body_dofs=6):
        self.contact_inputs = T.Tensor((1, numeric_dim_cap, 20), "float32")
        self.data.inverse = T.Tensor((3 * numeric_dim_nodes, body_dofs), 'float32')
        self.data.rows = T.Tensor((4 * numeric_dim_nodes + 1,), 'int32')
        self.data.metadata = T.Tensor((numeric_dim_capacity, 2), 'int32')
        self.data.coefficients = T.Tensor((numeric_dim_coefficients,), 'float32')
        self.data.contact_ends = T.Tensor((1, numeric_dim_geometry_n), 'int32')
        self.data.contact_sources = T.Tensor((1, 8 * numeric_dim_cap), 'int32')
        self.data.soft = Var("soft", "int32")
        self.joints = JointData.native_topology(
            numeric_dim_bodies,
            numeric_dim_joints,
            numeric_dim_joint_entries,
            rows=numeric_dim_joint_rows,
            dofs=body_dofs,
        )
        self._numeric_inputs()
        self.data.residual = T.Tensor((numeric_dim_nodes, 3, 1), "float32")
        self.local = CompactLocalData.native_contact(1, numeric_dim_geometry_n)
        self._numeric_body_data(body_dofs)
        if body_dofs == 12:
            self.body.diagonal = T.Tensor(
                (1, numeric_dim_bodies, 4, 4, 3, 3), "float32"
            )
            self.body.rhs = T.Tensor((1, numeric_dim_bodies, 12), "float32")
        self.body.mode = T.Tensor((numeric_dim_bodies,), "int32")
        self.body.ranges = T.Tensor((numeric_dim_bodies + 1,), "int32")
        self.body.inverse = T.Tensor(
            (numeric_dim_bodies, body_dofs, body_dofs, 1), "float32"
        )
        if body_dofs == 6:
            self.body.mass_matrix = T.Tensor((numeric_dim_bodies, 10, 1), "float32")
            self.body.partial = T.Tensor((1, numeric_dim_chunks, 27), "float32")
        self.contact_history = ContactHistoryData.__new__(ContactHistoryData)
        if analytic:
            self.contact_history.data = T.Tensor(
                (1, numeric_dim_contact_fields, numeric_dim_cap), "float32"
            )
        self.contact_history.ids = T.Tensor((1, 4, numeric_dim_cap), "int32")
        self.contact_history.weights = T.Tensor((1, 4, numeric_dim_cap), "float32")

    @variants(
        (False, 6),
        (True, 6),
        (False, 12),
        (True, 12),
        policy="grouped_jit",
        state=_numeric_body_native,
        bind=AssemblyStage.body_enabled,
        selected=True,
    )
    def body(self, analytic=False, body_dofs=6):
        threads = 256 if body_dofs == 12 else 128
        with T.Kernel(numeric_dim_bodies, threads=threads) as body:
            thread = T.get_thread_binding()
            peers = T.alloc_shared((numeric_dim_bodies,), "int32")
            result = T.alloc_local((1,), "float32")
            if self.data.diagnostic[0, 0] == 0:
                for j in T.serial(thread, numeric_dim_bodies, step=threads):
                    peers[j] = 0
                T.sync_threads()
                for vertex in T.serial(
                    self.data.soft + self.body.ranges[body] + thread // 32,
                    self.data.soft + self.body.ranges[body + 1],
                    step=threads // 32,
                ):
                    for at in T.serial(
                        self.local.contact_offsets[0, vertex] + thread % 32,
                        self.data.contact_ends[0, vertex],
                        step=32,
                    ):
                        slot = self.data.contact_sources[0, at] // 4
                        for corner in T.unroll(4):
                            u = self.contact_history.ids[0, corner, slot]
                            if u >= 0:
                                peer = self.integration.integers[
                                    0,
                                    self.integration.integers[0, Field.vertex_body] + u,
                                ]
                                if peer > body:
                                    T.atomic_or(peers[peer], 1)
                T.sync_threads()
                for part in T.unroll(body_dofs // 3):
                    node = self.data.soft + body * (body_dofs // 3) + part
                    for j in T.serial(
                        thread,
                        (self.data.rows[4 * node + 1] - self.data.rows[4 * node]) * 9,
                        step=threads,
                    ):
                        at = self.data.rows[4 * node] + j // 9
                        column = self.data.metadata[at, 0]
                        if column >= node:
                            row_dof, col_dof = (
                                node * 3 + j % 9 // 3,
                                column * 3 + j % 3,
                            )
                            if body_dofs == 12:
                                a = row_dof - self.data.soft * 3 - body * 12
                                peer = (col_dof - self.data.soft * 3) // 12
                                b = (col_dof - self.data.soft * 3) % 12
                                result[0] = 0.0
                                if body == peer:
                                    result[0] = self.body.diagonal[
                                        0, body, a // 3, b // 3, a % 3, b % 3
                                    ]
                            else:
                                body_coefficient(
                                    self,
                                    self.data.soft,
                                    body,
                                    row_dof - self.data.soft * 3 - body * 6,
                                    (col_dof - self.data.soft * 3) // 6,
                                    (col_dof - self.data.soft * 3) % 6,
                                    peers,
                                    result,
                                    analytic,
                                    contact_terms=False,
                                )
                            self.data.coefficients[(self.data.metadata[at, 1] >> 2) + j % 9] = (
                                result[0]
                            )
                T.sync_threads()
                if body_dofs == 12:
                    self.joint_affine_cross(body, thread)
                records = T.alloc_shared((14, 32), "float32")
                valid = T.alloc_shared((32,), "int32")
                if self.body.mode[body] == 0:
                    for peer in T.serial(body + 1, numeric_dim_bodies):
                        if peers[peer] != 0:
                            self.body_cross_contacts(
                                body,
                                peer,
                                thread,
                                records,
                                valid,
                                analytic,
                                body_dofs,
                            )
                if thread < body_dofs * body_dofs:
                    row = self.data.soft * 3 + body * body_dofs + thread // body_dofs
                    self.data.inverse[row, thread % body_dofs] = self.body.inverse[
                        body, thread // body_dofs, thread % body_dofs, 0
                    ]
                    if thread % body_dofs == 0:
                        self.data.rhs[row] = (
                            self.body.rhs[0, body, thread // body_dofs]
                            if body_dofs == 12
                            else self.data.residual[row // 3, row % 3, 0]
                        )

    def _numeric_publish_native(self, body_dofs=6):

        self._aot_prune_unused = False
        self.data.inverse = T.Tensor((3 * numeric_dim_nodes, body_dofs), 'float32')
        self.data.soft = Var("soft", "int32")
        self.data.diagnostic = T.Tensor((1, 3), "int32")
        self.data.residual = T.Tensor((numeric_dim_nodes, 3, 1), "float32")
        self.data.rhs = T.Tensor((3 * numeric_dim_nodes,), "float32")
        self.integration = IntegrationData.native(
            1, numeric_dim_geometry_n, numeric_dim_nf, ni=numeric_dim_ni, scalars=True
        )

    @variants(
        (6,),
        (12,),
        state=_numeric_publish_native,
        bind=AssemblyStage.numeric_enabled,
        selected=True,
    )
    def publish(self, body_dofs=6):
        with T.Kernel(T.ceildiv(3 * numeric_dim_nodes, 128), threads=128) as _block:
            row = _block * 128 + T.get_thread_binding()
            if self.data.diagnostic[0, 0] == 0 and row < 3 * numeric_dim_nodes:
                fixed = row < 3 * self.data.soft and (
                    self.integration.integers[
                        0, self.integration.integers[0, Field.particle_flags] + row // 3
                    ]
                    & 1
                    == 0
                    or self.integration.scalars[
                        0, self.integration.integers[0, Field.particle_mass] + row // 3
                    ]
                    <= 0
                )
                if fixed:
                    self.data.rhs[row] = 0
                    for j in T.unroll(body_dofs):
                        self.data.inverse[row, j] = 0
                valid = T.alloc_var("bool", init=T.isfinite(self.data.rhs[row]))
                for j in T.unroll(body_dofs):
                    valid = valid and T.isfinite(self.data.inverse[row, j])
                if (
                    row < 3 * self.data.soft
                    and (not fixed)
                    and (self.data.inverse[row, row % 3] <= 0)
                ):
                    valid = False
                if not valid:
                    T.atomic_add(self.data.diagnostic[0, 0], 1)
                self.data.residual[row // 3, row % 3, 0] = self.data.rhs[row]

    @partialmethod
    @T.macro
    def plane_diagonal(self, vertex, axis, diagonal, force):
        state = self.integration
        planes = self.plane
        normal, x, slip, lam, fc = local_arrays(5)
        force[0] = 0
        area = T.if_then_else(
            state.integers[0, Field.contact_area_enabled] != 0,
            state.scalars[0, state.integers[0, Field.contact_area] + vertex],
            1.0,
        )
        for plane in T.serial(planes.table.shape[1]):
            if planes.active[plane, vertex, 0] != 0:
                for k in T.unroll(3):
                    normal[k] = planes.table[0, plane, k]
                    x[k] = state.positions[0, vertex, k]
                    slip[k] = (
                        x[k]
                        - state.scalars[
                            0, state.integers[0, Field.old_q] + vertex * 3 + k
                        ]
                    )
                    lam[k] = planes.state[plane, vertex, k, 0]
                depth = (planes.table[0, plane, 3] + self.integration.scalars[0, self.integration.integers[0, Field.collision_thickness] + vertex]) - dot(normal, x)
                kn = planes.state[plane, vertex, 3, 0]
                st = T.alloc_local((2,), "float32")
                hessian = T.alloc_local((3,3), "float32")
                for j in T.unroll(2):
                    st[j] = area*planes.tangent_compliance[plane,vertex,j,0] if planes.tangent_compliance is not None else 0.0
                fn, ns, alpha, normal_k = projected_force(
                    normal, slip, lam, depth,
                    planes.table[0, plane, 10] * planes.depth[plane, vertex, 0],
                    kn, planes.table[0, plane, 8], fc,
                    state.integers[0, Field.contact_normal_form],
                    area * planes.compliance[plane, vertex, 0] if planes.compliance is not None else 0.0,
                    st, hessian,
                )
                active = fn > 0
                beta = T.if_then_else(state.integers[0, Field.contact_normal_form] != 0 or active, normal_k, 0.0) - alpha
                beta += T.if_then_else(
                    active and ns < 0, planes.table[0, plane, 9], 0.0
                )
                force[0] += area * (
                    fc[axis]
                    + T.if_then_else(
                        active and ns < 0,
                        -planes.table[0, plane, 9] * ns * normal[axis],
                        0.0,
                    )
                )
                for k in T.unroll(3):
                    increment = area * (
                        hessian[axis,k]
                        + T.if_then_else(active and ns < 0, planes.table[0,plane,9]*normal[axis]*normal[k],0.0)
                    )
                    if len(diagonal.shape) == 2:
                        diagonal[axis, k] += increment
                    else:
                        diagonal[k] += increment
        dt = self.initial_dt
        mass = state.scalars[0, state.integers[0, Field.particle_mass] + vertex] / (
            dt * dt
        )
        for k in T.unroll(3):
            if axis == k:
                if len(diagonal.shape) == 2:
                    diagonal[axis, k] += mass
                else:
                    diagonal[k] += mass
        force[0] += mass * (
            state.scalars[0, state.integers[0, Field.inertia] + vertex * 3 + axis]
            - state.positions[0, vertex, axis]
        )

    @partialmethod
    @T.macro
    def finish_vertex(self, vertex, h):
        s = self.data
        plane_force = T.alloc_local((1,), "float32")
        for axis in T.unroll(3):
            force = T.alloc_var("float32", init=0)
            for at in T.serial(
                self.material.offsets[vertex], self.material.offsets[vertex + 1]
            ):
                code = self.material.incidence[at]
                force += s.forces[(code % 4) * 3 + axis, code // 4]
            self.plane_diagonal(vertex, axis, h, plane_force)
            force += plane_force[0]
            self.data.rhs[vertex * 3 + axis] = force
        for axis in T.unroll(3):
            for j in T.serial(6, s.inverse.shape[1]):
                s.inverse[vertex * 3 + axis, j] = 0.0
            for j in T.unroll(3):
                s.inverse[vertex * 3 + axis, j + 3] = h[axis, j]
            inverse_row(h, s.inverse, vertex, axis)

    @partialmethod
    @T.macro
    def contact_blocks(self, tile, row, thread, h, force, analytic, body_dofs=6):
        s = self.data
        degree = s.rows[4 * row + 1] - s.rows[4 * row]
        begin = s.reserve[3 * self.integration.positions.shape[1] + row]
        end = begin + self.contact_history.numeric_counts[0, row + 1]
        result = ContactLeverData.local()
        packet = T.alloc_local((4,), "float32")
        for base in T.serial(0, degree + 1, step=64):
            k = base + thread
            column = T.if_then_else(k < degree, s.metadata[s.rows[4 * row] + k, 0], row)
            owns = k <= degree and column >= row
            for a in T.unroll(3):
                for j in T.unroll(3):
                    h[a, j] = 0
                    if owns:
                        if k < degree:
                            reference = s.metadata[s.rows[4 * row] + k, 1]
                            if (reference & 2) == 0 and column < self.data.soft:
                                h[a, j] = packed_read(self.data.coefficients, reference, a, j)
                        else:
                            h[a, j] = s.inverse[row * 3 + a, 3 + j]
            tile.columns[thread] = T.if_then_else(k < degree, column, 0x7FFFFFFF)
            for start in T.serial(begin, end, step=64):
                tile.masks[thread, 0], tile.masks[thread, 1] = T.uint32(0), T.uint32(0)
                if start + thread < end:
                    code = self.local.births[0, start + thread]
                    slot = code // 4
                    # Publication already excluded zero force/weight entries.
                    for j in T.vectorized(4):
                        packet[j] = self.contact_inputs[0, slot, 8 + j]
                    for j in T.unroll(3):
                        tile.response[j, thread] = packet[j]
                    tile.stiffness[0, thread] = packet[3]
                    for j in T.vectorized(4):
                        packet[j] = self.contact_inputs[0, slot, j]
                    for j in T.unroll(4):
                        tile.ids[j, thread] = T.reinterpret(packet[j], "int32")
                    for j in T.vectorized(4):
                        packet[j] = self.contact_inputs[0, slot, 4 + j]
                    for j in T.unroll(4):
                        tile.weights[j, thread] = packet[j]
                    tile.wa[thread] = packet[code % 4]
                    for j in T.vectorized(4):
                        packet[j] = self.contact_inputs[0, slot, 12 + j]
                    for j in T.unroll(4):
                        tile.stiffness[1 + j, thread] = packet[j]
                    tile.stiffness[5, thread] = self.contact_inputs[0, slot, 16]
                    tile.slots[thread] = slot
                else:
                    tile.wa[thread] = 0
                    for j in T.unroll(3):
                        tile.response[j, thread] = 0
                T.sync_threads()
                # Keep history/support intact; only route nonzero soft contributions.
                contributing = start + thread < end
                mask = T.ballot_sync(contributing)
                if thread % 32 == 0:
                    tile.live[thread // 32] = mask
                if contributing:
                    for corner in T.unroll(4):
                        vertex = tile.ids[corner, thread]
                        if vertex >= 0:
                            body = T.if_then_else(
                                vertex < self.data.soft,
                                -1,
                                self.integration.integers[
                                    0,
                                    self.integration.integers[0, Field.vertex_body]
                                    + vertex,
                                ],
                            )
                            for part in T.serial(
                                T.if_then_else(body < 0, 1, body_dofs // 3)
                            ):
                                target = T.if_then_else(
                                    body < 0,
                                    vertex,
                                    self.data.soft + (body_dofs // 3) * body + part,
                                )
                                if target > row:
                                    low = T.alloc_var("int32", init=0)
                                    high = T.alloc_var(
                                        "int32", init=T.max(0, T.min(64, degree - base))
                                    )
                                    while low < high:
                                        middle = (low + high) // 2
                                        if tile.columns[middle] < target:
                                            low = middle + 1
                                        else:
                                            high = middle
                                    if (
                                        low < T.max(0, T.min(64, degree - base))
                                        and tile.columns[low] == target
                                    ):
                                        T.atomic_or(
                                            tile.masks[low, thread // 32],
                                            T.uint32(1) << (thread % 32),
                                        )
                T.sync_threads()
                if base == 0 and thread < 3:
                    for j in T.serial(T.min(64, end - start)):
                        force[0] += tile.wa[j] * tile.response[thread, j]
                if owns:
                    for word in T.unroll(2):
                        bits = T.alloc_var(
                            "uint32",
                            init=T.if_then_else(
                                k < degree, tile.masks[thread, word], tile.live[word]
                            ),
                        )
                        while bits != 0:
                            local = 32 * word + T.__ffs(bits) - 1
                            bits &= bits - T.uint32(1)
                            slot, wa = tile.slots[local], tile.wa[local]
                            if column < self.data.soft:
                                w = T.alloc_var("float32", init=0)
                                for corner in T.unroll(4):
                                    if tile.ids[corner, local] == column:
                                        w += tile.weights[corner, local]
                                if w != 0:
                                    scale = wa * w
                                    for a in T.unroll(3):
                                        for j in T.unroll(3):
                                            h[a, j] += (
                                                scale
                                                * tile.stiffness[
                                                    sym_index(a, j, 3), local
                                                ]
                                            )
                            else:
                                body, part = (
                                    (column - self.data.soft) // (body_dofs // 3),
                                    (column - self.data.soft) % (body_dofs // 3),
                                )
                                self.collect_lever(
                                    result,
                                    tile,
                                    local,
                                    slot,
                                    body,
                                    analytic,
                                    body_dofs,
                                )
                                if result.present[0] != 0:
                                    for a in T.unroll(3):
                                        for j in T.unroll(3):
                                            value = T.alloc_var("float32", init=0)
                                            for b in T.unroll(3):
                                                jac = body_jacobian(
                                                    self,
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
                T.sync_threads()
            if owns:
                for a in T.unroll(3):
                    for j in T.unroll(3):
                        if k < degree:
                            reference = s.metadata[s.rows[4 * row] + k, 1]
                            if (reference & 2) == 0 or a <= j:
                                offset = T.if_then_else(
                                    (reference & 2) != 0, sym_index(a, j, 3), a * 3 + j
                                )
                                s.coefficients[(reference >> 2) + offset] = h[a, j]
                        else:
                            s.inverse[row * 3 + a, 3 + j] = h[a, j]

    @partialmethod
    @T.macro
    def body_cross_contacts(
        self, body, peer, thread, records, valid, analytic, body_dofs=6
    ):
        """One shared contact record supplies every ordered cross coefficient."""
        s = self.data
        total = T.alloc_var("float32", init=0)
        destination = T.alloc_var("int32", init=0)
        a, b = thread // body_dofs, thread % body_dofs
        if thread < body_dofs * body_dofs:
            node = self.data.soft + (body_dofs // 3) * body + a // 3
            column = self.data.soft + (body_dofs // 3) * peer + b // 3
            at = find_column(s.metadata, s.rows[4 * node], s.rows[4 * node + 1], column)
            destination = (s.metadata[at, 1] >> 2) + (a % 3) * 3 + b % 3
            total = s.coefficients[destination]
        for vertex in T.serial(
            self.data.soft + self.body.ranges[body], self.data.soft + self.body.ranges[body + 1]
        ):
            begin, end = (
                self.local.contact_offsets[0, vertex],
                s.contact_ends[0, vertex],
            )
            for base in T.serial(begin, end, step=32):
                if thread < 32:
                    valid[thread] = 0
                    if base + thread < end:
                        code = s.contact_sources[0, base + thread]
                        slot = code // 4
                        ra, rb = ContactLeverData.local(), ContactLeverData.local()
                        self.collect_lever(
                            ra,
                            self.contact_history,
                            slot,
                            slot,
                            body,
                            analytic,
                            body_dofs,
                        )
                        self.collect_lever(
                            rb,
                            self.contact_history,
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
                            for k in T.unroll(3):
                                records[2 + k, thread] = ra.lever[k]
                                records[5 + k, thread] = rb.lever[k]
                            for k in T.unroll(6):
                                records[8 + k, thread] = self.contact_inputs[
                                    0, slot, 11 + k
                                ]
                T.sync_threads()
                if thread < body_dofs * body_dofs:
                    la, lb = local_arrays(2)
                    for j in T.serial(T.min(32, end - base)):
                        if valid[j] != 0:
                            for k in T.unroll(3):
                                la[k] = records[2 + k, j]
                                lb[k] = records[5 + k, j]
                            for i in T.unroll(3):
                                for k in T.unroll(3):
                                    left = body_jacobian(
                                        self, body, records[0, j], la, i, a, body_dofs
                                    )
                                    right = body_jacobian(
                                        self, peer, records[1, j], lb, k, b, body_dofs
                                    )
                                    total += (
                                        left
                                        * records[8 + sym_index(i, k, 3), j]
                                        * right
                                    )
                T.sync_threads()
        if thread < body_dofs * body_dofs:
            s.coefficients[destination] = total

    @partialmethod
    @T.macro
    def joint_affine_cross(self, body, thread):
        """Transform each joint cross block once, in shared memory, before contacts."""
        s = self.data
        work = T.alloc_shared((12, 12), "float32")
        for at in T.serial(self.joints.offsets[body], self.joints.offsets[body + 1]):
            entry = self.joints.entries[at]
            joint, side = entry // 2, entry % 2
            peer = self.joints.ids[joint, 1 - side]
            if peer > body and self.body.mode[body] == 0 and self.body.mode[peer] == 0:
                if thread < 144:
                    a, b = thread // 12, thread % 12
                    value = T.alloc_var("float32", init=0.0)
                    for k in T.unroll(12):
                        value += (
                            self.joints.cross[0, joint, a, k]
                            * self.body.basis[0, peer, k, b]
                        )
                    work[a, b] = value
                T.sync_threads()
                if thread < 144:
                    a, b = thread // 12, thread % 12
                    value = T.alloc_var("float32", init=0.0)
                    for k in T.unroll(12):
                        value += self.body.basis[0, body, k, a] * work[k, b]
                    node, column = (
                        self.data.soft + 4 * body + a // 3,
                        self.data.soft + 4 * peer + b // 3,
                    )
                    destination = find_column(
                        s.metadata, s.rows[4 * node], s.rows[4 * node + 1], column
                    )
                    s.coefficients[
                        (s.metadata[destination, 1] >> 2) + (a % 3) * 3 + b % 3
                    ] += value
                T.sync_threads()

    def _support_native(self, body_parts=2):
        from vertex_lab.model.joint import JointData

        soft, nodes, words, cols, bodies, joints, entries = T.dynamic(
            "soft nodes words cols bodies joints entries"
        )
        self.data.bits = T.Tensor((nodes, words), 'uint32')
        self.data.degrees = T.Tensor((nodes,), 'int32')
        self.joints = JointData.native_topology(bodies, joints, entries)
        self.material = MaterialConnectivityData(
            rows=T.Tensor((soft + 1,), "int32"),
            columns=T.Tensor((cols,), "int32"),
        )

    @variants((2,), (4,), state=_support_native, bind=True, selected=True, group=False)
    def support_bits(self, body_parts=2):
        data = self.data
        soft = self.material.rows.shape[0] - 1
        nodes, words = data.bits.shape
        with T.Kernel(T.ceildiv(nodes, 128), threads=128) as block:
            row = block * 128 + T.get_thread_binding()
            if row < nodes:
                for word in T.serial(words):
                    data.bits[row, word] = 0
                if row < soft:
                    for entry in T.serial(
                        self.material.rows[row], self.material.rows[row + 1]
                    ):
                        col = self.material.columns[entry]
                        if col != row:
                            data.bits[row, col // 32] = data.bits[row, col // 32] | (
                                T.uint32(1) << T.uint32(col % 32)
                            )
                else:
                    for word in T.serial(words):
                        data.bits[row, word] = self.support_word(
                            (row - soft) // body_parts,
                            word,
                            soft,
                            body_parts,
                        )

    @variants((2,), (4,), state=_support_native, bind=True, selected=True, group=False)
    def support_degrees(self, body_parts=2):
        nodes, words = self.data.bits.shape
        with T.Kernel(T.ceildiv(nodes, 128), threads=128) as block:
            row = block * 128 + T.get_thread_binding()
            if row < nodes:
                count = T.alloc_var("int32", init=0)
                for word in T.serial(words):
                    count += T.popcount(self.data.bits[row, word])
                self.data.degrees[row] = T.bitwise_not(count)

    def _arena_native(self, row_arena=False):
        n = T.dynamic("n")
        if row_arena:
            self.data.row_arena = T.Tensor((n,), "int8")
            self.data.row_pool = Var("pool", "int32")
        else:
            self.data.arena = T.Tensor((n,), "int8")
            self.data.contact_pool = Var("pool", "int32")

    @variants(
        (False,), (True,), state=_arena_native, bind=True, selected=True, group=False
    )
    def arena(self, row_arena=False, occupied: T.int32 = 0):
        tree = self.data.row_arena if row_arena else self.data.arena
        pool = self.data.row_pool if row_arena else self.data.contact_pool
        unit = T.min(8, pool) if row_arena else 8
        n = tree.shape[0]
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                node = block * 128 + lane
                if node < n:
                    value = T.alloc_var("int32", init=-1)
                    if node > 0:
                        depth = 31 - T.clz(node)
                        span = T.alloc_var("int32", init=pool >> depth)
                        base = T.alloc_var("int32", init=(node - (1 << depth)) * span)
                        parent_base = (base // (span * 2)) * (span * 2)
                        if node == 1 or (
                            parent_base < occupied and parent_base + 2 * span > occupied
                        ):
                            free = T.alloc_var(
                                "int32",
                                init=T.min(span, T.max(0, base + span - occupied))
                                // unit,
                            )
                            if free > 0:
                                value = 31 - T.clz(T.Cast("uint32", free))
                    tree[node] = T.Cast("int8", value)

    def _intervals_native(self):
        geometry, nodes = T.dynamic("geometry nodes")
        self.data.rows = T.Tensor((4 * nodes + 1,), 'int32')
        self.data.contact_ends = T.Tensor((1, geometry), 'int32')
        self.data.reserve = T.Tensor((4 * geometry,), 'int32')
        self.local = CompactLocalData.native_contact(1, geometry)

    @variants((), state=_intervals_native, bind=True, selected=True, group=False)
    def intervals(self, reserve: T.int32 = 0, dense: T.int32 = 0):
        geometry = self.data.contact_ends.shape[1]
        nodes = (self.data.rows.shape[0] - 1) // 4
        with T.Kernel(
            T.ceildiv(T.max(4 * geometry, 4 * nodes + 1), 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < 4 * geometry:
                    self.data.reserve[i] = T.if_then_else(i < geometry, reserve, 0)
                if i <= geometry:
                    self.local.contact_offsets[0, i] = T.if_then_else(
                        i < geometry, i * reserve, 0
                    )
                if i < geometry:
                    self.data.contact_ends[0, i] = i * reserve
                if i < 4 * nodes + 1:
                    self.data.rows[i] = 0
                    if dense != 0 and i < 4 * nodes:
                        if i % 4 < 2:
                            self.data.rows[i] = (i // 4) * nodes
                        elif i % 4 == 2:
                            self.data.rows[i] = nodes

    def _work_plan_native(self, body_dofs=6):
        dofs, blocks = T.dynamic("dofs blocks")
        self.data.bounds = T.Tensor((blocks + 1,), "int32")
        self.data.unit_start = T.Tensor((dofs,), "int32")
        self.data.unit_size = T.Tensor((dofs,), "int32")
        self.data.cache_control = T.Tensor((1,), "int32")
        self.data.solver_soft = Var("soft", "int32")

    @variants(
        (6,), (12,), state=_work_plan_native, bind=True, selected=True, group=False
    )
    def work_plan(self, body_dofs=6):
        bounds = self.data.bounds
        start = self.data.unit_start
        size = self.data.unit_size
        soft = self.data.solver_soft
        dofs = start.shape[0]
        blocks = bounds.shape[0] - 1
        with T.Kernel(T.ceildiv(T.max(dofs, blocks + 1), 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < dofs:
                    width = T.if_then_else(i < 3 * soft, 3, body_dofs)
                    base = T.if_then_else(i < 3 * soft, 0, 3 * soft)
                    start[i] = base + (i - base) // width * width
                    size[i] = width
                if i <= blocks:
                    units = soft + (dofs - 3 * soft) // body_dofs
                    unit = T.Cast("int32", T.int64(i) * units // blocks)
                    bounds[i] = T.max(
                        T.min(unit, soft) * 3 + T.max(unit - soft, 0) * body_dofs,
                        dofs - 288 * (blocks - i),
                    )
                    if i == blocks:
                        bounds[i] = dofs


globals().update(export_methods(AssemblyAlgo))
