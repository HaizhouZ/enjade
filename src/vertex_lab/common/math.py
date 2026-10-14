# ruff: noqa: E741
# I is the baseline packed integer input.
"""Original local numerical laws expressed in TileLang, without CUDA helpers.

Adapted from the attributed Newton expressions in numerics.cuh (Apache-2.0).
All thread mapping is left to the enclosing tile program and layout inference.
"""

import tilelang.language.common as T

from vertex_lab.common.fields import Field


def packed_offset(I, field, static_layout=None):
    return I[field] if static_layout is None else static_layout[field]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def determinant(a):
    return (
        a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
        - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
        + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
    )


def signed_floor(x, floor=1e-6):
    return T.copysign(T.max(T.abs(x), floor), x)


@T.macro
def cross(a, b, out):
    for k in T.unroll(3):
        out[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3]


@T.macro
def outer(h, a, b, scale, symmetric=False):
    for i in T.unroll(3):
        for j in T.unroll(3):
            if not symmetric or j >= i:
                h[i, j] += scale * a[i] * b[j]


@T.macro
def prior_membrane_metric(e, I, F, metric, static_layout=None):
    p0 = T.alloc_local((3,), "float32")
    p1 = T.alloc_local((3,), "float32")
    a = I[packed_offset(I, Field.tri_indices, static_layout) + 3 * e]
    b = I[packed_offset(I, Field.tri_indices, static_layout) + 3 * e + 1]
    c = I[packed_offset(I, Field.tri_indices, static_layout) + 3 * e + 2]
    for k in T.unroll(3):
        e0 = (
            F[packed_offset(I, Field.old_q, static_layout) + 3 * b + k]
            - F[packed_offset(I, Field.old_q, static_layout) + 3 * a + k]
        )
        e1 = (
            F[packed_offset(I, Field.old_q, static_layout) + 3 * c + k]
            - F[packed_offset(I, Field.old_q, static_layout) + 3 * a + k]
        )
        p0[k] = (
            e0 * F[packed_offset(I, Field.tri_poses, static_layout) + 4 * e]
            + e1 * F[packed_offset(I, Field.tri_poses, static_layout) + 4 * e + 2]
        )
        p1[k] = (
            e0 * F[packed_offset(I, Field.tri_poses, static_layout) + 4 * e + 1]
            + e1 * F[packed_offset(I, Field.tri_poses, static_layout) + 4 * e + 3]
        )
    metric[0] = dot(p0, p0)
    metric[1] = dot(p0, p1)
    metric[2] = dot(p1, p1)


@T.macro
def membrane_tangent_coefficients(geometry, mu, s, normal, correction):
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
    for k in T.unroll(3):
        normal[k] = geometry[2, k]


@T.macro
def membrane_prepared(element, material, dt, system, geometry, tangent=None):
    """Membrane force/tangent from current corners and prepared material data."""
    order = element.corner
    p = material.rest_inverse
    force, h = system.force, system.hessian
    f0 = T.alloc_local((3,), "float32")
    f1 = T.alloc_local((3,), "float32")
    g0 = T.alloc_local((3,), "float32")
    g1 = T.alloc_local((3,), "float32")
    ff = T.alloc_local((3,), "float32")
    dj = T.alloc_local((3,), "float32")
    hh = T.alloc_local((3, 3), "float32")
    mu = T.alloc_var("float32", init=material.coefficients[0])
    damp = T.alloc_var("float32", init=material.coefficients[2])
    if material.flags & 1 != 0:
        for k in T.unroll(3):
            f0[k] = geometry[0, k]
            f1[k] = geometry[1, k]
        aa = T.alloc_var("float32", init=geometry[6, 0])
        bb = T.alloc_var("float32", init=geometry[6, 1])
        ab = T.alloc_var("float32", init=geometry[6, 2])
        J = T.alloc_var("float32", init=geometry[7, 0])
        ln = T.alloc_var("float32", init=material.coefficients[3])
        alpha = T.alloc_var("float32", init=material.coefficients[4])
        s = T.alloc_var("float32", init=ln * (J - alpha))
        m0 = T.alloc_var(
            "float32",
            init=(
                p[0] * T.float32(order == 1)
                - p[0] * T.float32(order == 0)
                + p[2] * T.float32(order == 2)
                - p[2] * T.float32(order == 0)
            ),
        )
        m1 = T.alloc_var(
            "float32",
            init=(
                p[1] * T.float32(order == 1)
                - p[1] * T.float32(order == 0)
                + p[3] * T.float32(order == 2)
                - p[3] * T.float32(order == 0)
            ),
        )
        for k in T.unroll(3):
            g0[k] = geometry[3, k]
            g1[k] = geometry[4, k]
            ff[k] = -((mu * f0[k] + s * g0[k]) * m0 + (mu * f1[k] + s * g1[k]) * m1)
            dj[k] = g0[k] * m0 + g1[k] * m1
        normal = T.alloc_local((3,), "float32")
        correction = T.alloc_local((5,), "float32")
        if tangent is None:
            membrane_tangent_coefficients(geometry, mu, s, normal, correction)
        else:
            for i in T.unroll(3):
                normal[i] = tangent[i]
            for i in T.unroll(5):
                correction[i] = tangent[3 + i]
        diag = T.alloc_var(
            "float32",
            init=correction[3] * (m0 * m0 + m1 * m1),
        )
        for i in T.unroll(3):
            for j in T.unroll(3):
                hh[i, j] = T.if_then_else(i == j, diag, 0.0)
        outer(hh, dj, dj, ln)
        normal_excess = T.alloc_var(
            "float32",
            init=correction[0] * m0 * m0
            + 2 * correction[1] * m0 * m1
            + correction[2] * m1 * m1,
        )
        outer(hh, normal, normal, -normal_excess)
        if material.flags & 2 != 0:
            v0 = T.alloc_local((3,), "float32")
            v1 = T.alloc_local((3,), "float32")
            v2 = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                v0[k] = (2.0 * m0) * f0[k]
                v1[k] = m0 * f1[k] + m1 * f0[k]
                v2[k] = (2.0 * m1) * f1[k]
            r0 = T.alloc_var("float32", init=(aa - material.previous_metric[0]) / dt)
            r1 = T.alloc_var("float32", init=(ab - material.previous_metric[1]) / dt)
            r2 = T.alloc_var("float32", init=(bb - material.previous_metric[2]) / dt)
            for k in T.unroll(3):
                ff[k] += -damp * (v0[k] * r0 + v1[k] * (2.0 * r1) + v2[k] * r2)
            outer(hh, v0, v0, damp / dt)
            outer(hh, v1, v1, 2.0 * damp / dt)
            outer(hh, v2, v2, damp / dt)
        for k in T.unroll(3):
            force[k] += ff[k] * material.measure
        for i in T.unroll(3):
            for j in T.unroll(3):
                h[i, j] += hh[i, j] * material.measure


@T.macro
def tet_prepared(element, material, dt, system, geometry):
    """Tet force/tangent; six previous metric entries use upper-triangle order."""
    order = element.corner
    force, h = system.force, system.hessian
    p = T.alloc_local((3, 3), "float32")
    f = T.alloc_local((3, 3), "float32")
    cof = T.alloc_local((3, 3), "float32")
    m = T.alloc_local((3,), "float32")
    cm = T.alloc_local((3,), "float32")
    mu = T.alloc_var("float32", init=material.coefficients[0])
    damp = T.alloc_var("float32", init=material.coefficients[2])
    ln = T.alloc_var("float32", init=material.coefficients[3])
    if material.flags & 1 != 0:
        for i in T.unroll(3):
            for j in T.unroll(3):
                p[i, j] = material.rest_inverse[3 * i + j]
        vol = T.alloc_var("float32", init=material.measure)
        for k in T.unroll(3):
            m[k] = T.if_then_else(
                order == 0,
                -(p[0, k] + p[1, k] + p[2, k]),
                T.if_then_else(
                    order == 1, p[0, k], T.if_then_else(order == 2, p[1, k], p[2, k])
                ),
            )
        for i in T.unroll(3):
            for j in T.unroll(3):
                f[i, j] = geometry[i, j]
                cof[i, j] = geometry[3 + i, j]
        J = T.alloc_var("float32", init=geometry[7, 0])
        alpha = T.alloc_var("float32", init=material.coefficients[4])
        s = T.alloc_var("float32", init=ln * (J - alpha))
        for k in T.unroll(3):
            cm[k] = cof[0, k] * m[0] + cof[1, k] * m[1] + cof[2, k] * m[2]
        for k in T.unroll(3):
            force[k] += -vol * (
                mu * (f[0, k] * m[0] + f[1, k] * m[1] + f[2, k] * m[2]) + s * cm[k]
            )
            h[k, k] += vol * mu * dot(m, m)
        outer(h, cm, cm, vol * ln)
        if material.flags & 2 != 0:
            grad = T.alloc_local((3,), "float32")
            for i in T.unroll(3):
                for j in T.unroll(3):
                    if j >= i:
                        for k in T.unroll(3):
                            grad[k] = f[j, k] * m[i] + f[i, k] * m[j]
                        metric_index = i * 3 - i * (i - 1) // 2 + j - i
                        rate = T.alloc_var(
                            "float32",
                            init=(
                                (
                                    f[i, 0] * f[j, 0]
                                    + f[i, 1] * f[j, 1]
                                    + f[i, 2] * f[j, 2]
                                )
                                - material.previous_metric[metric_index]
                            )
                            / dt,
                        )
                        weight = T.alloc_var(
                            "float32", init=T.if_then_else(i == j, 1.0, 2.0)
                        )
                        for k in T.unroll(3):
                            force[k] += (-vol * damp * weight * rate) * grad[k]
                        outer(h, grad, grad, vol * damp * weight / dt)


@T.macro
def prior_bending_angle(e, I, F, theta, valid):
    """Physical previous-state dihedral angle; no current-state gradient required."""
    x = T.alloc_local((4, 3), "float32")
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    edge = T.alloc_local((3,), "float32")
    n1 = T.alloc_local((3,), "float32")
    n2 = T.alloc_local((3,), "float32")
    eh = T.alloc_local((3,), "float32")
    cr = T.alloc_local((3,), "float32")
    valid[0] = 0
    theta[0] = 0.0
    for i in T.unroll(4):
        for j in T.unroll(3):
            v = I[I[Field.edge_indices] + 4 * e + i]
            x[i, j] = F[I[Field.old_q] + 3 * v + j]
    for k in T.unroll(3):
        a[k] = x[2, k] - x[0, k]
        b[k] = x[3, k] - x[0, k]
        c[k] = x[3, k] - x[1, k]
        d[k] = x[2, k] - x[1, k]
        edge[k] = x[3, k] - x[2, k]
    cross(a, b, n1)
    cross(c, d, n2)
    l1 = T.sqrt(dot(n1, n1))
    l2 = T.sqrt(dot(n2, n2))
    le = T.sqrt(dot(edge, edge))
    if (
        l1 >= 1e-6 * F[I[Field.length_scale]] * F[I[Field.length_scale]]
        and l2 >= 1e-6 * F[I[Field.length_scale]] * F[I[Field.length_scale]]
        and le >= 1e-6 * F[I[Field.length_scale]]
    ):
        valid[0] = 1
        for k in T.unroll(3):
            n1[k] *= 1.0 / l1
            n2[k] *= 1.0 / l2
            eh[k] = edge[k] * (1.0 / le)
        cross(n1, n2, cr)
        sn = dot(cr, eh)
        cs = dot(n1, n2)
        theta[0] = T.atan2(sn, cs)


@T.macro
def streamed_compact_bend_geometry(x, order, grad, theta, valid, length_scale=1.0):
    """Same compact derivative; finish edge-vector uses before angle evaluation."""
    edge = T.alloc_local((3,), "float32")
    eh = T.alloc_local((3,), "float32")
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    n1 = T.alloc_local((3,), "float32")
    n2 = T.alloc_local((3,), "float32")
    cr = T.alloc_local((3,), "float32")
    valid[0] = 0
    theta[0] = 0.0
    for k in T.unroll(3):
        edge[k] = x[3, k] - x[2, k]
    le = T.alloc_var("float32", init=T.sqrt(dot(edge, edge)))
    if le >= 1e-6 * length_scale:
        for k in T.unroll(3):
            eh[k] = edge[k] * (1.0 / le)
            a[k] = x[2, k] - x[0, k]
            b[k] = x[3, k] - x[0, k]
        cross(a, b, n1)
        u = T.alloc_var(
            "float32",
            init=dot(eh, b) * T.float32(order == 2)
            - dot(eh, a) * T.float32(order == 3)
            - le * T.float32(order == 0),
        )
        for k in T.unroll(3):
            c[k] = x[3, k] - x[1, k]
            d[k] = x[2, k] - x[1, k]
        cross(c, d, n2)
        v = T.alloc_var(
            "float32",
            init=dot(eh, c) * T.float32(order == 2)
            - dot(eh, d) * T.float32(order == 3)
            - le * T.float32(order == 1),
        )
        l1 = T.alloc_var("float32", init=T.sqrt(dot(n1, n1)))
        l2 = T.alloc_var("float32", init=T.sqrt(dot(n2, n2)))
        if (
            l1 >= 1e-6 * length_scale * length_scale
            and l2 >= 1e-6 * length_scale * length_scale
        ):
            valid[0] = 1
            for k in T.unroll(3):
                n1[k] *= 1.0 / l1
                n2[k] *= 1.0 / l2
            cross(n1, n2, cr)
            sn = T.alloc_var("float32", init=dot(cr, eh))
            cs = T.alloc_var("float32", init=dot(n1, n2))
            theta[0] = T.atan2(sn, cs)
            for k in T.unroll(3):
                grad[k] = n1[k] * (u / l1) + n2[k] * (v / l2)


@T.macro
def bending_prepared(element, material, dt, system, grad, theta, valid):
    force, h = system.force, system.hessian
    stiff = T.alloc_var("float32", init=material.stiffness)
    damp = T.alloc_var("float32", init=material.damping)
    entry = T.alloc_var(
        "int32",
        init=T.int32(
            material.flags & 1 != 0
            and element.vertices[0, 0] >= 0
            and element.vertices[1, 0] >= 0
        ),
    )
    if entry != 0:
        if valid[0] != 0:
            k = T.alloc_var("float32", init=stiff * material.rest_length)
            for j in T.unroll(3):
                force[j] += (-k * (theta[0] - material.rest_angle)) * grad[j]
            outer(h, grad, grad, k)
            if material.flags & 2 != 0 and T.int32(material.previous_valid) != 0:
                delta = T.alloc_var("float32", init=theta[0] - material.previous_angle)
                if delta > 3.141592653589793:
                    delta -= 6.283185307179586
                elif delta < -3.141592653589793:
                    delta += 6.283185307179586
                for j in T.unroll(3):
                    force[j] += (-damp * material.rest_length * (delta / dt)) * grad[j]
                outer(h, grad, grad, damp * material.rest_length / dt)


@T.macro
def elastic_geometry(kind, x, p, geometry):
    """Current element quantities shared by force and every tangent block."""
    dim = 2 if kind == 0 else 3
    for i in T.unroll(dim):
        for k in T.unroll(3):
            if kind == 0:
                geometry[i, k] = (x[1, k] - x[0, k]) * p[i] + (x[2, k] - x[0, k]) * p[
                    2 + i
                ]
            else:
                geometry[i, k] = (
                    (x[1, k] - x[0, k]) * p[i]
                    + (x[2, k] - x[0, k]) * p[3 + i]
                    + (x[3, k] - x[0, k]) * p[6 + i]
                )
    if kind == 0:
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
                init=T.call_extern(
                    "float32",
                    "__fmul_rn",
                    geometry[0, (k + 2) % 3],
                    geometry[1, (k + 1) % 3],
                ),
            )
            error = T.alloc_var(
                "float32",
                init=T.call_extern(
                    "float32",
                    "__fmaf_rn",
                    -geometry[0, (k + 2) % 3],
                    geometry[1, (k + 1) % 3],
                    product,
                ),
            )
            normal[k] = (
                T.call_extern(
                    "float32",
                    "__fmaf_rn",
                    geometry[0, (k + 1) % 3],
                    geometry[1, (k + 2) % 3],
                    -product,
                )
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
    else:
        for i in T.unroll(3):
            for k in T.unroll(3):
                geometry[3 + i, k] = (
                    geometry[(i + 1) % 3, (k + 1) % 3]
                    * geometry[(i + 2) % 3, (k + 2) % 3]
                    - geometry[(i + 1) % 3, (k + 2) % 3]
                    * geometry[(i + 2) % 3, (k + 1) % 3]
                )
        geometry[7, 0] = (
            geometry[0, 0] * geometry[3, 0]
            + geometry[0, 1] * geometry[3, 1]
            + geometry[0, 2] * geometry[3, 2]
        )


@T.macro
def membrane(element, material, dt, system):
    geometry = T.alloc_local((8, 3), "float32")
    if material.flags & 1 != 0:
        elastic_geometry(0, element.positions, material.rest_inverse, geometry)
        membrane_prepared(element, material, dt, system, geometry)


@T.macro
def tet(element, material, dt, system):
    geometry = T.alloc_local((8, 3), "float32")
    if material.flags & 1 != 0:
        elastic_geometry(2, element.positions, material.rest_inverse, geometry)
        tet_prepared(element, material, dt, system, geometry)


@T.macro
def bending(element, material, dt, system, length_scale=1.0):
    grad = T.alloc_local((3,), "float32")
    theta = T.alloc_local((1,), "float32")
    valid = T.alloc_local((1,), "int32")
    if (
        material.flags & 1 != 0
        and element.vertices[0, 0] >= 0
        and element.vertices[1, 0] >= 0
    ):
        streamed_compact_bend_geometry(
            element.positions, element.corner, grad, theta, valid, length_scale
        )
        bending_prepared(element, material, dt, system, grad, theta, valid)


def sym_index(i, j, d):
    a, b = T.min(i, j), T.max(i, j)
    return a * d - a * (a - 1) // 2 + b - a


@T.macro
def elastic_action(
    kind, element, material, dt, direction, world, acc, cache=None, prepare=False
):
    dim = 2 if kind == 0 else 3
    if material.flags & 1 != 0:
        geometry = T.alloc_local((8, 3), "float32")
        if cache is None or prepare:
            for a in T.unroll(8):
                for i in T.unroll(3):
                    geometry[a, i] = 0
            elastic_geometry(kind, element.positions, material.rest_inverse, geometry)
        else:
            for a in T.unroll(8):
                for i in T.unroll(3):
                    geometry[a, i] = cache[element.index, a * 3 + i]
        normal = T.alloc_local((3,), "float32")
        correction = T.alloc_local((5,), "float32")
        normal_action = T.alloc_var("float32", init=0)
        if kind == 0:
            if cache is None or prepare:
                membrane_tangent_coefficients(
                    geometry,
                    material.coefficients[0],
                    material.coefficients[3]
                    * (geometry[7, 0] - material.coefficients[4]),
                    normal,
                    correction,
                )
        if prepare:
            for a in T.unroll(8):
                for i in T.unroll(3):
                    cache[element.index, a * 3 + i] = geometry[a, i]
            if kind == 0:
                for i in T.unroll(3):
                    cache[element.index, 24 + i] = normal[i]
                for i in T.unroll(5):
                    cache[element.index, 27 + i] = correction[i]
        else:
            m = T.alloc_local((dim,), "float32")
            v = T.alloc_local((dim, 3), "float32")
            ga = T.alloc_local((3,), "float32")
            fa = T.alloc_local((3,), "float32")
            p = T.alloc_local((dim + 1 if cache is None else 1, 3), "float32")
            for c in T.unroll(dim + 1 if cache is None else 1):
                for i in T.unroll(3):
                    p[c, i] = direction[element.vertices[c, 0], i, world]
            for a in T.unroll(dim):
                m[a] = 0
                for b in T.unroll(dim):
                    m[a] += material.rest_inverse[b * dim + a] * (
                        T.float32(element.corner == b + 1)
                        - T.float32(element.corner == 0)
                    )
                for i in T.unroll(3):
                    v[a, i] = 0
                    if cache is None:
                        for b in T.unroll(dim):
                            v[a, i] += material.rest_inverse[b * dim + a] * (
                                p[b + 1, i] - p[0, i]
                            )
            if cache is not None:
                for b in T.unroll(dim):
                    for i in T.unroll(3):
                        neighbor = direction[element.vertices[b + 1, 0], i, world]
                        for a in T.unroll(dim):
                            v[a, i] += material.rest_inverse[b * dim + a] * (
                                neighbor - p[0, i]
                            )
            trace = T.alloc_var("float32", init=0)
            for i in T.unroll(3):
                ga[i], fa[i] = 0, 0
                for a in T.unroll(dim):
                    ga[i] += m[a] * geometry[3 + a, i]
                    fa[i] += m[a] * geometry[a, i]
                    trace += geometry[3 + a, i] * v[a, i]
            dv = T.alloc_local((3,), "float32")
            damp = T.alloc_local((dim,), "float32")
            for i in T.unroll(3):
                dv[i] = 0
                for a in T.unroll(dim):
                    dv[i] += m[a] * v[a, i]
            for a in T.unroll(dim):
                damp[a] = 0
                if material.flags & 2 != 0:
                    for i in T.unroll(3):
                        damp[a] += geometry[a, i] * dv[i] + fa[i] * v[a, i]
            # Complete elastic/damping values before fetching cached PSD data.
            # This removes ga/fa/damp from the normal/correction live interval
            # while retaining each component's original accumulation order.
            base_value = T.alloc_local((3,), "float32")
            if cache is not None:
                for i in T.unroll(3):
                    base_value[i] = (
                        material.coefficients[3] * ga[i] * trace
                        + material.coefficients[0] * dv[i]
                    )
                    for a in T.unroll(dim):
                        if material.flags & 2 != 0:
                            base_value[i] += (
                                (2 * material.coefficients[2] / dt)
                                * geometry[a, i]
                                * damp[a]
                            )
                if kind == 0:
                    for i in T.unroll(3):
                        normal[i] = cache[element.index, 24 + i]
                    for i in T.unroll(3):
                        correction[i] = cache[element.index, 27 + i]
            if kind == 0:
                for i in T.unroll(3):
                    normal_action += normal[i] * (
                        (m[0] * correction[0] + m[1] * correction[1]) * v[0, i]
                        + (m[0] * correction[1] + m[1] * correction[2]) * v[1, i]
                    )
                if cache is not None:
                    correction[3] = cache[element.index, 30]
                    correction[4] = cache[element.index, 31]
            for i in T.unroll(3):
                value = T.alloc_var(
                    "float32",
                    init=base_value[i]
                    if cache is not None
                    else material.coefficients[3] * ga[i] * trace
                    + material.coefficients[0] * dv[i],
                )
                if cache is None:
                    for a in T.unroll(dim):
                        if material.flags & 2 != 0:
                            value += (
                                (2 * material.coefficients[2] / dt)
                                * geometry[a, i]
                                * damp[a]
                            )
                if kind == 0:
                    value += (correction[3] - material.coefficients[0]) * dv[i]
                    value += correction[4] * (
                        m[0]
                        * (
                            v[1, (i + 1) % 3] * normal[(i + 2) % 3]
                            - v[1, (i + 2) % 3] * normal[(i + 1) % 3]
                        )
                        + m[1]
                        * (
                            normal[(i + 1) % 3] * v[0, (i + 2) % 3]
                            - normal[(i + 2) % 3] * v[0, (i + 1) % 3]
                        )
                    )
                    value -= normal[i] * normal_action
                acc[i] += material.measure * value


@T.macro
def inverse3(h, inv):
    det = T.alloc_var("float32", init=determinant(h))
    for i in T.unroll(3):
        for j in T.unroll(3):
            a, b = (i + 1) % 3, (i + 2) % 3
            c, d = (j + 1) % 3, (j + 2) % 3
            inv[i, j] = T.if_then_else(
                det > 0, (h[c, a] * h[d, b] - h[c, b] * h[d, a]) / det, 0.0
            )
