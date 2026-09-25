# ruff: noqa: E741
# I is the packed integer input, matching the preserved CUDA oracle.
"""Original local numerical laws expressed in TileLang, without CUDA helpers.

Adapted from the attributed Newton expressions in numerics.cuh (Apache-2.0).
All thread mapping is left to the enclosing tile program and layout inference.
"""

import tilelang.language.common as T
from .fields import Field


def packed_offset(I, field, static_layout=None):
    return I[field] if static_layout is None else static_layout[field]


def bound_scalar(value, enabled, dtype):
    return T.alloc_var(dtype, init=value) if enabled else value


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def determinant(a):
    return (
        a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
        - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
        + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
    )


def position(Q, v, k, cache=None, base=0, extent=0, lookup=None):
    if cache is None:
        return Q[v, k]
    if isinstance(cache, tuple):
        packed, header, displacement, factors = cache
        return (
            packed[header[Field.reference] + 3 * v + k]
            + displacement[v, k] * factors[v]
        )
    if len(cache.shape) == 1:
        return cache[k * Q.shape[0] + v]
    if lookup is not None:
        if len(lookup.shape) == 1:
            return cache[lookup[v], k]
        return cache[lookup[base, v], k]
    return T.if_then_else(
        (v >= base) & (v < base + extent), cache[v - base, k], Q[v, k]
    )


def corner_position(
    corner, element_positions, Q, v, k, cache=None, base=0, extent=0, lookup=None
):
    if element_positions is not None:
        positions, corners, incidence, degree = element_positions
        return positions[corners[incidence * degree + corner], k]
    return position(Q, v, k, cache, base, extent, lookup)


def signed_floor(x):
    return T.copysign(T.max(T.abs(x), 1e-6), x)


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
def membrane(
    e,
    order,
    I,
    F,
    Q,
    dt,
    force,
    h,
    cache=None,
    base=0,
    extent=0,
    lookup=None,
    prepared=False,
    rest_soa=None,
    rest_counts=(0, 0),
    element_positions=None,
    static_layout=None,
    bind_scalars=False,
    symmetric=False,
):
    p = T.alloc_local((4,), "float32")
    f0 = T.alloc_local((3,), "float32")
    f1 = T.alloc_local((3,), "float32")
    g0 = T.alloc_local((3,), "float32")
    g1 = T.alloc_local((3,), "float32")
    ff = T.alloc_local((3,), "float32")
    dj = T.alloc_local((3,), "float32")
    w = T.alloc_local((3,), "float32")
    hh = T.alloc_local((3, 3), "float32")
    mu = bound_scalar(
        F[packed_offset(I, Field.tri_materials, static_layout) + 5 * e],
        bind_scalars,
        "float32",
    )
    lam = bound_scalar(
        F[packed_offset(I, Field.tri_materials, static_layout) + 5 * e + 1],
        bind_scalars,
        "float32",
    )
    damp = bound_scalar(
        F[packed_offset(I, Field.tri_materials, static_layout) + 5 * e + 2],
        bind_scalars,
        "float32",
    )
    if mu > 0 or lam > 0:
        a = bound_scalar(
            I[packed_offset(I, Field.tri_indices, static_layout) + 3 * e],
            bind_scalars,
            "int32",
        )
        b = bound_scalar(
            I[packed_offset(I, Field.tri_indices, static_layout) + 3 * e + 1],
            bind_scalars,
            "int32",
        )
        c = bound_scalar(
            I[packed_offset(I, Field.tri_indices, static_layout) + 3 * e + 2],
            bind_scalars,
            "int32",
        )
        for k in T.unroll(4):
            p[k] = (
                rest_soa[k * rest_counts[0] + e]
                if rest_soa is not None
                else F[packed_offset(I, Field.tri_poses, static_layout) + 4 * e + k]
            )
        for k in T.unroll(3):
            e0 = corner_position(
                1, element_positions, Q, b, k, cache, base, extent, lookup
            ) - corner_position(
                0, element_positions, Q, a, k, cache, base, extent, lookup
            )
            e1 = corner_position(
                2, element_positions, Q, c, k, cache, base, extent, lookup
            ) - corner_position(
                0, element_positions, Q, a, k, cache, base, extent, lookup
            )
            f0[k] = e0 * p[0] + e1 * p[2]
            f1[k] = e0 * p[1] + e1 * p[3]
        aa = bound_scalar(dot(f0, f0), bind_scalars, "float32")
        bb = bound_scalar(dot(f1, f1), bind_scalars, "float32")
        ab = bound_scalar(dot(f0, f1), bind_scalars, "float32")
        J = bound_scalar(
            T.sqrt(T.max(aa * bb - ab * ab, 1e-20)), bind_scalars, "float32"
        )
        invJ = bound_scalar(1.0 / J, bind_scalars, "float32")
        ln = bound_scalar(lam + mu, bind_scalars, "float32")
        alpha = bound_scalar(1.0 + mu / signed_floor(ln), bind_scalars, "float32")
        s = bound_scalar(ln * (J - alpha), bind_scalars, "float32")
        m0 = bound_scalar(
            p[0] * T.float32(order == 1)
            - p[0] * T.float32(order == 0)
            + p[2] * T.float32(order == 2)
            - p[2] * T.float32(order == 0),
            bind_scalars,
            "float32",
        )
        m1 = bound_scalar(
            p[1] * T.float32(order == 1)
            - p[1] * T.float32(order == 0)
            + p[3] * T.float32(order == 2)
            - p[3] * T.float32(order == 0),
            bind_scalars,
            "float32",
        )
        for k in T.unroll(3):
            g0[k] = (f0[k] * bb - f1[k] * ab) * invJ
            g1[k] = (f1[k] * aa - f0[k] * ab) * invJ
            ff[k] = -((mu * f0[k] + s * g0[k]) * m0 + (mu * f1[k] + s * g1[k]) * m1)
            dj[k] = g0[k] * m0 + g1[k] * m1
            w[k] = f1[k] * m0 - f0[k] * m1
        r = bound_scalar(T.max(0.0, s) / J, bind_scalars, "float32")
        diag = bound_scalar(
            mu * (m0 * m0 + m1 * m1)
            + r * (m0 * m0 * bb + m1 * m1 * aa - 2.0 * m0 * m1 * ab),
            bind_scalars,
            "float32",
        )
        for i in T.unroll(3):
            for j in T.unroll(3):
                hh[i, j] = T.if_then_else(i == j, diag, 0.0)
        outer(hh, dj, dj, ln - r, symmetric=symmetric)
        outer(hh, w, w, -r, symmetric=symmetric)
        if damp > 0:
            p0 = T.alloc_local((3,), "float32")
            p1 = T.alloc_local((3,), "float32")
            v0 = T.alloc_local((3,), "float32")
            v1 = T.alloc_local((3,), "float32")
            v2 = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                if not prepared:
                    e0p = (
                        F[packed_offset(I, Field.old_q, static_layout) + 3 * b + k]
                        - F[packed_offset(I, Field.old_q, static_layout) + 3 * a + k]
                    )
                    e1p = (
                        F[packed_offset(I, Field.old_q, static_layout) + 3 * c + k]
                        - F[packed_offset(I, Field.old_q, static_layout) + 3 * a + k]
                    )
                    p0[k] = e0p * p[0] + e1p * p[2]
                    p1[k] = e0p * p[1] + e1p * p[3]
                v0[k] = (2.0 * m0) * f0[k]
                v1[k] = m0 * f1[k] + m1 * f0[k]
                v2[k] = (2.0 * m1) * f1[k]
            if prepared:
                r0 = bound_scalar(
                    (
                        aa
                        - F[
                            packed_offset(I, Field.prior_tri_metric, static_layout)
                            + 3 * e
                        ]
                    )
                    / dt,
                    bind_scalars,
                    "float32",
                )
                r1 = bound_scalar(
                    (
                        ab
                        - F[
                            packed_offset(I, Field.prior_tri_metric, static_layout)
                            + 3 * e
                            + 1
                        ]
                    )
                    / dt,
                    bind_scalars,
                    "float32",
                )
                r2 = bound_scalar(
                    (
                        bb
                        - F[
                            packed_offset(I, Field.prior_tri_metric, static_layout)
                            + 3 * e
                            + 2
                        ]
                    )
                    / dt,
                    bind_scalars,
                    "float32",
                )
            else:
                r0 = bound_scalar((aa - dot(p0, p0)) / dt, bind_scalars, "float32")
                r1 = bound_scalar((ab - dot(p0, p1)) / dt, bind_scalars, "float32")
                r2 = bound_scalar((bb - dot(p1, p1)) / dt, bind_scalars, "float32")
            for k in T.unroll(3):
                ff[k] += -damp * (v0[k] * r0 + v1[k] * (2.0 * r1) + v2[k] * r2)
            outer(hh, v0, v0, damp / dt, symmetric=symmetric)
            outer(hh, v1, v1, 2.0 * damp / dt, symmetric=symmetric)
            outer(hh, v2, v2, damp / dt, symmetric=symmetric)
        area = F[packed_offset(I, Field.tri_areas, static_layout) + e]
        for k in T.unroll(3):
            force[k] += ff[k] * area
        for i in T.unroll(3):
            for j in T.unroll(3):
                if not symmetric or j >= i:
                    h[i, j] += hh[i, j] * area


@T.macro
def tet(
    e,
    order,
    I,
    F,
    Q,
    dt,
    force,
    h,
    cache=None,
    base=0,
    extent=0,
    lookup=None,
    rest_soa=None,
    rest_counts=(0, 0),
    element_positions=None,
    static_layout=None,
    compact=False,
    bind_scalars=False,
    symmetric=False,
):
    p = T.alloc_local((3, 3), "float32")
    edges = T.alloc_local((3, 3), "float32")
    f = T.alloc_local((3, 3), "float32")
    cof = T.alloc_local((3, 3), "float32")
    m = T.alloc_local((3,), "float32")
    cm = T.alloc_local((3,), "float32")
    mu = bound_scalar(
        F[packed_offset(I, Field.tet_materials, static_layout) + 3 * e],
        bind_scalars,
        "float32",
    )
    lam = bound_scalar(
        F[packed_offset(I, Field.tet_materials, static_layout) + 3 * e + 1],
        bind_scalars,
        "float32",
    )
    damp = bound_scalar(
        F[packed_offset(I, Field.tet_materials, static_layout) + 3 * e + 2],
        bind_scalars,
        "float32",
    )
    ln = bound_scalar(lam + mu, bind_scalars, "float32")
    if mu > 0 or lam > 0:
        for i in T.unroll(3):
            for j in T.unroll(3):
                p[i, j] = (
                    rest_soa[4 * rest_counts[0] + (3 * i + j) * rest_counts[1] + e]
                    if rest_soa is not None
                    else F[
                        packed_offset(I, Field.tet_poses, static_layout)
                        + 9 * e
                        + 3 * i
                        + j
                    ]
                )
        if compact:
            vol = bound_scalar(
                F[packed_offset(I, Field.prior_tet_state, static_layout) + 19 * e],
                bind_scalars,
                "float32",
            )
        else:
            vol = bound_scalar(1.0 / (determinant(p) * 6.0), bind_scalars, "float32")
        a = bound_scalar(
            I[packed_offset(I, Field.tet_indices, static_layout) + 4 * e],
            bind_scalars,
            "int32",
        )
        for i in T.unroll(3):
            for j in T.unroll(3):
                edges[i, j] = corner_position(
                    i + 1,
                    element_positions,
                    Q,
                    I[
                        packed_offset(I, Field.tet_indices, static_layout)
                        + 4 * e
                        + i
                        + 1
                    ],
                    j,
                    cache,
                    base,
                    extent,
                    lookup,
                ) - corner_position(
                    0, element_positions, Q, a, j, cache, base, extent, lookup
                )
        for i in T.unroll(3):
            for j in T.unroll(3):
                f[i, j] = (
                    edges[0, j] * p[0, i]
                    + edges[1, j] * p[1, i]
                    + edges[2, j] * p[2, i]
                )
        for i in T.unroll(3):
            for j in T.unroll(3):
                cof[i, j] = (
                    f[(i + 1) % 3, (j + 1) % 3] * f[(i + 2) % 3, (j + 2) % 3]
                    - f[(i + 1) % 3, (j + 2) % 3] * f[(i + 2) % 3, (j + 1) % 3]
                )
        J = bound_scalar(
            f[0, 0] * cof[0, 0] + f[0, 1] * cof[0, 1] + f[0, 2] * cof[0, 2],
            bind_scalars,
            "float32",
        )
        alpha = bound_scalar(1.0 + mu / signed_floor(ln), bind_scalars, "float32")
        s = bound_scalar(ln * (J - alpha), bind_scalars, "float32")
        if compact:
            for k in T.unroll(3):
                m[k] = F[
                    packed_offset(I, Field.prior_tet_state, static_layout)
                    + 19 * e
                    + 1
                    + 3 * order
                    + k
                ]
        else:
            for k in T.unroll(3):
                m[k] = T.if_then_else(
                    order == 0,
                    -(p[0, k] + p[1, k] + p[2, k]),
                    T.if_then_else(
                        order == 1,
                        p[0, k],
                        T.if_then_else(order == 2, p[1, k], p[2, k]),
                    ),
                )
        for k in T.unroll(3):
            cm[k] = cof[0, k] * m[0] + cof[1, k] * m[1] + cof[2, k] * m[2]
        for k in T.unroll(3):
            force[k] += -vol * (
                mu * (f[0, k] * m[0] + f[1, k] * m[1] + f[2, k] * m[2]) + s * cm[k]
            )
            h[k, k] += vol * mu * dot(m, m)
        outer(h, cm, cm, vol * ln, symmetric=symmetric)
        if damp > 0:
            ep = T.alloc_local((3, 3), "float32")
            fp = T.alloc_local((3, 3), "float32")
            grad = T.alloc_local((3,), "float32")
            if not compact:
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        ep[i, j] = (
                            F[
                                packed_offset(I, Field.old_q, static_layout)
                                + 3
                                * I[
                                    packed_offset(I, Field.tet_indices, static_layout)
                                    + 4 * e
                                    + i
                                    + 1
                                ]
                                + j
                            ]
                            - F[
                                packed_offset(I, Field.old_q, static_layout) + 3 * a + j
                            ]
                        )
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        fp[i, j] = (
                            ep[0, j] * p[0, i] + ep[1, j] * p[1, i] + ep[2, j] * p[2, i]
                        )
            for i in T.unroll(3):
                for j in T.unroll(3):
                    if j >= i:
                        for k in T.unroll(3):
                            grad[k] = f[j, k] * m[i] + f[i, k] * m[j]
                        if compact:
                            # Upper-triangle order: 00,01,02,11,12,22.
                            metric_index = i * 3 - i * (i - 1) // 2 + j - i
                            rate = bound_scalar(
                                (
                                    (
                                        f[i, 0] * f[j, 0]
                                        + f[i, 1] * f[j, 1]
                                        + f[i, 2] * f[j, 2]
                                    )
                                    - F[
                                        packed_offset(
                                            I, Field.prior_tet_state, static_layout
                                        )
                                        + 19 * e
                                        + 13
                                        + metric_index
                                    ]
                                )
                                / dt,
                                bind_scalars,
                                "float32",
                            )
                        else:
                            rate = bound_scalar(
                                (
                                    (
                                        f[i, 0] * f[j, 0]
                                        + f[i, 1] * f[j, 1]
                                        + f[i, 2] * f[j, 2]
                                    )
                                    - (
                                        fp[i, 0] * fp[j, 0]
                                        + fp[i, 1] * fp[j, 1]
                                        + fp[i, 2] * fp[j, 2]
                                    )
                                )
                                / dt,
                                bind_scalars,
                                "float32",
                            )
                        weight = bound_scalar(
                            T.if_then_else(i == j, 1.0, 2.0), bind_scalars, "float32"
                        )
                        for k in T.unroll(3):
                            force[k] += (-vol * damp * weight * rate) * grad[k]
                        outer(
                            h, grad, grad, vol * damp * weight / dt, symmetric=symmetric
                        )


@T.macro
def normalized_skew(length, normal, v, out):
    sk = T.alloc_local((3, 3), "float32")
    col = T.alloc_local((3,), "float32")
    for i in T.unroll(3):
        for j in T.unroll(3):
            sk[i, j] = 0.0
    sk[0, 1] = -v[2]
    sk[0, 2] = v[1]
    sk[1, 0] = v[2]
    sk[1, 2] = -v[0]
    sk[2, 0] = -v[1]
    sk[2, 1] = v[0]
    for j in T.unroll(3):
        for i in T.unroll(3):
            col[i] = sk[i, j]
        nd = dot(normal, col)
        inv = 1.0 / length
        for i in T.unroll(3):
            out[i, j] = (col[i] - normal[i] * nd) * inv


@T.macro
def bend_geometry(
    e,
    order,
    I,
    F,
    Q,
    old,
    need_grad,
    grad,
    theta,
    valid,
    cache=None,
    base=0,
    extent=0,
    lookup=None,
    contracted=False,
    reuse_indices=False,
    element_positions=None,
    static_layout=None,
    compact=False,
    bind_scalars=False,
):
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
        if reuse_indices:
            corner = T.alloc_var(
                "int32",
                init=I[packed_offset(I, Field.edge_indices, static_layout) + 4 * e + i],
            )
        for j in T.unroll(3):
            v = (
                corner
                if reuse_indices
                else I[packed_offset(I, Field.edge_indices, static_layout) + 4 * e + i]
            )
            if old:
                x[i, j] = F[packed_offset(I, Field.old_q, static_layout) + 3 * v + j]
            else:
                x[i, j] = corner_position(
                    i, element_positions, Q, v, j, cache, base, extent, lookup
                )
    for k in T.unroll(3):
        a[k] = x[2, k] - x[0, k]
        b[k] = x[3, k] - x[0, k]
        c[k] = x[3, k] - x[1, k]
        d[k] = x[2, k] - x[1, k]
        edge[k] = x[3, k] - x[2, k]
    cross(a, b, n1)
    cross(c, d, n2)
    l1 = bound_scalar(T.sqrt(dot(n1, n1)), bind_scalars, "float32")
    l2 = bound_scalar(T.sqrt(dot(n2, n2)), bind_scalars, "float32")
    le = bound_scalar(T.sqrt(dot(edge, edge)), bind_scalars, "float32")
    if l1 >= 1e-6 and l2 >= 1e-6 and le >= 1e-6:
        valid[0] = 1
        for k in T.unroll(3):
            n1[k] *= 1.0 / l1
            n2[k] *= 1.0 / l2
            eh[k] = edge[k] * (1.0 / le)
        cross(n1, n2, cr)
        sn = bound_scalar(dot(cr, eh), bind_scalars, "float32")
        cs = bound_scalar(dot(n1, n2), bind_scalars, "float32")
        theta[0] = T.atan2(sn, cs)
        if need_grad:
            if compact:
                # Same dihedral derivative: normals are perpendicular to edge.
                # n2 = cs*n1 + sn*(eh x n1); cs^2 + sn^2 = 1.
                # Arithmetic masks keep mixed element corners on one path.
                u = T.alloc_var(
                    "float32",
                    init=dot(eh, b) * T.float32(order == 2)
                    - dot(eh, a) * T.float32(order == 3)
                    - le * T.float32(order == 0),
                )
                v = T.alloc_var(
                    "float32",
                    init=dot(eh, c) * T.float32(order == 2)
                    - dot(eh, d) * T.float32(order == 3)
                    - le * T.float32(order == 1),
                )
                for k in T.unroll(3):
                    grad[k] = n1[k] * (u / l1) + n2[k] * (v / l2)
            elif contracted:
                va = T.alloc_local((3,), "float32")
                vb = T.alloc_local((3,), "float32")
                ca = T.alloc_local((3,), "float32")
                cb = T.alloc_local((3,), "float32")
                wa = T.alloc_local((3,), "float32")
                wb = T.alloc_local((3,), "float32")
                pa = T.alloc_local((3,), "float32")
                pb = T.alloc_local((3,), "float32")
                ga = T.alloc_local((3,), "float32")
                gb = T.alloc_local((3,), "float32")
                cross(eh, n1, ca)
                cross(eh, n2, cb)
                for k in T.unroll(3):
                    va[k] = T.if_then_else(
                        order == 0, edge[k], T.if_then_else(order == 2, -b[k], a[k])
                    )
                    vb[k] = T.if_then_else(
                        order == 1, -edge[k], T.if_then_else(order == 2, c[k], -d[k])
                    )
                    wa[k] = -cb[k] * cs - n2[k] * sn
                    wb[k] = ca[k] * cs - n1[k] * sn
                da = dot(n1, wa)
                db = dot(n2, wb)
                for k in T.unroll(3):
                    pa[k] = wa[k] - n1[k] * da
                    pb[k] = wb[k] - n2[k] * db
                cross(pa, va, ga)
                cross(pb, vb, gb)
                for k in T.unroll(3):
                    grad[k] = T.if_then_else(
                        order != 1, ga[k] * (1.0 / l1), 0.0
                    ) + T.if_then_else(order != 0, gb[k] * (1.0 / l2), 0.0)
            else:
                ma = T.alloc_local((3, 3), "float32")
                mb = T.alloc_local((3, 3), "float32")
                va = T.alloc_local((3,), "float32")
                vb = T.alloc_local((3,), "float32")
                ca = T.alloc_local((3,), "float32")
                cb = T.alloc_local((3,), "float32")
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        ma[i, j] = 0.0
                        mb[i, j] = 0.0
                for k in T.unroll(3):
                    va[k] = T.if_then_else(
                        order == 0, edge[k], T.if_then_else(order == 2, -b[k], a[k])
                    )
                    vb[k] = T.if_then_else(
                        order == 1, -edge[k], T.if_then_else(order == 2, c[k], -d[k])
                    )
                if order != 1:
                    normalized_skew(l1, n1, va, ma)
                if order != 0:
                    normalized_skew(l2, n2, vb, mb)
                cross(eh, n1, ca)
                cross(eh, n2, cb)
                for k in T.unroll(3):
                    bca = mb[0, k] * ca[0] + mb[1, k] * ca[1] + mb[2, k] * ca[2]
                    acb = ma[0, k] * cb[0] + ma[1, k] * cb[1] + ma[2, k] * cb[2]
                    an2 = ma[0, k] * n2[0] + ma[1, k] * n2[1] + ma[2, k] * n2[2]
                    bn1 = mb[0, k] * n1[0] + mb[1, k] * n1[1] + mb[2, k] * n1[2]
                    grad[k] = (bca - acb) * cs - (an2 + bn1) * sn


@T.macro
def bending(
    e,
    order,
    I,
    F,
    Q,
    dt,
    force,
    h,
    cache=None,
    base=0,
    extent=0,
    lookup=None,
    prepared=False,
    contracted=False,
    reuse_indices=False,
    element_positions=None,
    static_layout=None,
    compact=False,
    bind_scalars=False,
    symmetric=False,
):
    stiff = bound_scalar(
        F[packed_offset(I, Field.edge_bending_properties, static_layout) + 2 * e],
        bind_scalars,
        "float32",
    )
    damp = bound_scalar(
        F[packed_offset(I, Field.edge_bending_properties, static_layout) + 2 * e + 1],
        bind_scalars,
        "float32",
    )
    if reuse_indices:
        entry = T.alloc_var(
            "int32",
            init=T.int32(
                stiff > 0
                and I[packed_offset(I, Field.edge_indices, static_layout) + 4 * e] >= 0
                and I[packed_offset(I, Field.edge_indices, static_layout) + 4 * e + 1]
                >= 0
            ),
        )
    if (
        entry != 0
        if reuse_indices
        else (
            stiff > 0
            and I[packed_offset(I, Field.edge_indices, static_layout) + 4 * e] >= 0
            and I[packed_offset(I, Field.edge_indices, static_layout) + 4 * e + 1] >= 0
        )
    ):
        grad = T.alloc_local((3,), "float32")
        theta = T.alloc_local((1,), "float32")
        valid = T.alloc_local((1,), "int32")
        bend_geometry(
            e,
            order,
            I,
            F,
            Q,
            False,
            True,
            grad,
            theta,
            valid,
            cache,
            base,
            extent,
            lookup,
            contracted,
            reuse_indices,
            element_positions,
            static_layout,
            compact=compact,
            bind_scalars=bind_scalars,
        )
        if valid[0] != 0:
            k = bound_scalar(
                stiff * F[packed_offset(I, Field.edge_rest_length, static_layout) + e],
                bind_scalars,
                "float32",
            )
            for j in T.unroll(3):
                force[j] += (
                    -k
                    * (
                        theta[0]
                        - F[packed_offset(I, Field.edge_rest_angle, static_layout) + e]
                    )
                ) * grad[j]
            outer(h, grad, grad, k, symmetric=symmetric)
            if damp > 0:
                prev = T.alloc_local((1,), "float32")
                vp = T.alloc_local((1,), "int32")
                unused = T.alloc_local((3,), "float32")
                if prepared:
                    prev[0] = F[
                        packed_offset(I, Field.prior_edge_angle, static_layout) + 2 * e
                    ]
                    vp[0] = T.int32(
                        F[
                            packed_offset(I, Field.prior_edge_angle, static_layout)
                            + 2 * e
                            + 1
                        ]
                    )
                else:
                    bend_geometry(
                        e,
                        order,
                        I,
                        F,
                        Q,
                        True,
                        False,
                        unused,
                        prev,
                        vp,
                        cache,
                        base,
                        extent,
                        lookup,
                        static_layout=static_layout,
                    )
                if vp[0] != 0:
                    delta = T.alloc_var("float32")
                    delta = theta[0] - prev[0]
                    if delta > 3.141592653589793:
                        delta -= 6.283185307179586
                    elif delta < -3.141592653589793:
                        delta += 6.283185307179586
                    for j in T.unroll(3):
                        force[j] += (
                            -damp
                            * F[
                                packed_offset(I, Field.edge_rest_length, static_layout)
                                + e
                            ]
                            * (delta / dt)
                        ) * grad[j]
                    outer(
                        h,
                        grad,
                        grad,
                        damp
                        * F[packed_offset(I, Field.edge_rest_length, static_layout) + e]
                        / dt,
                        symmetric=symmetric,
                    )


@T.macro
def contact(
    e,
    slot,
    I,
    F,
    Q,
    L,
    K,
    dt,
    force,
    h,
    branches,
    cache=None,
    base=0,
    extent=0,
    lookup=None,
    static_layout=None,
    symmetric=False,
):
    x = T.alloc_local((3,), "float32")
    old = T.alloc_local((3,), "float32")
    slip = T.alloc_local((3,), "float32")
    normal = T.alloc_local((3,), "float32")
    lam = T.alloc_local((3,), "float32")
    tangent = T.alloc_local((3,), "float32")
    fc = T.alloc_local((3,), "float32")
    hc = T.alloc_local((3, 3), "float32")
    for k in T.unroll(3):
        x[k] = 0.0
        old[k] = 0.0
    for i in T.unroll(3):
        for j in T.unroll(3):
            hc[i, j] = 0.0
    for j in T.unroll(4):
        v = I[packed_offset(I, Field.contact_ids, static_layout) + 4 * e + j]
        if v >= 0:
            weight = F[
                packed_offset(I, Field.contact_weights, static_layout) + 4 * e + j
            ]
            for k in T.unroll(3):
                x[k] += position(Q, v, k, cache, base, extent, lookup) * weight
                old[k] += (
                    F[packed_offset(I, Field.old_q, static_layout) + 3 * v + k] * weight
                )
    for k in T.unroll(3):
        slip[k] = (
            x[k]
            - old[k]
            - F[packed_offset(I, Field.contact_slip_offset, static_layout) + 3 * e + k]
        )
        normal[k] = F[
            packed_offset(I, Field.contact_normals, static_layout) + 3 * e + k
        ]
        lam[k] = L[e, k]
    depth = F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 5] - dot(
        normal, x
    )
    kn = K[e]
    mu = F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 1]
    kd = F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 2]
    weight = F[packed_offset(I, Field.contact_weights, static_layout) + 4 * e + slot]
    eff = T.if_then_else(
        depth < 0,
        depth,
        depth
        - F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 4]
        * F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 3],
    )
    oldn = dot(lam, normal)
    fn = T.max(0.0, oldn + kn * eff)
    ns = dot(normal, slip)
    for k in T.unroll(3):
        tangent[k] = lam[k] - normal[k] * oldn - kn * (slip[k] - normal[k] * ns)
    length = T.sqrt(dot(tangent, tangent))
    limit = mu * fn
    if length > limit and length > 0:
        for k in T.unroll(3):
            tangent[k] *= limit / length
    for k in T.unroll(3):
        fc[k] = normal[k] * fn + tangent[k]
    branches[0] = T.int32(depth < 0)
    branches[1] = T.int32(length > limit and length > 0)
    branches[2] = T.int32(dot(fc, normal) > 0)
    branches[3] = T.int32(ns < 0)
    if dot(fc, normal) > 0:
        outer(hc, normal, normal, kn, symmetric=symmetric)
        if mu > 0:
            for k in T.unroll(3):
                hc[k, k] += kn
            outer(hc, normal, normal, -kn, symmetric=symmetric)
        if ns < 0:
            for k in T.unroll(3):
                fc[k] += (-(kd / dt) * ns) * normal[k]
            outer(hc, normal, normal, kd / dt, symmetric=symmetric)
    for k in T.unroll(3):
        force[k] += weight * fc[k]
    for i in T.unroll(3):
        for j in T.unroll(3):
            if not symmetric or j >= i:
                h[i, j] += weight * weight * hc[i, j]
