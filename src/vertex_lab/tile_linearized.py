# ruff: noqa: E741
"""Experimental element constitutive preparation; inferred TileLang layouts."""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_math import cross, dot, determinant, signed_floor
from .fields import Field
from .tile_element_contributions import write_contributions


@jit
def make_prepare(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    ne: int,
    kind: int,
    layout: tuple,
    compact: bool = False,
    contributions: bool = False,
    diagonal_contributions: bool = False,
):
    assert not (contributions or diagonal_contributions) or compact
    assert not (contributions and diagonal_contributions)
    dim = 2 if kind == 0 else 3
    degree = 3 if kind == 0 else 4
    stride = ((28, 14, 43) if compact else (48, 14, 102))[kind]
    output_stride = (
        stride + 9 * degree
        if diagonal_contributions
        else (54 if kind == 0 else 90)
        if contributions
        else stride
    )
    index_field = (Field.tri_indices, Field.edge_indices, Field.tet_indices)[kind]

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        E: T.Tensor((worlds, output_stride, max(1, ne)), "float32"),
    ):
        with T.Kernel(T.ceildiv(max(1, ne), 64), worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            for lane in T.Parallel(64):
                e = bx * 64 + lane
                if e < ne:
                    value = T.alloc_local((stride,), "float32")
                    for k in T.serial(stride):
                        value[k] = 0.0
                    dt = F[layout[Field.dt]]
                    if kind != 1:
                        mu = T.alloc_var(
                            "float32",
                            init=F[
                                layout[
                                    (
                                        Field.tri_materials
                                        if kind == 0
                                        else Field.tet_materials
                                    )
                                ]
                                + (5 if kind == 0 else 3) * e
                            ],
                        )
                        lam = T.alloc_var(
                            "float32",
                            init=F[
                                layout[
                                    (
                                        Field.tri_materials
                                        if kind == 0
                                        else Field.tet_materials
                                    )
                                ]
                                + (5 if kind == 0 else 3) * e
                                + 1
                            ],
                        )
                        damp = T.alloc_var(
                            "float32",
                            init=F[
                                layout[
                                    (
                                        Field.tri_materials
                                        if kind == 0
                                        else Field.tet_materials
                                    )
                                ]
                                + (5 if kind == 0 else 3) * e
                                + 2
                            ],
                        )
                        if mu > 0 or lam > 0:
                            pose = T.alloc_local((dim, dim), "float32")
                            shape = T.alloc_local((degree, dim), "float32")
                            f = T.alloc_local((dim, 3), "float32")
                            old = T.alloc_local((dim, 3), "float32")
                            g = T.alloc_local((dim, 3), "float32")
                            p = T.alloc_local((dim, 3), "float32")
                            h = T.alloc_local((dim * 3, dim * 3), "float32")
                            for i in T.unroll(dim):
                                for j in T.unroll(dim):
                                    pose[i, j] = F[
                                        layout[
                                            (
                                                Field.tri_poses
                                                if kind == 0
                                                else Field.tet_poses
                                            )
                                        ]
                                        + dim * dim * e
                                        + dim * i
                                        + j
                                    ]
                            for i in T.unroll(dim):
                                shape[0, i] = 0.0
                                for j in T.unroll(dim):
                                    shape[j + 1, i] = pose[j, i]
                                    shape[0, i] -= pose[j, i]
                                for k in T.unroll(3):
                                    f[i, k] = 0.0
                                    old[i, k] = 0.0
                                    for j in T.unroll(dim):
                                        a = I[layout[index_field] + degree * e]
                                        b = I[layout[index_field] + degree * e + j + 1]
                                        f[i, k] += (
                                            Q[world, b, k] - Q[world, a, k]
                                        ) * pose[j, i]
                                        old[i, k] += (
                                            F[layout[Field.old_q] + 3 * b + k]
                                            - F[layout[Field.old_q] + 3 * a + k]
                                        ) * pose[j, i]
                            measure = T.alloc_var("float32")
                            J = T.alloc_var("float32")
                            if kind == 0:
                                aa = T.alloc_var(
                                    "float32",
                                    init=f[0, 0] * f[0, 0]
                                    + f[0, 1] * f[0, 1]
                                    + f[0, 2] * f[0, 2],
                                )
                                bb = T.alloc_var(
                                    "float32",
                                    init=f[1, 0] * f[1, 0]
                                    + f[1, 1] * f[1, 1]
                                    + f[1, 2] * f[1, 2],
                                )
                                ab = T.alloc_var(
                                    "float32",
                                    init=f[0, 0] * f[1, 0]
                                    + f[0, 1] * f[1, 1]
                                    + f[0, 2] * f[1, 2],
                                )
                                J = T.sqrt(T.max(aa * bb - ab * ab, 1e-20))
                                for k in T.unroll(3):
                                    g[0, k] = (bb * f[0, k] - ab * f[1, k]) / J
                                    g[1, k] = (aa * f[1, k] - ab * f[0, k]) / J
                                measure = F[layout[Field.tri_areas] + e]
                            else:
                                for i in T.unroll(3):
                                    for j in T.unroll(3):
                                        g[i, j] = (
                                            f[(i + 1) % 3, (j + 1) % 3]
                                            * f[(i + 2) % 3, (j + 2) % 3]
                                            - f[(i + 1) % 3, (j + 2) % 3]
                                            * f[(i + 2) % 3, (j + 1) % 3]
                                        )
                                J = (
                                    f[0, 0] * g[0, 0]
                                    + f[0, 1] * g[0, 1]
                                    + f[0, 2] * g[0, 2]
                                )
                                measure = 1.0 / (determinant(pose) * 6.0)
                            ln = T.alloc_var("float32", init=lam + mu)
                            s = T.alloc_var(
                                "float32", init=ln * (J - (1.0 + mu / signed_floor(ln)))
                            )
                            for i in T.unroll(dim):
                                for k in T.unroll(3):
                                    p[i, k] = mu * f[i, k] + s * g[i, k]
                            if not compact:
                                for u in T.unroll(dim * 3):
                                    for v in T.unroll(dim * 3):
                                        h[u, v] = (
                                            mu * T.float32(u == v)
                                            + ln * g[u // 3, u % 3] * g[v // 3, v % 3]
                                        )
                                        if kind == 0:
                                            if u // 3 == v // 3:
                                                other = 1 - u // 3
                                                h[u, v] += (T.max(s, 0.0) / J) * (
                                                    (bb if u < 3 else aa)
                                                    * T.float32(u % 3 == v % 3)
                                                    - f[other, u % 3] * f[other, v % 3]
                                                    - g[u // 3, u % 3]
                                                    * g[v // 3, v % 3]
                                                )
                                            else:
                                                a = u % 3 if u < 3 else v % 3
                                                b = v % 3 if u < 3 else u % 3
                                                h[u, v] += (T.max(s, 0.0) / J) * (
                                                    2.0 * f[0, a] * f[1, b]
                                                    - f[1, a] * f[0, b]
                                                    - ab * T.float32(a == b)
                                                    - g[0, a] * g[1, b]
                                                )
                            if damp > 0:
                                for i in T.unroll(dim):
                                    for j in T.unroll(dim):
                                        if j >= i:
                                            rate = T.alloc_var("float32", init=0.0)
                                            for k in T.unroll(3):
                                                rate += (
                                                    f[i, k] * f[j, k]
                                                    - old[i, k] * old[j, k]
                                                )
                                            rate /= dt
                                            weight = 1.0 if i == j else 2.0
                                            vgrad = T.alloc_local((dim * 3,), "float32")
                                            for u in T.unroll(dim * 3):
                                                vgrad[u] = (
                                                    T.float32(u // 3 == i) * f[j, u % 3]
                                                    + T.float32(u // 3 == j)
                                                    * f[i, u % 3]
                                                )
                                                p[u // 3, u % 3] += (
                                                    damp * weight * rate * vgrad[u]
                                                )
                                            if not compact:
                                                for u in T.unroll(dim * 3):
                                                    for v in T.unroll(dim * 3):
                                                        h[u, v] += (
                                                            damp
                                                            * weight
                                                            / dt
                                                            * vgrad[u]
                                                            * vgrad[v]
                                                        )
                            for i in T.unroll(degree):
                                for j in T.unroll(dim):
                                    value[dim * i + j] = shape[i, j]
                            for u in T.unroll(dim * 3):
                                value[degree * dim + u] = -measure * p[u // 3, u % 3]
                                if compact:
                                    value[degree * dim + dim * 3 + u] = f[u // 3, u % 3]
                                    value[degree * dim + dim * 6 + u] = g[u // 3, u % 3]
                                else:
                                    for v in T.unroll(dim * 3):
                                        value[
                                            degree * dim + dim * 3 + u * dim * 3 + v
                                        ] = measure * h[u, v]
                            if compact:
                                value[degree * dim + dim * 9] = measure * mu
                                value[degree * dim + dim * 9 + 1] = measure * ln
                                value[degree * dim + dim * 9 + 2] = (
                                    measure * T.max(s, 0.0) / J if kind == 0 else 0.0
                                )
                                value[degree * dim + dim * 9 + 3] = (
                                    measure * T.max(damp, 0.0) / dt
                                )
                    else:
                        stiff = F[layout[Field.edge_bending_properties] + 2 * e]
                        damp = F[layout[Field.edge_bending_properties] + 2 * e + 1]
                        if (
                            stiff > 0
                            and I[layout[index_field] + 4 * e] >= 0
                            and I[layout[index_field] + 4 * e + 1] >= 0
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
                            for i in T.unroll(4):
                                for k in T.unroll(3):
                                    x[i, k] = Q[
                                        world, I[layout[index_field] + 4 * e + i], k
                                    ]
                            for k in T.unroll(3):
                                a[k], b[k] = x[2, k] - x[0, k], x[3, k] - x[0, k]
                                c[k], d[k] = x[3, k] - x[1, k], x[2, k] - x[1, k]
                                edge[k] = x[3, k] - x[2, k]
                            cross(a, b, n1)
                            cross(c, d, n2)
                            l1 = T.alloc_var("float32", init=T.sqrt(dot(n1, n1)))
                            l2 = T.alloc_var("float32", init=T.sqrt(dot(n2, n2)))
                            le = T.alloc_var("float32", init=T.sqrt(dot(edge, edge)))
                            if l1 >= 1e-6 and l2 >= 1e-6 and le >= 1e-6:
                                for k in T.unroll(3):
                                    n1[k] /= l1
                                    n2[k] /= l2
                                    eh[k] = edge[k] / le
                                cross(n1, n2, cr)
                                theta = T.alloc_var(
                                    "float32", init=T.atan2(dot(cr, eh), dot(n1, n2))
                                )
                                length = F[layout[Field.edge_rest_length] + e]
                                fc = T.alloc_var(
                                    "float32",
                                    init=-stiff
                                    * length
                                    * (theta - F[layout[Field.edge_rest_angle] + e]),
                                )
                                hc = T.alloc_var("float32", init=stiff * length)
                                if (
                                    damp > 0
                                    and F[layout[Field.prior_edge_angle] + 2 * e + 1]
                                    != 0
                                ):
                                    delta = T.alloc_var(
                                        "float32",
                                        init=theta
                                        - F[layout[Field.prior_edge_angle] + 2 * e],
                                    )
                                    if delta > 3.141592653589793:
                                        delta -= 6.283185307179586
                                    elif delta < -3.141592653589793:
                                        delta += 6.283185307179586
                                    fc -= damp * length * delta / dt
                                    hc += damp * length / dt
                                for i in T.unroll(4):
                                    u = T.alloc_var(
                                        "float32",
                                        init=-le
                                        if i == 0
                                        else dot(eh, b)
                                        if i == 2
                                        else -dot(eh, a)
                                        if i == 3
                                        else 0.0,
                                    )
                                    v = T.alloc_var(
                                        "float32",
                                        init=-le
                                        if i == 1
                                        else dot(eh, c)
                                        if i == 2
                                        else -dot(eh, d)
                                        if i == 3
                                        else 0.0,
                                    )
                                    for k in T.unroll(3):
                                        value[3 * i + k] = n1[k] * (u / l1) + n2[k] * (
                                            v / l2
                                        )
                                value[12] = fc
                                value[13] = hc

                    if contributions:
                        write_contributions(value, E, world, e, kind)
                    else:
                        for k in T.unroll(stride):
                            E[world, k, e] = value[k]
                    if diagonal_contributions:
                        write_contributions(
                            value, E, world, e, kind, diagonal_only=True
                        )

    return main


@T.macro
def frozen_response(e, order, I, Q, Ref, E, kind, force, layout):
    if kind == 1:
        delta = T.alloc_var("float32", init=0.0)
        for corner in T.unroll(4):
            v = I[layout[Field.edge_indices] + 4 * e + corner]
            if v >= 0:
                for k in T.unroll(3):
                    delta += E[3 * corner + k, e] * (Q[v, k] - Ref[v, k])
        for k in T.unroll(3):
            force[k] -= E[13, e] * E[3 * order + k, e] * delta
    else:
        df = T.alloc_local(((6 if kind == 0 else 9),), "float32")
        # Construct displacement gradients from edges; common translations cancel.
        for a in T.unroll(2 if kind == 0 else 3):
            for k in T.unroll(3):
                df[3 * a + k] = 0.0
                for corner in T.unroll(1, 3 if kind == 0 else 4):
                    v = I[
                        layout[Field.tri_indices if kind == 0 else Field.tet_indices]
                        + (3 if kind == 0 else 4) * e
                        + corner
                    ]
                    root = I[
                        layout[Field.tri_indices if kind == 0 else Field.tet_indices]
                        + (3 if kind == 0 else 4) * e
                    ]
                    df[3 * a + k] += E[(2 if kind == 0 else 3) * corner + a, e] * (
                        (Q[v, k] - Ref[v, k]) - (Q[root, k] - Ref[root, k])
                    )
        dim = 2 if kind == 0 else 3
        ns = 6 if kind == 0 else 12
        f = T.alloc_local((dim, 3), "float32")
        g = T.alloc_local((dim, 3), "float32")
        dp = T.alloc_local((dim, 3), "float32")
        dj = T.alloc_var("float32", init=0.0)
        for a in T.unroll(dim):
            for k in T.unroll(3):
                f[a, k] = E[ns + dim * 3 + a * 3 + k, e]
                g[a, k] = E[ns + dim * 6 + a * 3 + k, e]
                dj += g[a, k] * df[3 * a + k]
        mu = T.alloc_var("float32", init=E[ns + dim * 9, e])
        ln = T.alloc_var("float32", init=E[ns + dim * 9 + 1, e])
        r = T.alloc_var("float32", init=E[ns + dim * 9 + 2, e])
        damp = T.alloc_var("float32", init=E[ns + dim * 9 + 3, e])
        for a in T.unroll(dim):
            for k in T.unroll(3):
                dp[a, k] = mu * df[3 * a + k] + (ln - r) * g[a, k] * dj
        if kind == 0:
            aa = T.alloc_var("float32", init=0.0)
            bb = T.alloc_var("float32", init=0.0)
            ab = T.alloc_var("float32", init=0.0)
            ad0 = T.alloc_var("float32", init=0.0)
            ad1 = T.alloc_var("float32", init=0.0)
            bd0 = T.alloc_var("float32", init=0.0)
            bd1 = T.alloc_var("float32", init=0.0)
            for k in T.unroll(3):
                aa += f[0, k] * f[0, k]
                bb += f[1, k] * f[1, k]
                ab += f[0, k] * f[1, k]
                ad0 += f[0, k] * df[k]
                ad1 += f[0, k] * df[3 + k]
                bd0 += f[1, k] * df[k]
                bd1 += f[1, k] * df[3 + k]
            for k in T.unroll(3):
                dp[0, k] += r * (
                    bb * df[k]
                    - f[1, k] * bd0
                    + 2.0 * f[0, k] * bd1
                    - f[1, k] * ad1
                    - ab * df[3 + k]
                )
                dp[1, k] += r * (
                    aa * df[3 + k]
                    - f[0, k] * ad1
                    + 2.0 * f[1, k] * ad0
                    - f[0, k] * bd0
                    - ab * df[k]
                )
        if damp > 0:
            for a in T.unroll(dim):
                for b in T.unroll(dim):
                    dc = T.alloc_var("float32", init=0.0)
                    for k in T.unroll(3):
                        dc += f[a, k] * df[3 * b + k] + f[b, k] * df[3 * a + k]
                    for k in T.unroll(3):
                        dp[a, k] += 2.0 * damp * f[b, k] * dc
        for k in T.unroll(3):
            for a in T.unroll(dim):
                force[k] -= E[dim * order + a, e] * dp[a, k]
