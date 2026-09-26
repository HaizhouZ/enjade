# ruff: noqa: E741
"""Original local laws with vector coordinates distributed over four lanes.

The fourth lane participates in component exchange and Hessian accumulation.
Subgroup operations are isolated in component_exchange, not implicit in tiles.
"""

import tilelang.language.common as T
from .fields import Field
from .tile_backend import component_exchange as get


def dot(a, b, mask):
    return (
        get(a, 0, mask) * get(b, 0, mask)
        + get(a, 1, mask) * get(b, 1, mask)
        + get(a, 2, mask) * get(b, 2, mask)
    )


def cross(a, b, axis, mask):
    return get(a, (axis + 1) % 3, mask) * get(b, (axis + 2) % 3, mask) - get(
        a, (axis + 2) % 3, mask
    ) * get(b, (axis + 1) % 3, mask)


@T.macro
def membrane(e, order, lane, mask, I, F, Q, layout, out, corners):
    mu = T.alloc_var("float32", init=F[layout[Field.tri_materials] + 5 * e])
    lam = T.alloc_var("float32", init=F[layout[Field.tri_materials] + 5 * e + 1])
    damp = T.alloc_var("float32", init=F[layout[Field.tri_materials] + 5 * e + 2])
    active = T.alloc_var("uint32", init=T.ballot_sync(mu > 0 or lam > 0, mask))
    if mu > 0 or lam > 0:
        axis = lane % 3
        a = get(corners, 0, active)
        b = get(corners, 1, active)
        c = get(corners, 2, active)
        p0 = T.alloc_var("float32", init=F[layout[Field.tri_poses] + 4 * e])
        p1 = T.alloc_var("float32", init=F[layout[Field.tri_poses] + 4 * e + 1])
        p2 = T.alloc_var("float32", init=F[layout[Field.tri_poses] + 4 * e + 2])
        p3 = T.alloc_var("float32", init=F[layout[Field.tri_poses] + 4 * e + 3])
        e0 = Q[b, axis] - Q[a, axis]
        e1 = Q[c, axis] - Q[a, axis]
        f0 = T.alloc_var("float32", init=e0 * p0 + e1 * p2)
        f1 = T.alloc_var("float32", init=e0 * p1 + e1 * p3)
        aa = T.alloc_var("float32", init=dot(f0, f0, active))
        bb = T.alloc_var("float32", init=dot(f1, f1, active))
        ab = T.alloc_var("float32", init=dot(f0, f1, active))
        J = T.alloc_var("float32", init=T.sqrt(T.max(aa * bb - ab * ab, 1e-20)))
        ln = T.alloc_var("float32", init=lam + mu)
        s = T.alloc_var(
            "float32",
            init=ln * (J - (1.0 + mu / T.copysign(T.max(T.abs(ln), 1e-6), ln))),
        )
        m0 = T.alloc_var(
            "float32",
            init=p0 * T.float32(order == 1)
            - p0 * T.float32(order == 0)
            + p2 * T.float32(order == 2)
            - p2 * T.float32(order == 0),
        )
        m1 = T.alloc_var(
            "float32",
            init=p1 * T.float32(order == 1)
            - p1 * T.float32(order == 0)
            + p3 * T.float32(order == 2)
            - p3 * T.float32(order == 0),
        )
        g0 = (f0 * bb - f1 * ab) * (1.0 / J)
        g1 = (f1 * aa - f0 * ab) * (1.0 / J)
        force = T.alloc_var(
            "float32", init=-((mu * f0 + s * g0) * m0 + (mu * f1 + s * g1) * m1)
        )
        dj = T.alloc_var("float32", init=g0 * m0 + g1 * m1)
        w = T.alloc_var("float32", init=f1 * m0 - f0 * m1)
        r = T.alloc_var("float32", init=T.max(0.0, s) / J)
        diag = T.alloc_var(
            "float32",
            init=mu * (m0 * m0 + m1 * m1)
            + r * (m0 * m0 * bb + m1 * m1 * aa - 2.0 * m0 * m1 * ab),
        )
        hh = T.alloc_local((3,), "float32")
        for block in T.unroll(3):
            k = lane + block * 4
            row, col = (k - 3) // 3, (k - 3) % 3
            # All participants execute exchanges even where k denotes force.
            u = get(dj, T.max(row, 0), active)
            v = get(dj, col, active)
            wu = get(w, T.max(row, 0), active)
            wv = get(w, col, active)
            hh[block] = T.if_then_else(row == col, diag, 0.0)
            hh[block] += (ln - r) * u * v
            hh[block] += -r * wu * wv
        damping_mask = T.alloc_var("uint32", init=T.ballot_sync(damp > 0, active))
        if damp > 0:
            dt = F[layout[Field.dt]]
            v0 = T.alloc_var("float32", init=(2.0 * m0) * f0)
            v1 = T.alloc_var("float32", init=m0 * f1 + m1 * f0)
            v2 = T.alloc_var("float32", init=(2.0 * m1) * f1)
            r0 = (aa - F[layout[Field.prior_tri_metric] + 3 * e]) / dt
            r1 = (ab - F[layout[Field.prior_tri_metric] + 3 * e + 1]) / dt
            r2 = (bb - F[layout[Field.prior_tri_metric] + 3 * e + 2]) / dt
            force += -damp * (v0 * r0 + v1 * (2.0 * r1) + v2 * r2)
            for block in T.unroll(3):
                k = lane + block * 4
                row, col = T.max((k - 3) // 3, 0), (k - 3) % 3
                hh[block] += (
                    (damp / dt)
                    * get(v0, row, damping_mask)
                    * get(v0, col, damping_mask)
                )
                hh[block] += (
                    (2.0 * damp / dt)
                    * get(v1, row, damping_mask)
                    * get(v1, col, damping_mask)
                )
                hh[block] += (
                    (damp / dt)
                    * get(v2, row, damping_mask)
                    * get(v2, col, damping_mask)
                )
        area = F[layout[Field.tri_areas] + e]
        for block in T.unroll(3):
            out[block] += T.if_then_else(lane + block * 4 < 3, force, hh[block]) * area


@T.macro
def bending(e, order, lane, mask, I, F, Q, layout, out, corners):
    stiff = F[layout[Field.edge_bending_properties] + 2 * e]
    damp = F[layout[Field.edge_bending_properties] + 2 * e + 1]
    a0 = get(corners, 0, mask)
    a1 = get(corners, 1, mask)
    entry = stiff > 0 and a0 >= 0 and a1 >= 0
    active = T.alloc_var("uint32", init=T.ballot_sync(entry, mask))
    if entry:
        axis = lane % 3
        x0 = Q[a0, axis]
        x1 = Q[a1, axis]
        x2 = Q[get(corners, 2, active), axis]
        x3 = Q[get(corners, 3, active), axis]
        a = T.alloc_var("float32", init=x2 - x0)
        b = T.alloc_var("float32", init=x3 - x0)
        c = T.alloc_var("float32", init=x3 - x1)
        d = T.alloc_var("float32", init=x2 - x1)
        edge = T.alloc_var("float32", init=x3 - x2)
        n1 = T.alloc_var("float32", init=cross(a, b, axis, active))
        n2 = T.alloc_var("float32", init=cross(c, d, axis, active))
        l1 = T.alloc_var("float32", init=T.sqrt(dot(n1, n1, active)))
        l2 = T.alloc_var("float32", init=T.sqrt(dot(n2, n2, active)))
        le = T.alloc_var("float32", init=T.sqrt(dot(edge, edge, active)))
        valid = l1 >= 1e-6 and l2 >= 1e-6 and le >= 1e-6
        valid_mask = T.alloc_var("uint32", init=T.ballot_sync(valid, active))
        if valid:
            n1 *= 1.0 / l1
            n2 *= 1.0 / l2
            eh = T.alloc_var("float32", init=edge * (1.0 / le))
            cr = T.alloc_var("float32", init=cross(n1, n2, axis, valid_mask))
            sn = T.alloc_var("float32", init=dot(cr, eh, valid_mask))
            cs = T.alloc_var("float32", init=dot(n1, n2, valid_mask))
            theta = T.alloc_var("float32", init=T.atan2(sn, cs))
            va = T.alloc_var(
                "float32",
                init=T.if_then_else(
                    order == 0, edge, T.if_then_else(order == 2, -b, a)
                ),
            )
            vb = T.alloc_var(
                "float32",
                init=T.if_then_else(
                    order == 1, -edge, T.if_then_else(order == 2, c, -d)
                ),
            )
            ca = T.alloc_var("float32", init=cross(eh, n1, axis, valid_mask))
            cb = T.alloc_var("float32", init=cross(eh, n2, axis, valid_mask))
            wa = T.alloc_var("float32", init=-cb * cs - n2 * sn)
            wb = T.alloc_var("float32", init=ca * cs - n1 * sn)
            da = T.alloc_var("float32", init=dot(n1, wa, valid_mask))
            db = T.alloc_var("float32", init=dot(n2, wb, valid_mask))
            pa = T.alloc_var("float32", init=wa - n1 * da)
            pb = T.alloc_var("float32", init=wb - n2 * db)
            ga = T.alloc_var("float32", init=cross(pa, va, axis, valid_mask))
            gb = T.alloc_var("float32", init=cross(pb, vb, axis, valid_mask))
            grad = T.alloc_var(
                "float32",
                init=T.if_then_else(order != 1, ga * (1.0 / l1), 0.0)
                + T.if_then_else(order != 0, gb * (1.0 / l2), 0.0),
            )
            length = F[layout[Field.edge_rest_length] + e]
            stiffness = stiff * length
            rest = F[layout[Field.edge_rest_angle] + e]
            for block in T.unroll(3):
                k = lane + block * 4
                row, col = T.max((k - 3) // 3, 0), (k - 3) % 3
                u = get(grad, row, valid_mask)
                v = get(grad, col, valid_mask)
                out[block] += T.if_then_else(
                    k < 3, (-stiffness * (theta - rest)) * grad, stiffness * u * v
                )
            damping = (
                damp > 0 and T.int32(F[layout[Field.prior_edge_angle] + 2 * e + 1]) != 0
            )
            damping_mask = T.alloc_var(
                "uint32", init=T.ballot_sync(damping, valid_mask)
            )
            if damping:
                delta = T.alloc_var(
                    "float32", init=theta - F[layout[Field.prior_edge_angle] + 2 * e]
                )
                if delta > 3.141592653589793:
                    delta -= 6.283185307179586
                elif delta < -3.141592653589793:
                    delta += 6.283185307179586
                dt = F[layout[Field.dt]]
                for block in T.unroll(3):
                    k = lane + block * 4
                    row, col = T.max((k - 3) // 3, 0), (k - 3) % 3
                    u = get(grad, row, damping_mask)
                    v = get(grad, col, damping_mask)
                    out[block] += T.if_then_else(
                        k < 3,
                        (-damp * length * (delta / dt)) * grad,
                        (damp * length / dt) * u * v,
                    )


@T.macro
def tet(e, order, lane, mask, I, F, Q, layout, out, corners):
    mu = T.alloc_var("float32", init=F[layout[Field.tet_materials] + 3 * e])
    lam = T.alloc_var("float32", init=F[layout[Field.tet_materials] + 3 * e + 1])
    damp = T.alloc_var("float32", init=F[layout[Field.tet_materials] + 3 * e + 2])
    active = T.alloc_var("uint32", init=T.ballot_sync(mu > 0 or lam > 0, mask))
    if mu > 0 or lam > 0:
        axis = lane % 3
        p0 = T.alloc_var("float32", init=F[layout[Field.tet_poses] + 9 * e + axis])
        p1 = T.alloc_var("float32", init=F[layout[Field.tet_poses] + 9 * e + 3 + axis])
        p2 = T.alloc_var("float32", init=F[layout[Field.tet_poses] + 9 * e + 6 + axis])
        det = (
            get(p0, 0, active)
            * (
                get(p1, 1, active) * get(p2, 2, active)
                - get(p1, 2, active) * get(p2, 1, active)
            )
            - get(p0, 1, active)
            * (
                get(p1, 0, active) * get(p2, 2, active)
                - get(p1, 2, active) * get(p2, 0, active)
            )
            + get(p0, 2, active)
            * (
                get(p1, 0, active) * get(p2, 1, active)
                - get(p1, 1, active) * get(p2, 0, active)
            )
        )
        vol = T.alloc_var("float32", init=1.0 / (det * 6.0))
        a = get(corners, 0, active)
        b = get(corners, 1, active)
        c = get(corners, 2, active)
        d = get(corners, 3, active)
        e0 = Q[b, axis] - Q[a, axis]
        e1 = Q[c, axis] - Q[a, axis]
        e2 = Q[d, axis] - Q[a, axis]
        f0 = T.alloc_var(
            "float32",
            init=e0 * get(p0, 0, active)
            + e1 * get(p1, 0, active)
            + e2 * get(p2, 0, active),
        )
        f1 = T.alloc_var(
            "float32",
            init=e0 * get(p0, 1, active)
            + e1 * get(p1, 1, active)
            + e2 * get(p2, 1, active),
        )
        f2 = T.alloc_var(
            "float32",
            init=e0 * get(p0, 2, active)
            + e1 * get(p1, 2, active)
            + e2 * get(p2, 2, active),
        )
        cof0 = T.alloc_var("float32", init=cross(f1, f2, axis, active))
        cof1 = T.alloc_var("float32", init=cross(f2, f0, axis, active))
        cof2 = T.alloc_var("float32", init=cross(f0, f1, axis, active))
        J = T.alloc_var("float32", init=dot(f0, cof0, active))
        ln = T.alloc_var("float32", init=lam + mu)
        s = T.alloc_var(
            "float32",
            init=ln * (J - (1.0 + mu / T.copysign(T.max(T.abs(ln), 1e-6), ln))),
        )
        m = T.alloc_var(
            "float32",
            init=T.if_then_else(
                order == 0,
                -(p0 + p1 + p2),
                T.if_then_else(order == 1, p0, T.if_then_else(order == 2, p1, p2)),
            ),
        )
        m0 = T.alloc_var("float32", init=get(m, 0, active))
        m1 = T.alloc_var("float32", init=get(m, 1, active))
        m2 = T.alloc_var("float32", init=get(m, 2, active))
        cm = T.alloc_var("float32", init=cof0 * m0 + cof1 * m1 + cof2 * m2)
        force = -vol * (mu * (f0 * m0 + f1 * m1 + f2 * m2) + s * cm)
        diag = vol * mu * (m0 * m0 + m1 * m1 + m2 * m2)
        for block in T.unroll(3):
            k = lane + block * 4
            row, col = T.max((k - 3) // 3, 0), (k - 3) % 3
            u = get(cm, row, active)
            v = get(cm, col, active)
            if k < 3:
                out[block] += force
            else:
                if row == col:
                    out[block] += diag
                out[block] += (vol * ln) * u * v
        damping_mask = T.alloc_var("uint32", init=T.ballot_sync(damp > 0, active))
        if damp > 0:
            ep0 = (
                F[layout[Field.old_q] + 3 * b + axis]
                - F[layout[Field.old_q] + 3 * a + axis]
            )
            ep1 = (
                F[layout[Field.old_q] + 3 * c + axis]
                - F[layout[Field.old_q] + 3 * a + axis]
            )
            ep2 = (
                F[layout[Field.old_q] + 3 * d + axis]
                - F[layout[Field.old_q] + 3 * a + axis]
            )
            fp0 = T.alloc_var(
                "float32",
                init=ep0 * get(p0, 0, damping_mask)
                + ep1 * get(p1, 0, damping_mask)
                + ep2 * get(p2, 0, damping_mask),
            )
            fp1 = T.alloc_var(
                "float32",
                init=ep0 * get(p0, 1, damping_mask)
                + ep1 * get(p1, 1, damping_mask)
                + ep2 * get(p2, 1, damping_mask),
            )
            fp2 = T.alloc_var(
                "float32",
                init=ep0 * get(p0, 2, damping_mask)
                + ep1 * get(p1, 2, damping_mask)
                + ep2 * get(p2, 2, damping_mask),
            )
            dt = F[layout[Field.dt]]
            for u in T.unroll(3, explicit=True):
                for v in T.unroll(3, explicit=True):
                    if v >= u:
                        fu = T.if_then_else(u == 0, f0, T.if_then_else(u == 1, f1, f2))
                        fv = T.if_then_else(v == 0, f0, T.if_then_else(v == 1, f1, f2))
                        pu = T.if_then_else(
                            u == 0, fp0, T.if_then_else(u == 1, fp1, fp2)
                        )
                        pv = T.if_then_else(
                            v == 0, fp0, T.if_then_else(v == 1, fp1, fp2)
                        )
                        grad = T.alloc_var(
                            "float32",
                            init=fv * get(m, u, damping_mask)
                            + fu * get(m, v, damping_mask),
                        )
                        rate = (
                            dot(fu, fv, damping_mask) - dot(pu, pv, damping_mask)
                        ) / dt
                        weight = T.if_then_else(u == v, 1.0, 2.0)
                        for block in T.unroll(3):
                            k = lane + block * 4
                            row, col = T.max((k - 3) // 3, 0), (k - 3) % 3
                            ga = get(grad, row, damping_mask)
                            gb = get(grad, col, damping_mask)
                            out[block] += T.if_then_else(
                                k < 3,
                                (-vol * damp * weight * rate) * grad,
                                (vol * damp * weight / dt) * ga * gb,
                            )


@T.macro
def contact(e, slot, lane, mask, I, F, Q, L, K, layout, out, corners):
    axis = lane % 3
    x = T.alloc_var("float32", init=0.0)
    old = T.alloc_var("float32", init=0.0)
    for j in T.unroll(4):
        v = get(corners, j, mask)
        if v >= 0:
            weight = F[layout[Field.contact_weights] + 4 * e + j]
            x += Q[v, axis] * weight
            old += F[layout[Field.old_q] + 3 * v + axis] * weight
    slip = T.alloc_var(
        "float32", init=x - old - F[layout[Field.contact_slip_offset] + 3 * e + axis]
    )
    normal = T.alloc_var(
        "float32", init=F[layout[Field.contact_normals] + 3 * e + axis]
    )
    lam = T.alloc_var("float32", init=L[e, axis])
    depth = F[layout[Field.contact_params] + 7 * e + 5] - dot(normal, x, mask)
    kn = T.alloc_var("float32", init=K[e])
    mu = F[layout[Field.contact_params] + 7 * e + 1]
    kd = F[layout[Field.contact_params] + 7 * e + 2]
    weight = F[layout[Field.contact_weights] + 4 * e + slot]
    eff = T.if_then_else(
        depth < 0,
        depth,
        depth
        - F[layout[Field.contact_params] + 7 * e + 4]
        * F[layout[Field.contact_params] + 7 * e + 3],
    )
    oldn = T.alloc_var("float32", init=dot(lam, normal, mask))
    fn = T.alloc_var("float32", init=T.max(0.0, oldn + kn * eff))
    ns = T.alloc_var("float32", init=dot(normal, slip, mask))
    tangent = T.alloc_var(
        "float32", init=lam - normal * oldn - kn * (slip - normal * ns)
    )
    length = T.alloc_var("float32", init=T.sqrt(dot(tangent, tangent, mask)))
    limit = mu * fn
    if length > limit and length > 0:
        tangent *= limit / length
    fc = T.alloc_var("float32", init=normal * fn + tangent)
    active = T.alloc_var("bool", init=dot(fc, normal, mask) > 0)
    if active and ns < 0:
        fc += (-(kd / F[layout[Field.dt]]) * ns) * normal
    for block in T.unroll(3):
        k = lane + block * 4
        row, col = T.max((k - 3) // 3, 0), (k - 3) % 3
        a = get(normal, row, mask)
        b = get(normal, col, mask)
        hc = T.alloc_var("float32", init=0.0)
        if active:
            hc += kn * a * b
            if mu > 0:
                if row == col:
                    hc += kn
                hc += -kn * a * b
            if ns < 0:
                hc += (kd / F[layout[Field.dt]]) * a * b
        out[block] += T.if_then_else(k < 3, weight * fc, weight * weight * hc)
