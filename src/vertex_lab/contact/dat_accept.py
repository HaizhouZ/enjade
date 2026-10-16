# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Dynamic DAT preparation, relative-motion acceptance and count publication."""

from itertools import product

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments, local_arrays, view
from vertex_lab.common.fields import Field
from vertex_lab.common.types import DatAcceptance
from vertex_lab.contact.arguments import DatPair, ShapeState, shape_arrays
from vertex_lab.contact.contact import closest_triangle, edge_st
from vertex_lab.contact.shape import rigid_support, round_down, shape_direction
from vertex_lab.contact.shape_bounds import vertex_shape
from vertex_lab.model.body_dat import curve_fraction


@variants(())
def header_program():
    worlds, ni = T.dynamic("worlds ni")

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        cap: T.int32,
    ):
        with T.Kernel(worlds) as w:
            I[w, Field.candidate_count] = T.min(Count[w, 0], cap)

    return main


@variants(())
def empty_refresh_program():
    worlds, ni = T.dynamic("worlds ni")
    """Publish an empty mesh CSR and retain analytic-plane capacity failures."""

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        ContactEnds: T.Tensor((worlds, T.dynamic("vertices")), "int32"),
        n: T.int32,
        cap: T.int32,
    ):
        layout = view(I, (ni,), dtype="int32")
        with T.Kernel(T.ceildiv(n + 1, 128), worlds, threads=128) as (block, w):
            for lane in T.Parallel(128):
                v = block * 128 + lane
                if v < n:
                    ContactEnds[w, v] = I[w, layout[Field.contact_offsets] + v]
                if v == n:
                    I[w, layout[Field.contact_offsets] + n] = 0
                if v == 0:
                    I[w, Field.candidate_count] = 0
                    I[w, Field.contact_count] = 0
                    I[w, Field.dat_vertex_count] = 0
                    Count[w, 0] = 0
                    Count[w, 1] = 0
                    if PlaneCounts[w] > cap:
                        T.atomic_or(Count[w, 2], 1)
                    if Control[w, 0] < 2147483647:
                        Control[w, 0] += 1
                    else:
                        T.atomic_or(Count[w, 2], 2)
                    Control[w, 1] = 0
                    Control[w, 2] = 0
                    Control[w, 3] = 0

    return main


@variants(())
def initialize_program():
    worlds, ni, extent = T.dynamic("worlds ni extent")

    @T.prim_func
    def main(
        Header: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Caps: T.Tensor((worlds, extent), "float32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
    ):
        with T.Kernel(T.ceildiv(extent, 128), worlds, threads=128) as (block, w):
            v = block * 128 + T.get_thread_binding()
            if v < extent:
                Previous[w, v], Next[w, v], Caps[w, v] = 0, 1, 1
            if v < 2:
                Count[w, v] = 0
                Sizes[w, v] = 0
            if v == 0:
                Header[w, Field.candidate_count] = 0
                Header[w, Field.contact_count] = 0
                ActiveCount[w] = 0

    return main


@T.macro
def unknown(v, I, n, bodies, out):
    out[0] = v
    if I[Field.dat_group] != 0:
        out[0] = I[I[Field.dat_group] + v]
    if bodies > 0:
        owner = I[I[Field.vertex_body] + v]
        if owner >= 0:
            out[0] = n + owner


@T.macro
def accept_pair(pair, gamma, acceptance, w, changed, I):
    kind, c, gaps, owners = pair.kind, pair.coefficients, pair.gaps, pair.owners
    previous, next_ = acceptance.previous, acceptance.next
    enabled = T.alloc_var("bool", init=True)
    if I[Field.rigid_dat_disabled] != 0:
        for h in T.unroll(4):
            if owners[h] >= I[Field.vertex_count]:
                enabled = False
    changed[0] = False
    if enabled:
        bounds = T.alloc_local((4,), "float32")
        for h in T.unroll(4):
            bounds[h] = 1.0
        for h in T.unroll(4):
            if kind != 0 or h < 3:
                a = T.if_then_else(kind == 0, 0, h // 2)
                b = T.if_then_else(kind == 0, h + 1, 2 + h % 2)
                closing = T.ieee_add(
                    T.max(-c[a], 0.0), T.max(-c[b], 0.0), rounding_mode="ru"
                )
                if closing > 0:
                    budget_base = T.ieee_mul(gamma, gaps[h], rounding_mode="rd")
                    budget_open_a = T.ieee_fmaf(
                        T.max(c[a], 0.0),
                        previous[w, owners[a]],
                        budget_base,
                        rounding_mode="rd",
                    )
                    budget = T.ieee_fmaf(
                        T.max(c[b], 0.0),
                        previous[w, owners[b]],
                        budget_open_a,
                        rounding_mode="rd",
                    )
                    if budget < closing:
                        bound = T.max(
                            0.0, T.ieee_fdiv(budget, closing, rounding_mode="rd")
                        )
                        if c[a] < 0:
                            bounds[a] = T.min(bounds[a], bound)
                        if c[b] < 0:
                            bounds[b] = T.min(bounds[b], bound)
        changed[0] = False
        for h in T.unroll(4):
            if bounds[h] < 1.0:
                changed[0] = True
                T.atomic_min(next_[w, owners[h]], bounds[h])


@T.macro
def direction_coefficients(pair, acceptance, w, n, bodies, precise=False):
    kind, ids, owners = pair.kind, pair.ids, pair.owners
    normal, c = pair.normal, pair.coefficients
    D, Curve = acceptance.proposal, acceptance.curve
    for h in T.unroll(4):
        sign = T.if_then_else(T.if_then_else(kind == 0, h == 0, h < 2), 1.0, -1.0)
        value = T.alloc_var("float64" if precise else "float32", init=0)
        for k in T.unroll(3):
            velocity = T.alloc_var("float32", init=D[w, ids[h], k])
            if bodies > 0:
                if owners[h] >= n:
                    velocity = Curve[w, ids[h], k]
            if precise:
                value += T.float64(sign) * T.float64(normal[k]) * T.float64(velocity)
            else:
                value = T.ieee_fmaf(
                    sign * normal[k], velocity, value, rounding_mode="rd"
                )
        if precise:
            if bodies > 0:
                if owners[h] >= n:
                    norm = T.sqrt(
                        T.float64(normal[0]) * T.float64(normal[0])
                        + T.float64(normal[1]) * T.float64(normal[1])
                        + T.float64(normal[2]) * T.float64(normal[2])
                    )
                    value -= 0.5 * norm * T.float64(Curve[w, ids[h], 3])
            c[h] = T.float32(value)
            if T.float64(c[h]) > value:
                c[h] = T.nextafter(c[h], -T.infinity("float32"))
        else:
            if bodies > 0:
                if owners[h] >= n and Curve[w, ids[h], 3] > 0:
                    squared = T.alloc_var("float32", init=0)
                    for k in T.unroll(3):
                        squared = T.ieee_fmaf(
                            normal[k], normal[k], squared, rounding_mode="ru"
                        )
                    norm = T.ieee_fsqrt(squared, rounding_mode="ru")
                    remainder = T.ieee_mul(
                        0.5 * norm, Curve[w, ids[h], 3], rounding_mode="ru"
                    )
                    value = T.ieee_sub(value, remainder, rounding_mode="rd")
            c[h] = value


@T.macro
def prepare_pair(acceptance, pair, I, F, Geometry, w, e, n, bodies):
    kind, ids = pair.kind, pair.ids
    normal, c, gaps = pair.normal, pair.coefficients, pair.gaps
    direction_coefficients(pair, acceptance, w, n, bodies)
    unrestricted = T.alloc_var(
        "bool",
        init=(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
        >= 0.5,
    )
    for k in T.unroll(3):
        unrestricted = unrestricted and T.isfinite(normal[k])
    for h in T.unroll(4):
        a = T.if_then_else(kind == 0, 0, h // 2)
        b = T.if_then_else(kind == 0, T.min(h + 1, 3), 2 + h % 2)
        gaps[h] = 0
        publication_scale = T.alloc_var("float32", init=F[I[Field.length_scale]])
        for k in T.unroll(3):
            publication_scale = T.max(
                publication_scale,
                T.max(
                    T.abs(F[I[Field.reference] + 3 * ids[a] + k]),
                    T.abs(F[I[Field.reference] + 3 * ids[b] + k]),
                ),
            )
            gaps[h] = T.ieee_fmaf(
                normal[k],
                F[I[Field.reference] + 3 * ids[a] + k],
                gaps[h],
                rounding_mode="rd",
            )
            gaps[h] = T.ieee_fmaf(
                -normal[k],
                F[I[Field.reference] + 3 * ids[b] + k],
                gaps[h],
                rounding_mode="rd",
            )
        # Preserve a positive separation through FP32 anchor publication.
        if (
            T.ieee_mul(gaps[h], 1.0 - F[I[Field.dat_gamma]], rounding_mode="rd")
            < 8e-7 * publication_scale
        ):
            gaps[h] = T.ieee_sub(gaps[h], 8e-7 * publication_scale, rounding_mode="rd")
        closing = T.ieee_add(T.max(-c[a], 0.0), T.max(-c[b], 0.0), rounding_mode="ru")
        budget = T.ieee_mul(F[I[Field.dat_gamma]], gaps[h], rounding_mode="rd")
        unrestricted = (
            unrestricted
            and gaps[h] >= 0
            and budget >= closing
            and T.isfinite(gaps[h])
            and T.isfinite(c[h])
        )
    if not unrestricted:
        gap64 = T.alloc_local((4,), "float64")
        scales = T.alloc_local((4,), "float64")
        repair = T.alloc_var(
            "bool",
            init=(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
            < 0.5,
        )
        for h in T.unroll(4):
            a = T.if_then_else(kind == 0, 0, h // 2)
            b = T.if_then_else(kind == 0, T.min(h + 1, 3), 2 + h % 2)
            gap64[h] = 0
            scales[h] = T.float64(F[I[Field.length_scale]])
            for k in T.unroll(3):
                ra = T.float64(F[I[Field.reference] + 3 * ids[a] + k])
                rb = T.float64(F[I[Field.reference] + 3 * ids[b] + k])
                gap64[h] += T.float64(normal[k]) * (ra - rb)
                scales[h] = T.max(scales[h], T.max(T.abs(ra), T.abs(rb)))
            if gap64[h] < 0:
                repair = True
        if repair:
            p0, p1, p2, p3, nearest, sep = local_arrays(6, (3,), "float64")
            st = T.alloc_local((2,), "float64")
            for k in T.unroll(3):
                origin = T.float64(F[I[Field.reference] + 3 * ids[0] + k])
                p0[k] = 0
                p1[k] = T.float64(F[I[Field.reference] + 3 * ids[1] + k]) - origin
                p2[k] = T.float64(F[I[Field.reference] + 3 * ids[2] + k]) - origin
                p3[k] = T.float64(F[I[Field.reference] + 3 * ids[3] + k]) - origin
            if kind == 0:
                closest_triangle(p1, p2, p3, p0, nearest, "float64")
                for k in T.unroll(3):
                    sep[k] = -nearest[k]
            else:
                edge_st(
                    p0,
                    p1,
                    p2,
                    p3,
                    st,
                    1e-24 * F[I[Field.length_scale]] * F[I[Field.length_scale]],
                    "float64",
                )
                for k in T.unroll(3):
                    nearest[k] = p2[k] + st[1] * (p3[k] - p2[k])
                    sep[k] = st[0] * p1[k] - nearest[k]
            length = T.sqrt(sep[0] * sep[0] + sep[1] * sep[1] + sep[2] * sep[2])
            for k in T.unroll(3):
                normal[k] = T.float32(sep[k] / T.max(length, 1e-30))
                Geometry[w, e, k] = normal[k]
                Geometry[w, e, 3 + k] = T.float32(
                    nearest[k] + T.float64(F[I[Field.reference] + 3 * ids[0] + k])
                )
                Geometry[w, e, 6 + k] = T.float32(sep[k])
            if length < 1e-14 * F[I[Field.length_scale]]:
                T.atomic_or(acceptance.status[w, 2], 32)
        for k in T.unroll(3):
            if not T.isfinite(normal[k]):
                T.atomic_or(acceptance.status[w, 2], 32)
        direction_coefficients(pair, acceptance, w, n, bodies, precise=True)
        for h in T.unroll(4):
            a = T.if_then_else(kind == 0, 0, h // 2)
            b = T.if_then_else(kind == 0, T.min(h + 1, 3), 2 + h % 2)
            value = T.alloc_var("float64", init=gap64[h])
            if repair:
                value = 0
                for k in T.unroll(3):
                    ra = T.float64(F[I[Field.reference] + 3 * ids[a] + k])
                    rb = T.float64(F[I[Field.reference] + 3 * ids[b] + k])
                    value += T.float64(normal[k]) * (ra - rb)
            if value < -8e-7 * scales[h]:
                T.atomic_or(acceptance.status[w, 2], 32)
            if value * (1.0 - T.float64(F[I[Field.dat_gamma]])) < 8e-7 * scales[h]:
                value = T.max(T.float64(0), value - 8e-7 * scales[h])
            gaps[h] = T.float32(value)
            if T.float64(gaps[h]) > value and value > 0:
                gaps[h] = T.nextafter(gaps[h], 0.0)
    for h in T.unroll(4):
        acceptance.coefficients[w, e, h] = gaps[h]
        acceptance.coefficients[w, e, 4 + h] = c[h]


@T.macro
def plane_accept_point(p, w, v, n, bodies, analytic):
    I, F, D, Curve, Table = p.I, p.F, p.D, p.Curve, p.Table
    Caps, Next, planes = p.Caps, p.Next, p.planes
    Pose = p.BodyPose if analytic else None
    Motion = p.BodyMotion if analytic else None
    integers = view(I, (I.shape[1],), offset=w * I.shape[1], dtype="int32")
    scalars = view(F, (F.shape[1],), offset=w * F.shape[1], dtype="float32")

    if (
        v < n
        and (
            integers[Field.rigid_dat_disabled] == 0
            or bodies == 0
            or v < integers[Field.soft_vertex_count]
        )
        and (
            integers[Field.collision_vertex_mask] == 0
            or integers[integers[Field.collision_vertex_mask] + v] != 0
        )
    ):
        index = T.alloc_var("int32", init=v)
        if integers[Field.dat_group] != 0:
            index = integers[integers[Field.dat_group] + v]
        rigid = T.alloc_var("bool", init=False)
        if bodies > 0:
            owner = integers[integers[Field.vertex_body] + v]
            if owner >= 0:
                index = n + owner
                rigid = True
        cap = T.alloc_var("float32", init=1)
        for plane in T.serial(planes):
            shape = T.alloc_var("int32", init=-1)
            if Pose is not None:
                shape = vertex_shape(integers, v)
            t = T.alloc_local((1,), "float32")
            if Pose is not None and shape >= 0:
                meta = integers[Field.shape_geometry]
                geometry = shape_arrays(
                    integers, scalars, meta, "shapes", "data", "vertices", "radii"
                )
                shape_state = ShapeState(geometry, Pose, motion=Motion)
                normal, negative, origin, point = local_arrays(4, (3,), "float32")
                coefficient = T.alloc_local((1,), "float32")
                for k in T.unroll(3):
                    normal[k] = Table[w, plane, k]
                    negative[k] = -normal[k]
                    origin[k] = 0
                rigid_support(shape_state, w, shape, negative, origin, point)
                shape_direction(shape_state, w, shape, normal, coefficient)
                gap = T.alloc_var("float64", init=-T.float64(Table[w, plane, 7]))
                scale = T.alloc_var(
                    "float64", init=scalars[integers[Field.length_scale]]
                )
                for k in T.unroll(3):
                    gap += T.float64(normal[k]) * T.float64(point[k])
                    scale = T.max(scale, T.abs(T.float64(point[k])))
                curve_fraction(
                    -coefficient[0],
                    0.0,
                    T.max(0.0, round_down(gap - 8e-7 * scale)),
                    scalars[integers[Field.dat_gamma]],
                    t,
                )
            else:
                budget = T.alloc_var("float64", init=-T.float64(Table[w, plane, 7]))
                closing = T.alloc_var("float64", init=0)
                curvature = T.alloc_var("float32", init=0)
                if bodies > 0:
                    if rigid:
                        curvature = Curve[w, v, 3]
                for k in T.unroll(3):
                    budget += T.float64(Table[w, plane, k]) * T.float64(
                        scalars[integers[Field.reference] + 3 * v + k]
                    )
                    velocity = T.alloc_var("float32", init=D[w, v, k])
                    if bodies > 0:
                        if rigid:
                            velocity = Curve[w, v, k]
                    closing -= T.float64(Table[w, plane, k]) * T.float64(velocity)
                curve_fraction(
                    T.float32(closing),
                    curvature,
                    T.float32(budget),
                    scalars[integers[Field.dat_gamma]],
                    t,
                )
            cap = T.min(cap, t[0])
        T.atomic_min(Caps[w, index], cap)
        T.atomic_min(Next[w, index], cap)


def acceptance_arguments(
    worlds, n, ni, nf, extent, curve_n, plane_storage, body_storage, original_ni=None
):
    fields = dict(
        I=T.Tensor((worlds, ni), "int32"),
        F=T.Tensor((worlds, nf), "float32"),
        D=T.Tensor((worlds, n, 3), "float32"),
        Curve=T.Tensor((worlds, curve_n, 5), "float32"),
        Table=T.Tensor((worlds, plane_storage, 22), "float32"),
        Previous=T.Tensor((worlds, extent), "float32"),
        Next=T.Tensor((worlds, extent), "float32"),
        Caps=T.Tensor((worlds, extent), "float32"),
        Factors=T.Tensor((worlds, n), "float32"),
        BodyFactors=T.Tensor((worlds, body_storage), "float32"),
        ActiveCount=T.Tensor((worlds,), "int32"),
    )
    if original_ni is not None:
        fields.update(
            Header=T.Tensor((worlds, original_ni), "int32"),
            Count=T.Tensor((worlds, 3), "int32"),
            Sizes=T.Tensor((worlds, 2), "int32"),
        )
    return arguments(
        **fields,
        BodyPose=T.Tensor((worlds, body_storage, 7), "float32"),
        BodyMotion=T.Tensor((worlds, body_storage, 6), "float32"),
        planes=T.int32,
    )


@variants(*product(("initialize", "planes", "reset", "publish"), (False, True)))
def vectors_program(mode, analytic=False):
    worlds, n, ni, nf, extent, curve_n, plane_storage, body_storage = T.dynamic(
        "worlds n ni nf extent curve_n plane_storage body_storage"
    )

    @T.prim_func
    def main():
        p = acceptance_arguments(
            worlds, n, ni, nf, extent, curve_n, plane_storage, body_storage
        )
        bodies = extent - n
        with T.Kernel(T.ceildiv(extent, 128), worlds, threads=128) as (block, w):
            lane = T.get_thread_binding()
            v = block * 128 + lane
            if v < extent:
                if mode == "initialize":
                    p.Previous[w, v], p.Next[w, v], p.Caps[w, v] = 0, 1, 1
                    if v == 0:
                        p.ActiveCount[w] = 0
                elif mode == "reset":
                    p.Previous[w, v] = p.Next[w, v]
                    p.Next[w, v] = p.Caps[w, v]
                elif mode == "publish":
                    if v < n:
                        p.Factors[w, v] = p.Next[
                            w,
                            T.if_then_else(
                                p.I[w, Field.dat_group] != 0,
                                p.I[w, p.I[w, Field.dat_group] + v],
                                v,
                            ),
                        ]
                    else:
                        p.BodyFactors[w, v - n] = p.Next[w, v]
                elif mode == "planes":
                    plane_accept_point(p, w, v, n, bodies, analytic)

    return main


@variants((False,), (True,))
def pairs_program(prepare):
    worlds, n, ni, nf, cap, extent, curve_n = T.dynamic(
        "worlds n ni nf cap extent curve_n"
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Curve: T.Tensor((worlds, curve_n, 5), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        Coefficients: T.Tensor((worlds, cap, 8), "float32"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
        Active: T.Tensor((worlds, cap), "int32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        jobs: T.int32,
    ):
        acceptance = DatAcceptance(
            proposal=D,
            curve=Curve,
            coefficients=Coefficients,
            status=Status,
            previous=Previous,
            next=Next,
        )
        bodies = extent - n
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            I = view(AllI, (ni,), offset=w * ni, dtype="int32")
            F = view(AllF, (nf,), offset=w * nf, dtype="float32")
            count = T.alloc_var("int32", init=I[Field.candidate_count])
            if not prepare:
                count = ActiveCount[w]
            for step in T.serial(T.ceildiv(count, jobs * 128)):
                for lane in T.Parallel(128):
                    row = (step * jobs + block) * 128 + lane
                    if row < count:
                        e = T.alloc_var("int32", init=row)
                        if not prepare:
                            e = Active[w, row]
                        kind = I[I[Field.dat_candidates] + 5 * e]
                        ids = T.alloc_local((4,), "int32")
                        owners = T.alloc_local((4,), "int32")
                        c = T.alloc_local((4,), "float32")
                        gaps = T.alloc_local((4,), "float32")
                        normal = T.alloc_local((3,), "float32")
                        for k in T.unroll(3):
                            normal[k] = Geometry[w, e, k]
                        for h in T.unroll(4):
                            ids[h] = I[I[Field.dat_candidates] + 5 * e + 1 + h]
                            idx = T.alloc_local((1,), "int32")
                            unknown(ids[h], I, n, bodies, idx)
                            owners[h] = idx[0]
                        pair = DatPair(kind, c, gaps, owners, ids, normal)
                        if prepare:
                            prepare_pair(
                                acceptance,
                                pair,
                                I,
                                F,
                                Geometry,
                                w,
                                e,
                                n,
                                bodies,
                            )
                        else:
                            for h in T.unroll(4):
                                gaps[h], c[h] = (
                                    Coefficients[w, e, h],
                                    Coefficients[w, e, 4 + h],
                                )
                        changed = T.alloc_local((1,), "bool")
                        accept_pair(
                            pair,
                            F[I[Field.dat_gamma]],
                            acceptance,
                            w,
                            changed,
                            I,
                        )
                        if prepare:
                            if changed[0]:
                                slot = T.atomic_add(ActiveCount[w], 1, return_prev=True)
                                Active[w, slot] = e

    return main


@T.macro
def relax_world(p, w):
    n = p.Factors.shape[1]
    extent = p.Next.shape[1]
    bodies = extent - n
    ni = p.AllI.shape[1]
    nf = p.AllF.shape[1]
    prior = T.alloc_shared((1, extent), "float32")
    accepted = T.alloc_shared((1, extent), "float32")
    I = view(p.AllI, (ni,), offset=w * ni, dtype="int32")
    F = view(p.AllF, (nf,), offset=w * nf, dtype="float32")
    for v in T.Parallel(extent):
        accepted[0, v] = p.Next[w, v]
    T.sync_threads()
    for iteration in T.serial(p.Passes - 1):
        for v in T.Parallel(extent):
            prior[0, v] = accepted[0, v]
            accepted[0, v] = p.Caps[w, v]
        T.sync_threads()
        for step in T.serial(T.ceildiv(p.ActiveCount[w], 256)):
            for lane in T.Parallel(256):
                row = step * 256 + lane
                if row < p.ActiveCount[w]:
                    e = p.Active[w, row]
                    kind = I[I[Field.dat_candidates] + 5 * e]
                    owners = T.alloc_local((4,), "int32")
                    c = T.alloc_local((4,), "float32")
                    gaps = T.alloc_local((4,), "float32")
                    for h in T.unroll(4):
                        idx = T.alloc_local((1,), "int32")
                        unknown(
                            I[I[Field.dat_candidates] + 5 * e + 1 + h],
                            I,
                            n,
                            bodies,
                            idx,
                        )
                        owners[h] = idx[0]
                        c[h] = p.Coefficients[w, e, 4 + h]
                        gaps[h] = p.Coefficients[w, e, h]
                    changed = T.alloc_local((1,), "bool")
                    accept_pair(
                        DatPair(kind, c, gaps, owners),
                        F[I[Field.dat_gamma]],
                        DatAcceptance(previous=prior, next=accepted),
                        0,
                        changed,
                        I,
                    )
        T.sync_threads()
    for v in T.Parallel(extent):
        if p.Passes > 1:
            p.Previous[w, v] = prior[0, v]
        p.Next[w, v] = accepted[0, v]
        if v < n:
            p.Factors[w, v] = accepted[
                0,
                T.if_then_else(I[Field.dat_group] != 0, I[I[Field.dat_group] + v], v),
            ]
        else:
            p.BodyFactors[w, v - n] = accepted[0, v]


@variants((False,), (True,), policy="grouped_jit")
def relax_program(count=False):
    worlds, n, ni, nf, cap, extent, body_storage = T.dynamic(
        "worlds n ni nf cap extent body_storage"
    )

    def inputs():
        fields = dict(
            AllI=T.Tensor((worlds, ni), "int32"),
            AllF=T.Tensor((worlds, nf), "float32"),
            Coefficients=T.Tensor((worlds, cap, 8), "float32"),
            Previous=T.Tensor((worlds, extent), "float32"),
            Next=T.Tensor((worlds, extent), "float32"),
            Caps=T.Tensor((worlds, extent), "float32"),
            Active=T.Tensor((worlds, cap), "int32"),
            ActiveCount=T.Tensor((worlds,), "int32"),
            Factors=T.Tensor((worlds, n), "float32"),
            BodyFactors=T.Tensor((worlds, body_storage), "float32"),
        )
        if count:
            fields["Count"] = T.Tensor((worlds, 3), "int32")
        return arguments(**fields, Passes=T.int32)

    @T.prim_func
    def main():
        p = inputs()
        with T.Kernel(worlds, threads=256) as w:
            if count:
                if T.get_thread_binding() == 0:
                    p.AllI[w, Field.candidate_count] = T.min(p.Count[w, 0], cap)
            relax_world(p, w)

    return main


@variants(
    *(
        (threads, empty_mesh, analytic)
        for threads, empty_mesh, analytic in product(
            (32, 64, 128, 256, 512, 1024), (False, True), (False, True)
        )
    )
)
def prepare_program(threads, empty_mesh=False, analytic=False):
    worlds, n, ni, original_ni, nf, extent, curve_n, plane_storage, body_storage = (
        T.dynamic(
            "worlds n ni original_ni nf extent curve_n plane_storage body_storage"
        )
    )

    @T.prim_func
    def main():
        p = acceptance_arguments(
            worlds, n, ni, nf, extent, curve_n, plane_storage, body_storage, original_ni
        )
        bodies = extent - n
        with T.Kernel(worlds, threads=threads) as w:
            v = T.get_thread_binding()
            if v < extent:
                p.Previous[w, v], p.Next[w, v], p.Caps[w, v] = 0, 1, 1
            if v < 2:
                p.Count[w, v] = 0
                p.Sizes[w, v] = 0
            if v == 0:
                p.Header[w, Field.candidate_count] = 0
                p.Header[w, Field.contact_count] = 0
                p.ActiveCount[w] = 0
            T.sync_threads()
            if v < n:
                plane_accept_point(p, w, v, n, bodies, analytic)

            if empty_mesh:
                T.sync_threads()
                if v < n:
                    p.Factors[w, v] = p.Next[
                        w,
                        T.if_then_else(
                            p.I[w, Field.dat_group] != 0,
                            p.I[w, p.I[w, Field.dat_group] + v],
                            v,
                        ),
                    ]
                elif v < extent:
                    p.BodyFactors[w, v - n] = p.Next[w, v]
                if v == 0:
                    p.I[w, Field.candidate_count] = 0

    return main
