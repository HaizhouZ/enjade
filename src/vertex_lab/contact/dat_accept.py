# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Dynamic DAT preparation, relative-motion acceptance and count publication."""

from vertex_lab.aot.declarations import variants
from vertex_lab.common.types import DatAcceptance
import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.contact.shape import rigid_support
from vertex_lab.contact.shape_bounds import vertex_shape
from vertex_lab.contact.shape import shape_direction, round_down
from vertex_lab.model.body_dat import curve_fraction
from vertex_lab.contact.dat_contact import closest_triangle, edge_st


@variants((True,), (False,))
def reset_program(reset_sizes=True):
    worlds, ni = (T.dynamic(x) for x in ("worlds", "ni"))

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
    ):
        with T.Kernel(worlds) as w:
            for j in T.Parallel(2):
                Count[w, j] = 0
                if reset_sizes:
                    Sizes[w, j] = 0
            I[w, Field.candidate_count] = 0
            I[w, Field.contact_count] = 0

    return main


@variants(())
def header_program():
    worlds, ni = (T.dynamic(x) for x in ("worlds", "ni"))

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
    worlds, ni = (T.dynamic(x) for x in ("worlds", "ni"))
    """Publish an empty mesh CSR and retain analytic-plane capacity failures."""

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        n: T.int32,
        cap: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(T.ceildiv(n + 1, 128), worlds, threads=128) as (block, w):
            for lane in T.Parallel(128):
                v = block * 128 + lane
                if v <= n:
                    I[w, layout[Field.contact_offsets] + v] = 0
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
    worlds, ni, extent = (T.dynamic(x) for x in ("worlds", "ni", "extent"))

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
def accept_pair(kind, c, gaps, gamma, owners, previous, next_, w, changed):
    bounds = T.alloc_local((4,), "float32")
    for h in T.unroll(4):
        bounds[h] = 1.0
    for h in T.unroll(4):
        if kind != 0 or h < 3:
            a = T.if_then_else(kind == 0, 0, h // 2)
            b = T.if_then_else(kind == 0, h + 1, 2 + h % 2)
            closing = T.call_extern(
                "float32", "__fadd_ru", T.max(-c[a], 0.0), T.max(-c[b], 0.0)
            )
            if closing > 0:
                budget_base = T.call_extern("float32", "__fmul_rd", gamma, gaps[h])
                budget_open_a = T.call_extern(
                    "float32",
                    "__fmaf_rd",
                    T.max(c[a], 0.0),
                    previous[w, owners[a]],
                    budget_base,
                )
                budget = T.call_extern(
                    "float32",
                    "__fmaf_rd",
                    T.max(c[b], 0.0),
                    previous[w, owners[b]],
                    budget_open_a,
                )
                if budget < closing:
                    bound = T.max(
                        0.0, T.call_extern("float32", "__fdiv_rd", budget, closing)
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
def direction_coefficients(
    kind, ids, owners, normal, c, D, Curve, w, n, bodies, precise=False
):
    if precise:
        for h in T.unroll(4):
            sign = T.if_then_else(T.if_then_else(kind == 0, h == 0, h < 2), 1.0, -1.0)
            value = T.alloc_var("float64", init=0)
            for k in T.unroll(3):
                velocity = T.alloc_var("float32", init=D[w, ids[h], k])
                if bodies > 0:
                    if owners[h] >= n:
                        velocity = Curve[w, ids[h], k]
                value += T.float64(sign) * T.float64(normal[k]) * T.float64(velocity)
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
                c[h] = T.call_extern(
                    "float32", "nextafterf", c[h], -T.infinity("float32")
                )
    else:
        for h in T.unroll(4):
            sign = T.if_then_else(T.if_then_else(kind == 0, h == 0, h < 2), 1.0, -1.0)
            value = T.alloc_var("float32", init=0)
            for k in T.unroll(3):
                velocity = T.alloc_var("float32", init=D[w, ids[h], k])
                if bodies > 0:
                    if owners[h] >= n:
                        velocity = Curve[w, ids[h], k]
                value = T.call_extern(
                    "float32",
                    "__fmaf_rd",
                    sign * normal[k],
                    velocity,
                    value,
                )
            if bodies > 0:
                if owners[h] >= n and Curve[w, ids[h], 3] > 0:
                    squared = T.alloc_var("float32", init=0)
                    for k in T.unroll(3):
                        squared = T.call_extern(
                            "float32",
                            "__fmaf_ru",
                            normal[k],
                            normal[k],
                            squared,
                        )
                    norm = T.call_extern("float32", "__fsqrt_ru", squared)
                    remainder = T.call_extern(
                        "float32",
                        "__fmul_ru",
                        0.5 * norm,
                        Curve[w, ids[h], 3],
                    )
                    value = T.call_extern("float32", "__fsub_rd", value, remainder)
            c[h] = value


@T.macro
def prepare_pair(
    acceptance, kind, ids, owners, normal, c, gaps, I, F, Geometry, w, e, n, bodies
):
    direction_coefficients(kind, ids, owners, normal, c, acceptance.proposal, acceptance.curve, w, n, bodies)
    unrestricted = T.alloc_var(
        "bool",
        init=(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
        >= 0.5,
    )
    for k in T.unroll(3):
        unrestricted = unrestricted and T.call_extern("bool", "isfinite", normal[k])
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
            gaps[h] = T.call_extern(
                "float32",
                "__fmaf_rd",
                normal[k],
                F[I[Field.reference] + 3 * ids[a] + k],
                gaps[h],
            )
            gaps[h] = T.call_extern(
                "float32",
                "__fmaf_rd",
                -normal[k],
                F[I[Field.reference] + 3 * ids[b] + k],
                gaps[h],
            )
        # Preserve a positive separation through FP32 anchor publication.
        if (
            T.call_extern("float32", "__fmul_rd", gaps[h], 1.0 - F[I[Field.dat_gamma]])
            < 8e-7 * publication_scale
        ):
            gaps[h] = T.call_extern(
                "float32", "__fsub_rd", gaps[h], 8e-7 * publication_scale
            )
        closing = T.call_extern(
            "float32", "__fadd_ru", T.max(-c[a], 0.0), T.max(-c[b], 0.0)
        )
        budget = T.call_extern("float32", "__fmul_rd", F[I[Field.dat_gamma]], gaps[h])
        unrestricted = (
            unrestricted
            and gaps[h] >= 0
            and budget >= closing
            and T.call_extern("bool", "isfinite", gaps[h])
            and T.call_extern("bool", "isfinite", c[h])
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
            p0 = T.alloc_local((3,), "float64")
            p1 = T.alloc_local((3,), "float64")
            p2 = T.alloc_local((3,), "float64")
            p3 = T.alloc_local((3,), "float64")
            nearest = T.alloc_local((3,), "float64")
            sep = T.alloc_local((3,), "float64")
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
            if not T.call_extern("bool", "isfinite", normal[k]):
                T.atomic_or(acceptance.status[w, 2], 32)
        direction_coefficients(
            kind, ids, owners, normal, c, acceptance.proposal, acceptance.curve, w, n, bodies, True
        )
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
                gaps[h] = T.call_extern("float32", "nextafterf", gaps[h], 0.0)
    for h in T.unroll(4):
        acceptance.coefficients[w, e, h] = gaps[h]
        acceptance.coefficients[w, e, 4 + h] = c[h]


@T.macro
def cache_projection(ids, normal, I, F, Coefficients, w, e):
    """Experiment-only sufficient geometry after final normal repair."""
    scale = T.alloc_var("float64", init=F[I[Field.length_scale]])
    for h in T.unroll(4):
        value = T.alloc_var("float64", init=0)
        for k in T.unroll(3):
            position = T.float64(F[I[Field.reference] + 3 * ids[h] + k])
            origin = T.float64(F[I[Field.reference] + 3 * ids[0] + k])
            value += T.float64(normal[k]) * (position - origin)
            scale = T.max(scale, T.abs(position))
        if h > 0:
            Coefficients[w, e, h - 1] = value
    Coefficients[w, e, 3] = scale


@T.macro
def plane_accept_point(
    I, F, D, Curve, Table, Caps, Next, w, v, n, bodies, planes, Pose=None, Motion=None
):
    # Bind each world's packed arrays once. Besides shortening address chains,
    # this avoids treating the (potentially huge) world stride as a vector lane
    # count in the compiler's scalar-read pattern analysis.
    integers = T.make_tensor(
        I.access_ptr("rw", offset=w * I.shape[1]), (I.shape[1],), "int32"
    )
    scalars = T.make_tensor(
        F.access_ptr("rw", offset=w * F.shape[1]), (F.shape[1],), "float32"
    )

    if v < n and (
        integers[Field.collision_vertex_mask] == 0
        or integers[integers[Field.collision_vertex_mask] + v] != 0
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
                Shapes = T.make_tensor(
                    integers.access_ptr("rw", offset=integers[meta + S.shapes]),
                    (integers[meta + S.count], 4),
                    "int32",
                )
                Data = T.make_tensor(
                    scalars.access_ptr("rw", offset=integers[meta + S.data]),
                    (integers[meta + S.count], 15),
                    "float32",
                )
                Vertices = T.make_tensor(
                    scalars.access_ptr("rw", offset=integers[meta + S.points]),
                    (integers[meta + S.vertices], 3),
                    "float32",
                )
                Radii = T.make_tensor(
                    scalars.access_ptr("rw", offset=integers[meta + S.radii]),
                    (integers[meta + S.count],),
                    "float32",
                )
                normal = T.alloc_local((3,), "float32")
                negative = T.alloc_local((3,), "float32")
                origin = T.alloc_local((3,), "float32")
                point = T.alloc_local((3,), "float32")
                coefficient = T.alloc_local((1,), "float32")
                for k in T.unroll(3):
                    normal[k] = Table[w, plane, k]
                    negative[k] = -normal[k]
                    origin[k] = 0
                rigid_support(
                    Shapes, Data, Vertices, Pose, w, shape, negative, origin, point
                )
                shape_direction(
                    Shapes,
                    Data,
                    Vertices,
                    Pose,
                    Motion,
                    Radii,
                    w,
                    shape,
                    normal,
                    coefficient,
                )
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


@variants(
    ("initialize", False), ("planes", False), ("initialize", True), ("planes", True)
)
def vectors_program(mode, analytic=False):
    worlds, n, ni, nf, extent, curve_n, plane_storage, body_storage = (
        T.dynamic(x)
        for x in (
            "worlds",
            "n",
            "ni",
            "nf",
            "extent",
            "curve_n",
            "plane_storage",
            "body_storage",
        )
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Curve: T.Tensor((worlds, curve_n, 5), "float32"),
        Table: T.Tensor((worlds, plane_storage, 22), "float32"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Caps: T.Tensor((worlds, extent), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        BodyFactors: T.Tensor((worlds, body_storage), "float32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        BodyPose: T.Tensor((worlds, body_storage, 7), "float32"),
        BodyMotion: T.Tensor((worlds, body_storage, 6), "float32"),
        planes: T.int32,
    ):
        bodies = extent - n
        with T.Kernel(T.ceildiv(extent, 128), worlds, threads=128) as (block, w):
            lane = T.get_thread_binding()
            v = block * 128 + lane
            if v < extent:
                if mode == "initialize":
                    Previous[w, v], Next[w, v], Caps[w, v] = 0, 1, 1
                    if v == 0:
                        ActiveCount[w] = 0
                elif mode == "reset":
                    Previous[w, v] = Next[w, v]
                    Next[w, v] = Caps[w, v]
                elif mode == "publish":
                    if v < n:
                        Factors[w, v] = Next[
                            w,
                            T.if_then_else(
                                I[w, Field.dat_group] != 0,
                                I[w, I[w, Field.dat_group] + v],
                                v,
                            ),
                        ]
                    else:
                        BodyFactors[w, v - n] = Next[w, v]
                elif mode == "planes":
                    plane_accept_point(
                        I,
                        F,
                        D,
                        Curve,
                        Table,
                        Caps,
                        Next,
                        w,
                        v,
                        n,
                        bodies,
                        planes,
                        BodyPose if analytic else None,
                        BodyMotion if analytic else None,
                    )

    return main


def pairs_program(prepare, cached_projection=False):
    worlds, n, ni, nf, cap, extent, curve_n = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "cap", "extent", "curve_n")
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Curve: T.Tensor((worlds, curve_n, 5), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        Coefficients: T.Tensor(
            (worlds, cap, 8), "float64" if cached_projection else "float32"
        ),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
        Active: T.Tensor((worlds, cap), "int32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        jobs: T.int32,
    ):
        bodies = extent - n
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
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
                        if prepare:
                            prepare_pair(
                                DatAcceptance(
                                    proposal=D,
                                    curve=Curve,
                                    coefficients=Coefficients,
                                    status=Status,
                                ),
                                kind,
                                ids,
                                owners,
                                normal,
                                c,
                                gaps,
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
                            kind,
                            c,
                            gaps,
                            F[I[Field.dat_gamma]],
                            owners,
                            Previous,
                            Next,
                            w,
                            changed,
                        )
                        if prepare:
                            if changed[0]:
                                if cached_projection:
                                    cache_projection(
                                        ids, normal, I, F, Coefficients, w, e
                                    )
                                slot = T.atomic_add(ActiveCount[w], 1, return_prev=True)
                                Active[w, slot] = e

    return main


@T.macro
def relax_world(
    AllI,
    AllF,
    Coefficients,
    Previous,
    Next,
    Caps,
    Active,
    ActiveCount,
    Factors,
    BodyFactors,
    Passes,
    w,
):
    n = Factors.shape[1]
    extent = Next.shape[1]
    bodies = extent - n
    ni = AllI.shape[1]
    nf = AllF.shape[1]
    prior = T.alloc_shared((1, extent), "float32")
    accepted = T.alloc_shared((1, extent), "float32")
    I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
    F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
    for v in T.Parallel(extent):
        accepted[0, v] = Next[w, v]
    T.sync_threads()
    for iteration in T.serial(Passes - 1):
        for v in T.Parallel(extent):
            prior[0, v] = accepted[0, v]
            accepted[0, v] = Caps[w, v]
        T.sync_threads()
        for step in T.serial(T.ceildiv(ActiveCount[w], 256)):
            for lane in T.Parallel(256):
                row = step * 256 + lane
                if row < ActiveCount[w]:
                    e = Active[w, row]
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
                        c[h] = Coefficients[w, e, 4 + h]
                        gaps[h] = Coefficients[w, e, h]
                    changed = T.alloc_local((1,), "bool")
                    accept_pair(
                        kind,
                        c,
                        gaps,
                        F[I[Field.dat_gamma]],
                        owners,
                        prior,
                        accepted,
                        0,
                        changed,
                    )
        T.sync_threads()
    for v in T.Parallel(extent):
        if Passes > 1:
            Previous[w, v] = prior[0, v]
        Next[w, v] = accepted[0, v]
        if v < n:
            Factors[w, v] = accepted[
                0,
                T.if_then_else(I[Field.dat_group] != 0, I[I[Field.dat_group] + v], v),
            ]
        else:
            BodyFactors[w, v - n] = accepted[0, v]


@variants((), policy="grouped_jit")
def relax_program():
    worlds, n, ni, nf, cap, extent, body_storage = (
        T.dynamic(x)
        for x in ("worlds", "n", "ni", "nf", "cap", "extent", "body_storage")
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        Coefficients: T.Tensor((worlds, cap, 8), "float32"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Caps: T.Tensor((worlds, extent), "float32"),
        Active: T.Tensor((worlds, cap), "int32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        Factors: T.Tensor((worlds, n), "float32"),
        BodyFactors: T.Tensor((worlds, body_storage), "float32"),
        Passes: T.int32,
    ):
        with T.Kernel(worlds, threads=256) as w:
            relax_world(
                AllI,
                AllF,
                Coefficients,
                Previous,
                Next,
                Caps,
                Active,
                ActiveCount,
                Factors,
                BodyFactors,
                Passes,
                w,
            )

    return main


@variants((), policy="grouped_jit")
def relax_count_program():
    worlds, n, ni, nf, cap, extent, body_storage = (
        T.dynamic(x)
        for x in ("worlds", "n", "ni", "nf", "cap", "extent", "body_storage")
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        Coefficients: T.Tensor((worlds, cap, 8), "float32"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Caps: T.Tensor((worlds, extent), "float32"),
        Active: T.Tensor((worlds, cap), "int32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        Factors: T.Tensor((worlds, n), "float32"),
        BodyFactors: T.Tensor((worlds, body_storage), "float32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Passes: T.int32,
    ):
        with T.Kernel(worlds, threads=256) as w:
            if T.get_thread_binding() == 0:
                AllI[w, Field.candidate_count] = T.min(Count[w, 0], cap)
            relax_world(
                AllI,
                AllF,
                Coefficients,
                Previous,
                Next,
                Caps,
                Active,
                ActiveCount,
                Factors,
                BodyFactors,
                Passes,
                w,
            )

    return main


@variants(
    (32, False, False),
    (32, True, False),
    (64, False, False),
    (64, True, False),
    (128, False, False),
    (128, True, False),
    (256, False, False),
    (256, True, False),
    (512, False, False),
    (512, True, False),
    (1024, False, False),
    (1024, True, False),
    (32, False, True),
    (32, True, True),
    (64, False, True),
    (64, True, True),
    (128, False, True),
    (128, True, True),
    (256, False, True),
    (256, True, True),
    (512, False, True),
    (512, True, True),
    (1024, False, True),
    (1024, True, True),
)
def prepare_program(threads, empty_mesh=False, analytic=False):
    worlds, n, ni, original_ni, nf, extent, curve_n, plane_storage, body_storage = (
        T.dynamic(x)
        for x in (
            "worlds",
            "n",
            "ni",
            "original_ni",
            "nf",
            "extent",
            "curve_n",
            "plane_storage",
            "body_storage",
        )
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Curve: T.Tensor((worlds, curve_n, 5), "float32"),
        Table: T.Tensor((worlds, plane_storage, 22), "float32"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Caps: T.Tensor((worlds, extent), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        BodyFactors: T.Tensor((worlds, body_storage), "float32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        Header: T.Tensor((worlds, original_ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        BodyPose: T.Tensor((worlds, body_storage, 7), "float32"),
        BodyMotion: T.Tensor((worlds, body_storage, 6), "float32"),
        planes: T.int32,
    ):
        bodies = extent - n
        with T.Kernel(worlds, threads=threads) as w:
            v = T.get_thread_binding()
            if v < extent:
                Previous[w, v], Next[w, v], Caps[w, v] = 0, 1, 1
            if v < 2:
                Count[w, v] = 0
                Sizes[w, v] = 0
            if v == 0:
                Header[w, Field.candidate_count] = 0
                Header[w, Field.contact_count] = 0
                ActiveCount[w] = 0
            T.sync_threads()
            if v < n:
                plane_accept_point(
                    I,
                    F,
                    D,
                    Curve,
                    Table,
                    Caps,
                    Next,
                    w,
                    v,
                    n,
                    bodies,
                    planes,
                    BodyPose if analytic else None,
                    BodyMotion if analytic else None,
                )

            if empty_mesh:
                T.sync_threads()
                if v < n:
                    Factors[w, v] = Next[
                        w,
                        T.if_then_else(
                            I[w, Field.dat_group] != 0,
                            I[w, I[w, Field.dat_group] + v],
                            v,
                        ),
                    ]
                elif v < extent:
                    BodyFactors[w, v - n] = Next[w, v]
                if v == 0:
                    I[w, Field.candidate_count] = 0

    return main
