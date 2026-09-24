# ruff: noqa: E741
"""Time integration and dynamic contact dataflow in TileLang."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import dot
from .tile_contact import norm, closest_triangle, edge_st


@jit
def make_state(n: int, ni: int, nf: int, mode: str, tile: int = 256):
    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        D: T.Tensor((n, 3), "float32"),
        V: T.Tensor((n, 3), "float32"),
        Force: T.Tensor((n, 3), "float32"),
        Target: T.Tensor((n, 3), "float32"),
        Factors: T.Tensor((n,), "float32"),
        gravity: T.Tensor((3,), "float32"),
    ):
        with T.Kernel(T.ceildiv(n, tile)) as bx:
            for j in T.Parallel(tile):
                v = bx * tile + j
                if v < n:
                    if mode == "predict" or mode == "reference":
                        Factors[v] = 1.0
                    for k in T.unroll(3):
                        dt = F[I[Field.dt]]
                        if mode == "predict":
                            F[I[Field.old_q] + v * 3 + k] = Q[v, k]
                            F[I[Field.reference] + v * 3 + k] = Q[v, k]
                            value = T.alloc_var("float32", init=Target[v, k])
                            mass = F[I[Field.particle_mass] + v]
                            if (I[I[Field.particle_flags] + v] & 1) != 0 and mass > 0:
                                value = (
                                    Q[v, k]
                                    + dt * V[v, k]
                                    + dt * dt * (gravity[k] + Force[v, k] / mass)
                                )
                            F[I[Field.inertia] + v * 3 + k] = value
                            D[v, k] = value - Q[v, k]
                        elif mode == "reference":
                            F[I[Field.reference] + v * 3 + k] = Q[v, k]
                            D[v, k] = 0.0
                        elif mode == "velocity":
                            V[v, k] = (Q[v, k] - F[I[Field.old_q] + v * 3 + k]) / dt

    return main


@T.macro
def pair_geometry(kind, x, weights, normal, distance):
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    u = T.alloc_local((3,), "float32")
    v = T.alloc_local((3,), "float32")
    w = T.alloc_local((3,), "float32")
    st = T.alloc_local((2,), "float32")
    for k in T.unroll(3):
        a[k] = x[0, k]
        b[k] = x[1, k]
        c[k] = x[2, k]
        d[k] = x[3, k]
    if kind == 0:
        closest_triangle(b, c, d, a, point)
        for k in T.unroll(3):
            u[k] = c[k] - b[k]
            v[k] = d[k] - b[k]
            w[k] = point[k] - b[k]
        uu = T.alloc_var("float32", init=dot(u, u))
        vv = T.alloc_var("float32", init=dot(v, v))
        uv = T.alloc_var("float32", init=dot(u, v))
        den = T.alloc_var("float32", init=uu * vv - uv * uv)
        s = T.alloc_var(
            "float32", init=(vv * dot(u, w) - uv * dot(v, w)) / T.max(den, 1e-30)
        )
        t = T.alloc_var(
            "float32", init=(uu * dot(v, w) - uv * dot(u, w)) / T.max(den, 1e-30)
        )
        weights[0] = 1.0
        weights[1] = -(1.0 - s - t)
        weights[2] = -s
        weights[3] = -t
    else:
        edge_st(a, b, c, d, st)
        weights[0] = 1.0 - st[0]
        weights[1] = st[0]
        weights[2] = -(1.0 - st[1])
        weights[3] = -st[1]
    for k in T.unroll(3):
        normal[k] = 0.0
        for j in T.unroll(4):
            normal[k] += weights[j] * x[j, k]
    distance[0] = norm(normal)
    for k in T.unroll(3):
        normal[k] /= T.max(distance[0], 1e-30)


@jit
def make_detect(
    n: int,
    nt: int,
    ne: int,
    np_: int,
    ni: int,
    nf: int,
    cap: int,
    kind: int,
    self_contact: bool = True,
    tile: int = 128,
):
    jobs = n * nt if kind == 0 else ne * ne if kind == 1 else n * np_

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        Rest: T.Tensor((n, 3), "float32"),
        Planes: T.Tensor((max(np_, 1), 4), "float32"),
        Count: T.Tensor((3,), "int32"),
        Keys: T.Tensor((cap, 3), "int32"),
        Settings: T.Tensor((9,), "float32"),
        predict: T.int32,
    ):
        with T.Kernel(T.ceildiv(max(jobs, 1), tile)) as bx:
            for j in T.Parallel(tile):
                pair = T.alloc_var("int32", init=bx * tile + j)
                if pair < jobs:
                    if kind == 2:
                        vertex = T.alloc_var("int32", init=pair // max(np_, 1))
                        plane = T.alloc_var("int32", init=pair % max(np_, 1))
                        dist = T.alloc_var("float32", init=-Planes[plane, 3])
                        future = T.alloc_var("float32", init=-Planes[plane, 3])
                        for k in T.unroll(3):
                            dist += Planes[plane, k] * Q[vertex, k]
                            future += (
                                Planes[plane, k] * F[I[Field.inertia] + vertex * 3 + k]
                            )
                        if (
                            T.min(dist, T.if_then_else(predict != 0, future, dist))
                            < Settings[1]
                        ):
                            row = T.alloc_var(
                                "int32",
                                init=T.atomic_add(Count[1], 1, return_prev=True),
                            )
                            if row < cap:
                                Keys[row, 0] = 2
                                Keys[row, 1] = vertex
                                Keys[row, 2] = plane
                                for h in T.unroll(4):
                                    I[I[Field.contact_ids] + row * 4 + h] = (
                                        T.if_then_else(h == 0, vertex, -1)
                                    )
                                    F[I[Field.contact_weights] + row * 4 + h] = (
                                        T.float32(h == 0)
                                    )
                                for k in T.unroll(3):
                                    F[I[Field.contact_normals] + row * 3 + k] = Planes[
                                        plane, k
                                    ]
                                    F[I[Field.contact_slip_offset] + row * 3 + k] = 0.0
                                F[I[Field.contact_params] + row * 7 + 5] = (
                                    Settings[0] + Planes[plane, 3]
                                )
                            else:
                                T.atomic_or(Count[2], 1)
                    elif self_contact:
                        left = T.alloc_var(
                            "int32", init=pair // max(nt if kind == 0 else ne, 1)
                        )
                        right = T.alloc_var(
                            "int32", init=pair % max(nt if kind == 0 else ne, 1)
                        )
                        ids = T.alloc_local((4,), "int32")
                        x = T.alloc_local((4, 3), "float32")
                        xr = T.alloc_local((4, 3), "float32")
                        lo = T.alloc_local((4, 3), "float32")
                        hi = T.alloc_local((4, 3), "float32")
                        if kind == 0:
                            ids[0] = left
                            for h in T.unroll(3):
                                ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
                        else:
                            ids[0] = I[I[Field.edge_indices] + left * 4 + 2]
                            ids[1] = I[I[Field.edge_indices] + left * 4 + 3]
                            ids[2] = I[I[Field.edge_indices] + right * 4 + 2]
                            ids[3] = I[I[Field.edge_indices] + right * 4 + 3]
                        valid = T.alloc_var("int32", init=1)
                        if kind == 0:
                            for h in T.unroll(1, 4):
                                if ids[0] == ids[h]:
                                    valid = 0
                        else:
                            if left >= right:
                                valid = 0
                            for a in T.unroll(2):
                                for b in T.unroll(2):
                                    if ids[a] == ids[b + 2]:
                                        valid = 0
                        for h in T.unroll(4):
                            for k in T.unroll(3):
                                x[h, k] = Q[ids[h], k]
                                xr[h, k] = Rest[ids[h], k]
                                future = T.if_then_else(
                                    predict != 0,
                                    F[I[Field.inertia] + ids[h] * 3 + k],
                                    x[h, k],
                                )
                                lo[h, k] = T.min(x[h, k], future)
                                hi[h, k] = T.max(x[h, k], future)
                        for k in T.unroll(3):
                            if kind == 0:
                                if (
                                    lo[0, k]
                                    > T.max(hi[1, k], T.max(hi[2, k], hi[3, k]))
                                    + Settings[1]
                                    or hi[0, k]
                                    < T.min(lo[1, k], T.min(lo[2, k], lo[3, k]))
                                    - Settings[1]
                                ):
                                    valid = 0
                            else:
                                if (
                                    T.min(lo[0, k], lo[1, k])
                                    > T.max(hi[2, k], hi[3, k]) + Settings[1]
                                    or T.max(hi[0, k], hi[1, k])
                                    < T.min(lo[2, k], lo[3, k]) - Settings[1]
                                ):
                                    valid = 0
                        if valid != 0:
                            weights = T.alloc_local((4,), "float32")
                            normal = T.alloc_local((3,), "float32")
                            distance = T.alloc_local((1,), "float32")
                            if Settings[8] > 0:
                                pair_geometry(kind, xr, weights, normal, distance)
                                if distance[0] < Settings[8]:
                                    valid = 0
                            if valid != 0:
                                pair_geometry(kind, x, weights, normal, distance)
                                # Swept bounds retain distant candidates for prediction DAT.
                                if distance[0] < Settings[1] or predict != 0:
                                    row = T.alloc_var(
                                        "int32",
                                        init=T.atomic_add(
                                            Count[0], 1, return_prev=True
                                        ),
                                    )
                                    if row < cap:
                                        I[I[Field.dat_candidates] + row * 5] = kind
                                        for h in T.unroll(4):
                                            I[
                                                I[Field.dat_candidates]
                                                + row * 5
                                                + h
                                                + 1
                                            ] = ids[h]
                                    else:
                                        T.atomic_or(Count[2], 1)
                                    if distance[0] > 1e-12:
                                        contact = T.alloc_var(
                                            "int32",
                                            init=T.atomic_add(
                                                Count[1], 1, return_prev=True
                                            ),
                                        )
                                        if contact < cap:
                                            Keys[contact, 0] = kind
                                            Keys[contact, 1] = left
                                            Keys[contact, 2] = right
                                            for h in T.unroll(4):
                                                I[
                                                    I[Field.contact_ids]
                                                    + contact * 4
                                                    + h
                                                ] = ids[h]
                                                F[
                                                    I[Field.contact_weights]
                                                    + contact * 4
                                                    + h
                                                ] = weights[h]
                                            for k in T.unroll(3):
                                                F[
                                                    I[Field.contact_normals]
                                                    + contact * 3
                                                    + k
                                                ] = normal[k]
                                                F[
                                                    I[Field.contact_slip_offset]
                                                    + contact * 3
                                                    + k
                                                ] = 0.0
                                            F[
                                                I[Field.contact_params]
                                                + contact * 7
                                                + 5
                                            ] = Settings[0]
                                        else:
                                            T.atomic_or(Count[2], 1)

    return main


@jit
def make_contacts(n: int, ni: int, nf: int, cap: int, mode: str, tile: int = 128):
    scan = 1 << (n + 1).bit_length()
    jobs = (
        1
        if mode == "prefix"
        else T.ceildiv(cap if mode == "history" or mode == "scatter" else n + 1, tile)
    )

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Count: T.Tensor((3,), "int32"),
        Keys: T.Tensor((cap, 3), "int32"),
        OldKeys: T.Tensor((cap, 3), "int32"),
        OldNormals: T.Tensor((cap, 3), "float32"),
        OldLam: T.Tensor((cap, 3), "float32"),
        OldK: T.Tensor((cap,), "float32"),
        OldCount: T.Tensor((1,), "int32"),
        Lam: T.Tensor((cap, 3), "float32"),
        K: T.Tensor((cap,), "float32"),
        Degrees: T.Tensor((n + 1,), "int32"),
        Cursor: T.Tensor((n,), "int32"),
        Settings: T.Tensor((9,), "float32"),
        first: T.int32,
    ):
        with T.Kernel(jobs) as bx:
            if mode == "prefix":
                a = T.alloc_fragment((scan,), "int32")
                b = T.alloc_fragment((scan,), "int32")
                for j in T.Parallel(scan):
                    a[j] = T.if_then_else(j <= n, Degrees[T.min(j, n)], 0)
                T.cumsum(a, b)
                for j in T.Parallel(n + 1):
                    I[I[Field.contact_offsets] + j] = b[j]
                I[Field.candidate_count] = T.min(Count[0], cap)
                I[Field.contact_count] = T.min(Count[1], cap)
            else:
                for j in T.Parallel(tile):
                    e = T.alloc_var("int32", init=bx * tile + j)
                    if mode == "clear":
                        if e <= n:
                            Degrees[e] = 0
                        if e < n:
                            Cursor[e] = 0
                    elif mode == "scatter":
                        if e < T.min(Count[1], cap):
                            for h in T.unroll(4):
                                vertex = T.alloc_var(
                                    "int32", init=I[I[Field.contact_ids] + e * 4 + h]
                                )
                                if vertex >= 0:
                                    slot = T.alloc_var(
                                        "int32",
                                        init=T.atomic_add(
                                            Cursor[vertex], 1, return_prev=True
                                        ),
                                    )
                                    I[
                                        I[Field.contact_inc]
                                        + I[I[Field.contact_offsets] + vertex]
                                        + slot
                                    ] = e * 4 + h
                    else:
                        if e < T.min(Count[1], cap):
                            old = T.alloc_var("int32", init=-1)
                            p = T.alloc_var("int32", init=0)
                            while p < OldCount[0] and old < 0:
                                if (
                                    Keys[e, 0] == OldKeys[p, 0]
                                    and Keys[e, 1] == OldKeys[p, 1]
                                    and Keys[e, 2] == OldKeys[p, 2]
                                ):
                                    old = p
                                p += 1
                            normal = T.alloc_local((3,), "float32")
                            prev = T.alloc_local((3,), "float32")
                            tangent = T.alloc_local((3,), "float32")
                            for k in T.unroll(3):
                                normal[k] = F[I[Field.contact_normals] + e * 3 + k]
                                Lam[e, k] = 0.0
                            K[e] = Settings[7]
                            if old >= 0:
                                alignment = T.alloc_var("float32", init=0.0)
                                normal_force = T.alloc_var("float32", init=0.0)
                                for k in T.unroll(3):
                                    prev[k] = OldNormals[old, k]
                                    alignment += prev[k] * normal[k]
                                    normal_force += OldLam[old, k] * prev[k]
                                if alignment > 0.5:
                                    normal_force = T.max(normal_force, 0.0)
                                    for k in T.unroll(3):
                                        tangent[k] = (
                                            OldLam[old, k] - normal_force * prev[k]
                                        )
                                    projection = T.alloc_var(
                                        "float32", init=dot(tangent, normal)
                                    )
                                    for k in T.unroll(3):
                                        tangent[k] -= projection * normal[k]
                                    scale = T.alloc_var(
                                        "float32",
                                        init=T.min(
                                            1.0,
                                            Settings[2]
                                            * normal_force
                                            / T.max(norm(tangent), 1e-30),
                                        ),
                                    )
                                    for k in T.unroll(3):
                                        Lam[e, k] = T.if_then_else(
                                            first != 0, Settings[4] * Settings[6], 1.0
                                        ) * (
                                            normal_force * normal[k]
                                            + tangent[k] * scale
                                        )
                                    K[e] = T.max(
                                        Settings[7],
                                        OldK[old]
                                        * T.if_then_else(first != 0, Settings[6], 1.0),
                                    )
                            depth = T.alloc_var(
                                "float32", init=F[I[Field.contact_params] + e * 7 + 5]
                            )
                            for h in T.unroll(4):
                                vertex = T.alloc_var(
                                    "int32", init=I[I[Field.contact_ids] + e * 4 + h]
                                )
                                if vertex >= 0:
                                    T.atomic_add(Degrees[vertex + 1], 1)
                                    for k in T.unroll(3):
                                        depth -= (
                                            normal[k]
                                            * F[I[Field.contact_weights] + e * 4 + h]
                                            * F[I[Field.old_q] + vertex * 3 + k]
                                        )
                            F[I[Field.contact_params] + e * 7] = Settings[7]
                            F[I[Field.contact_params] + e * 7 + 1] = Settings[2]
                            F[I[Field.contact_params] + e * 7 + 2] = Settings[3]
                            F[I[Field.contact_params] + e * 7 + 3] = T.max(depth, 0.0)
                            F[I[Field.contact_params] + e * 7 + 4] = Settings[4]
                            F[I[Field.contact_params] + e * 7 + 6] = Settings[5]

    return main


@jit
def make_health(n: int, cap: int, tile: int = 256):
    @T.prim_func
    def main(
        Q: T.Tensor((n, 3), "float32"),
        V: T.Tensor((n, 3), "float32"),
        Lam: T.Tensor((cap, 3), "float32"),
        K: T.Tensor((cap,), "float32"),
        Count: T.Tensor((3,), "int32"),
    ):
        with T.Kernel(T.ceildiv(max(n, cap), tile)) as bx:
            for j in T.Parallel(tile):
                i = bx * tile + j
                if i < n:
                    for k in T.unroll(3):
                        if not (T.abs(Q[i, k]) < T.infinity("float32")) or not (
                            T.abs(V[i, k]) < T.infinity("float32")
                        ):
                            T.atomic_or(Count[2], 2)
                if i < T.min(Count[1], cap):
                    if not (T.abs(K[i]) < T.infinity("float32")):
                        T.atomic_or(Count[2], 2)
                    for k in T.unroll(3):
                        if not (T.abs(Lam[i, k]) < T.infinity("float32")):
                            T.atomic_or(Count[2], 2)

    return main
