# ruff: noqa: E741
"""Time integration and dynamic contact dataflow in TileLang."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import dot
from .tile_contact import norm, edge_st
from .tile_geometry import triangle_contact_geometry
from .tile_history import hash_slot


@jit
def make_state(n: int, ni: int, nf: int, mode: str, tile: int = 256, worlds: int = 1):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * (ni),), "int32"),
        AllF: T.Tensor((worlds * (nf),), "float32"),
        AllQ: T.Tensor((worlds * (n), 3), "float32"),
        AllD: T.Tensor((worlds * (n), 3), "float32"),
        AllV: T.Tensor((worlds * (n), 3), "float32"),
        AllForce: T.Tensor((worlds * (n), 3), "float32"),
        AllTarget: T.Tensor((worlds * (n), 3), "float32"),
        AllFactors: T.Tensor((worlds * (n),), "float32"),
        Allgravity: T.Tensor((worlds * (3),), "float32"),
    ):
        with T.Kernel(T.ceildiv(n, tile), worlds) as (bx, world):
            I = T.make_tensor(
                AllI.access_ptr("rw", offset=world * (ni)), (ni,), "int32"
            )
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * (nf)), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            V = T.make_tensor(
                AllV.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            Force = T.make_tensor(
                AllForce.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            Target = T.make_tensor(
                AllTarget.access_ptr("rw", offset=world * ((n) * (3))),
                (n, 3),
                "float32",
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=world * (n)), (n,), "float32"
            )
            gravity = T.make_tensor(
                Allgravity.access_ptr("rw", offset=world * (3)), (3,), "float32"
            )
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
                        elif mode == "drive":
                            if (I[I[Field.particle_flags] + v] & 1) == 0:
                                Q[v, k] = Target[v, k]
                                V[v, k] = 0.0
                        elif mode == "velocity":
                            V[v, k] = (Q[v, k] - F[I[Field.old_q] + v * 3 + k]) / dt

    return main


@T.macro
def pair_geometry(kind, x, weights, normal, distance, epsilon):
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    bary = T.alloc_local((3,), "float32")
    st = T.alloc_local((2,), "float32")
    for k in T.unroll(3):
        a[k] = x[0, k]
        b[k] = x[1, k]
        c[k] = x[2, k]
        d[k] = x[3, k]
    if kind == 0:
        triangle_contact_geometry(b, c, d, a, point, bary)
        weights[0] = 1.0
        for j in T.unroll(3):
            weights[j + 1] = -bary[j]
    else:
        edge_st(a, b, c, d, st, epsilon)
        weights[0] = 1.0 - st[0]
        weights[1] = st[0]
        weights[2] = -(1.0 - st[1])
        weights[3] = -st[1]
    for k in T.unroll(3):
        if kind == 0:
            normal[k] = a[k] - point[k]
        else:
            normal[k] = 0.0
            for j in T.unroll(4):
                normal[k] += weights[j] * x[j, k]
    magnitude = T.alloc_var("float32", init=norm(normal))
    if kind == 0:
        distance[0] = magnitude
    else:
        for k in T.unroll(3):
            point[k] = (c[k] + st[1] * (d[k] - c[k])) - (a[k] + st[0] * (b[k] - a[k]))
        distance[0] = norm(point)
    for k in T.unroll(3):
        normal[k] /= T.max(magnitude, 1e-30)


@T.macro
def emit_pair(
    kind,
    left,
    right,
    I,
    F,
    Q,
    Rest,
    Count,
    Keys,
    Settings,
    predict,
    cap,
    rest_checked=False,
):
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
        if left == right:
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
                lo[0, k] > T.max(hi[1, k], T.max(hi[2, k], hi[3, k])) + Settings[1]
                or hi[0, k] < T.min(lo[1, k], T.min(lo[2, k], lo[3, k])) - Settings[1]
            ):
                valid = 0
        else:
            if (
                T.min(lo[0, k], lo[1, k]) > T.max(hi[2, k], hi[3, k]) + Settings[1]
                or T.max(hi[0, k], hi[1, k]) < T.min(lo[2, k], lo[3, k]) - Settings[1]
            ):
                valid = 0
    if valid != 0:
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        if not rest_checked and Settings[8] > 0:
            pair_geometry(kind, xr, weights, normal, distance, F[I[Field.dat_eps]])
            if distance[0] < Settings[8]:
                valid = 0
        if valid != 0:
            pair_geometry(kind, x, weights, normal, distance, F[I[Field.dat_eps]])
            # Swept bounds retain distant candidates for prediction DAT.
            if distance[0] < Settings[1] or predict != 0:
                row = T.alloc_var(
                    "int32",
                    init=T.atomic_add(Count[0], 1, return_prev=True),
                )
                if row < cap:
                    I[I[Field.dat_candidates] + row * 5] = kind
                    for h in T.unroll(4):
                        I[I[Field.dat_candidates] + row * 5 + h + 1] = ids[h]
                else:
                    T.atomic_or(Count[2], 1)
                if distance[0] > 1e-12 and (kind == 0 or left < right):
                    contact = T.alloc_var(
                        "int32",
                        init=T.atomic_add(Count[1], 1, return_prev=True),
                    )
                    if contact < cap:
                        Keys[contact, 0] = kind
                        Keys[contact, 1] = left
                        Keys[contact, 2] = right
                        for h in T.unroll(4):
                            I[I[Field.contact_ids] + contact * 4 + h] = ids[
                                (h + 1) % 4 if kind == 0 else h
                            ]
                            F[I[Field.contact_weights] + contact * 4 + h] = weights[
                                (h + 1) % 4 if kind == 0 else h
                            ]
                        for k in T.unroll(3):
                            F[I[Field.contact_normals] + contact * 3 + k] = normal[k]
                            F[I[Field.contact_slip_offset] + contact * 3 + k] = 0.0
                        F[I[Field.contact_params] + contact * 7 + 5] = Settings[0]
                    else:
                        T.atomic_or(Count[2], 1)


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
    worlds: int = 1,
):
    jobs = n * nt if kind == 0 else ne * ne if kind == 1 else n * np_

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * (ni),), "int32"),
        AllF: T.Tensor((worlds * (nf),), "float32"),
        AllQ: T.Tensor((worlds * (n), 3), "float32"),
        AllRest: T.Tensor((worlds * (n), 3), "float32"),
        AllPlanes: T.Tensor((worlds * (max(np_, 1)), 4), "float32"),
        AllCount: T.Tensor((worlds * (3),), "int32"),
        AllKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllSettings: T.Tensor((worlds * (14),), "float32"),
        predict: T.int32,
    ):
        with T.Kernel(T.ceildiv(max(jobs, 1), tile), worlds) as (bx, world):
            I = T.make_tensor(
                AllI.access_ptr("rw", offset=world * (ni)), (ni,), "int32"
            )
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * (nf)), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            Rest = T.make_tensor(
                AllRest.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            Planes = T.make_tensor(
                AllPlanes.access_ptr("rw", offset=world * ((max(np_, 1)) * (4))),
                (max(np_, 1), 4),
                "float32",
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * (3)), (3,), "int32"
            )
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "int32",
            )
            Settings = T.make_tensor(
                AllSettings.access_ptr("rw", offset=world * (14)), (14,), "float32"
            )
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
                        if Settings[13] != 0:
                            dist = -Planes[plane, 3]
                            for k in T.unroll(3):
                                dist += (
                                    Planes[plane, k]
                                    * F[I[Field.old_q] + vertex * 3 + k]
                                )
                            future = dist
                        if (I[I[Field.particle_flags] + vertex] & 1) != 0 and (
                            T.min(dist, T.if_then_else(predict != 0, future, dist))
                            < Settings[10]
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
                                    Settings[9] + Planes[plane, 3]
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
                        emit_pair(
                            kind,
                            left,
                            right,
                            I,
                            F,
                            Q,
                            Rest,
                            Count,
                            Keys,
                            Settings,
                            predict,
                            cap,
                        )

    return main


@jit
def make_contacts(
    n: int,
    ni: int,
    nf: int,
    cap: int,
    mode: str,
    tile: int = 128,
    hashed: bool = True,
    worlds: int = 1,
    membership: bool = False,
):
    size = 1 << (2 * cap - 1).bit_length()
    scan = 1 << (n + 1).bit_length()
    jobs = (
        1
        if mode == "prefix"
        else T.ceildiv(cap if mode == "history" or mode == "scatter" else n + 1, tile)
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * (ni),), "int32"),
        AllF: T.Tensor((worlds * (nf),), "float32"),
        AllCount: T.Tensor((worlds * (3),), "int32"),
        AllKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllOldKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllOldNormals: T.Tensor((worlds * (cap), 3), "float32"),
        AllOldLam: T.Tensor((worlds * (cap), 3), "float32"),
        AllOldK: T.Tensor((worlds * (cap),), "float32"),
        AllOldCount: T.Tensor((worlds * (1),), "int32"),
        AllLam: T.Tensor((worlds * (cap), 3), "float32"),
        AllK: T.Tensor((worlds * (cap),), "float32"),
        AllDegrees: T.Tensor((worlds * (n + 1),), "int32"),
        AllCursor: T.Tensor((worlds * (n),), "int32"),
        AllSettings: T.Tensor((worlds * (14),), "float32"),
        first: T.int32,
        AllTable: T.Tensor((worlds * (size),), "int32"),
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(
                AllI.access_ptr("rw", offset=world * (ni)), (ni,), "int32"
            )
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * (nf)), (nf,), "float32"
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * (3)), (3,), "int32"
            )
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "int32",
            )
            OldKeys = T.make_tensor(
                AllOldKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "int32",
            )
            OldNormals = T.make_tensor(
                AllOldNormals.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            OldLam = T.make_tensor(
                AllOldLam.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            OldK = T.make_tensor(
                AllOldK.access_ptr("rw", offset=world * (cap)), (cap,), "float32"
            )
            OldCount = T.make_tensor(
                AllOldCount.access_ptr("rw", offset=world * (1)), (1,), "int32"
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            K = T.make_tensor(
                AllK.access_ptr("rw", offset=world * (cap)), (cap,), "float32"
            )
            Degrees = T.make_tensor(
                AllDegrees.access_ptr("rw", offset=world * (n + 1)), (n + 1,), "int32"
            )
            Cursor = T.make_tensor(
                AllCursor.access_ptr("rw", offset=world * (n)), (n,), "int32"
            )
            Settings = T.make_tensor(
                AllSettings.access_ptr("rw", offset=world * (14)), (14,), "float32"
            )
            Table = T.make_tensor(
                AllTable.access_ptr("rw", offset=world * (size)), (size,), "int32"
            )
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
                            if membership:
                                I[I[Field.dat_mask] + e] = 0
                        if membership and e == 0:
                            I[Field.dat_vertex_count] = 0
                    elif mode == "scatter":
                        if membership and e < T.min(Count[0], cap):
                            for h in T.unroll(4):
                                vertex = T.alloc_var(
                                    "int32",
                                    init=I[I[Field.dat_candidates] + 5 * e + h + 1],
                                )
                                was_set = T.alloc_var(
                                    "int32",
                                    init=T.atomic_max(
                                        I[I[Field.dat_mask] + vertex],
                                        1,
                                        return_prev=True,
                                    ),
                                )
                                if was_set == 0:
                                    slot = T.alloc_var(
                                        "int32",
                                        init=T.atomic_add(
                                            I[Field.dat_vertex_count],
                                            1,
                                            return_prev=True,
                                        ),
                                    )
                                    I[I[Field.dat_vertices] + slot] = vertex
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
                            if hashed:
                                slot = T.alloc_var(
                                    "int32", init=hash_slot(Keys, e, size)
                                )
                                attempts = T.alloc_var("int32", init=0)
                                searching = T.alloc_var("int32", init=1)
                                while searching != 0 and attempts < size:
                                    p = T.alloc_var("int32", init=Table[slot])
                                    if p >= cap:
                                        searching = 0
                                    else:
                                        if (
                                            Keys[e, 0] == OldKeys[p, 0]
                                            and Keys[e, 1] == OldKeys[p, 1]
                                            and Keys[e, 2] == OldKeys[p, 2]
                                        ):
                                            old = p
                                            searching = 0
                                    slot = (slot + 1) & (size - 1)
                                    attempts += 1
                            else:
                                p = T.alloc_var("int32", init=0)
                                while p < OldCount[0] and old < 0:
                                    if (
                                        Keys[e, 0] == OldKeys[p, 0]
                                        and Keys[e, 1] == OldKeys[p, 1]
                                        and Keys[e, 2] == OldKeys[p, 2]
                                    ):
                                        old = p
                                    p += 1
                            friction = T.alloc_var(
                                "float32",
                                init=T.if_then_else(
                                    Keys[e, 0] == 2, Settings[11], Settings[2]
                                ),
                            )
                            damping = T.alloc_var(
                                "float32",
                                init=T.if_then_else(
                                    Keys[e, 0] == 2, Settings[12], Settings[3]
                                ),
                            )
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
                                            friction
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
                            F[I[Field.contact_params] + e * 7 + 1] = friction
                            F[I[Field.contact_params] + e * 7 + 2] = damping
                            F[I[Field.contact_params] + e * 7 + 3] = T.max(depth, 0.0)
                            F[I[Field.contact_params] + e * 7 + 4] = Settings[4]
                            F[I[Field.contact_params] + e * 7 + 6] = Settings[5]

    return main


@jit
def make_health(n: int, cap: int, tile: int = 256, worlds: int = 1):
    @T.prim_func
    def main(
        AllQ: T.Tensor((worlds * (n), 3), "float32"),
        AllV: T.Tensor((worlds * (n), 3), "float32"),
        AllLam: T.Tensor((worlds * (cap), 3), "float32"),
        AllK: T.Tensor((worlds * (cap),), "float32"),
        AllCount: T.Tensor((worlds * (3),), "int32"),
    ):
        with T.Kernel(T.ceildiv(max(n, cap), tile), worlds) as (bx, world):
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            V = T.make_tensor(
                AllV.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * ((cap) * (3))),
                (cap, 3),
                "float32",
            )
            K = T.make_tensor(
                AllK.access_ptr("rw", offset=world * (cap)), (cap,), "float32"
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * (3)), (3,), "int32"
            )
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
