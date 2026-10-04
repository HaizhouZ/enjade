# ruff: noqa: E741
"""Rigid CSR rows run in parallel within fixed per-proxy reduction blocks."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .precompute_math import sym_index
from .tile_types import PlaneContacts, LocalSystem
from .tile_plane_store import plane_force
from .tile_body_math import point_jacobian, point_direction, quaternion_matrix, inverse6


@jit
def make_body_chunks(
    worlds, n, soft_n, bodies, ni, nf, cap, layout, chunks, planes, mode, cached=False
):
    size = soft_n + 2 * bodies
    channels = 27 if mode == "init" else 6

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        BodyPose: T.Tensor((worlds, bodies, 7), "float32"),
        BodyChunks: T.Tensor((chunks, 3), "int32"),
        BodyPartial: T.Tensor((worlds, chunks, 27), "float32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        ContactData: T.Tensor((worlds, 16, cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        PcgDirection: T.Tensor((size, 3, worlds), "float32"),
        PlaneState: T.Tensor((max(1, planes), n, 4, worlds), "float32"),
        PlaneActive: T.Tensor((max(1, planes), n, worlds), "int32"),
        PlaneDepth: T.Tensor((max(1, planes), n, worlds), "float32"),
        PlaneTable: T.Tensor((worlds, max(1, planes), 22), "float32"),
    ):
        with T.Kernel(chunks, worlds, threads=128) as (chunk, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=w * 3 * n), (n, 3), "float32"
            )
            values = T.alloc_fragment((128, channels), "float32")
            sums = T.alloc_fragment((channels,), "float32")
            for lane in T.Parallel(128):
                body, start, end = (
                    BodyChunks[chunk, 0],
                    BodyChunks[chunk, 1],
                    BodyChunks[chunk, 2],
                )
                vertex = start
                accum = T.alloc_local((channels,), "float32")
                for i in T.unroll(channels):
                    accum[i] = 0
                if vertex < end:
                    lo = I[layout[Field.contact_offsets] + vertex]
                    hi = I[layout[Field.contact_offsets] + vertex + 1]
                    for idx in T.serial(T.ceildiv(hi - lo, 128)):
                        pos = lo + idx * 128 + lane
                        if pos < hi:
                            entry = I[layout[Field.contact_inc] + pos]
                            slot, corner = entry // 4, entry % 4
                            first = T.alloc_var("int32", init=4)
                            weight = T.alloc_var("float32", init=0)
                            lever = T.alloc_local((3,), "float32")
                            for i in T.unroll(3):
                                lever[i] = 0
                            for h in T.unroll(4):
                                v = SlotIds[w, h, slot]
                                if v >= 0 and I[layout[Field.vertex_body] + v] == body:
                                    first = T.min(first, h)
                                    weight += SlotWeights[w, h, slot]
                                    for i in T.unroll(3):
                                        lever[i] += SlotWeights[w, h, slot] * (
                                            Q[v, i] - BodyPose[w, body, i]
                                        )
                            if corner == first:
                                J = T.alloc_local((3, 6), "float32")
                                point_jacobian(lever, J)
                                for i in T.unroll(3):
                                    J[i, i] = weight
                                K = T.alloc_local((3, 3), "float32")
                                for i in T.unroll(3):
                                    for j in T.unroll(3):
                                        K[i, j] = (
                                            T.float32(i == j)
                                            * ContactResponse[w, 3, slot]
                                            + ContactResponse[w, 4, slot]
                                            * ContactData[
                                                w, 6 + sym_index(i, j, 3), slot
                                            ]
                                        )
                                relative = T.alloc_local((3,), "float32")
                                force = T.alloc_local((3,), "float32")
                                if mode != "init" and not cached:
                                    for i in T.unroll(3):
                                        relative[i] = 0
                                    for h in T.unroll(4):
                                        v = SlotIds[w, h, slot]
                                        if v >= 0:
                                            p = T.alloc_local((3,), "float32")
                                            point_direction(
                                                v,
                                                I,
                                                layout,
                                                Q,
                                                BodyPose,
                                                PcgDirection,
                                                w,
                                                soft_n,
                                                bodies,
                                                p,
                                            )
                                            for i in T.unroll(3):
                                                relative[i] += (
                                                    SlotWeights[w, h, slot] * p[i]
                                                )
                                for i in T.unroll(3):
                                    if mode == "init" or cached:
                                        force[i] = ContactResponse[w, i, slot]
                                    else:
                                        force[i] = 0
                                        for j in T.unroll(3):
                                            force[i] += K[i, j] * relative[j]
                                for a in T.unroll(6):
                                    for i in T.unroll(3):
                                        accum[a] += J[i, a] * force[i]
                                    if mode == "init":
                                        for b in T.unroll(a, 6):
                                            for i in T.unroll(3):
                                                for j in T.unroll(3):
                                                    accum[6 + sym_index(a, b, 6)] += (
                                                        J[i, a] * K[i, j] * J[j, b]
                                                    )
                    if planes and lane == 0:
                        cf = T.alloc_local((3,), "float32")
                        ch = T.alloc_local((3, 3), "float32")
                        lever = T.alloc_local((3,), "float32")
                        J = T.alloc_local((3, 6), "float32")
                        for i in T.unroll(3):
                            cf[i] = 0
                            lever[i] = Q[vertex, i] - BodyPose[w, body, i]
                            for j in T.unroll(3):
                                ch[i, j] = 0
                        plane_force(
                            vertex,
                            w,
                            PlaneContacts(
                                PlaneState, PlaneActive, PlaneDepth, PlaneTable, planes
                            ),
                            F,
                            Q,
                            layout,
                            LocalSystem(cf, ch),
                        )
                        point_jacobian(lever, J)
                        if mode != "init":
                            p = T.alloc_local((3,), "float32")
                            point_direction(
                                vertex,
                                I,
                                layout,
                                Q,
                                BodyPose,
                                PcgDirection,
                                w,
                                soft_n,
                                bodies,
                                p,
                            )
                            for i in T.unroll(3):
                                cf[i] = 0
                                for j in T.unroll(3):
                                    cf[i] += ch[i, j] * p[j]
                        for a in T.unroll(6):
                            for i in T.unroll(3):
                                accum[a] += J[i, a] * cf[i]
                            if mode == "init":
                                for b in T.unroll(a, 6):
                                    for i in T.unroll(3):
                                        for j in T.unroll(3):
                                            accum[6 + sym_index(a, b, 6)] += (
                                                J[i, a] * ch[i, j] * J[j, b]
                                            )
                for i in T.unroll(channels):
                    values[lane, i] = accum[i]
            T.reduce_sum(values, sums, dim=0)
            for i in T.Parallel(channels):
                BodyPartial[w, chunk, i] = sums[i]

    return main


@jit
def make_body_reduce(
    worlds,
    bodies,
    soft_n,
    chunks,
    nf,
    layout,
    products,
    offset,
    mode,
    rf=False,
    joints=0,
    joint_entries=1,
):
    size = soft_n + 2 * bodies

    @T.prim_func
    def main(
        AllF: T.Tensor((worlds, nf), "float32"),
        BodyPose: T.Tensor((worlds, bodies, 7), "float32"),
        BodyParams: T.Tensor((worlds, bodies, 10), "float32"),
        BodyMode: T.Tensor((bodies,), "int32"),
        BodyRanges: T.Tensor((bodies + 1,), "int32"),
        BodyPartial: T.Tensor((worlds, chunks, 27), "float32"),
        BodyTargetInertia: T.Tensor((worlds, bodies, 12), "float32"),
        BodyInverse: T.Tensor((bodies, 6, 6, worlds), "float32"),
        JointPartial: T.Tensor((worlds, max(1, 2 * joints), 27), "float32"),
        JointOffsets: T.Tensor((bodies + 1,), "int32"),
        JointEntries: T.Tensor((joint_entries,), "int32"),
        PcgResidual: T.Tensor((size, 3, worlds), "float32"),
        PcgDirection: T.Tensor((size, 3, worlds), "float32"),
        PcgAction: T.Tensor((size, 3, worlds), "float32"),
        PcgDisplacement: T.Tensor((size, 3, worlds), "float32"),
        PcgProducts: T.Tensor((1, products, worlds), "float32"),
        PcgDiagnostic: T.Tensor((worlds, 3), "int32"),
        RFHistory: T.Tensor(
            (size if rf else 1, 3 if rf else 1, worlds if rf else 1), "float32"
        ),
        RFImage: T.Tensor(
            (size if rf else 1, 3 if rf else 1, worlds if rf else 1), "float32"
        ),
        RFSeed: T.Tensor(
            (3 if rf else 1, products if rf else 1, worlds if rf else 1), "float32"
        ),
    ):
        with T.Kernel(bodies, worlds, threads=32) as (body, w):
            for lane in T.Parallel(1):
                if lane == 0:
                    h = T.alloc_local((6, 6), "float32")
                    f = T.alloc_local((6,), "float32")
                    q = T.alloc_local((4,), "float32")
                    R = T.alloc_local((3, 3), "float32")
                    S = T.alloc_local((3, 3), "float32")
                    for i in T.unroll(4):
                        q[i] = BodyPose[w, body, 3 + i]
                    quaternion_matrix(q, R)
                    dt = AllF[w, layout[Field.dt]]
                    invdt2 = 1 / (dt * dt)
                    mass = BodyParams[w, body, 0]
                    tr = (
                        BodyParams[w, body, 1]
                        + BodyParams[w, body, 5]
                        + BodyParams[w, body, 9]
                    )
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            S[i, j] = (
                                T.float32(i == j) * tr * 0.5
                                - BodyParams[w, body, 1 + 3 * i + j]
                            )
                    for a in T.unroll(6):
                        f[a] = 0
                        for b in T.unroll(6):
                            h[a, b] = T.float32(a == b and a < 3) * mass * invdt2
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    h[i + 3, j + 3] += (
                                        R[i, a]
                                        * BodyParams[w, body, 1 + 3 * a + b]
                                        * R[j, b]
                                        * invdt2
                                    )
                    if mode == "init":
                        for i in T.unroll(3):
                            f[i] = (
                                mass
                                * invdt2
                                * (BodyTargetInertia[w, body, i] - BodyPose[w, body, i])
                            )
                            j, k = (i + 1) % 3, (i + 2) % 3
                            for a in T.unroll(3):
                                for b in T.unroll(3):
                                    f[3 + i] += (
                                        (
                                            R[j, a]
                                            - BodyTargetInertia[w, body, 3 + 3 * j + a]
                                        )
                                        * S[a, b]
                                        * R[k, b]
                                        - (
                                            R[k, a]
                                            - BodyTargetInertia[w, body, 3 + 3 * k + a]
                                        )
                                        * S[a, b]
                                        * R[j, b]
                                    ) * invdt2
                    else:
                        for a in T.unroll(6):
                            for b in T.unroll(6):
                                f[a] += (
                                    h[a, b]
                                    * PcgDirection[soft_n + 2 * body + b // 3, b % 3, w]
                                )
                    for idx in T.serial(BodyRanges[body + 1] - BodyRanges[body]):
                        c = BodyRanges[body] + idx
                        for a in T.unroll(6):
                            f[a] += BodyPartial[w, c, a]
                            if mode == "init":
                                for b in T.unroll(6):
                                    h[a, b] += BodyPartial[w, c, 6 + sym_index(a, b, 6)]
                    if joints:
                        for idx in T.serial(
                            JointOffsets[body + 1] - JointOffsets[body]
                        ):
                            c = JointEntries[JointOffsets[body] + idx]
                            for a in T.unroll(6):
                                f[a] += JointPartial[w, c, a]
                                if mode == "init":
                                    for b in T.unroll(6):
                                        h[a, b] += JointPartial[
                                            w, c, 6 + sym_index(a, b, 6)
                                        ]
                    dot = T.alloc_var("float32", init=0)
                    norm = T.alloc_var("float32", init=0)
                    num = T.alloc_var("float32", init=0)
                    if mode == "init":
                        inv = T.alloc_local((6, 6), "float32")
                        valid = T.alloc_local((1,), "int32")
                        inverse6(h, inv, valid)
                        if BodyMode[body] == 0 and valid[0] == 0:
                            T.atomic_add(PcgDiagnostic[w, 0], 1)
                        for a in T.unroll(6):
                            row, col = soft_n + 2 * body + a // 3, a % 3
                            z = T.alloc_var("float32", init=0)
                            for b in T.unroll(6):
                                value = T.if_then_else(
                                    BodyMode[body] == 0 and valid[0] != 0,
                                    inv[a, b],
                                    0.0,
                                )
                                BodyInverse[body, a, b, w] = value
                                z += value * f[b]
                            PcgResidual[row, col, w] = T.if_then_else(
                                BodyMode[body] == 0, f[a], 0.0
                            )
                            PcgDisplacement[row, col, w] = 0
                            if rf:
                                PcgDirection[row, col, w] = T.if_then_else(
                                    BodyMode[body] == 0, RFHistory[row, col, w], 0.0
                                )
                            else:
                                PcgDirection[row, col, w] = z
                            dot += T.if_then_else(BodyMode[body] == 0, f[a] * z, 0.0)
                    else:
                        for a in T.unroll(6):
                            row, col = soft_n + 2 * body + a // 3, a % 3
                            value = T.if_then_else(BodyMode[body] == 0, f[a], 0.0)
                            if rf:
                                RFImage[row, col, w] = value
                                norm += (
                                    PcgDirection[row, col, w]
                                    * PcgDirection[row, col, w]
                                )
                                num += (
                                    PcgDirection[row, col, w] * PcgResidual[row, col, w]
                                )
                            else:
                                PcgAction[row, col, w] = value
                            dot += value * PcgDirection[row, col, w]
                    if rf and mode != "init":
                        RFSeed[0, offset + body, w] = norm
                        RFSeed[1, offset + body, w] = dot
                        RFSeed[2, offset + body, w] = num
                    else:
                        PcgProducts[0, offset + body, w] = dot

    return main
