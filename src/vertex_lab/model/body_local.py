# ruff: noqa: E741
"""Rigid CSR rows run in parallel within fixed per-proxy reduction blocks."""

from vertex_lab.aot.declarations import variants
from vertex_lab.common.types import RigidContacts
import tilelang.language.common as T
from vertex_lab.model.body_math import corner_position, corner_direction
from vertex_lab.common.fields import Field
from vertex_lab.common.math import sym_index
from vertex_lab.common.types import PlaneContacts, LocalSystem
from vertex_lab.assembly.plane_store import plane_force
from vertex_lab.contact.shape_bounds import plane_positions
from vertex_lab.model.body_math import (
    point_jacobian,
    point_direction,
    quaternion_matrix,
    inverse6,
)




@T.macro
def body_contact(
    contacts,
    I,
    Q,
    BodyPose,
    PcgDirection,
    layout,
    body,
    w,
    pos,
    soft_n,
    bodies,
    mode,
    cached,
    accum,
    analytic=False,
):
    entry = contacts.sources[pos]
    slot, corner = entry // 4, entry % 4
    first = T.alloc_var("int32", init=4)
    weight = T.alloc_var("float32", init=0)
    lever = T.alloc_local((3,), "float32")
    for i in T.unroll(3):
        lever[i] = 0
    for h in T.unroll(4):
        v = contacts.ids[w, h, slot]
        if v >= 0 and I[layout[Field.vertex_body] + v] == body:
            first = T.min(first, h)
            weight += contacts.weights[w, h, slot]
            if analytic:
                point = T.alloc_local((3,), "float32")
                corner_position(contacts.data, BodyPose, Q, w, slot, h, v, point)
                for i in T.unroll(3):
                    lever[i] += contacts.weights[w, h, slot] * (
                        point[i] - BodyPose[w, body, i]
                    )
            else:
                for i in T.unroll(3):
                    lever[i] += contacts.weights[w, h, slot] * (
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
                K[i, j] = contacts.inputs[w, slot, 11 + sym_index(i, j, 3)]
        relative = T.alloc_local((3,), "float32")
        force = T.alloc_local((3,), "float32")
        if mode != "init":
            if cached:
                for i in T.unroll(3):
                    relative[i] = contacts.response[w, i, slot]
            else:
                for i in T.unroll(3):
                    relative[i] = 0
                for h in T.unroll(4):
                    v = contacts.ids[w, h, slot]
                    if v >= 0:
                        p = T.alloc_local((3,), "float32")
                        if analytic:
                            corner_direction(
                                contacts.data,
                                BodyPose,
                                Q,
                                I,
                                layout,
                                PcgDirection,
                                w,
                                slot,
                                h,
                                v,
                                soft_n,
                                bodies,
                                p,
                            )
                        else:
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
                            relative[i] += contacts.weights[w, h, slot] * p[i]
        for i in T.unroll(3):
            if mode == "init":
                force[i] = contacts.inputs[w, slot, 8 + i]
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
                            accum[6 + sym_index(a, b, 6)] += J[i, a] * K[i, j] * J[j, b]


@T.macro
def body_plane(
    planes_view,
    F,
    Q,
    I,
    BodyPose,
    PcgDirection,
    layout,
    vertex,
    body,
    w,
    soft_n,
    bodies,
    mode,
    accum,
    tangent=None,
    tangent_offset=0,
    publish_tangent=None,
    Prior=None,
):
    if Prior is not None:
        for plane in T.serial(planes_view.count):
            if planes_view.active[plane, vertex, w] != 0:
                cf = T.alloc_local((3,), "float32")
                ch = T.alloc_local((3, 3), "float32")
                point = T.alloc_local((3,), "float32")
                previous = T.alloc_local((3,), "float32")
                lever = T.alloc_local((3,), "float32")
                J = T.alloc_local((3, 6), "float32")
                plane_positions(
                    I,
                    F,
                    Q,
                    BodyPose,
                    Prior,
                    planes_view.state,
                    w,
                    plane,
                    vertex,
                    point,
                    previous,
                )
                for i in T.unroll(3):
                    cf[i] = 0
                    lever[i] = point[i] - BodyPose[w, body, i]
                    for j in T.unroll(3):
                        ch[i, j] = 0
                point_jacobian(lever, J)
                if tangent is not None:
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            ch[i, j] = tangent[
                                vertex - tangent_offset, 6 * plane + sym_index(i, j, 3)
                            ]
                else:
                    plane_force(
                        vertex,
                        w,
                        PlaneContacts(
                            planes_view.state, planes_view.active, planes_view.depth, planes_view.table, planes_view.count
                        ),
                        F,
                        Q,
                        layout,
                        LocalSystem(cf, ch),
                        point,
                        previous,
                        plane,
                    )
                if publish_tangent is not None:
                    for i in T.unroll(3):
                        for j in T.unroll(i, 3):
                            publish_tangent[
                                vertex - soft_n, 6 * plane + sym_index(i, j, 3)
                            ] = ch[i, j]
                if mode != "init":
                    direction = T.alloc_local((3,), "float32")
                    for i in T.unroll(3):
                        j, k = (i + 1) % 3, (i + 2) % 3
                        direction[i] = (
                            PcgDirection[soft_n + 2 * body, i, w]
                            + PcgDirection[soft_n + 2 * body + 1, j, w] * lever[k]
                            - PcgDirection[soft_n + 2 * body + 1, k, w] * lever[j]
                        )
                    for i in T.unroll(3):
                        cf[i] = 0
                        for j in T.unroll(3):
                            cf[i] += ch[i, j] * direction[j]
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
    else:
        cf = T.alloc_local((3,), "float32")
        ch = T.alloc_local((3, 3), "float32")
        lever = T.alloc_local((3,), "float32")
        J = T.alloc_local((3, 6), "float32")
        for i in T.unroll(3):
            cf[i] = 0
            lever[i] = Q[vertex, i] - BodyPose[w, body, i]
            for j in T.unroll(3):
                ch[i, j] = 0
        if tangent is not None:
            for i in T.unroll(3):
                for j in T.unroll(3):
                    ch[i, j] = tangent[vertex - tangent_offset, sym_index(i, j, 3)]
        else:
            plane_force(
                vertex,
                w,
                PlaneContacts(planes_view.state, planes_view.active, planes_view.depth, planes_view.table, planes_view.count),
                F,
                Q,
                layout,
                LocalSystem(cf, ch),
            )
        if publish_tangent is not None:
            for i in T.unroll(3):
                for j in T.unroll(i, 3):
                    publish_tangent[vertex - soft_n, sym_index(i, j, 3)] = ch[i, j]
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


@T.macro
def body_inertia(
    BodyPose,
    BodyParams,
    BodyMassMatrix,
    BodyTargetInertia,
    AllF,
    PcgDirection,
    layout,
    soft_n,
    body,
    w,
    mode,
    h,
    f,
):
    if mode == "init":
        q = T.alloc_local((4,), "float32")
        R = T.alloc_local((3, 3), "float32")
        S = T.alloc_local((3, 3), "float32")
        for i in T.unroll(4):
            q[i] = BodyPose[w, body, 3 + i]
        quaternion_matrix(q, R)
        dt = AllF[w, layout[Field.dt]]
        invdt2 = 1 / (dt * dt)
        mass = BodyParams[w, body, 0]
        tr = BodyParams[w, body, 1] + BodyParams[w, body, 5] + BodyParams[w, body, 9]
        for i in T.unroll(3):
            for j in T.unroll(3):
                S[i, j] = (
                    T.float32(i == j) * tr * 0.5 - BodyParams[w, body, 1 + 3 * i + j]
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
        BodyMassMatrix[body, 0, w] = h[0, 0]
        for i in T.unroll(3):
            for j in T.unroll(3):
                BodyMassMatrix[body, 1 + 3 * i + j, w] = h[i + 3, j + 3]
        for i in T.unroll(3):
            f[i] = (
                mass * invdt2 * (BodyTargetInertia[w, body, i] - BodyPose[w, body, i])
            )
            j, k = (i + 1) % 3, (i + 2) % 3
            for a in T.unroll(3):
                for b in T.unroll(3):
                    f[3 + i] += (
                        (R[j, a] - BodyTargetInertia[w, body, 3 + 3 * j + a])
                        * S[a, b]
                        * R[k, b]
                        - (R[k, a] - BodyTargetInertia[w, body, 3 + 3 * k + a])
                        * S[a, b]
                        * R[j, b]
                    ) * invdt2
    else:
        for a in T.unroll(6):
            f[a] = 0
            for b in T.unroll(6):
                h[a, b] = T.float32(a == b and a < 3) * BodyMassMatrix[body, 0, w]
        for i in T.unroll(3):
            for j in T.unroll(3):
                h[i + 3, j + 3] = BodyMassMatrix[body, 1 + 3 * i + j, w]
        for a in T.unroll(6):
            for b in T.unroll(6):
                f[a] += h[a, b] * PcgDirection[soft_n + 2 * body + b // 3, b % 3, w]


@T.macro
def body_publish(
    BodyMode,
    BodyInverse,
    PcgDiagnostic,
    PcgResidual,
    PcgDisplacement,
    PcgDirection,
    PcgAction,
    PcgProducts,
    RFHistory,
    RFImage,
    RFSeed,
    soft_n,
    body,
    w,
    offset,
    mode,
    rf,
    h,
    f,
):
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
            PcgResidual[row, col, w] = T.if_then_else(BodyMode[body] == 0, f[a], 0.0)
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
                norm += PcgDirection[row, col, w] * PcgDirection[row, col, w]
                num += PcgDirection[row, col, w] * PcgResidual[row, col, w]
            else:
                PcgAction[row, col, w] = value
            dot += value * PcgDirection[row, col, w]
    if rf and mode != "init":
        RFSeed[0, offset + body, w] = norm
        RFSeed[1, offset + body, w] = dot
        RFSeed[2, offset + body, w] = num
    else:
        PcgProducts[0, offset + body, w] = dot


@variants(("init", False, False), ("init", False, True))
def body_chunks_program(mode, cached=False, analytic=False):
    threads = 32
    worlds, n, ni, nf, cap, bodies, chunks, size, plane_storage = (
        T.dynamic(x)
        for x in (
            "worlds",
            "n",
            "ni",
            "nf",
            "cap",
            "bodies",
            "chunks",
            "size",
            "plane_storage",
        )
    )
    plane_vertices = T.dynamic("plane_vertices")
    plane_channels = T.dynamic("plane_channels")
    channels = 27 if mode == "init" else 6

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        BodyPose: T.Tensor((worlds, bodies, 7), "float32"),
        BodyPrior: T.Tensor((worlds, bodies, 7), "float32"),
        BodyChunks: T.Tensor((chunks, 3), "int32"),
        BodyPartial: T.Tensor((worlds, chunks, 27), "float32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        ContactData: T.Tensor((worlds, 32 if analytic else 16, cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        ContactInputs: T.Tensor((worlds, cap, 20), "float32"),
        ContactSources: T.Tensor((worlds, 8 * cap), "int32"),
        ContactEnds: T.Tensor((worlds, n), "int32"),
        PcgDirection: T.Tensor((size, 3, worlds), "float32"),
        PlaneState: T.Tensor(
            (plane_storage, n, 8 if analytic else 4, worlds), "float32"
        ),
        PlaneActive: T.Tensor((plane_storage, n, worlds), "int32"),
        PlaneDepth: T.Tensor((plane_storage, n, worlds), "float32"),
        PlaneTable: T.Tensor((worlds, plane_storage, 22), "float32"),
        BodyPlaneTangent: T.Tensor((worlds, plane_vertices, plane_channels), "float32"),
        planes: T.int32,
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        soft_n = size - 2 * bodies
        with T.Kernel(chunks, worlds, threads=threads) as (chunk, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=w * 3 * n), (n, 3), "float32"
            )
            contact_sources = T.make_tensor(
                ContactSources.access_ptr("rw", offset=w * 8 * cap),
                (8 * cap,),
                "int32",
            )
            tangent_cache = T.make_tensor(
                BodyPlaneTangent.access_ptr(
                    "rw", offset=w * plane_vertices * plane_channels
                ),
                (plane_vertices, plane_channels),
                "float32",
            )
            values = T.alloc_fragment((threads, channels), "float32")
            sums = T.alloc_fragment((channels,), "float32")
            for lane in T.Parallel(threads):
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
                    hi = ContactEnds[w, vertex]
                    for idx in T.serial(T.ceildiv(hi - lo, threads)):
                        pos = lo + idx * threads + lane
                        if pos < hi:
                            body_contact(
                                RigidContacts(
                                    ids=SlotIds,
                                    weights=SlotWeights,
                                    data=ContactData,
                                    response=ContactResponse,
                                    inputs=ContactInputs,
                                    sources=contact_sources,
                                ),
                                I,
                                Q,
                                BodyPose,
                                PcgDirection,
                                layout,
                                body,
                                w,
                                pos,
                                soft_n,
                                bodies,
                                mode,
                                cached,
                                accum,
                                analytic,
                            )
                    if planes > 0 and lane == 0:
                        body_plane(
                            PlaneContacts(
                                state=PlaneState,
                                active=PlaneActive,
                                depth=PlaneDepth,
                                table=PlaneTable,
                                count=planes,
                            ),
                            F,
                            Q,
                            I,
                            BodyPose,
                            PcgDirection,
                            layout,
                            vertex,
                            body,
                            w,
                            soft_n,
                            bodies,
                            mode,
                            accum,
                            publish_tangent=tangent_cache if mode == "init" else None,
                            Prior=BodyPrior if analytic else None,
                        )
                for i in T.unroll(channels):
                    values[lane, i] = accum[i]
            T.reduce_sum(values, sums, dim=0)
            for i in T.Parallel(channels):
                BodyPartial[w, chunk, i] = sums[i]

    return main


@variants(("init", False))
def body_reduce_program(mode, rf=False):
    worlds, bodies, size, chunks, ni, nf, products, joint_rows, joint_entries = (
        T.dynamic(name)
        for name in (
            "worlds",
            "bodies",
            "size",
            "chunks",
            "ni",
            "nf",
            "products",
            "joint_rows",
            "joint_entries",
        )
    )

    channels = 42 if mode == "init" else 6

    @T.prim_func
    def main(
        AllF: T.Tensor((worlds, nf), "float32"),
        BodyPose: T.Tensor((worlds, bodies, 7), "float32"),
        BodyParams: T.Tensor((worlds, bodies, 10), "float32"),
        BodyMassMatrix: T.Tensor((bodies, 10, worlds), "float32"),
        BodyMode: T.Tensor((bodies,), "int32"),
        BodyRanges: T.Tensor((bodies + 1,), "int32"),
        BodyPartial: T.Tensor((worlds, chunks, 27), "float32"),
        BodyTargetInertia: T.Tensor((worlds, bodies, 12), "float32"),
        BodyInverse: T.Tensor((bodies, 6, 6, worlds), "float32"),
        JointPartial: T.Tensor((worlds, joint_rows, 27), "float32"),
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
        AllI: T.Tensor((worlds, ni), "int32"),
        offset: T.int32,
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        soft_n = size - 2 * bodies
        with T.Kernel(bodies, worlds, threads=64) as (body, w):
            shared = T.alloc_shared((channels,), "float32")
            lane = T.get_thread_binding()
            h = T.alloc_local((6, 6), "float32")
            f = T.alloc_local((6,), "float32")
            if lane == 0:
                body_inertia(
                    BodyPose,
                    BodyParams,
                    BodyMassMatrix,
                    BodyTargetInertia,
                    AllF,
                    PcgDirection,
                    layout,
                    soft_n,
                    body,
                    w,
                    mode,
                    h,
                    f,
                )
                for a in T.unroll(6):
                    shared[a] = f[a]
                    if mode == "init":
                        for b in T.unroll(6):
                            shared[6 + 6 * a + b] = h[a, b]
            T.sync_threads()
            if lane < channels:
                channel = T.if_then_else(
                    lane < 6, lane, 6 + sym_index((lane - 6) // 6, (lane - 6) % 6, 6)
                )
                value = T.alloc_var("float32", init=shared[lane])
                for idx in T.serial(BodyRanges[body + 1] - BodyRanges[body]):
                    value += BodyPartial[w, BodyRanges[body] + idx, channel]
                for idx in T.serial(JointOffsets[body + 1] - JointOffsets[body]):
                    value += JointPartial[
                        w, JointEntries[JointOffsets[body] + idx], channel
                    ]
                shared[lane] = value
            T.sync_threads()
            if lane == 0:
                for a in T.unroll(6):
                    f[a] = shared[a]
                    if mode == "init":
                        for b in T.unroll(6):
                            h[a, b] = shared[6 + 6 * a + b]
                body_publish(
                    BodyMode,
                    BodyInverse,
                    PcgDiagnostic,
                    PcgResidual,
                    PcgDisplacement,
                    PcgDirection,
                    PcgAction,
                    PcgProducts,
                    RFHistory,
                    RFImage,
                    RFSeed,
                    soft_n,
                    body,
                    w,
                    offset,
                    mode,
                    rf,
                    h,
                    f,
                )

    return main
