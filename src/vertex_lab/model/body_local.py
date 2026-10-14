# ruff: noqa: E741
"""Rigid force and inverse initialization for the BSR solver."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.assembly.data import PlaneState
from vertex_lab.assembly.plane_store import plane_force
from vertex_lab.common.arguments import argument, arguments
from vertex_lab.common.fields import Field
from vertex_lab.common.math import sym_index
from vertex_lab.common.types import LocalSystem, PlaneContacts
from vertex_lab.contact.arguments import AssemblyContacts
from vertex_lab.contact.shape_bounds import plane_positions
from vertex_lab.model.body_math import (
    corner_position,
    inverse6,
    point_jacobian,
    quaternion_matrix,
)
from vertex_lab.model.data import JointSystem, RigidSystem
from vertex_lab.solver.data import SolverVectors


@T.macro
def project_contact(accum, jacobian, force, stiffness):
    """Accumulate Jᵀf and the packed upper triangle of JᵀKJ."""
    for a in T.unroll(6):
        for i in T.unroll(3):
            accum[a] += jacobian[i, a] * force[i]
        for b in T.unroll(a, 6):
            for i in T.unroll(3):
                for j in T.unroll(3):
                    accum[6 + sym_index(a, b, 6)] += (
                        jacobian[i, a] * stiffness[i, j] * jacobian[j, b]
                    )


@T.macro
def body_contact(contacts, I, Q, BodyPose, layout, body, w, pos, accum, analytic=False):
    entry = contacts.sources[pos]
    slot, corner = (entry // 4, entry % 4)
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
        force = T.alloc_local((3,), "float32")
        for i in T.unroll(3):
            force[i] = contacts.inputs[w, slot, 8 + i]
        project_contact(accum, J, force, K)


@T.macro
def body_plane(
    planes_view,
    F,
    Q,
    I,
    BodyPose,
    layout,
    vertex,
    body,
    w,
    soft_n,
    accum,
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
                plane_force(
                    vertex,
                    w,
                    PlaneContacts(
                        planes_view.state,
                        planes_view.active,
                        planes_view.depth,
                        planes_view.table,
                        planes_view.count,
                    ),
                    F,
                    Q,
                    layout,
                    LocalSystem(cf, ch),
                    point,
                    previous,
                    plane,
                )
                for i in T.unroll(3):
                    for j in T.unroll(i, 3):
                        publish_tangent[
                            vertex - soft_n, 6 * plane + sym_index(i, j, 3)
                        ] = ch[i, j]
                project_contact(accum, J, cf, ch)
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
        plane_force(
            vertex,
            w,
            PlaneContacts(
                planes_view.state,
                planes_view.active,
                planes_view.depth,
                planes_view.table,
                planes_view.count,
            ),
            F,
            Q,
            layout,
            LocalSystem(cf, ch),
        )
        for i in T.unroll(3):
            for j in T.unroll(i, 3):
                publish_tangent[vertex - soft_n, sym_index(i, j, 3)] = ch[i, j]
        point_jacobian(lever, J)
        project_contact(accum, J, cf, ch)


@T.macro
def body_inertia(rigid, AllF, layout, body, w, h, f):
    q = T.alloc_local((4,), "float32")
    R = T.alloc_local((3, 3), "float32")
    S = T.alloc_local((3, 3), "float32")
    for i in T.unroll(4):
        q[i] = rigid.pose[w, body, 3 + i]
    quaternion_matrix(q, R)
    dt = AllF[w, layout[Field.dt]]
    invdt2 = 1 / (dt * dt)
    mass = rigid.params[w, body, 0]
    tr = rigid.params[w, body, 1] + rigid.params[w, body, 5] + rigid.params[w, body, 9]
    for i in T.unroll(3):
        for j in T.unroll(3):
            S[i, j] = (
                T.float32(i == j) * tr * 0.5 - rigid.params[w, body, 1 + 3 * i + j]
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
                        * rigid.params[w, body, 1 + 3 * a + b]
                        * R[j, b]
                        * invdt2
                    )
    rigid.mass_matrix[body, 0, w] = h[0, 0]
    for i in T.unroll(3):
        for j in T.unroll(3):
            rigid.mass_matrix[body, 1 + 3 * i + j, w] = h[i + 3, j + 3]
    for i in T.unroll(3):
        f[i] = mass * invdt2 * (rigid.inertia[w, body, i] - rigid.pose[w, body, i])
        j, k = ((i + 1) % 3, (i + 2) % 3)
        for a in T.unroll(3):
            for b in T.unroll(3):
                f[3 + i] += (
                    (R[j, a] - rigid.inertia[w, body, 3 + 3 * j + a])
                    * S[a, b]
                    * R[k, b]
                    - (R[k, a] - rigid.inertia[w, body, 3 + 3 * k + a])
                    * S[a, b]
                    * R[j, b]
                ) * invdt2


@T.macro
def body_publish(rigid, solver, soft_n, body, w, offset, h, f):
    dot = T.alloc_var("float32", init=0)
    inv = T.alloc_local((6, 6), "float32")
    valid = T.alloc_local((1,), "int32")
    inverse6(h, inv, valid)
    if rigid.mode[body] == 0 and valid[0] == 0:
        T.atomic_add(solver.diagnostic[w, 0], 1)
    for a in T.unroll(6):
        row, col = (soft_n + 2 * body + a // 3, a % 3)
        z = T.alloc_var("float32", init=0)
        for b in T.unroll(6):
            value = T.if_then_else(
                rigid.mode[body] == 0 and valid[0] != 0, inv[a, b], 0.0
            )
            rigid.inverse[body, a, b, w] = value
            z += value * f[b]
        solver.residual[row, col, w] = T.if_then_else(rigid.mode[body] == 0, f[a], 0.0)
        solver.displacement[row, col, w] = 0
        solver.direction[row, col, w] = z
        dot += T.if_then_else(rigid.mode[body] == 0, f[a] * z, 0.0)
    solver.products[0, offset + body, w] = dot


@variants((False,), (True,))
def body_chunks_program(analytic=False):
    threads = 32
    worlds, n, ni, nf, cap, bodies, chunks, plane_storage = T.dynamic(
        "worlds n ni nf cap bodies chunks plane_storage"
    )
    plane_vertices = T.dynamic("plane_vertices")
    plane_channels = T.dynamic("plane_channels")
    channels = 27
    dimensions = dict(
        worlds=worlds,
        bodies=bodies,
        chunks=chunks,
        n=n,
        cap=cap,
        analytic=analytic,
        plane_storage=plane_storage,
    )

    @T.prim_func
    def main():
        p = arguments(
            AllI=T.Tensor((worlds, ni), "int32"),
            AllF=T.Tensor((worlds, nf), "float32"),
            AllQ=T.Tensor((worlds, 3 * n), "float32"),
        )
        rigid = RigidSystem.declare(dimensions, ("pose", "prior", "chunks", "partial"))
        contacts = AssemblyContacts.declare(
            dimensions, ("ids", "weights", "data", "inputs", "sources", "ends")
        )

        planes_state = PlaneState.declare(
            dimensions, ("state", "active", "depth", "table")
        )
        BodyPlaneTangent = argument(
            "BodyPlaneTangent",
            T.Tensor((worlds, plane_vertices, plane_channels), "float32"),
        )
        planes = argument("planes", T.int32)
        soft_n = argument("soft_n", T.int32)
        layout = T.make_tensor(p.AllI.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(chunks, worlds, threads=threads) as (chunk, w):
            I = T.make_tensor(p.AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(p.AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            Q = T.make_tensor(
                p.AllQ.access_ptr("rw", offset=w * 3 * n), (n, 3), "float32"
            )
            contact_sources = T.make_tensor(
                contacts.sources.access_ptr("rw", offset=w * 8 * cap),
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
                    rigid.chunks[chunk, 0],
                    rigid.chunks[chunk, 1],
                    rigid.chunks[chunk, 2],
                )
                vertex = start
                accum = T.alloc_local((channels,), "float32")
                for i in T.unroll(channels):
                    accum[i] = 0
                if vertex < end:
                    lo = I[layout[Field.contact_offsets] + vertex]
                    hi = contacts.ends[w, vertex]
                    for idx in T.serial(T.ceildiv(hi - lo, threads)):
                        pos = lo + idx * threads + lane
                        if pos < hi:
                            body_contact(
                                contacts.replace(sources=contact_sources),
                                I,
                                Q,
                                rigid.pose,
                                layout,
                                body,
                                w,
                                pos,
                                accum,
                                analytic,
                            )
                    if planes > 0 and lane == 0:
                        body_plane(
                            PlaneContacts(
                                state=planes_state.state,
                                active=planes_state.active,
                                depth=planes_state.depth,
                                table=planes_state.table,
                                count=planes,
                            ),
                            F,
                            Q,
                            I,
                            rigid.pose,
                            layout,
                            vertex,
                            body,
                            w,
                            soft_n,
                            accum,
                            publish_tangent=tangent_cache,
                            Prior=rigid.prior if analytic else None,
                        )
                for i in T.unroll(channels):
                    values[lane, i] = accum[i]
            T.reduce_sum(values, sums, dim=0)
            for i in T.Parallel(channels):
                rigid.partial[w, chunk, i] = sums[i]

    return main


@variants(())
def body_reduce_program():
    worlds, bodies, size, chunks, ni, nf, products, joint_rows, joint_entries = (
        T.dynamic("worlds bodies size chunks ni nf products joint_rows joint_entries")
    )
    channels = 42
    dimensions = dict(
        worlds=worlds,
        bodies=bodies,
        size=size,
        chunks=chunks,
        joint_rows=joint_rows,
        joint_entries=joint_entries,
        products=products,
    )

    @T.prim_func
    def main():
        F = argument("AllF", T.Tensor((worlds, nf), "float32"))
        rigid = RigidSystem.declare(
            dimensions,
            (
                "pose",
                "params",
                "mass_matrix",
                "mode",
                "ranges",
                "partial",
                "inertia",
                "inverse",
            ),
        )
        joints = JointSystem.declare(dimensions, ("partial", "offsets", "entries"))
        solver = SolverVectors.declare(
            dimensions,
            ("residual", "direction", "displacement", "products", "diagnostic"),
        )
        I = argument("AllI", T.Tensor((worlds, ni), "int32"))
        offset = argument("offset", T.int32)
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        soft_n = size - 2 * bodies
        with T.Kernel(bodies, worlds, threads=64) as (body, w):
            shared = T.alloc_shared((channels,), "float32")
            lane = T.get_thread_binding()
            h = T.alloc_local((6, 6), "float32")
            f = T.alloc_local((6,), "float32")
            if lane == 0:
                body_inertia(rigid, F, layout, body, w, h, f)
                for a in T.unroll(6):
                    shared[a] = f[a]
                    for b in T.unroll(6):
                        shared[6 + 6 * a + b] = h[a, b]
            T.sync_threads()
            if lane < channels:
                channel = T.if_then_else(
                    lane < 6, lane, 6 + sym_index((lane - 6) // 6, (lane - 6) % 6, 6)
                )
                value = T.alloc_var("float32", init=shared[lane])
                for idx in T.serial(rigid.ranges[body + 1] - rigid.ranges[body]):
                    value += rigid.partial[w, rigid.ranges[body] + idx, channel]
                for idx in T.serial(joints.offsets[body + 1] - joints.offsets[body]):
                    value += joints.partial[
                        w, joints.entries[joints.offsets[body] + idx], channel
                    ]
                shared[lane] = value
            T.sync_threads()
            if lane == 0:
                for a in T.unroll(6):
                    f[a] = shared[a]
                    for b in T.unroll(6):
                        h[a, b] = shared[6 + 6 * a + b]
                body_publish(rigid, solver, soft_n, body, w, offset, h, f)

    return main
