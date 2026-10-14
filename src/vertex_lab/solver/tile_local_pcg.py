# ruff: noqa: E741
"""Shared material/contact algebra and small inverse; no PCG execution backend."""

import tilelang.language.common as T
import tilelang.language as TL
from vertex_lab.aot.kernel_api import make_contact_action as make_contact_action
from vertex_lab.common.tile_math import (
    elastic_geometry,
    determinant,
    dot,
    cross,
    membrane_tangent_coefficients,
)
from vertex_lab.common.tile_math import sym_index
from vertex_lab.common.fields import Field
from vertex_lab.common.tile_types import LocalSystem
from vertex_lab.model.tile_body_math import point_direction
from vertex_lab.model.tile_body_math import corner_direction
from vertex_lab.assembly.tile_plane_store import plane_force


@T.macro
def elastic_action(
    kind, element, material, dt, direction, world, acc, cache=None, prepare=False
):
    dim = 2 if kind == 0 else 3
    if material.flags & 1 != 0:
        geometry = T.alloc_local((8, 3), "float32")
        if cache is None or prepare:
            for a in T.unroll(8):
                for i in T.unroll(3):
                    geometry[a, i] = 0
            elastic_geometry(kind, element.positions, material.rest_inverse, geometry)
        else:
            for a in T.unroll(8):
                for i in T.unroll(3):
                    geometry[a, i] = cache[element.index, a * 3 + i]
        normal = T.alloc_local((3,), "float32")
        correction = T.alloc_local((5,), "float32")
        normal_action = T.alloc_var("float32", init=0)
        if kind == 0:
            if cache is None or prepare:
                membrane_tangent_coefficients(
                    geometry,
                    material.coefficients[0],
                    material.coefficients[3]
                    * (geometry[7, 0] - material.coefficients[4]),
                    normal,
                    correction,
                )
        if prepare:
            for a in T.unroll(8):
                for i in T.unroll(3):
                    cache[element.index, a * 3 + i] = geometry[a, i]
            if kind == 0:
                for i in T.unroll(3):
                    cache[element.index, 24 + i] = normal[i]
                for i in T.unroll(5):
                    cache[element.index, 27 + i] = correction[i]
        else:
            m = T.alloc_local((dim,), "float32")
            v = T.alloc_local((dim, 3), "float32")
            ga = T.alloc_local((3,), "float32")
            fa = T.alloc_local((3,), "float32")
            p = T.alloc_local((dim + 1 if cache is None else 1, 3), "float32")
            for c in T.unroll(dim + 1 if cache is None else 1):
                for i in T.unroll(3):
                    p[c, i] = direction[element.vertices[c, 0], i, world]
            for a in T.unroll(dim):
                m[a] = 0
                for b in T.unroll(dim):
                    m[a] += material.rest_inverse[b * dim + a] * (
                        T.float32(element.corner == b + 1)
                        - T.float32(element.corner == 0)
                    )
                for i in T.unroll(3):
                    v[a, i] = 0
                    if cache is None:
                        for b in T.unroll(dim):
                            v[a, i] += material.rest_inverse[b * dim + a] * (
                                p[b + 1, i] - p[0, i]
                            )
            if cache is not None:
                for b in T.unroll(dim):
                    for i in T.unroll(3):
                        neighbor = direction[element.vertices[b + 1, 0], i, world]
                        for a in T.unroll(dim):
                            v[a, i] += material.rest_inverse[b * dim + a] * (
                                neighbor - p[0, i]
                            )
            trace = T.alloc_var("float32", init=0)
            for i in T.unroll(3):
                ga[i], fa[i] = 0, 0
                for a in T.unroll(dim):
                    ga[i] += m[a] * geometry[3 + a, i]
                    fa[i] += m[a] * geometry[a, i]
                    trace += geometry[3 + a, i] * v[a, i]
            dv = T.alloc_local((3,), "float32")
            damp = T.alloc_local((dim,), "float32")
            for i in T.unroll(3):
                dv[i] = 0
                for a in T.unroll(dim):
                    dv[i] += m[a] * v[a, i]
            for a in T.unroll(dim):
                damp[a] = 0
                if material.flags & 2 != 0:
                    for i in T.unroll(3):
                        damp[a] += geometry[a, i] * dv[i] + fa[i] * v[a, i]
            # Complete elastic/damping values before fetching cached PSD data.
            # This removes ga/fa/damp from the normal/correction live interval
            # while retaining each component's original accumulation order.
            base_value = T.alloc_local((3,), "float32")
            if cache is not None:
                for i in T.unroll(3):
                    base_value[i] = (
                        material.coefficients[3] * ga[i] * trace
                        + material.coefficients[0] * dv[i]
                    )
                    for a in T.unroll(dim):
                        if material.flags & 2 != 0:
                            base_value[i] += (
                                (2 * material.coefficients[2] / dt)
                                * geometry[a, i]
                                * damp[a]
                            )
                if kind == 0:
                    for i in T.unroll(3):
                        normal[i] = cache[element.index, 24 + i]
                    for i in T.unroll(3):
                        correction[i] = cache[element.index, 27 + i]
            if kind == 0:
                for i in T.unroll(3):
                    normal_action += normal[i] * (
                        (m[0] * correction[0] + m[1] * correction[1]) * v[0, i]
                        + (m[0] * correction[1] + m[1] * correction[2]) * v[1, i]
                    )
                if cache is not None:
                    correction[3] = cache[element.index, 30]
                    correction[4] = cache[element.index, 31]
            for i in T.unroll(3):
                value = T.alloc_var(
                    "float32",
                    init=base_value[i]
                    if cache is not None
                    else material.coefficients[3] * ga[i] * trace
                    + material.coefficients[0] * dv[i],
                )
                if cache is None:
                    for a in T.unroll(dim):
                        if material.flags & 2 != 0:
                            value += (
                                (2 * material.coefficients[2] / dt)
                                * geometry[a, i]
                                * damp[a]
                            )
                if kind == 0:
                    value += (correction[3] - material.coefficients[0]) * dv[i]
                    value += correction[4] * (
                        m[0]
                        * (
                            v[1, (i + 1) % 3] * normal[(i + 2) % 3]
                            - v[1, (i + 2) % 3] * normal[(i + 1) % 3]
                        )
                        + m[1]
                        * (
                            normal[(i + 1) % 3] * v[0, (i + 2) % 3]
                            - normal[(i + 2) % 3] * v[0, (i + 1) % 3]
                        )
                    )
                    value -= normal[i] * normal_action
                acc[i] += material.measure * value


@T.macro
def bending_action(
    element,
    material,
    dt,
    length_scale,
    direction,
    world,
    acc,
    cache=None,
    prepare=False,
    angle_state=None,
    initial_gradient=None,
):
    if angle_state is not None:
        angle_state[0], angle_state[1] = 0, 0
    if initial_gradient is not None:
        for c in T.unroll(4):
            for i in T.unroll(3):
                initial_gradient[c, i] = 0
    if prepare:
        for i in T.unroll(13):
            cache[element.index, i] = 0
    if cache is not None and not prepare:
        value = T.alloc_var("float32", init=0)
        for corner in T.unroll(4):
            for i in T.unroll(3):
                value += (
                    cache[element.index, corner * 3 + i]
                    * direction[element.vertices[corner, 0], i, world]
                )
        for i in T.unroll(3):
            acc[i] += (
                cache[element.index, 12]
                * cache[element.index, element.corner * 3 + i]
                * value
            )
    else:
        if (
            material.flags & 1 != 0
            and element.vertices[0, 0] >= 0
            and element.vertices[1, 0] >= 0
        ):
            # All four gradients share the edge and two triangle normals. Contract
            # them with p before selecting the output row; no angle is needed by Ap.
            edge = T.alloc_local((3,), "float32")
            eh = T.alloc_local((3,), "float32")
            a = T.alloc_local((3,), "float32")
            b = T.alloc_local((3,), "float32")
            c = T.alloc_local((3,), "float32")
            d = T.alloc_local((3,), "float32")
            n1 = T.alloc_local((3,), "float32")
            n2 = T.alloc_local((3,), "float32")
            grad = T.alloc_local((4, 3), "float32")
            for i in T.unroll(3):
                edge[i] = element.positions[3, i] - element.positions[2, i]
            le = T.sqrt(dot(edge, edge))
            if le >= 1e-6 * length_scale:
                inv_le = 1 / le
                for i in T.unroll(3):
                    eh[i] = edge[i] * inv_le
                    a[i] = element.positions[2, i] - element.positions[0, i]
                    b[i] = element.positions[3, i] - element.positions[0, i]
                    c[i] = element.positions[3, i] - element.positions[1, i]
                    d[i] = element.positions[2, i] - element.positions[1, i]
                cross(a, b, n1)
                cross(c, d, n2)
                l1 = T.sqrt(dot(n1, n1))
                l2 = T.sqrt(dot(n2, n2))
                if (
                    l1 >= 1e-6 * length_scale * length_scale
                    and l2 >= 1e-6 * length_scale * length_scale
                ):
                    da, db, dc, dd = dot(eh, a), dot(eh, b), dot(eh, c), dot(eh, d)
                    value = T.alloc_var("float32", init=0)
                    inv_l1, inv_l2 = 1 / l1, 1 / l2
                    for i in T.unroll(3):
                        n1[i] *= inv_l1
                        n2[i] *= inv_l2
                        grad[0, i] = n1[i] * (-le * inv_l1)
                        grad[1, i] = n2[i] * (-le * inv_l2)
                        grad[2, i] = n1[i] * (db * inv_l1) + n2[i] * (dc * inv_l2)
                        grad[3, i] = n1[i] * (-da * inv_l1) + n2[i] * (-dd * inv_l2)
                    if angle_state is not None:
                        cr = T.alloc_local((3,), "float32")
                        cross(n1, n2, cr)
                        angle_state[0] = T.atan2(dot(cr, eh), dot(n1, n2))
                        angle_state[1] = 1
                    if initial_gradient is not None:
                        # Preserve the streamed force/diagonal derivative's
                        # arithmetic order, distinct from the action factor.
                        for corner in T.unroll(4):
                            u = (
                                db * T.float32(corner == 2)
                                - da * T.float32(corner == 3)
                                - le * T.float32(corner == 0)
                            )
                            v = (
                                dc * T.float32(corner == 2)
                                - dd * T.float32(corner == 3)
                                - le * T.float32(corner == 1)
                            )
                            for i in T.unroll(3):
                                initial_gradient[corner, i] = n1[i] * (u / l1) + n2[
                                    i
                                ] * (v / l2)
                    stiffness = material.rest_length * (
                        material.stiffness
                        + T.if_then_else(
                            material.flags & 2 != 0
                            and T.int32(material.previous_valid) != 0,
                            material.damping / dt,
                            0.0,
                        )
                    )
                    if prepare:
                        for corner in T.unroll(4):
                            for i in T.unroll(3):
                                cache[element.index, corner * 3 + i] = grad[corner, i]
                        cache[element.index, 12] = stiffness
                    else:
                        for corner in T.unroll(4):
                            for i in T.unroll(3):
                                value += (
                                    grad[corner, i]
                                    * direction[element.vertices[corner, 0], i, world]
                                )
                        for i in T.unroll(3):
                            acc[i] += stiffness * grad[element.corner, i] * value


@T.macro
def contact_action(
    state,
    contacts,
    ids,
    direction,
    acc,
    vertex,
    part,
    w,
    pose,
    soft_n=0,
    bodies=0,
    parts=2,
    cached=False,
    analytic=False,
):
    I, layout = state.integers, state.layout
    lo = I[layout[Field.contact_offsets] + vertex]
    hi = I[layout[Field.contact_offsets] + vertex + 1]
    for batch in T.serial(T.ceildiv(hi - lo, parts)):
        pos = lo + batch * parts + part
        if pos < hi:
            entry = I[layout[Field.contact_inc] + pos]
            slot, own = entry // 4, entry % 4
            s = T.alloc_local((3,), "float32")
            if cached:
                for i in T.unroll(3):
                    s[i] = contacts.response[w, i, slot]
            else:
                for j in T.unroll(3):
                    s[j] = 0
                for c in T.unroll(4):
                    neighbor = ids[w, c, slot]
                    if neighbor >= 0:
                        p = T.alloc_local((3,), "float32")
                        if analytic:
                            corner_direction(
                                contacts.data,
                                pose,
                                state.positions,
                                I,
                                layout,
                                direction,
                                w,
                                slot,
                                c,
                                neighbor,
                                soft_n,
                                bodies,
                                p,
                            )
                        else:
                            point_direction(
                                neighbor,
                                I,
                                layout,
                                state.positions,
                                pose,
                                direction,
                                w,
                                soft_n,
                                bodies,
                                p,
                            )
                        for j in T.unroll(3):
                            s[j] += contacts.weights[w, c, slot] * p[j]
            for i in T.unroll(3):
                acc[i] += (
                    contacts.weights[w, own, slot]
                    * contacts.response[w, 3, slot]
                    * s[i]
                )
                for j in T.unroll(3):
                    acc[i] += (
                        contacts.weights[w, own, slot]
                        * contacts.response[w, 4, slot]
                        * contacts.data[w, 6 + sym_index(i, j, 3), slot]
                        * s[j]
                    )


@T.macro
def finish_action(
    batch,
    planes,
    partial,
    jobs,
    color,
    bx,
    subgroup,
    direction,
    action,
    products,
    product_offset,
    warp_merge=False,
    centers=None,
    rf=False,
    residual=None,
    rf_image=None,
    rf_seed=None,
):
    AllI, AllF, AllQ, layout = (
        batch.integers,
        batch.scalars,
        batch.positions,
        batch.layout,
    )
    worlds, nf, n = partial.shape[3], AllF.shape[1], AllQ.shape[1] // 3
    center_count = partial.shape[1]
    worker_parts = 2 if warp_merge else 1
    vals = T.alloc_fragment((center_count, worker_parts, worlds), "float32")
    reduced = T.alloc_fragment((worker_parts, worlds), "float32")
    if rf:
        norms = T.alloc_fragment((center_count, worker_parts, worlds), "float32")
        nums = T.alloc_fragment((center_count, worker_parts, worlds), "float32")
        norm_sum = T.alloc_fragment((worker_parts, worlds), "float32")
        num_sum = T.alloc_fragment((worker_parts, worlds), "float32")
    for local_v, worker_part, local_w in T.Parallel(center_count, worker_parts, worlds):
        w = local_w
        vertex = T.if_then_else(
            w < AllI.shape[0], jobs[color, bx, local_v + subgroup * center_count], -1
        )
        vals[local_v, worker_part, local_w] = 0
        if rf:
            norms[local_v, worker_part, local_w] = 0
            nums[local_v, worker_part, local_w] = 0
        own = T.alloc_local((3,), "float32")
        peer = T.alloc_local((3,), "float32")
        if warp_merge:
            for j in T.unroll(3):
                own[j] = partial[j, local_v, worker_part, local_w]
                peer[j] = T.call_extern(
                    "float32",
                    "__shfl_xor_sync",
                    T.uint32(4294967295),
                    own[j],
                    worlds,
                    32,
                )
        if (
            vertex >= 0
            and worker_part == 0
            and T.get_thread_binding() < center_count * worker_parts * worlds
        ):
            if (
                AllI[w, layout[Field.particle_flags] + vertex] & 1 != 0
                and AllF[w, layout[Field.particle_mass] + vertex] > 0
            ):
                F = T.make_tensor(
                    AllF.access_ptr("r", offset=w * nf), (nf,), "float32", strides=(1,)
                )
                if centers is not None:
                    # plane_force reads only Q[vertex, :]. Alias this worker's
                    # existing shared center row, without another global gather.
                    Q = T.make_tensor_from_addr(
                        centers.access_ptr("r", offset=(local_v * worlds + w) * 4),
                        (n, 3),
                        "float32",
                        strides=(0, 1),
                        storage_scope="shared",
                    )
                else:
                    Q = T.make_tensor(
                        AllQ.access_ptr("r", offset=w * 3 * n),
                        (n, 3),
                        "float32",
                        strides=(3, 1),
                    )
                cf = T.alloc_local((3,), "float32")
                ch = T.alloc_local((3, 3), "float32")
                for j in T.unroll(3):
                    cf[j] = 0
                    for k in T.unroll(3):
                        ch[j, k] = 0
                plane_force(vertex, w, planes, F, Q, layout, LocalSystem(cf, ch))
                mass = F[layout[Field.particle_mass] + vertex]
                invdt2 = 1 / (F[layout[Field.dt]] * F[layout[Field.dt]])
                for j in T.unroll(3):
                    value = T.alloc_var(
                        "float32", init=mass * invdt2 * direction[vertex, j, w]
                    )
                    for k in T.unroll(3):
                        value += ch[j, k] * direction[vertex, k, w]
                    if warp_merge:
                        value += own[j]
                        value += peer[j]
                    else:
                        for part in T.unroll(2):
                            value += partial[j, local_v, part, local_w]
                    if rf:
                        rf_image[vertex, j, w] = value
                        norms[local_v, worker_part, local_w] += (
                            direction[vertex, j, w] * direction[vertex, j, w]
                        )
                        nums[local_v, worker_part, local_w] += (
                            direction[vertex, j, w] * residual[vertex, j, w]
                        )
                    else:
                        action[vertex, j, w] = value
                    vals[local_v, worker_part, local_w] += (
                        value * direction[vertex, j, w]
                    )
            else:
                for j in T.unroll(3):
                    if rf:
                        rf_image[vertex, j, w] = 0
                    else:
                        action[vertex, j, w] = 0
    T.reduce_sum(vals, reduced, dim=0)
    if rf:
        T.reduce_sum(norms, norm_sum, dim=0)
        T.reduce_sum(nums, num_sum, dim=0)
    for part, w in T.Parallel(worker_parts, worlds):
        if part == 0 and w < AllI.shape[0]:
            if rf:
                rf_seed[0, product_offset + (16 // center_count) * bx + subgroup, w] = (
                    norm_sum[part, w]
                )
                rf_seed[1, product_offset + (16 // center_count) * bx + subgroup, w] = (
                    reduced[part, w]
                )
                rf_seed[2, product_offset + (16 // center_count) * bx + subgroup, w] = (
                    num_sum[part, w]
                )
            else:
                products[
                    0, product_offset + (16 // center_count) * bx + subgroup, w
                ] = reduced[part, w]


@T.macro
def inverse3(h, inv):
    det = T.alloc_var("float32", init=determinant(h))
    for i in T.unroll(3):
        for j in T.unroll(3):
            a, b = (i + 1) % 3, (i + 2) % 3
            c, d = (j + 1) % 3, (j + 2) % 3
            inv[i, j] = T.if_then_else(
                det > 0, (h[c, a] * h[d, b] - h[c, b] * h[d, a]) / det, 0.0
            )


def contact_action_program(analytic=False):
    worlds, ni, q3, bodies, cap, size = (
        TL.dynamic(s) for s in ("worlds", "ni", "q3", "bodies", "cap", "size")
    )

    @TL.prim_func
    def main(
        AllI: TL.Tensor((worlds, ni), "int32"),
        AllQ: TL.Tensor((worlds, q3), "float32"),
        BodyPose: TL.Tensor((worlds, bodies, 7), "float32"),
        SlotRows: TL.Tensor((worlds, cap), "int32"),
        SlotIds: TL.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: TL.Tensor((worlds, 4, cap), "float32"),
        ContactData: TL.Tensor((worlds, 32 if analytic else 16, cap), "float32"),
        ContactResponse: TL.Tensor((worlds, 5, cap), "float32"),
        ContactCounts: TL.Tensor((worlds, 3), "int32"),
        PcgDirection: TL.Tensor((size, 3, worlds), "float32"),
        jobs: TL.int32,
    ):
        with TL.Kernel(jobs, worlds, threads=128) as (bx, w):
            I = TL.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            Q = TL.make_tensor(
                AllQ.access_ptr("rw", offset=w * q3), (q3 // 3, 3), "float32"
            )
            layout = I
            soft_n = I[Field.soft_vertex_count]
            for step in TL.serial(
                TL.ceildiv(TL.min(ContactCounts[w, 1], cap), jobs * 128)
            ):
                for lane in TL.Parallel(128):
                    row = (step * jobs + bx) * 128 + lane
                    if row < TL.min(ContactCounts[w, 1], cap):
                        slot = SlotRows[w, row]
                        relative = TL.alloc_local((3,), "float32")
                        for k in TL.unroll(3):
                            relative[k] = 0
                        for h in TL.unroll(4):
                            vertex = SlotIds[w, h, slot]
                            if vertex >= 0:
                                p = TL.alloc_local((3,), "float32")
                                if analytic:
                                    corner_direction(
                                        ContactData,
                                        BodyPose,
                                        Q,
                                        I,
                                        layout,
                                        PcgDirection,
                                        w,
                                        slot,
                                        h,
                                        vertex,
                                        soft_n,
                                        I[Field.body_count],
                                        p,
                                    )
                                else:
                                    point_direction(
                                        vertex,
                                        I,
                                        layout,
                                        Q,
                                        BodyPose,
                                        PcgDirection,
                                        w,
                                        soft_n,
                                        I[Field.body_count],
                                        p,
                                    )
                                for k in TL.unroll(3):
                                    relative[k] += SlotWeights[w, h, slot] * p[k]
                        for i in TL.unroll(3):
                            ContactResponse[w, i, slot] = relative[i]

    return main
