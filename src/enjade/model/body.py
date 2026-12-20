# ruff: noqa: E741
"""Rigid state and force/inverse assembly shared by BSR and dual-state transitions."""

from __future__ import annotations

import cuda.bindings.driver as cuda
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator

import cutlass
from cutlass import cute
from enjade.aot.declarations import variants
from enjade.common.fields import Field
from enjade.common.math import sym_index
from enjade.common.views import leading_slice, local_arrays
from enjade.model.body_math import (
    corner_position,
    inverse6,
    point_jacobian,
    quaternion_matrix,
    quaternion_log,
    quaternion_multiply,
    rotation_increment,
)
from enjade.common.math import dot
from enjade.contact.geometry import plane_positions
from enjade.contact.response import plane_width, projected_force
from typing import TYPE_CHECKING, Optional


from enjade.model.data import BodyPhase, SurfacePhase

if TYPE_CHECKING:
    pass


@cute.jit
def _project_contact( accum, jacobian, force, stiffness):
    """Accumulate Jᵀf and the packed upper triangle of JᵀKJ."""
    for a in cutlass.range_constexpr(6):
        for i in cutlass.range_constexpr(3):
            accum[a] += jacobian[i, a] * force[i]
        for b in cutlass.range_constexpr(a, 6):
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    accum[6 + sym_index(a, b, 6)] += (
                        jacobian[i, a] * stiffness[i, j] * jacobian[j, b]
                    )

@cute.jit
def _assemble_inertia( body, w, h, f, scalars, integers, trial, params, mass_matrix, inertia):
    AllF = scalars
    layout = leading_slice(integers, 0)
    q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    R, S = local_arrays(2, (3, 3))
    for i in cutlass.range_constexpr(4):
        q[i] = cutlass.Float32(trial[w, body, 3 + i])
    quaternion_matrix(q, R)
    dt = cutlass.Float32(AllF[w, cutlass.Int32(layout[Field.dt])])
    invdt2 = 1 / (dt * dt)
    mass = cutlass.Float32(params[w, body, 0])
    tr = (
        cutlass.Float32(params[w, body, 1])
        + cutlass.Float32(params[w, body, 5])
        + cutlass.Float32(params[w, body, 9])
    )
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            S[i, j] = (
                cutlass.Float32(i == j) * tr * 0.5
                - cutlass.Float32(params[w, body, 1 + 3 * i + j])
            )
    for a in cutlass.range_constexpr(6):
        f[a] = 0.0
        for b in cutlass.range_constexpr(6):
            h[a, b] = cutlass.Float32(a == b and a < 3) * mass * invdt2
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    h[i + 3, j + 3] += (
                        R[i, a]
                        * cutlass.Float32(params[w, body, 1 + 3 * a + b])
                        * R[j, b]
                        * invdt2
                    )
    mass_matrix[body, 0, w] = h[0, 0]
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            mass_matrix[body, 1 + 3 * i + j, w] = h[i + 3, j + 3]
    for i in cutlass.range_constexpr(3):
        f[i] = (
            mass
            * invdt2
            * (cutlass.Float32(inertia[w, body, i]) - cutlass.Float32(trial[w, body, i]))
        )
        j, k = ((i + 1) % 3, (i + 2) % 3)
        for a in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                f[3 + i] += (
                    (R[j, a] - cutlass.Float32(inertia[w, body, 3 + 3 * j + a]))
                    * S[a, b]
                    * R[k, b]
                    - (R[k, a] - cutlass.Float32(inertia[w, body, 3 + 3 * k + a]))
                    * S[a, b]
                    * R[j, b]
                ) * invdt2

@cute.jit
def _publish( body, w, h, f, displacement, mode, diagnostic, inverse, residual):
    soft_n = cute.size(displacement, mode=[0]) - 2 * cute.size(mode, mode=[0])
    inv = cute.make_rmem_tensor(cute.make_ordered_layout((6, 6), order=(1, 0)), cutlass.Float32)
    valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
    inverse6(h, inv, valid)
    if cutlass.Int32(mode[body]) == 0 and valid[0] == 0:
        cute.arch.atomic_add(diagnostic.iterator + w * cute.get(diagnostic.stride, mode=[0]), 1)
    for a in cutlass.range_constexpr(6):
        row, col = (soft_n + 2 * body + a // 3, a % 3)
        for b in cutlass.range_constexpr(6):
            value = inv[a, b] if cutlass.Int32(mode[body]) == 0 and valid[0] != 0 else 0.0
            inverse[body, a, b, w] = value
        residual[row, col, w] = f[a] if cutlass.Int32(mode[body]) == 0 else 0.0
        displacement[row, col, w] = 0.0


@cute.jit
def _chunk_contact(body, w, pos, accum, analytic: cutlass.Constexpr, body_dofs: cutlass.Constexpr, ids: cute.Tensor, weights: cute.Tensor, contact_data: cute.Tensor, inputs: cute.Tensor, sources: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, trial: cute.Tensor, points: cute.Tensor, scalars: cute.Tensor, plane_tangent: cute.Tensor, prior: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_compliance: cute.Tensor, plane_tangent_compliance: cute.Tensor, chunks: cute.Tensor, ends: cute.Tensor, partial: cute.Tensor):
    from enjade.assembly.bsr.affine import contact_diagonal

    sources = leading_slice(sources, w)
    I = leading_slice(integers, w)
    Q = leading_slice(positions, w)
    layout = leading_slice(integers, 0)
    BodyPose = trial
    entry = cutlass.Int32(sources[pos])
    slot, corner = (entry // 4, entry % 4)
    first = cutlass.Int32(4)
    weight = cutlass.Float32(0)
    lever = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for i in cutlass.range_constexpr(3):
        lever[i] = 0.0
    for h in cutlass.range_constexpr(4):
        v = cutlass.Int32(ids[w, h, slot])
        if v >= 0:
            if cutlass.Int32(I[cutlass.Int32(layout[Field.vertex_body]) + v]) == body:
                first = min(first, h)
                weight += cutlass.Float32(weights[w, h, slot])
                if cutlass.const_expr(body_dofs == 12):
                    soft = cute.size(Q, mode=[0]) - cute.size(points, mode=[0])
                    for i in cutlass.range_constexpr(3):
                        material = cutlass.Float32(points[v - soft, i, w])
                        if cutlass.const_expr(analytic):
                            if cutlass.Float32(contact_data[w, 16 + h, slot]) > 0:
                                material = cutlass.Float32(contact_data[w, 20 + 3 * h + i, slot])
                        lever[i] += cutlass.Float32(weights[w, h, slot]) * material
                elif cutlass.const_expr(analytic):
                    point = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    corner_position(contact_data, BodyPose, Q, w, slot, h, v, point)
                    for i in cutlass.range_constexpr(3):
                        lever[i] += cutlass.Float32(weights[w, h, slot]) * (
                            point[i] - BodyPose[w, body, i]
                        )
                else:
                    for i in cutlass.range_constexpr(3):
                        lever[i] += cutlass.Float32(weights[w, h, slot]) * (
                            Q[v, i] - BodyPose[w, body, i]
                        )
    if corner == first:
        K = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                K[i, j] = inputs[w, slot, 11 + sym_index(i, j, 3)]
        force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            force[i] = inputs[w, slot, 8 + i]
        if cutlass.const_expr(body_dofs == 6):
            J = cute.make_rmem_tensor(cute.make_ordered_layout((3, 6), order=(1, 0)), cutlass.Float32)
            point_jacobian(lever, J)
            for i in cutlass.range_constexpr(3):
                J[i, i] = weight
            _project_contact(accum, J, force, K)
        else:
            contact_diagonal(accum, weight, lever, force, K)



@cute.jit
def _chunk_plane(vertex, body, w, accum, analytic: cutlass.Constexpr, body_dofs: cutlass.Constexpr, integers: cute.Tensor, positions: cute.Tensor, trial: cute.Tensor, points: cute.Tensor, scalars: cute.Tensor, plane_tangent: cute.Tensor, prior: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_compliance: cute.Tensor, plane_tangent_compliance: cute.Tensor):
    from enjade.assembly.bsr.affine import contact_diagonal

    F = leading_slice(scalars, w)
    Q = leading_slice(positions, w)
    I = leading_slice(integers, w)
    layout = leading_slice(integers, 0)
    publish_tangent = leading_slice(plane_tangent, w)
    BodyPose = trial
    Prior = prior
    soft_n = cutlass.Int32(I[Field.soft_vertex_count])
    planes = cute.size(plane_table, mode=[1])
    outer_count = cutlass.Int32(1)
    if cutlass.const_expr(analytic):
        outer_count = planes
    for index in cutlass.range(outer_count):
        if not analytic or plane_active[index, vertex, w] != 0:
            cf = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            ch = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
            point, previous, lever = local_arrays(3)
            if cutlass.const_expr(analytic):
                plane_positions(
                    I,
                    F,
                    Q,
                    BodyPose,
                    Prior,
                    plane_state,
                    w,
                    index,
                    vertex,
                    point,
                    previous,
                    affine=body_dofs == 12,
                )
            for i in cutlass.range_constexpr(3):
                cf[i] = 0.0
                if cutlass.const_expr(analytic):
                    lever[i] = point[i] - BodyPose[w, body, i]
                else:
                    lever[i] = Q[vertex, i] - BodyPose[w, body, i]
                for j in cutlass.range_constexpr(3):
                    ch[i, j] = 0.0
            area = cutlass.Float32(1.0)
            if cutlass.Int32(layout[Field.contact_area_enabled]) != 0:
                area = F[cutlass.Int32(layout[Field.contact_area]) + vertex]
            inner_count = cutlass.Int32(1)
            if cutlass.const_expr(not analytic):
                inner_count = planes
            for slot in cutlass.range(inner_count):
                plane = slot
                if cutlass.const_expr(analytic):
                    plane = index
                if plane_active[plane, vertex, w] != 0:
                    normal, x, slip, lam = local_arrays(4)
                    for k in cutlass.range_constexpr(3):
                        normal[k] = cutlass.Float32(plane_table[w, plane, k])
                        if cutlass.const_expr(analytic):
                            x[k] = point[k]
                            slip[k] = x[k] - previous[k]
                        else:
                            x[k] = Q[vertex, k]
                            slip[k] = x[k] - F[cutlass.Int32(layout[Field.old_q]) + 3 * vertex + k]
                        lam[k] = cutlass.Float32(plane_state[plane, vertex, k, w])
                    depth = (cutlass.Float32(plane_table[w, plane, 3]) + cutlass.Float32(scalars[w, cutlass.Int32(integers[w, Field.collision_thickness]) + vertex])) - dot(normal, x)

                    mu = cutlass.Float32(plane_table[w, plane, 8])
                    eta = cutlass.Float32(plane_table[w, plane, 9])
                    fc = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                    hessian = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
                    for j in cutlass.range_constexpr(2):
                        st[j] = area * plane_tangent_compliance[plane, vertex, j, w]
                    _, ns = projected_force(
                        normal,
                        slip,
                        lam,
                        depth,
                        mu,
                        fc,
                        cutlass.Int32(integers[w, Field.contact_normal_form]),
                        area * plane_compliance[plane, vertex, w],
                        st, hessian, plane_width(integers, w, vertex),
                    )
                    active = dot(fc, normal) > 0
                    for a in cutlass.range_constexpr(3):
                        if active and ns < 0:
                            fc[a] += -eta * ns * normal[a]
                        cf[a] += area * fc[a]
                        for b in cutlass.range_constexpr(3):
                            damping = cutlass.Float32(0.0)
                            if active and ns < 0:
                                damping = eta * normal[a] * normal[b]
                            ch[a, b] += area * (hessian[a, b] + damping)
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(i, 3):
                    channel = sym_index(i, j, 3)
                    if cutlass.const_expr(analytic):
                        channel += 6 * index
                    publish_tangent[vertex - soft_n, channel] = ch[i, j]
            if cutlass.const_expr(body_dofs == 6):
                J = cute.make_rmem_tensor(cute.make_ordered_layout((3, 6), order=(1, 0)), cutlass.Float32)
                point_jacobian(lever, J)
                _project_contact(accum, J, cf, ch)
            else:
                for i in cutlass.range_constexpr(3):
                    lever[i] = points[vertex - soft_n, i, w]
                    if (
                        analytic
                        and cutlass.Float32(plane_state[index, vertex, 7, w]) > 0
                    ):
                        lever[i] = cutlass.Float32(plane_state[index, vertex, 4 + i, w])
                contact_diagonal(accum, 1.0, lever, cf, ch)



@cute.kernel
def _body_chunks(analytic: cutlass.Constexpr, body_dofs: cutlass.Constexpr, ids: cute.Tensor, weights: cute.Tensor, contact_data: cute.Tensor, inputs: cute.Tensor, sources: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, trial: cute.Tensor, points: cute.Tensor, scalars: cute.Tensor, plane_tangent: cute.Tensor, prior: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_compliance: cute.Tensor, plane_tangent_compliance: cute.Tensor, chunks: cute.Tensor, ends: cute.Tensor, partial: cute.Tensor):
    threads = 32
    channels = body_dofs * (body_dofs + 3) // 2
    layout = leading_slice(integers, 0)
    chunk, w = cute.arch.block_idx()[0:2]
    I = leading_slice(integers, w)
    smem = SmemAllocator()
    reduced_channels = 72 if body_dofs == 12 else channels
    reduced = smem.allocate_tensor(cutlass.Float32, cute.make_layout((reduced_channels,)))
    lane = cute.arch.thread_idx()[0]
    body, start, end = (
        cutlass.Int32(chunks[chunk, 0]),
        cutlass.Int32(chunks[chunk, 1]),
        cutlass.Int32(chunks[chunk, 2]),
    )
    vertex = start
    accum = cute.make_rmem_tensor(cute.make_layout((72 if body_dofs == 12 else channels,)), cutlass.Float32)
    for i in cutlass.range_constexpr(accum.shape[0]):
        accum[i] = 0.0
    has_mesh = cutlass.Boolean(False)
    if vertex < end:
        lo = cutlass.Int32(I[cutlass.Int32(layout[Field.contact_offsets]) + vertex])
        hi = cutlass.Int32(ends[w, vertex])
        has_mesh = hi > lo
        for idx in cutlass.range(cute.ceil_div(hi - lo, threads)):
            pos = lo + idx * threads + lane
            if pos < hi:
                _chunk_contact(body, w, pos, accum, analytic, body_dofs, ids, weights, contact_data, inputs, sources, integers, positions, trial, points, scalars, plane_tangent, prior, plane_table, plane_active, plane_state, plane_depth, plane_compliance, plane_tangent_compliance, chunks, ends, partial)
        if cute.size(plane_table, mode=[1]) > 0 and lane == 0:
            _chunk_plane(vertex, body, w, accum, analytic, body_dofs, integers, positions, trial, points, scalars, plane_tangent, prior, plane_table, plane_active, plane_state, plane_depth, plane_compliance, plane_tangent_compliance)
    if has_mesh:
        for i in cutlass.range_constexpr(reduced_channels):
            value = cutlass.Float32(accum[i])
            for level in cutlass.range_constexpr(5):
                value += cute.arch.shuffle_sync_bfly(value, 16 >> level)
            if lane == 0:
                reduced[i] = value
    elif lane == 0:
        # Plane terms are evaluated by lane zero alone.
        for i in cutlass.range_constexpr(reduced_channels):
            reduced[i] = accum[i]
    cute.arch.sync_warp()
    if body_dofs == 12:
        for i in cutlass.range(cute.arch.thread_idx()[0], 12, cute.arch.block_dim()[0]):
            partial[w, chunk, i] = reduced[i]
        for _index in cutlass.range(cute.arch.thread_idx()[0], 144, cute.arch.block_dim()[0]):
            a, b = _index // 12, _index % 12
            if a <= b:
                partial[w, chunk, 12 + sym_index(a, b, 12)] = (
                    reduced[
                        12
                        + 6 * sym_index(a // 3, b // 3, 4)
                        + sym_index(a % 3, b % 3, 3)
                    ]
                )
    else:
        # Six-DOF and MPM coefficient readers share geometry indexing.
        slot = vertex - cutlass.Int32(I[Field.soft_vertex_count])
        for i in cutlass.range(cute.arch.thread_idx()[0], channels, cute.arch.block_dim()[0]):
            partial[w, slot, i] = reduced[i]


@variants((False, 6), (True, 6), (False, 12), (True, 12))
@cute.jit
def body_chunks(
    analytic: cutlass.Constexpr,
    body_dofs: cutlass.Constexpr,
    ids: cute.Tensor,
    weights: cute.Tensor,
    contact_data: cute.Tensor,
    inputs: cute.Tensor,
    sources: cute.Tensor,
    integers: cute.Tensor,
    positions: cute.Tensor,
    trial: cute.Tensor,
    points: cute.Tensor,
    scalars: cute.Tensor,
    plane_tangent: cute.Tensor,
    prior: cute.Tensor,
    plane_table: cute.Tensor,
    plane_active: cute.Tensor,
    plane_state: cute.Tensor,
    plane_depth: cute.Tensor,
    plane_compliance: cute.Tensor,
    plane_tangent_compliance: cute.Tensor,
    chunks: cute.Tensor,
    ends: cute.Tensor,
    partial: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(chunks, mode=[0]) > 0 and cute.size(trial, mode=[0]) > 0:
        _body_chunks(analytic, body_dofs, ids, weights, contact_data, inputs, sources, integers, positions, trial, points, scalars, plane_tangent, prior, plane_table, plane_active, plane_state, plane_depth, plane_compliance, plane_tangent_compliance, chunks, ends, partial).launch(grid=[cute.size(chunks, mode=[0]), cute.size(trial, mode=[0]), 1], block=[32, 1, 1], min_blocks_per_mp=16, stream=stream)

@cute.jit
def _advance_rotation(pose: cute.Tensor, theta, w, body):
    q, inc, out = local_arrays(3, (4,))
    for i in cutlass.range_constexpr(4):
        q[i] = pose[w, body, 3 + i]
    rotation_increment(theta, inc)
    quaternion_multiply(inc, q, out)
    norm = cutlass.Float32(0)
    for i in cutlass.range_constexpr(4):
        norm += out[i] * out[i]
    for i in cutlass.range_constexpr(4):
        pose[w, body, 3 + i] = out[i] * cute.math.rsqrt(norm)



@cute.jit
def _update_point(mode: cutlass.Constexpr, body, w, committed: cute.Tensor, prior: cute.Tensor, anchor: cute.Tensor, trial: cute.Tensor, target: cute.Tensor, inertia: cute.Tensor, velocity: cute.Tensor, force: cute.Tensor, params: cute.Tensor, rdot: cute.Tensor, mode_tensor: cute.Tensor, factor: cute.Tensor, motion: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, status: cute.Tensor, gravity: cute.Tensor, displacement: cute.Tensor, diagnostic: cute.Tensor):
    soft_n = integers[0, Field.soft_vertex_count]
    dt = cutlass.Float32(scalars[w, cutlass.Int32(integers[0, Field.dt])])
    q, qr, inc, out = local_arrays(4, (4,))
    theta = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    R = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    valid = (
        status[w, 2] == 0
        and diagnostic[w, 0] == 0
        and diagnostic[w, 1] == 0
        and diagnostic[w, 2] == 0
    )
    if mode == BodyPhase.BEGIN:
        for i in cutlass.range_constexpr(7):
            prior[w, body, i] = cutlass.Float32(committed[w, body, i])
            anchor[w, body, i] = cutlass.Float32(committed[w, body, i])
            trial[w, body, i] = cutlass.Float32(committed[w, body, i])
        for i in cutlass.range_constexpr(4):
            q[i] = cutlass.Float32(committed[w, body, 3 + i])
        quaternion_matrix(q, R)
        for i in cutlass.range_constexpr(3):
            inertia[w, body, i] = (
                cutlass.Float32(committed[w, body, i])
                + dt * cutlass.Float32(velocity[w, body, i])
                + dt
                * dt
                * (
                    cutlass.Float32(gravity[w, i])
                    + cutlass.Float32(force[w, body, i]) / cutlass.Float32(params[w, body, 0])
                )
            )
            for a in cutlass.range_constexpr(3):
                inertia[w, body, 3 + 3 * i + a] = (
                    R[i, a] + dt * cutlass.Float32(rdot[w, body, i, a])
                )
        if cutlass.Int32(mode_tensor[body]) == 1:
            for i in cutlass.range_constexpr(7):
                trial[w, body, i] = target[w, body, i]
    elif mode == BodyPhase.TRIAL:
        if valid and cutlass.Int32(mode_tensor[body]) == 0:
            for i in cutlass.range_constexpr(3):
                trial[w, body, i] = cutlass.Float32(trial[w, body, i]) + cutlass.Float32(displacement[soft_n + 2 * body, i, w])
                theta[i] = displacement[soft_n + 2 * body + 1, i, w]
            _advance_rotation(trial if mode == BodyPhase.TRIAL else anchor, theta, w, body)
    elif mode == BodyPhase.MOTION:
        factor[w, body] = 1.0
        for i in cutlass.range_constexpr(4):
            q[i] = cutlass.Float32(trial[w, body, 3 + i])
            qr[i] = cutlass.Float32(anchor[w, body, 3 + i]) * (1.0 if i == 0 else -1.0)
        quaternion_multiply(q, qr, out)
        quaternion_log(out, theta)
        for i in cutlass.range_constexpr(3):
            motion[w, body, i] = (
                cutlass.Float32(trial[w, body, i]) - cutlass.Float32(anchor[w, body, i])
            )
            motion[w, body, 3 + i] = theta[i]
    elif mode == BodyPhase.ANCHOR:
        if status[w, 2] == 0:
            for i in cutlass.range_constexpr(3):
                anchor[w, body, i] = cutlass.Float32(anchor[w, body, i]) + (
                    cutlass.Float32(factor[w, body]) * cutlass.Float32(motion[w, body, i])
                )
                theta[i] = (
                    cutlass.Float32(factor[w, body]) * cutlass.Float32(motion[w, body, 3 + i])
                )
            _advance_rotation(trial if mode == BodyPhase.TRIAL else anchor, theta, w, body)
    elif mode == BodyPhase.COMMIT:
        if status[w, 2] == 0:
            for i in cutlass.range_constexpr(4):
                q[i] = cutlass.Float32(anchor[w, body, 3 + i])
                qr[i] = cutlass.Float32(prior[w, body, 3 + i])
            quaternion_matrix(q, R)
            Rn = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
            quaternion_matrix(qr, Rn)
            for i in cutlass.range_constexpr(3):
                velocity[w, body, i] = (
                    cutlass.Float32(anchor[w, body, i]) - cutlass.Float32(prior[w, body, i])
                ) / dt
                for j in cutlass.range_constexpr(3):
                    rdot[w, body, i, j] = (R[i, j] - Rn[i, j]) / dt
            for i in cutlass.range_constexpr(7):
                committed[w, body, i] = cutlass.Float32(anchor[w, body, i])



@cute.kernel
def _body_state(mode: cutlass.Constexpr, committed: cute.Tensor, prior: cute.Tensor, anchor: cute.Tensor, trial: cute.Tensor, target: cute.Tensor, inertia: cute.Tensor, velocity: cute.Tensor, force: cute.Tensor, params: cute.Tensor, rdot: cute.Tensor, mode_tensor: cute.Tensor, factor: cute.Tensor, motion: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, status: cute.Tensor, gravity: cute.Tensor, displacement: cute.Tensor, diagnostic: cute.Tensor):
    block = cute.arch.block_idx()[0]
    worlds = cute.size(trial, mode=[0])
    bodies = cute.size(trial, mode=[1])
    for lane in cutlass.range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
        task = block * 32 + lane
        body, world = task // worlds, task % worlds
        if body < bodies:
            _update_point(mode, body, world, committed, prior, anchor, trial, target, inertia, velocity, force, params, rdot, mode_tensor, factor, motion, integers, scalars, status, gravity, displacement, diagnostic)

@variants((0,), (1,), (2,), (3,), (4,))
@cute.jit
def body_state(
    mode: cutlass.Constexpr,
    committed: cute.Tensor,
    prior: cute.Tensor,
    anchor: cute.Tensor,
    trial: cute.Tensor,
    target: cute.Tensor,
    inertia: cute.Tensor,
    velocity: cute.Tensor,
    force: cute.Tensor,
    params: cute.Tensor,
    rdot: cute.Tensor,
    mode_tensor: cute.Tensor,
    factor: cute.Tensor,
    motion: cute.Tensor,
    integers: cute.Tensor,
    scalars: cute.Tensor,
    status: cute.Tensor,
    gravity: cute.Tensor,
    displacement: cute.Tensor,
    diagnostic: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(trial, mode=[0]) > 0 and cute.size(trial, mode=[1]) > 0:
        _body_state(mode, committed, prior, anchor, trial, target, inertia, velocity, force, params, rdot, mode_tensor, factor, motion, integers, scalars, status, gravity, displacement, diagnostic).launch(grid=[cute.ceil_div(cute.size(trial, mode=[0]) * cute.size(trial, mode=[1]), 32), 1, 1], block=[32, 1, 1], stream=stream)

@cute.jit
def _surface_point(phase: cutlass.Constexpr, body_dofs: cutlass.Constexpr, p, w, points_tensor: cute.Tensor, pose: cute.Tensor, motion_tensor: cute.Tensor, curve_tensor: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, displacement: cute.Tensor, aligned: cute.Tensor, scalars: cute.Tensor, output: cute.Tensor):
    layout = leading_slice(integers, 0)
    soft_n = cute.size(positions, mode=[1]) - cute.size(points_tensor, mode=[0])
    curve = phase == SurfacePhase.CURVE
    v = soft_n + p
    b = integers[w, cutlass.Int32(layout[Field.vertex_body]) + v]
    if body_dofs == 12:
        square = cutlass.Float32(0.0)
        for i in cutlass.range_constexpr(3):
            value = cutlass.Float32(cutlass.Float32(motion_tensor[w, b, i]) if curve else pose[w, b, i],
            )
            for j in cutlass.range_constexpr(3):
                value = cute.math.fma(
                    cutlass.Float32(motion_tensor[w, b, 3 + 3 * j + i])
                    if curve
                    else pose[w, b, 3 + 3 * j + i],
                    cutlass.Float32(points_tensor[p, j, w]),
                    value,
                )
            if curve:
                curve_tensor[w, v, i] = value
                square += value * value
            else:
                displacement[w, v, i] = 0.0
                output[w, v, i] = value
                positions[w, v, i] = value
                aligned[v, w, i] = value
                scalars[w, layout[Field.reference] + 3 * v + i] = value
        if curve:
            curve_tensor[w, v, 3] = 0.0
            curve_tensor[w, v, 4] = cute.math.sqrt(square)
    else:
        q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        R = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        rho = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for i in cutlass.range_constexpr(4):
            q[i] = pose[w, b, 3 + i]
        quaternion_matrix(q, R)
        for i in cutlass.range_constexpr(3):
            rho[i] = 0.0
            for j in cutlass.range_constexpr(3):
                rho[i] += R[i, j] * cutlass.Float32(points_tensor[p, j, w])
        if curve:
            angle2 = cutlass.Float32(0)
            perp2 = cutlass.Float32(0)
            trans2 = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                tang = (
                    cutlass.Float32(motion_tensor[w, b, 3 + j]) * rho[k]
                    - cutlass.Float32(motion_tensor[w, b, 3 + k]) * rho[j]
                )
                perp2 += tang * tang
                angle2 += (
                    cutlass.Float32(motion_tensor[w, b, 3 + i]) * cutlass.Float32(motion_tensor[w, b, 3 + i])
                )
                trans2 += cutlass.Float32(motion_tensor[w, b, i]) * cutlass.Float32(motion_tensor[w, b, i])
                curve_tensor[w, v, i] = cutlass.Float32(motion_tensor[w, b, i]) + tang
            angle = cute.math.sqrt(angle2)
            curve_tensor[w, v, 3] = angle * cute.math.sqrt(perp2)
            curve_tensor[w, v, 4] = cute.math.sqrt(trans2) + (2 * cute.math.sqrt(perp2) / max(angle, 1e-20) * cute.math.sin(angle * 0.5) if angle2 > 1e-20 else 0.0)
        else:
            for i in cutlass.range_constexpr(3):
                value = pose[w, b, i] + rho[i]
                displacement[w, v, i] = 0.0
                output[w, v, i] = value
                positions[w, v, i] = value
                aligned[v, w, i] = value
                scalars[w, layout[Field.reference] + 3 * v + i] = value


@cute.kernel
def _body_points(phase: cutlass.Constexpr, body_dofs: cutlass.Constexpr, points_tensor: cute.Tensor, pose: cute.Tensor, motion_tensor: cute.Tensor, curve_tensor: cute.Tensor, integers: cute.Tensor, positions: cute.Tensor, displacement: cute.Tensor, aligned: cute.Tensor, scalars: cute.Tensor, output: cute.Tensor):
    block = cute.arch.block_idx()[0]
    worlds = cute.size(points_tensor, mode=[2])
    lane = cute.arch.thread_idx()[0]
    task = block * 128 + lane
    point, world = task // worlds, task % worlds
    if point < cute.size(points_tensor, mode=[0]):
        _surface_point(phase, body_dofs, point, world, points_tensor, pose, motion_tensor, curve_tensor, integers, positions, displacement, aligned, scalars, output)

@variants((0, 6), (1, 6), (2, 6), (0, 12), (1, 12), (2, 12))
@cute.jit
def body_points(
    phase: cutlass.Constexpr,
    body_dofs: cutlass.Constexpr,
    points_tensor: cute.Tensor,
    pose: cute.Tensor,
    motion_tensor: cute.Tensor,
    curve_tensor: cute.Tensor,
    integers: cute.Tensor,
    positions: cute.Tensor,
    displacement: cute.Tensor,
    aligned: cute.Tensor,
    scalars: cute.Tensor,
    output: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(points_tensor, mode=[0]) > 0 and cute.size(points_tensor, mode=[2]) > 0:
        _body_points(phase, body_dofs, points_tensor, pose, motion_tensor, curve_tensor, integers, positions, displacement, aligned, scalars, output).launch(grid=[cute.ceil_div(cute.size(points_tensor, mode=[0]) * cute.size(points_tensor, mode=[2]), 128), 1, 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _body_bulk(has_joints: cutlass.Constexpr, mode: cute.Tensor, scalars: cute.Tensor, integers: cute.Tensor, trial: cute.Tensor, params: cute.Tensor, mass_matrix: cute.Tensor, inertia: cute.Tensor, joint_offsets: Optional[cute.Tensor], joint_partial: Optional[cute.Tensor], joint_entries: Optional[cute.Tensor], diagnostic: cute.Tensor, bulk_diagonal: cute.Tensor, displacement: cute.Tensor):
    if cutlass.const_expr(has_joints):
        assert joint_offsets is not None
        assert joint_partial is not None
        assert joint_entries is not None
    block, w = cute.arch.block_idx()[0:2]
    body = block * 32 + cute.arch.thread_idx()[0]
    if body < cute.size(mode, mode=[0]):
        h = cute.make_rmem_tensor(cute.make_ordered_layout((6, 6), order=(1, 0)), cutlass.Float32)
        f = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
        _assemble_inertia(body, w, h, f, scalars, integers, trial, params, mass_matrix, inertia)
        for a in cutlass.range_constexpr(6):
            value = cutlass.Float32(0.0)
            if cutlass.Int32(mode[body]) == 0:
                value = h[a, a]
                if cutlass.const_expr(has_joints):
                    assert joint_offsets is not None
                    assert joint_partial is not None
                    assert joint_entries is not None
                    for at in cutlass.range(cutlass.Int32(joint_offsets[body]), cutlass.Int32(joint_offsets[body + 1]), 1):
                        value += cutlass.Float32(joint_partial[w, cutlass.Int32(joint_entries[at]), 6 + sym_index(a, a, 6)])
                if value <= 0 or not cute.math.isfinite(value):
                    cute.arch.atomic_or(diagnostic.iterator + w * cute.get(diagnostic.stride, mode=[0]), cutlass.Int32(1))
            bulk_diagonal[w, 3 * (cute.size(displacement, mode=[0]) - 2 * cute.size(mode, mode=[0])) + 6 * body + a] = value


@variants((False,), (True,))
@cute.jit
def body_bulk(
    has_joints: cutlass.Constexpr,
    mode: cute.Tensor,
    scalars: cute.Tensor,
    integers: cute.Tensor,
    trial: cute.Tensor,
    params: cute.Tensor,
    mass_matrix: cute.Tensor,
    inertia: cute.Tensor,
    joint_offsets: Optional[cute.Tensor],
    joint_partial: Optional[cute.Tensor],
    joint_entries: Optional[cute.Tensor],
    diagnostic: cute.Tensor,
    bulk_diagonal: cute.Tensor,
    displacement: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(mode, mode=[0]) > 0 and cute.size(trial, mode=[0]) > 0:
        _body_bulk(has_joints, mode, scalars, integers, trial, params, mass_matrix, inertia, joint_offsets, joint_partial, joint_entries, diagnostic, bulk_diagonal, displacement).launch(grid=[cute.ceil_div(cute.size(mode, mode=[0]), 32), cute.size(trial, mode=[0]), 1], block=[32, 1, 1], stream=stream)

@cute.kernel
def _body_reduce(has_joints: cutlass.Constexpr, scalars: cute.Tensor, integers: cute.Tensor, trial: cute.Tensor, params: cute.Tensor, mass_matrix: cute.Tensor, inertia: cute.Tensor, ranges: cute.Tensor, partial: cute.Tensor, joint_offsets: Optional[cute.Tensor], joint_partial: Optional[cute.Tensor], joint_entries: Optional[cute.Tensor], displacement: cute.Tensor, mode: cute.Tensor, diagnostic: cute.Tensor, inverse: cute.Tensor, residual: cute.Tensor):
    if cutlass.const_expr(has_joints):
        assert joint_offsets is not None
        assert joint_partial is not None
        assert joint_entries is not None
    channels = 42
    body, w = cute.arch.block_idx()[0:2]
    shared = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout((channels,)))
    lane = cute.arch.thread_idx()[0]
    h = cute.make_rmem_tensor(cute.make_ordered_layout((6, 6), order=(1, 0)), cutlass.Float32)
    f = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
    if lane == 0:
        _assemble_inertia(body, w, h, f, scalars, integers, trial, params, mass_matrix, inertia)
        for a in cutlass.range_constexpr(6):
            shared[a] = f[a]
            for b in cutlass.range_constexpr(6):
                shared[6 + 6 * a + b] = h[a, b]
    cute.arch.sync_threads()
    if lane < channels:
        channel = lane if lane < 6 else 6 + sym_index((lane - 6) // 6, (lane - 6) % 6, 6)
        value = cutlass.Float32(shared[lane])
        for idx in cutlass.range(
            cutlass.Int32(ranges[body + 1]) - cutlass.Int32(ranges[body])
        ):
            value += partial[
                w, cutlass.Int32(ranges[body]) + idx, channel
            ]
        if cutlass.const_expr(has_joints):
            assert joint_offsets is not None
            assert joint_partial is not None
            assert joint_entries is not None
            for idx in cutlass.range(
                cutlass.Int32(joint_offsets[body + 1])
                - cutlass.Int32(joint_offsets[body])
            ):
                value += joint_partial[
                    w,
                    joint_entries[
                        cutlass.Int32(joint_offsets[body]) + idx
                    ],
                    channel,
                ]
        shared[lane] = value
    cute.arch.sync_threads()
    if lane == 0:
        for a in cutlass.range_constexpr(6):
            f[a] = shared[a]
            for b in cutlass.range_constexpr(6):
                h[a, b] = shared[6 + 6 * a + b]
        _publish(body, w, h, f, displacement, mode, diagnostic, inverse, residual)


@variants((False,), (True,))
@cute.jit
def body_reduce(
    has_joints: cutlass.Constexpr,
    scalars: cute.Tensor,
    integers: cute.Tensor,
    trial: cute.Tensor,
    params: cute.Tensor,
    mass_matrix: cute.Tensor,
    inertia: cute.Tensor,
    ranges: cute.Tensor,
    partial: cute.Tensor,
    joint_offsets: Optional[cute.Tensor],
    joint_partial: Optional[cute.Tensor],
    joint_entries: Optional[cute.Tensor],
    displacement: cute.Tensor,
    mode: cute.Tensor,
    diagnostic: cute.Tensor,
    inverse: cute.Tensor,
    residual: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(mode, mode=[0]) > 0 and cute.size(trial, mode=[0]) > 0:
        _body_reduce(has_joints, scalars, integers, trial, params, mass_matrix, inertia, ranges, partial, joint_offsets, joint_partial, joint_entries, displacement, mode, diagnostic, inverse, residual).launch(grid=[cute.size(mode, mode=[0]), cute.size(trial, mode=[0]), 1], block=[64, 1, 1], stream=stream)

@cute.kernel
def _initialize_6d(Pose: cute.Tensor, Angular: cute.Tensor, rdot: cute.Tensor,
                   ranges: cute.Tensor, chunks: cute.Tensor, integers: cute.Tensor):
    body, world = cute.arch.block_idx()[0:2]
    for lane in cutlass.range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
        if lane == 0:
            q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            r = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
            for k in cutlass.range_constexpr(4):
                q[k] = Pose[world, body, k + 3]
            quaternion_matrix(q, r)
            for index in cutlass.range_constexpr(9):
                i, j = index // 3, index % 3
                k, h = (i + 1) % 3, (i + 2) % 3
                rdot[world, body, i, j] = cutlass.Float32(
                    -cutlass.Float32(Angular[world, body, h]) * r[k, j]
                    + cutlass.Float32(Angular[world, body, k]) * r[h, j]
                )
        for index in cutlass.range(cutlass.Int32(ranges[body]) + lane, cutlass.Int32(ranges[body + 1]), 32):
            chunks[index, 0] = body
            soft_n = cutlass.Int32(integers[0, Field.soft_vertex_count])
            chunks[index, 1] = soft_n + index
            chunks[index, 2] = soft_n + index + 1


@variants(())
@cute.jit
def initialize_6d(
    pose: cute.Tensor,
    angular: cute.Tensor,
    rdot: cute.Tensor,
    ranges: cute.Tensor,
    chunks: cute.Tensor,
    integers: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(pose, mode=[0]) > 0 and cute.size(pose, mode=[1]) > 0:
        _initialize_6d(pose, angular, rdot, ranges, chunks, integers).launch(
            grid=[cute.size(pose, mode=[1]), cute.size(pose, mode=[0]), 1], block=[32, 1, 1], stream=stream,
        )


def aot_exports():
    for function in (body_chunks, body_bulk, body_reduce, body_points, initialize_6d, body_state):
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "model_body_" + function.__name__ + ("_" + suffix if suffix else "")


def aot_arguments(function, choices):
    import inspect
    from typing import get_args

    integer_tensors = {"ids", "sources", "integers", "plane_active", "chunks", "ends",
                       "mode", "mode_tensor", "joint_offsets", "joint_entries", "ranges", "diagnostic", "status"}
    ranks = {
        "body_chunks": {'ids': 3, 'weights': 3, 'contact_data': 3, 'inputs': 3, 'sources': 2, 'integers': 2, 'positions': 3, 'trial': 3, 'points': 3, 'scalars': 2, 'plane_tangent': 3, 'prior': 3, 'plane_table': 3, 'plane_active': 3, 'plane_state': 4, 'plane_depth': 3, 'plane_compliance': 3, 'plane_tangent_compliance': 4, 'chunks': 2, 'ends': 2, 'partial': 3},
        "body_state": {'committed': 3, 'prior': 3, 'anchor': 3, 'trial': 3, 'target': 3, 'inertia': 3, 'velocity': 3, 'force': 3, 'params': 3, 'rdot': 4, 'mode_tensor': 1, 'factor': 2, 'motion': 3, 'integers': 2, 'scalars': 2, 'status': 2, 'gravity': 2, 'displacement': 3, 'diagnostic': 2},
        "body_points": {'points_tensor': 3, 'pose': 3, 'motion_tensor': 3, 'curve_tensor': 3, 'integers': 2, 'positions': 3, 'displacement': 3, 'aligned': 3, 'scalars': 2, 'output': 3},
        "body_bulk": {'joint_offsets': 1, 'joint_partial': 3, 'joint_entries': 1, 'mode': 1, 'scalars': 2, 'integers': 2, 'trial': 3, 'params': 3, 'mass_matrix': 3, 'inertia': 3, 'diagnostic': 2, 'bulk_diagonal': 2, 'displacement': 3},
        "body_reduce": {'joint_offsets': 1, 'joint_partial': 3, 'joint_entries': 1, 'scalars': 2, 'integers': 2, 'trial': 3, 'params': 3, 'mass_matrix': 3, 'inertia': 3, 'ranges': 1, 'partial': 3, 'displacement': 3, 'mode': 1, 'diagnostic': 2, 'inverse': 4, 'residual': 3},
        "initialize_6d": {'pose': 3, 'angular': 3, 'rdot': 4, 'ranges': 1, 'chunks': 2, 'integers': 2},
    }
    signature = inspect.signature(function, eval_str=True)
    values = list(choices)
    for name, parameter in list(signature.parameters.items())[len(choices):]:
        annotation = parameter.annotation
        members = get_args(annotation)
        if type(None) in members:
            if not choices[0]:
                values.append(None)
                continue
            annotation, = (member for member in members if member is not type(None))
        if annotation is cute.Tensor:
            rank = ranks[function.__name__][name]
            dtype = cutlass.Int32 if name in integer_tensors else cutlass.Float32
            values.append(cute.runtime.make_fake_tensor(
                dtype, tuple(cute.sym_int32() for _ in range(rank)),
                tuple(cute.sym_int64() if i < rank - 1 else 1 for i in range(rank)),
            ))
        elif annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            raise TypeError(f"Unsupported body AOT argument: {function.__name__}.{name}")
    return tuple(values)
