# ruff: noqa: E741
"Soft trial search with shared contact coefficients and PCGAlgo residual reuse."
from __future__ import annotations


from enjade.model.body_math import quaternion_matrix

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import kernel_exports, variants
from enjade.common.fields import Field
from enjade.solver._schedule.policy import TRIAL_CONTACT_TILES
from enjade.common.math import dot, sym_index
from enjade.common.views import local_arrays, view
from enjade.contact.response import plane_width, plane_predictor, mesh_soft_contact_width, projected_force, project_recovered_force
from enjade.contact.geometry import transform_point
from enjade.model.affine import joint_work_correction, orthogonality_correction


import cuda.bindings.driver as cuda
from cutlass.cute.runtime import make_fake_stream


@cute.jit
def accepts_work(work, slope, amount, error=0.0):
    """Armijo test with an optional quadrature error bound."""
    return (
        slope < 0
        and cute.math.isfinite(slope)
        and cute.math.isfinite(work)
        and error >= 0
        and cute.math.isfinite(work.dtype(error))
        and work + error <= 1e-4 * amount * slope
        and error <= 0.01 * max(-work, work.dtype(1e-14))
    )


@cute.jit
def prepare_contact(
    x,
    d,
    prior,
    normal,
    state,
    friction,
    damping,
    depth_bias,
    initial,
    hessian,
    episode,
    output,
    form,
    compliance,
    tangent_compliance,
):
    c = output
    linear = cutlass.Float32(0)
    quadratic = cutlass.Float32(0)
    # Depth, normal motion, soft width, slip, damping and friction, then work and response data.
    c[1], c[2], c[3] = 0.0, 0.0, 0.0
    c[0] = depth_bias
    c[4], c[5] = damping, friction
    for k in cutlass.range_constexpr(3):
        c[0] -= normal[k] * x[k]
        c[1] += normal[k] * d[k]
        c[3] += normal[k] * (x[k] - prior[k])
        linear += cutlass.Float32(initial[k]) * d[k]
        for j in cutlass.range_constexpr(3):
            quadratic += cutlass.Float32(d[k]) * hessian[k, j] * d[j]
    output[9], output[10] = cutlass.Float32(form), compliance
    for k in cutlass.range_constexpr(3):
        output[11+k], output[14+k] = normal[k], state[k]
        output[17+k], output[20+k] = x[k]-prior[k], d[k]
    for j in cutlass.range_constexpr(2):
        output[23+j] = tangent_compliance[j]
    output[6], output[7], output[8] = linear, quadratic, episode
    # An unloaded, separating row has zero projected force over the whole
    # segment. Preserve the two subtracted terms even in that case.
    if c[0] <= 0 and c[0] <= c[1] and dot(state, normal) <= 0:
        output[10] = 0.0
    return output[10] > 0 or linear != 0 or quadratic != 0


@cute.jit
def complementarity_work(arg_quadrature: cute.Tensor, c, amount, result):
    # Keep the current force-work merit; only its selected normal law changes.
    # Split at zero geometric gap and zero normal slip before existing Gauss 4/8.
    cuts = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    cuts[0], cuts[3] = 0.0, amount
    cuts[1], cuts[2] = amount, amount
    if abs(c[1]) > 1e-30:
        cuts[1] = max(cutlass.Float32(0), min(amount, c[0] / c[1]))
        cuts[2] = max(cutlass.Float32(0), min(amount, -c[3] / c[1]))
    lo, hi = min(cuts[1], cuts[2]), max(cuts[1], cuts[2])
    cuts[1], cuts[2] = lo, hi
    coarse = cutlass.Float32(0)
    fine = cutlass.Float32(0)
    for interval in range(3):
        width = cuts[interval + 1] - cuts[interval]
        if width > 0 and c[10] > 0:
            for sample in range(12):
                t = cuts[interval] + width * arg_quadrature[sample, 0]
                depth = c[0] - c[1] * t
                slip = c[3] + c[1] * t
                normal_vector = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                physical_history = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                sample_slip = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                sample_force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    normal_vector[k],physical_history[k] = c[11+k],c[14+k]
                    sample_slip[k] = c[17+k]+t*c[20+k]
                st[0],st[1] = c[23],c[24]
                projected_force(normal_vector,sample_slip,physical_history,depth,c[5],sample_force,c[9],c[10],st,soft_width=c[2])
                frozen = max(dot(normal_vector, physical_history), 0.0) if c[9] < 0 else cutlass.Float32(-1.0)
                physical_normal = project_recovered_force(normal_vector, c[5], sample_force, frozen)
                value = 0.0
                for k in cutlass.range_constexpr(3):
                    value -= sample_force[k]*c[20+k]
                if physical_normal > 0 and slip < 0:
                    value += c[4]*slip*c[1]
                weighted = width * arg_quadrature[sample, 1] * value
                if sample < 4:
                    coarse += weighted
                else:
                    fine += weighted
    result[0] = c[8] * fine + amount * c[6] - 0.5 * amount * amount * c[7]
    result[1] = c[8] * abs(fine - coarse)


@cute.jit
def score_chunk(arg_quadrature: cute.Tensor, payload, needed, parameters, count, accumulator):
    tid = cute.arch.thread_idx()[0]
    if tid == 0:
        count[0] = count.element_type(0)
    cute.arch.sync_threads()
    mask = cute.arch.vote_ballot_sync(needed)
    base = cutlass.Int32(0)
    if tid % 32 == 0:
        base = cute.arch.atomic_add(count.iterator + (0) * cute.get(count.stride, mode=[0]), cute.arch.popc(mask))
    base = cute.arch.shuffle_sync(base, 0)
    rank = cute.arch.popc(mask & ((cutlass.Uint32(1) << (tid % 32)) - cutlass.Uint32(1)))
    if needed:
        for k in cutlass.range_constexpr(25):
            parameters[k, base + rank] = payload[k]
    cute.arch.sync_threads()
    for chunk in range(cute.ceil_div(count[0], 8)):
        row = 8 * chunk + tid // 16
        if row < count[0] and tid % 16 < 9:
            coefficients = cute.make_rmem_tensor(cute.make_layout((25,)), cutlass.Float32)
            for k in cutlass.range_constexpr(25):
                coefficients[k] = parameters[k, row]
            amount = cutlass.Float32(1) / cutlass.Float32(1 << (tid % 16))
            integral = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            complementarity_work(arg_quadrature, coefficients, amount, integral)
            accumulator[0] += accumulator.dtype(integral[0])
            accumulator[1] += accumulator.dtype(integral[1])
    cute.arch.sync_threads()


@cute.jit
def endpoint_work(c, alpha):
    """Contact work correction divided by the positive step length."""
    slope = c[6] - 0.5 * alpha * c[7]
    if c[10] > 0:
        normal, history, slip, force = local_arrays(4)
        compliance = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
        compliance[0], compliance[1] = c[23], c[24]
        for k in cutlass.range_constexpr(3):
            normal[k], history[k] = c[11+k], c[14+k]
            slip[k] = c[17+k] + alpha * c[20+k]
        projected_force(normal, slip, history, c[0] - alpha*c[1], c[5], force,
                        c[9], c[10], compliance, None, c[2])
        frozen = max(dot(normal, history), 0.0) if c[9] < 0 else cutlass.Float32(-1.0)
        normal_load = project_recovered_force(normal, c[5], force, frozen)
        value = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            value -= force[k] * c[20+k]
        normal_slip = c[3] + alpha*c[1]
        if normal_load > 0 and normal_slip < 0:
            value += c[4] * normal_slip * c[1]
        slope += c[8] * value
    return slope


@cute.jit
def add_contact_work(payload, values, group, split: cutlass.Constexpr):
    # A group owns consecutive powers of two. The row order and each
    # candidate's arithmetic within a row are independent of the grouping.
    count = 3 if split else 9
    for choice in cutlass.range_constexpr(count):
        alpha = cutlass.Float32(1.0 / (1 << choice))
        if cutlass.const_expr(split):
            alpha *= cutlass.Float32(1) / cutlass.Float32(1 << (3 * group))
        values[choice] += values.element_type(endpoint_work(payload, alpha))


@cute.jit
def load_material_point(arg_assembly_displacement: cute.Tensor, arg_body_points: cute.Tensor, arg_body_trial: cute.Tensor, vertex, result):
    assert arg_body_points is not None
    nodes = cute.size(arg_assembly_displacement, mode=[0])
    for k in cutlass.range_constexpr(3):
        result[k] = arg_body_points[vertex - (nodes - 4 * cute.size(arg_body_trial, mode=[1])), k, 0]


@cute.jit
def point_direction(body_dofs: cutlass.Constexpr, arg_assembly_displacement: cute.Tensor, arg_body_direction: cute.Tensor | None, arg_body_trial: cute.Tensor, arg_direction: cute.Tensor, owner, vertex, point, result, material):
    direction, displacement = arg_direction, arg_assembly_displacement
    for k in cutlass.range_constexpr(3):
        result[k] = result.element_type(0)
        if owner < 0:
            result[k] = direction[vertex, k]
        elif cutlass.const_expr(body_dofs == 12):
            assert arg_body_direction is not None
            result[k] = arg_body_direction[0, owner, k]
            for j in cutlass.range_constexpr(3):
                result[k] += arg_body_direction[0, owner, 3 + 3 * j + k] * material[j]
        else:
            a, b = (k + 1) % 3, (k + 2) % 3
            node = cute.size(displacement, mode=[0]) - 2 * cute.size(arg_body_trial, mode=[1]) + 2 * owner
            result[k] = (
                displacement[node, k, 0]
                + displacement[node + 1, a, 0]
                * (point[b] - arg_body_trial[0, owner, b])
                - displacement[node + 1, b, 0]
                * (point[a] - arg_body_trial[0, owner, a])
            )


@cute.jit
def reduce_terms(values, work, block, offset, count: cutlass.Constexpr):
    tid = cute.arch.thread_idx()[0]
    shared = SmemAllocator().allocate_tensor(
        values.element_type, cute.make_ordered_layout((count, 4), order=(1, 0))
    )
    for choice in cutlass.range_constexpr(count):
        value = values[choice]
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
        if tid % 32 == 0:
            shared[choice, tid // 32] = value
    cute.arch.sync_threads()
    if tid < count:
        work[block, offset + tid] = (
            shared[tid, 0] + shared[tid, 1] + shared[tid, 2] + shared[tid, 3]
        )


# One logical contact tile initially covers 16 rows. The block grouping
# is part of the floating-point reduction order, independent of occupancy.
@cute.jit
def _contact_tiles(status, adaptive):
    tiles = cutlass.Int32(TRIAL_CONTACT_TILES)
    if adaptive != 0:
        rows = status[0, 1]
        tiles = cutlass.Int32(1)
        for level in cutlass.range_constexpr(7):
            if rows > (16 << level):
                tiles = cutlass.Int32(2 << level)
    return tiles


@cute.jit
def _term_block(mixed: cutlass.Constexpr, body_dofs: cutlass.Constexpr, has_joints: cutlass.Constexpr, pure_rigid: cutlass.Constexpr, integral: cutlass.Constexpr, split: cutlass.Constexpr, arg_assembly_displacement: cute.Tensor | None, arg_assembly_residual: cute.Tensor, arg_assembly_rhs: cute.Tensor, arg_body_direction: cute.Tensor | None, arg_body_parameters: cute.Tensor | None, arg_body_plane_tangent: cute.Tensor | None, arg_body_points: cute.Tensor | None, arg_body_prior: cute.Tensor | None, arg_body_trial: cute.Tensor | None, arg_contact_area_weight: cute.Tensor, arg_contact_compliance: cute.Tensor, arg_contact_tangent_compliance: cute.Tensor, arg_direction: cute.Tensor, arg_history_data: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_joint_data_control: cute.Tensor | None, arg_joint_data_frames: cute.Tensor | None, arg_joint_data_ids: cute.Tensor | None, arg_joint_data_params: cute.Tensor | None, arg_joint_data_response: cute.Tensor | None, arg_plane_active: cute.Tensor, arg_plane_compliance: cute.Tensor, arg_plane_depth: cute.Tensor, arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor, arg_plane_tangent_compliance: cute.Tensor, arg_quadrature: cute.Tensor | None, arg_work: cute.Tensor, dt: cutlass.Float32, block: cutlass.Int32, contact_blocks: cutlass.Int32):
    if cutlass.const_expr(mixed):
        assert arg_assembly_displacement is not None
        assert arg_body_trial is not None
        assert arg_body_prior is not None
        assert arg_body_plane_tangent is not None
    if cutlass.const_expr(body_dofs == 12):
        assert arg_body_direction is not None
        assert arg_body_parameters is not None
        assert arg_body_points is not None
    if cutlass.const_expr(has_joints):
        assert arg_joint_data_control is not None
        assert arg_joint_data_frames is not None
        assert arg_joint_data_ids is not None
        assert arg_joint_data_params is not None
        assert arg_joint_data_response is not None
    assert arg_plane_compliance is not None
    assert arg_plane_tangent_compliance is not None
    affine = cutlass.const_expr(body_dofs == 12)
    dtype = cutlass.Float32 if affine or pure_rigid else cutlass.Float64
    scalar = cutlass.Float32 if affine or pure_rigid else cutlass.Float64
    n = cute.size(arg_integration_trial, mode=[1])
    cap = cute.size(arg_history_rows, mode=[1])
    planes = cute.size(arg_plane_state, mode=[0])
    pf = cute.size(arg_plane_state, mode=[2])
    fields = cute.size(arg_history_data, mode=[1])
    nodes = cute.size(arg_assembly_displacement, mode=[0]) if mixed else n
    bodies = cute.size(arg_body_trial, mode=[1]) if mixed else 0
    joints = cute.size(arg_joint_data_ids, mode=[0]) if has_joints else 0
    vector_blocks = (
        (max(nodes, bodies + joints) + 127) // 128
        if affine
        else (nodes + 127) // 128
    )
    plane_blocks = (planes * n + 31) // 32
    Q = view(arg_integration_trial, (n, 3))
    D = arg_direction
    Rhs = arg_assembly_rhs
    Residual = view(arg_assembly_residual, (3 * nodes,))
    PlaneValues = view(arg_plane_state, (planes, n, pf))
    Active = view(arg_plane_active, (planes, n))
    Table = view(arg_plane_table, (planes, 22))
    Rows = view(arg_history_rows, (cap,))
    Data = view(arg_history_data, (fields, cap))
    State = view(arg_history_state, (cap, 8))
    Inputs = view(arg_inputs, (cap, 20))
    Count = view(arg_integration_status, (3,))
    Prior = view(arg_integration_scalars, (n, 3), offset=cutlass.Int32(arg_integration_integers[0, Field.old_q]))
    # Vector blocks supply all nine trials and the initial slope.
    # Only contact blocks split the trials, sharing one logical work row.
    group_id = cutlass.Int32(0)
    if cutlass.const_expr(split):
        if block >= vector_blocks:
            group_id = (block - vector_blocks) % 3
            block = vector_blocks + (block - vector_blocks) // 3
    tid = cute.arch.thread_idx()[0]
    values = cute.make_rmem_tensor(cute.make_layout((10,)), dtype)
    for k in cutlass.range_constexpr(10):
        values[k] = values.element_type(0)
    payload = cute.make_rmem_tensor(cute.make_layout((25,)), cutlass.Float32)
    if cutlass.const_expr(integral):
        parameters = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((25, 128), order=(1, 0)))
        count = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
        scratch = SmemAllocator().allocate_tensor(dtype, cute.make_ordered_layout((128,), order=(0,)))
        accumulator = cute.make_rmem_tensor(cute.make_layout((2,)), dtype)
        accumulator[0], accumulator[1] = accumulator.element_type(0), accumulator.element_type(0)
    needed = cutlass.Boolean(False)
    if block < vector_blocks:
        vertex = block * 128 + tid
        if vertex < nodes:
            linear = dtype(0)
            quadratic = dtype(0)
            for k in cutlass.range_constexpr(3):
                row = 3 * vertex + k
                direction = view(arg_assembly_displacement, (nodes, 3))[vertex, k] if mixed else (D)[vertex, k]
                linear -= scalar(Rhs[row]) * direction
                quadratic += (
                    0.5 * scalar(direction) * (scalar(Rhs[row]) - Residual[row])
                )
            for choice in cutlass.range_constexpr(9):
                amount = scalar(1.0 / (1 << choice))
                if cutlass.const_expr(integral):
                    values[choice] = amount * linear + amount * amount * quadratic
                else:
                    values[choice] = linear + amount * quadratic
            values[9] = linear
        if cutlass.const_expr(affine):
            task = vertex
            if task < bodies:
                polynomial = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                pose, direction = local_arrays(2, (12,))
                for a in cutlass.range_constexpr(12):
                    pose[a] = view(arg_body_trial, (cute.size(arg_body_trial, mode=[1]), cute.size(arg_body_trial, mode=[2])))[task, a]
                    direction[a] = view(arg_body_direction, (bodies, 12))[task, a]
                orthogonality_correction(
                    pose,
                    direction,
                    view(arg_body_parameters, (bodies, 11))[task, 10],
                    polynomial,
                )
                for choice in cutlass.range_constexpr(9):
                    alpha = cutlass.Float32(1.0 / (1 << choice))
                    if cutlass.const_expr(integral):
                        values[choice] += (
                            alpha
                            * alpha
                            * (
                                polynomial[0]
                                + alpha * (polynomial[1] + alpha * polynomial[2])
                            )
                        )
                    else:
                        values[choice] += (
                            alpha * (polynomial[0] + alpha * (polynomial[1] + alpha * polynomial[2]))
                        )
            if cutlass.const_expr(has_joints):
                assert arg_joint_data_ids is not None
                if task >= bodies and task < bodies + joints:
                    joint = task - bodies
                    states, directions = local_arrays(2, (2, 12))
                    frames = cute.make_rmem_tensor(cute.make_layout((2, 7)), cutlass.Float32)
                    for side in cutlass.range_constexpr(2):
                        owner = cutlass.Int32(arg_joint_data_ids[joint, side])
                        for a in cutlass.range_constexpr(12):
                            states[side, a] = (view(arg_body_trial, (cute.size(arg_body_trial, mode=[1]), cute.size(arg_body_trial, mode=[2])))[max(owner, 0), a] if owner >= 0 else cutlass.Float32(a >= 3 and (a - 3) // 3 == a % 3))
                            directions[side, a] = (view(arg_body_direction, (bodies, 12))[max(owner, 0), a] if owner >= 0 else 0.0)
                        for a in cutlass.range_constexpr(7):
                            frames[side, a] = view(arg_joint_data_frames, (joints, 2, 7))[joint, side, a]
                    correction = cute.make_rmem_tensor(cute.make_layout((9,)), cutlass.Float32)
                    response = cute.make_rmem_tensor(cute.make_layout((13,)), cutlass.Float32)
                    for r in cutlass.range_constexpr(13):
                        response[r] = view(arg_joint_data_response, (joints, 13))[joint, r]
                    joint_work_correction(
                        states,
                        directions,
                        frames,
                        arg_joint_data_ids[joint, 2],
                        view(arg_joint_data_params, (joints, 3))[joint, 1],
                        view(arg_joint_data_control, (joints, 5))[joint, 3] + view(arg_joint_data_control, (joints, 5))[joint, 4] / dt,
                        response,
                        correction,
                    )
                    for choice in cutlass.range_constexpr(9):
                        if cutlass.const_expr(integral):
                            values[choice] += correction[choice]
                        else:
                            values[choice] += correction[choice] * (1 << choice)
    else:
        x, d, prior, normal, state, initial = local_arrays(6)
        hessian = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
        if block < vector_blocks + plane_blocks:
            at = (block - vector_blocks) * 32 + tid
            if tid < 32 and at < planes * n:
                p, v = at // n, at % n
                if (Active)[p, v] != 0:
                    depth = cutlass.Float32(((Table)[p, 3] + arg_integration_scalars[0, cutlass.Int32(arg_integration_integers[0, Field.collision_thickness]) + v]))
                    for k in cutlass.range_constexpr(3):
                        x[k], d[k], prior[k] = (
                            (Q)[v, k],
                            (D)[v, k],
                            (Prior)[v, k],
                        )
                        normal[k], state[k] = (
                            (Table)[p, k],
                            (PlaneValues)[p, v, k],
                        )
                    if cutlass.const_expr(mixed):
                        body = view(arg_integration_integers, (cute.size(arg_integration_integers, mode=[1]),), dtype=cutlass.Int32)[view(arg_integration_integers, (cute.size(arg_integration_integers, mode=[1]),), dtype=cutlass.Int32)[Field.vertex_body] + v]
                        local = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                        if cutlass.const_expr(affine):
                            if body >= 0:
                                load_material_point(arg_assembly_displacement, arg_body_points, arg_body_trial, v, local)
                        if body >= 0 and pf == 8:
                            for k in cutlass.range_constexpr(3):
                                local[k] = (PlaneValues)[p, v, 4 + k]
                            transform_point(arg_body_trial, 0, body, local, x)
                            assert arg_body_prior is not None
                            transform_point(
                                arg_body_prior, 0, body, local, prior
                            )
                        point_direction(body_dofs, arg_assembly_displacement, arg_body_direction, arg_body_trial, arg_direction,
                            body,
                            v,
                            x,
                            d,
                            local if affine else None,
                        )
                    slip = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        depth -= normal[k] * x[k]
                        slip[k] = x[k] - prior[k]
                    area = cutlass.Float32(1.0)
                    if cutlass.Int32(arg_integration_integers[0,Field.contact_area_enabled]) != 0:
                        area = arg_integration_scalars[0,cutlass.Int32(arg_integration_integers[0,Field.contact_area])+v]
                    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                    for j in cutlass.range_constexpr(2):
                        st[j] = area*cutlass.Float32(arg_plane_tangent_compliance[p,v,j,0])
                    fn, slipn = projected_force(
                        normal,
                        slip,
                        state,
                        depth,
                        (Table)[p, 8],
                        initial,
                        cutlass.Int32(arg_integration_integers[0, Field.contact_normal_form]),
                        area*cutlass.Float32(arg_plane_compliance[p, v, 0]),
                        st, hessian, plane_width(arg_integration_integers, 0, v), plane_predictor(arg_plane_state, p, v, 0),
                    )
                    for k in cutlass.range_constexpr(3):
                        initial[k] -= normal[k] * ((Table)[p, 9] * slipn if fn > 0 and slipn < 0 else cutlass.Float32(0))
                        for j in cutlass.range_constexpr(3):
                            hessian[k,j] = area*(hessian[k,j]+((Table)[p,9]*normal[k]*normal[j] if fn>0 and slipn<0 else cutlass.Float32(0)))
                        initial[k] *= area
                    if cutlass.const_expr(mixed):
                        body = cutlass.Int32(arg_integration_integers[0, cutlass.Int32(arg_integration_integers[0, Field.vertex_body]) + v])
                        if body >= 0:
                            soft = nodes - (body_dofs // 3) * bodies
                            for k in cutlass.range_constexpr(3):
                                for j in cutlass.range_constexpr(3):
                                    if pf == 8:
                                        hessian[k, j] = view(arg_body_plane_tangent, (cute.size(arg_body_plane_tangent, mode=[1]), cute.size(arg_body_plane_tangent, mode=[2])))[
                                            v - soft, 6 * p + sym_index(k, j, 3)
                                        ]
                    needed = prepare_contact(
                        x,
                        d,
                        prior,
                        normal,
                        state,
                        (Table)[p, 8],
                        (Table)[p, 9],
                        ((Table)[p, 3] + arg_integration_scalars[0, cutlass.Int32(arg_integration_integers[0, Field.collision_thickness]) + v]),
                        initial,
                        hessian,
                        area,
                        payload,
                        cutlass.Int32(arg_integration_integers[0, Field.contact_normal_form]),
                        area*cutlass.Float32(arg_plane_compliance[p, v, 0]),
                        st,
                    )
                    payload[2] = plane_width(arg_integration_integers, 0, v)
            if cutlass.const_expr(integral):
                score_chunk(arg_quadrature, payload, needed, parameters, count, accumulator)
            else:
                if needed:
                    add_contact_work(payload, values, group_id, split)
        else:
            # Spread short contact lists over more blocks. Grow the tile in
            # groups of 16 so dense lists amortize coefficient preparation.
            groups = cute.ceil_div(Count[1], 16 * contact_blocks)
            batch = 16 * max(1, groups) if groups <= 4 else 128
            for step in range(cute.ceil_div((Count)[1], contact_blocks * batch)):
                at = (
                    step * contact_blocks + block - vector_blocks - plane_blocks
                ) * batch + tid
                needed = False
                if tid < batch and at < (Count)[1]:
                    slot = (Rows)[at]
                    for k in cutlass.range_constexpr(3):
                        x[k], d[k] = x.element_type(0), d.element_type(0)
                        prior[k], normal[k], state[k] = (
                            (Data)[k, slot],
                            (State)[slot, k + 4],
                            (State)[slot, k],
                        )
                        initial[k] = (Inputs)[slot, 8 + k]
                    ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                    weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                    for corner in cutlass.range_constexpr(4):
                        vertex = ((Inputs)[slot, corner]).bitcast(cutlass.Int32)
                        weight = (Inputs)[slot, 4 + corner]
                        ids[corner], weights[corner] = vertex, weight
                        if vertex >= 0 and weight != 0:
                            point, velocity = local_arrays(2)
                            for k in cutlass.range_constexpr(3):
                                point[k] = (Q)[vertex, k]
                                velocity[k] = (D)[vertex, k]
                            if cutlass.const_expr(mixed):
                                body = view(arg_integration_integers, (cute.size(arg_integration_integers, mode=[1]),), dtype=cutlass.Int32)[view(arg_integration_integers, (cute.size(arg_integration_integers, mode=[1]),), dtype=cutlass.Int32)[Field.vertex_body] + vertex]
                                local = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                                if cutlass.const_expr(affine):
                                    if body >= 0:
                                        load_material_point(arg_assembly_displacement, arg_body_points, arg_body_trial, vertex, local)
                                if fields > 16:
                                    shape_body = (
                                        cutlass.Int32((Data)[16 + corner, slot]) - 1
                                    )
                                    if shape_body >= 0:
                                        for k in cutlass.range_constexpr(3):
                                            local[k] = (Data)[
                                                20 + 3 * corner + k, slot
                                            ]
                                        transform_point(
                                            arg_body_trial,
                                            0,
                                            shape_body,
                                            local,
                                            point,
                                        )
                                point_direction(body_dofs, arg_assembly_displacement, arg_body_direction, arg_body_trial, arg_direction,
                                    body,
                                    vertex,
                                    point,
                                    velocity,
                                    local if affine else None,
                                )
                            for k in cutlass.range_constexpr(3):
                                x[k] += weight * point[k]
                                d[k] += weight * velocity[k]
                    for k in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            hessian[k, j] = Inputs[slot, 11 + sym_index(k, j, 3)]
                    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                    area = cutlass.Float32(1.0)
                    if cutlass.Int32(arg_integration_integers[0,Field.contact_area_enabled]) != 0:
                        area = arg_contact_area_weight[0,slot]
                    for j in cutlass.range_constexpr(2):
                        st[j] = arg_contact_tangent_compliance[0,slot,j]
                    needed = prepare_contact(
                        x,
                        d,
                        prior,
                        normal,
                        state,
                        (Data)[12, slot],
                        (Data)[13, slot],
                        (Data)[15, slot],
                        initial,
                        hessian,
                        area*(State)[slot, 7],
                        payload,
                        cutlass.Int32(arg_integration_integers[0, Field.contact_normal_form]),
                        arg_contact_compliance[0, slot],
                        st,
                    )
                    payload[2] = mesh_soft_contact_width(arg_integration_integers, 0, ids, weights)
                if cutlass.const_expr(integral):
                    score_chunk(arg_quadrature, payload, needed, parameters, count, accumulator)
                else:
                    if needed:
                        add_contact_work(payload, values, group_id, split)
    if cutlass.const_expr(integral):
        if block < vector_blocks:
            reduce_terms(values, arg_work, block, 0, 10)
        else:
            scratch[tid] = accumulator[0]
            cute.arch.sync_threads()
            if tid < 10:
                value = dtype(0)
                if tid < 9:
                    for group in cutlass.range_constexpr(8):
                        value += scratch[16 * group + tid]
                arg_work[block, tid] = value
        cute.arch.sync_threads()
        scratch[tid] = accumulator[1]
        cute.arch.sync_threads()
        if tid < 9:
            error = dtype(0)
            for group in cutlass.range_constexpr(8):
                error += scratch[16 * group + tid]
            arg_work[block, 10 + tid] = error
    elif cutlass.const_expr(split):
        if block < vector_blocks:
            reduce_terms(values, arg_work, block, 0, 10)
        else:
            reduce_terms(values, arg_work, block, 3 * group_id, 3)
            if group_id == 0 and tid == 0:
                arg_work[block, 9] = dtype(0)
    else:
        reduce_terms(values, arg_work, block, 0, 10)


@cute.kernel
def _terms(mixed: cutlass.Constexpr, body_dofs: cutlass.Constexpr, has_joints: cutlass.Constexpr, pure_rigid: cutlass.Constexpr, integral: cutlass.Constexpr, split: cutlass.Constexpr, arg_assembly_displacement: cute.Tensor | None, arg_assembly_residual: cute.Tensor, arg_assembly_rhs: cute.Tensor, arg_body_direction: cute.Tensor | None, arg_body_parameters: cute.Tensor | None, arg_body_plane_tangent: cute.Tensor | None, arg_body_points: cute.Tensor | None, arg_body_prior: cute.Tensor | None, arg_body_trial: cute.Tensor | None, arg_contact_area_weight: cute.Tensor, arg_contact_compliance: cute.Tensor, arg_contact_tangent_compliance: cute.Tensor, arg_direction: cute.Tensor, arg_history_data: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_joint_data_control: cute.Tensor | None, arg_joint_data_frames: cute.Tensor | None, arg_joint_data_ids: cute.Tensor | None, arg_joint_data_params: cute.Tensor | None, arg_joint_data_response: cute.Tensor | None, arg_plane_active: cute.Tensor, arg_plane_compliance: cute.Tensor, arg_plane_depth: cute.Tensor, arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor, arg_plane_tangent_compliance: cute.Tensor, arg_quadrature: cute.Tensor | None, arg_work: cute.Tensor, dt: cutlass.Float32, adaptive: cutlass.Int32):
    tiles = _contact_tiles(arg_integration_status, adaptive)
    jobs = cute.size(arg_work, mode=[0]) - TRIAL_CONTACT_TILES + tiles
    if cutlass.const_expr(split):
        vectors = cute.ceil_div(cute.size(arg_integration_trial, mode=[1]), 128)
        jobs = vectors + 3 * (jobs - vectors)
    for job in cutlass.range(cute.arch.block_idx()[0], jobs, cute.arch.grid_dim()[0]):
        _term_block(
            mixed, body_dofs, has_joints, pure_rigid, integral, split, arg_assembly_displacement,
            arg_assembly_residual, arg_assembly_rhs, arg_body_direction, arg_body_parameters,
            arg_body_plane_tangent, arg_body_points, arg_body_prior, arg_body_trial, arg_contact_area_weight,
            arg_contact_compliance, arg_contact_tangent_compliance, arg_direction, arg_history_data,
            arg_history_rows, arg_history_state, arg_inputs, arg_integration_integers, arg_integration_scalars,
            arg_integration_status, arg_integration_trial, arg_joint_data_control, arg_joint_data_frames,
            arg_joint_data_ids, arg_joint_data_params, arg_joint_data_response, arg_plane_active,
            arg_plane_compliance, arg_plane_depth, arg_plane_state, arg_plane_table, arg_plane_tangent_compliance,
            arg_quadrature, arg_work, dt, job, tiles,
        )
        # All warps must finish reading reduction scratch before the next tile.
        cute.arch.sync_threads()


@cute.kernel
def _finish(mixed: cutlass.Constexpr, body_dofs: cutlass.Constexpr, pure_rigid: cutlass.Constexpr, integral: cutlass.Constexpr, arg_assembly_displacement: cute.Tensor | None, arg_direction: cute.Tensor, arg_stats: cute.Tensor, arg_work: cute.Tensor, arg_integration_status: cute.Tensor, solver_soft: cutlass.Int32, adaptive: cutlass.Int32):
    dtype = cutlass.Float32 if body_dofs == 12 or pure_rigid else cutlass.Float64
    scalar = cutlass.Float32 if body_dofs == 12 or pure_rigid else cutlass.Float64
    soft_direction = arg_direction
    if cutlass.const_expr(mixed):
        assert arg_assembly_displacement is not None
        nodes = cute.size(arg_assembly_displacement, mode=[0])
        direction = view(arg_assembly_displacement, (nodes, 3))
    else:
        nodes = cute.size(soft_direction, mode=[0])
        direction = soft_direction
    blocks = cute.size(arg_work, mode=[0]) - TRIAL_CONTACT_TILES + _contact_tiles(arg_integration_status, adaptive)
    tid = cute.arch.thread_idx()[0]
    choice, lane = tid // 32, tid % 32
    totals = SmemAllocator().allocate_tensor(dtype, cute.make_ordered_layout((10,), order=(0,)))
    if cutlass.const_expr(integral):
        errors = SmemAllocator().allocate_tensor(dtype, cute.make_ordered_layout((10,), order=(0,)))
        amount = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((1,), order=(0,)))
        value = dtype(0)
        error = dtype(0)
        for index in range(cute.ceil_div(blocks, 32)):
            block = 32 * index + lane
            if block < blocks:
                value += arg_work[block, choice]
                if choice < 9:
                    error += arg_work[block, 10 + choice]
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
            error += cute.arch.shuffle_sync_down(error, 16 >> level)
        if lane == 0:
            totals[choice], errors[choice] = value, error
        cute.arch.sync_threads()
        if tid == 0:
            best = dtype(0)
            selected_error = dtype(0)
            amount[0] = amount.element_type(0)
            for c in cutlass.range_constexpr(9):
                alpha = scalar(1.0 / (1 << c))
                accepted = accepts_work(totals[c], totals[9], alpha, errors[c])
                if totals[c] < best and accepted:
                    best, amount[0] = totals[c], cutlass.Float32(alpha)
                    selected_error = errors[c]
            (
                arg_stats[0, 0],
                arg_stats[0, 1],
                arg_stats[0, 2],
                arg_stats[0, 3],
                arg_stats[0, 4],
            ) = scalar(amount[0]), totals[9], best, selected_error, scalar(9)
    else:
        amount = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout((1,)))
        value = dtype(0)
        for index in range(cute.ceil_div(blocks, 32)):
            block = 32 * index + lane
            if block < blocks:
                value += arg_work[block, choice]
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
        if lane == 0:
            totals[choice] = value
        cute.arch.sync_threads()
        if tid == 0:
            # All terms are normalized by alpha, including the Armijo bound.
            amount[0] = 0.0
            accepted = dtype(0)
            for k in cutlass.range_constexpr(9):
                if amount[0] == 0 and accepts_work(totals[k], totals[9], dtype(1)):
                    amount[0] = cutlass.Float32(1.0 / (1 << k))
                    accepted = totals[k] * dtype(amount[0])
            arg_stats[0, 0] = scalar(amount[0])
            arg_stats[0, 1] = totals[9]
            arg_stats[0, 2] = accepted
            arg_stats[0, 3] = totals[0]
            arg_stats[0, 4] = scalar(9)
    if tid == 0:
        arg_stats[0, 5] = scalar(arg_stats[0, 5]) + 1
        arg_stats[0, 6] += scalar(amount[0] < 1)
        arg_stats[0, 7] += scalar(amount[0] == 0 and totals[9] != 0)
    cute.arch.sync_threads()
    for chunk in range(cute.ceil_div(nodes, 320)):
        vertex = chunk * 320 + tid
        if vertex < nodes:
            for k in cutlass.range_constexpr(3):
                direction[vertex, k] *= amount[0]
                if cutlass.const_expr(mixed):
                    if vertex < solver_soft:
                        soft_direction[vertex, k] = direction[vertex, k]


@cute.jit
def rotate_increment(
    v, omega, amount, result, velocity, dtype=cutlass.Float64, difference=False
):
    square = dtype(0)
    cross, twice = local_arrays(2, (3,), dtype)
    for k in cutlass.range_constexpr(3):
        square += omega[k] * omega[k]
        cross[k] = (
            omega[(k + 1) % 3] * v[(k + 2) % 3]
            - omega[(k + 2) % 3] * v[(k + 1) % 3]
        )
    for k in cutlass.range_constexpr(3):
        twice[k] = (
            omega[(k + 1) % 3] * cross[(k + 2) % 3]
            - omega[(k + 2) % 3] * cross[(k + 1) % 3]
        )
    angle = cute.math.sqrt(square)
    s = (amount if square < 1e-12 else cute.math.sin(angle * amount) / max(angle, 1e-30))
    c = (0.5 * amount * amount if square < 1e-12 else 2
        * cute.math.sin(0.5 * angle * amount)
        * cute.math.sin(0.5 * angle * amount)
        / max(square, 1e-30))
    for k in cutlass.range_constexpr(3):
        result[k] = (dtype(0) if difference else v[k]) + s * cross[k] + c * twice[k]
        velocity[k] = cute.math.cos(angle * amount) * cross[k] + s * twice[k]


@cute.jit
def sum_terms(terms, tid):
    for level in cutlass.range_constexpr(8):
        if tid < (128 >> level):
            terms[tid, 0] += terms[tid + (128 >> level), 0]
            terms[tid, 1] += terms[tid + (128 >> level), 1]
        cute.arch.sync_threads()


@cute.kernel
def _rigid_linesearch(arg_assembly_displacement: cute.Tensor, arg_assembly_rhs: cute.Tensor, arg_body_inertia: cute.Tensor, arg_body_params: cute.Tensor, arg_body_prior: cute.Tensor, arg_body_trial: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_joint_data_control: cute.Tensor, arg_joint_data_frames: cute.Tensor, arg_joint_data_ids: cute.Tensor, arg_joint_data_params: cute.Tensor, arg_joint_data_response: cute.Tensor, arg_plane_active: cute.Tensor, arg_plane_compliance: cute.Tensor, arg_plane_depth: cute.Tensor, arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor, arg_plane_tangent_compliance: cute.Tensor, arg_quadrature: cute.Tensor, arg_stats: cute.Tensor):
    assert arg_body_prior is not None
    assert arg_plane_compliance is not None
    assert arg_plane_tangent_compliance is not None
    worlds, bodies = cute.size(arg_body_trial, mode=[0]), cute.size(arg_body_trial, mode=[1])
    joints = cute.size(arg_joint_data_ids, mode=[0])
    n = cute.size(arg_plane_state, mode=[1])
    w = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    R0 = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((32, 3, 3), order=(2, 1, 0)))
    R = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((32, 3, 3), order=(2, 1, 0)))
    terms = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((256, 3), order=(1, 0)))
    control = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4,), order=(0,)))
    contact_work = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((64, 3), order=(1, 0)))
    omega, v, out, vel = local_arrays(4)
    value = cutlass.Float32(0)
    error = cutlass.Float32(0)
    amount = cutlass.Float32(0)
    attempts = cutlass.Int32(0)
    q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    rotation = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    if tid < bodies:
        for k in cutlass.range_constexpr(4):
            q[k] = (arg_body_trial)[w, tid, k + 3]
        quaternion_matrix(q, rotation)
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                R0[tid, i, j] = rotation[i, j]
    value = cutlass.Float32(0)
    if tid < bodies:
        for k in cutlass.range_constexpr(6):
            value -= cutlass.Float32(arg_assembly_rhs[
                    (tid * 6 + k) * worlds + w
                ]) * cutlass.Float32(arg_assembly_displacement[
                    2 * tid + k // 3, k % 3, w
                ])
    terms[tid, 0] = value
    terms[tid, 1] = terms.element_type(0)
    cute.arch.sync_threads()
    sum_terms(terms, tid)
    if tid == 0:
        control[0] = control.element_type(1)
        control[1] = control.element_type(0)
        control[2] = terms[0, 0]
    cute.arch.sync_threads()
    while (
        attempts < 16 and cutlass.Float32(control[1]) == 0 and cutlass.Float32(control[2]) < 0
    ):
        amount = cutlass.Float32(control[0])
        # Each body computes its candidate rotation once for all joint lanes.
        if tid < bodies:
            for k in cutlass.range_constexpr(3):
                omega[k] = (
                    cutlass.Float32(arg_assembly_displacement[
                        2 * tid + 1, k, w
                    ])
                )
            for j in cutlass.range_constexpr(3):
                for k in cutlass.range_constexpr(3):
                    v[k] = R0[tid, k, j]
                rotate_increment(
                    v,
                    omega,
                    cutlass.Float32(amount),
                    out,
                    vel,
                    dtype=cutlass.Float32,
                    difference=True,
                )
                for k in cutlass.range_constexpr(3):
                    R[tid, k, j] = out[k]
        cute.arch.sync_threads()
        value = cutlass.Float32(0)
        error = cutlass.Float32(0)
        if tid < bodies:
            # Stable difference, not subtraction of two large energies.
            for k in cutlass.range_constexpr(3):
                delta = cutlass.Float32(amount) * cutlass.Float32(arg_assembly_displacement[
                        2 * tid, k, w
                    ])
                value += (
                    cutlass.Float32((arg_body_params)[w, tid, 0])
                    * delta
                    * (
                        cutlass.Float32((arg_body_trial)[w, tid, k])
                        - cutlass.Float32((arg_body_inertia)[w, tid, k])
                        + 0.5 * delta
                    )
                )
            trace = cutlass.Float32((arg_body_params)[w, tid, 1]
                + cutlass.Float32((arg_body_params)[w, tid, 5])
                + cutlass.Float32((arg_body_params)[w, tid, 9]))
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        shape = (0.5 * trace if j == k else 0.0) - cutlass.Float32((arg_body_params)[
                                w, tid, 1 + 3 * j + k
                            ])
                        value += (
                            R[tid, i, j]
                            * shape
                            * (
                                R0[tid, i, k]
                                - cutlass.Float32((arg_body_inertia)[
                                        w, tid, 3 + 3 * i + k
                                    ])
                                + 0.5 * R[tid, i, k]
                            )
                        )
            value /= (
                cutlass.Float32(arg_integration_scalars[
                    w, cutlass.Int32(arg_integration_integers[w, Field.dt])
                ])
                * cutlass.Float32(arg_integration_scalars[
                    w, cutlass.Int32(arg_integration_integers[w, Field.dt])
                ])
            )
        elif tid < bodies + joints:
            j = tid - bodies
            a, b = (
                cutlass.Int32(arg_joint_data_ids[j, 0]),
                cutlass.Int32(arg_joint_data_ids[j, 1]),
            )
            ell = cutlass.Float32((arg_joint_data_params)[w, j, 0])
            stiffness = cutlass.Float32((arg_joint_data_params)[w, j, 1])
            change = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                change[k] = cutlass.Float32(amount) * (
                    cutlass.Float32(arg_assembly_displacement[
                            2 * b, k, w
                        ])
                    - cutlass.Float32(arg_assembly_displacement[
                            2 * a, k, w
                        ])
                )
                change[k + 3] = change.element_type(0)
            for side in cutlass.range_constexpr(2):
                owner = (a if side == 0 else b)
                sign = (-1.0 if side == 0 else 1.0)
                for k in cutlass.range_constexpr(4):
                    q[k] = cutlass.Float32((arg_joint_data_frames)[
                            w, j, side, 3 + k
                        ])
                quaternion_matrix(q, rotation)
                for i in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        change[i] += (
                            sign
                            * R[owner, i, k]
                            * cutlass.Float32((arg_joint_data_frames)[
                                    w, j, side, k
                                ])
                        )
                        change[i + 3] += (
                            sign * ell * R[owner, i, k] * rotation[k, 2]
                        )
            for k in cutlass.range_constexpr(6):
                index = (k if k < 3 else k + 6)
                value += change[k] * (
                    -cutlass.Float32(arg_joint_data_response[w, j, index])
                    + 0.5 * stiffness * change[k]
                )
            axes = cute.make_rmem_tensor(cute.make_layout((2, 3, 2)), cutlass.Float32)
            axes0 = cute.make_rmem_tensor(cute.make_layout((2, 3, 2)), cutlass.Float32)
            for side in cutlass.range_constexpr(2):
                owner = (a if side == 0 else b)
                for k in cutlass.range_constexpr(4):
                    q[k] = (arg_joint_data_frames)[w, j, side, 3 + k]
                quaternion_matrix(q, rotation)
                for i in cutlass.range_constexpr(3):
                    for axis in cutlass.range_constexpr(2):
                        initial = cutlass.Float32(0)
                        delta = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            initial += R0[owner, i, k] * rotation[k, axis]
                            delta += R[owner, i, k] * rotation[k, axis]
                        axes0[side, i, axis] = initial
                        axes[side, i, axis] = delta
            x0 = cutlass.Float32(0)
            y0 = cutlass.Float32(0)
            x1 = cutlass.Float32(0)
            y1 = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                x0 += axes0[0, i, 0] * axes0[1, i, 0]
                y0 += axes0[0, i, 1] * axes0[1, i, 0]
                x1 += (
                    axes[0, i, 0] * axes0[1, i, 0]
                    + axes0[0, i, 0] * axes[1, i, 0]
                    + axes[0, i, 0] * axes[1, i, 0]
                )
                y1 += (
                    axes[0, i, 1] * axes0[1, i, 0]
                    + axes0[0, i, 1] * axes[1, i, 0]
                    + axes[0, i, 1] * axes[1, i, 0]
                )
            angle_change = cute.math.atan2(
                y1 * x0 - x1 * y0,
                x0 * x0 + y0 * y0 + x1 * x0 + y1 * y0,
            )
            x1 += x0
            y1 += y0
            dt = cutlass.Float32(arg_integration_scalars[
                w, cutlass.Int32(arg_integration_integers[w, Field.dt])
            ])
            drive_stiffness = (
                (arg_joint_data_control)[w, j, 3]
                + (arg_joint_data_control)[w, j, 4] / dt
            )
            value += angle_change * (
                -cutlass.Float32(arg_joint_data_response[w, j, 12])
                + 0.5 * drive_stiffness * angle_change
            )
            if x0 * x0 + y0 * y0 < 1e-10 or x1 * x1 + y1 * y1 < 1e-10:
                value = cutlass.Float32(float("inf"))
        elif tid < bodies + joints + 3 * n:
            vertex = (tid - bodies - joints) % n
            cohort = (tid - bodies - joints) // n
            contact_work[vertex, cohort] = contact_work.element_type(0)
            if (arg_plane_active)[0, vertex, w] != 0:
                owner = cutlass.Int32(arg_integration_integers[
                    w,
                    cutlass.Int32(arg_integration_integers[w, Field.vertex_body])
                    + vertex,
                ])
                normal, local, previous, lever, slip = local_arrays(5)
                contact_omega = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                contact_q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                contact_rotation = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                point, tangent_velocity = local_arrays(2)
                for k in cutlass.range_constexpr(3):
                    normal[k] = cutlass.Float32((arg_plane_table)[w, 0, k])
                    local[k] = cutlass.Float32((arg_plane_state)[
                            0, vertex, 4 + k, w
                        ])
                    contact_omega[k] = cutlass.Float32(arg_assembly_displacement[
                            2 * owner + 1, k, w
                        ])
                for k in cutlass.range_constexpr(4):
                    contact_q[k] = cutlass.Float32((arg_body_prior)[w, owner, 3 + k])
                quaternion_matrix(contact_q, contact_rotation)
                for i in cutlass.range_constexpr(3):
                    lever[i] = lever.element_type(0)
                    previous[i] = cutlass.Float32((arg_body_prior)[w, owner, i])
                    for k in cutlass.range_constexpr(3):
                        lever[i] += R0[owner, i, k] * local[k]
                        previous[i] += contact_rotation[i, k] * local[k]
                mu = cutlass.Float32((arg_plane_table)[w, 0, 8])
                coarse_work = cutlass.Float32(0)
                fine_work = cutlass.Float32(0)
                for offset in range(4):
                    sample = cohort * 4 + offset
                    t = cutlass.Float32(amount * arg_quadrature[sample, 0])
                    rotate_increment(
                        lever,
                        contact_omega,
                        t,
                        point,
                        tangent_velocity,
                        dtype=cutlass.Float32,
                    )
                    depth = cutlass.Float32(cutlass.Float32((arg_plane_table)[w, 0, 3] + cutlass.Float32(arg_integration_scalars[w, cutlass.Int32(arg_integration_integers[w, Field.collision_thickness]) + vertex])))
                    ns = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(3):
                        point[k] += cutlass.Float32((arg_body_trial)[w, owner, k]) + t * cutlass.Float32(arg_assembly_displacement[
                                2 * owner, k, w
                            ])
                        tangent_velocity[k] += cutlass.Float32(arg_assembly_displacement[
                                2 * owner, k, w
                            ])
                        depth -= normal[k] * point[k]
                        slip[k] = point[k] - previous[k]
                        ns += normal[k] * slip[k]
                    form = cutlass.Int32(arg_integration_integers[w, Field.contact_normal_form])
                    history_force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    fb_force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        history_force[k] = cutlass.Float32(arg_plane_state[0,vertex,k,w])
                    for j in cutlass.range_constexpr(2):
                        st[j] = cutlass.Float32(arg_plane_tangent_compliance[0,vertex,j,w])
                    projected_force(normal,slip,history_force,depth,mu,fb_force,form,cutlass.Float32(arg_plane_compliance[0,vertex,w]),st,None,plane_width(arg_integration_integers,w,vertex))
                    frozen = max(dot(normal, history_force), 0.0) if form < 0 else cutlass.Float32(-1.0)
                    recovered = project_recovered_force(normal, mu, fb_force, frozen)
                    work = 0.0
                    for k in cutlass.range_constexpr(3):
                        work -= (fb_force[k]+(-cutlass.Float32(arg_plane_table[w,0,9])*ns*normal[k] if recovered>0 and ns<0 else cutlass.Float32(0)))*tangent_velocity[k]
                    if sample < 4:
                        coarse_work += (
                            amount * arg_quadrature[sample, 1] * work
                        )
                    else:
                        fine_work += amount * arg_quadrature[sample, 1] * work
                contact_work[vertex, cohort] = coarse_work + fine_work
        cute.arch.sync_threads()
        if tid >= bodies + joints and tid < bodies + joints + n:
            vertex = tid - bodies - joints
            value = contact_work[vertex, 1] + contact_work[vertex, 2]
            error = abs(value - contact_work[vertex, 0])
        terms[tid, 0] = value
        terms[tid, 1] = error
        cute.arch.sync_threads()
        sum_terms(terms, tid)
        if tid == 0:
            if accepts_work(terms[0, 0], cutlass.Float32(control[2]), amount, terms[0, 1]):
                control[1] = control.element_type(1)
            else:
                control[0] *= 0.5
        cute.arch.sync_threads()
        attempts += 1
    amount = (cutlass.Float32(control[0]) if cutlass.Float32(control[1]) > 0 else cutlass.Float32(0))
    if tid < bodies:
        for k in cutlass.range_constexpr(6):
            arg_assembly_displacement[
                2 * tid + k // 3, k % 3, w
            ] *= cutlass.Float32(amount)
    if tid == 0:
        arg_stats[w, 0] = amount
        arg_stats[w, 1] = cutlass.Float32(control[2])
        arg_stats[w, 2] = terms[0, 0]
        arg_stats[w, 3] = terms[0, 1]
        arg_stats[w, 4] = cutlass.Float32(attempts)
        arg_stats[w, 5] = cutlass.Float32(arg_stats[w, 5]) + 1
        arg_stats[w, 6] += cutlass.Float32(amount < 1)
        arg_stats[w, 7] += cutlass.Float32(amount == 0 and cutlass.Float32(control[2]) != 0)


@variants(
    *((mixed, dofs, joints, rigid, integral, False)
      for mixed, dofs, joints, rigid in (
          (False, 6, False, False), (True, 6, False, False), (True, 6, False, True),
          (True, 12, False, False), (True, 12, True, False),
      ) for integral in (False, True)),
    (False, 6, False, False, False, True),
)
@cute.jit
def terms(mixed: cutlass.Constexpr, body_dofs: cutlass.Constexpr, has_joints: cutlass.Constexpr, pure_rigid: cutlass.Constexpr, integral: cutlass.Constexpr, split: cutlass.Constexpr, arg_assembly_displacement: cute.Tensor | None, arg_assembly_residual: cute.Tensor, arg_assembly_rhs: cute.Tensor, arg_body_direction: cute.Tensor | None, arg_body_parameters: cute.Tensor | None, arg_body_plane_tangent: cute.Tensor | None, arg_body_points: cute.Tensor | None, arg_body_prior: cute.Tensor | None, arg_body_trial: cute.Tensor | None, arg_contact_area_weight: cute.Tensor, arg_contact_compliance: cute.Tensor, arg_contact_tangent_compliance: cute.Tensor, arg_direction: cute.Tensor, arg_history_data: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_joint_data_control: cute.Tensor | None, arg_joint_data_frames: cute.Tensor | None, arg_joint_data_ids: cute.Tensor | None, arg_joint_data_params: cute.Tensor | None, arg_joint_data_response: cute.Tensor | None, arg_plane_active: cute.Tensor, arg_plane_compliance: cute.Tensor, arg_plane_depth: cute.Tensor, arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor, arg_plane_tangent_compliance: cute.Tensor, arg_quadrature: cute.Tensor | None, arg_work: cute.Tensor, dt: cutlass.Float32, adaptive: cutlass.Int32, workers: cutlass.Int32, stream: cuda.CUstream):
    _terms(
        mixed, body_dofs, has_joints, pure_rigid, integral, split, arg_assembly_displacement,
        arg_assembly_residual, arg_assembly_rhs, arg_body_direction, arg_body_parameters, arg_body_plane_tangent,
        arg_body_points, arg_body_prior, arg_body_trial, arg_contact_area_weight, arg_contact_compliance,
        arg_contact_tangent_compliance, arg_direction, arg_history_data, arg_history_rows, arg_history_state,
        arg_inputs, arg_integration_integers, arg_integration_scalars, arg_integration_status,
        arg_integration_trial, arg_joint_data_control, arg_joint_data_frames, arg_joint_data_ids,
        arg_joint_data_params, arg_joint_data_response, arg_plane_active, arg_plane_compliance, arg_plane_depth,
        arg_plane_state, arg_plane_table, arg_plane_tangent_compliance, arg_quadrature, arg_work, dt, adaptive,
    ).launch(grid=[workers, 1, 1], block=[128, 1, 1], stream=stream)


@variants(*(case + (integral,) for case in [(False,6,False),(True,6,False),(True,6,True),(True,12,False)] for integral in (False, True)))
@cute.jit
def finish(mixed: cutlass.Constexpr, body_dofs: cutlass.Constexpr, pure_rigid: cutlass.Constexpr, integral: cutlass.Constexpr, arg_assembly_displacement: cute.Tensor | None, arg_direction: cute.Tensor, arg_stats: cute.Tensor, arg_work: cute.Tensor, arg_integration_status: cute.Tensor, solver_soft: cutlass.Int32, adaptive: cutlass.Int32, stream: cuda.CUstream):
    _finish(mixed, body_dofs, pure_rigid, integral, arg_assembly_displacement, arg_direction, arg_stats, arg_work, arg_integration_status, solver_soft, adaptive).launch(grid=[1, 1, 1], block=[320, 1, 1], stream=stream)

@variants(*[()])
@cute.jit
def rigid_linesearch(arg_assembly_displacement: cute.Tensor, arg_assembly_rhs: cute.Tensor, arg_body_inertia: cute.Tensor, arg_body_params: cute.Tensor, arg_body_prior: cute.Tensor, arg_body_trial: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_joint_data_control: cute.Tensor, arg_joint_data_frames: cute.Tensor, arg_joint_data_ids: cute.Tensor, arg_joint_data_params: cute.Tensor, arg_joint_data_response: cute.Tensor, arg_plane_active: cute.Tensor, arg_plane_compliance: cute.Tensor, arg_plane_depth: cute.Tensor, arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor, arg_plane_tangent_compliance: cute.Tensor, arg_quadrature: cute.Tensor, arg_stats: cute.Tensor, stream: cuda.CUstream):
    _rigid_linesearch(arg_assembly_displacement, arg_assembly_rhs, arg_body_inertia, arg_body_params, arg_body_prior, arg_body_trial, arg_integration_integers, arg_integration_scalars, arg_joint_data_control, arg_joint_data_frames, arg_joint_data_ids, arg_joint_data_params, arg_joint_data_response, arg_plane_active, arg_plane_compliance, arg_plane_depth, arg_plane_state, arg_plane_table, arg_plane_tangent_compliance, arg_quadrature, arg_stats).launch(grid=[cute.size(arg_body_trial, mode=[0]), 1, 1], block=[256, 1, 1], stream=stream)


def aot_exports():
    return kernel_exports("solver_soft_linesearch", terms, finish, rigid_linesearch)


def aot_arguments(function, choices):
    import inspect

    ranks = {'terms': (3, 3, 1, 3, 3, 3, 3, 3, 3, 2, 2, 3, 2, 3, 2, 3, 3, 2, 2, 2, 3, 3, 4, 2, 3, 3, 3, 3, 3, 4, 3, 4, 2, 2), 'finish': (3, 2, 2, 2, 2), 'rigid_linesearch': (3, 1, 3, 3, 3, 3, 2, 2, 3, 4, 2, 3, 3, 3, 3, 3, 4, 3, 4, 2, 2)}
    integers = {'arg_integration_status', 'arg_integration_integers', 'arg_history_rows', 'arg_plane_active', 'arg_joint_data_ids'}
    values = list(choices)
    names = list(inspect.signature(function).parameters)[len(choices):]
    mixed, dofs, joints, pure = (True, 6, True, True)
    if function is terms:
        mixed, dofs, joints, pure, integral, _ = choices
    elif function is finish:
        mixed, dofs, pure, integral = choices
    for name, rank in zip(names, ranks[function.__name__]):
        absent = (function is not rigid_linesearch and (
            (name.startswith("arg_body_") or name == "arg_assembly_displacement") and not mixed
            or name == "arg_quadrature" and not integral
            or name.startswith("arg_joint_data_") and not joints
            or name in ("arg_body_direction", "arg_body_points", "arg_body_parameters") and dofs != 12
        ))
        if absent:
            values.append(None)
            continue
        dtype = cutlass.Int32 if name in integers else cutlass.Float32
        if name in ("arg_work", "arg_stats") and function is not rigid_linesearch:
            dtype = cutlass.Float32 if dofs == 12 or pure else cutlass.Float64
        values.append(cute.runtime.make_fake_tensor(
            dtype, tuple(cute.sym_int32() for _ in range(rank)),
            (*[cute.sym_int64() for _ in range(rank - 1)], 1),
        ))
    if function is terms:
        values.extend((cutlass.Float32(0), cutlass.Int32(0), cutlass.Int32(1)))
    elif function is finish:
        values.extend((cutlass.Int32(0), cutlass.Int32(0)))
    return (*values, make_fake_stream())
