"""Native joint-tree block kernels and explicit pointer launch ABI."""
from __future__ import annotations

import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator
import cuda.bindings.driver as cuda
from vertex_lab.aot.declarations import variants
from vertex_lab.aot.backend import set_conditional
from vertex_lab.common.fields import Field, ShapeField
from vertex_lab.common.math import dot, nextafter
from vertex_lab.common.views import leading_slice, local_arrays, view
from vertex_lab.contact.geometry import pair_fraction
from vertex_lab.model.body_math import quaternion_matrix, inverse_frame

BLOCK_THREADS = 1024

@cute.jit
def _store_row(Bound: cute.Tensor, Budget: cute.Tensor, Local: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, candidates_I: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, raw, bound, soft_ids, soft_values, w):
    lane = cute.arch.thread_idx()[0] % 32
    push = cutlass.Float32(integration_scalars[w, cutlass.Int32(candidates_I[w, Field.dat_bound_push])])
    bound = max(0.0, cute.math.add(bound, -push, rounding=cute.math.RoundingMode.DOWN))
    own = max(raw, 0) if lane < cute.size(Local, mode=[1]) else 0.0
    joint_closing = cute.arch.warp_reduction_sum(own)
    closing = cutlass.Float32(joint_closing)
    for h in cutlass.range_constexpr(2):
        closing += max(soft_values[h], 0)
    if closing > bound:
        row = cutlass.Int32(0)
        if lane == 0:
            row = cute.arch.atomic_add(Rows.iterator + w * cute.get(Rows.stride, mode=[0]), 1)
        row = cute.arch.shuffle_sync(row, 0)
        if row < cute.size(Local, mode=[2]):
            theta = joint_closing / closing
            coefficient = max(raw, 0) - theta * max(-raw, 0) if lane < cute.size(Local, mode=[1]) else 0.0
            scale = max(cute.arch.warp_reduction_max(abs(coefficient)), 1e-30)
            factor = cutlass.Float32(theta / scale)
            normalized = cutlass.Float32(coefficient / scale)
            budget = cutlass.Float32(factor * bound)
            if lane < cute.size(Local, mode=[1]):
                Raw[w, lane, row] = raw
                Local[w, lane, row] = normalized
            if lane == 0:
                Bound[w, row] = bound
                Scale[w, row, 0] = factor
                Budget[w, row] = budget
                Scale[w, row, 1] = closing
                for h in cutlass.range_constexpr(2):
                    SoftId[w, row, h] = soft_ids[h]
                    Soft[w, row, h] = soft_values[h]
        elif lane == 0:
            cute.arch.atomic_or(integration_status.iterator + w * cute.get(integration_status.stride, mode=[0]) + 2 * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(1))



@cute.jit
def _point_motion(Path: cute.Tensor, w, body, column, local, normal):
    result = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(3):
        displacement = cutlass.Float32(Path[w, body, column, i])
        for j in cutlass.range_constexpr(3):
            displacement += Path[w, body, column, 3 + 3 * j + i] * local[j]
        result += normal[i] * displacement
    return result



@cute.jit
def _initialize_rows(JointNext: cute.Tensor, JointPrevious: cute.Tensor, Work: cute.Tensor, running0: cute.Tensor, running1: cute.Tensor, w, index):
    if index < cute.size(JointPrevious, mode=[1]):
        JointPrevious[w, index] = 0.0
        JointNext[w, index] = 0.0
    if index < 4:
        Work[w, index] = 0
    if index == 0:
        running0[w], running1[w] = 1, 0



@cute.kernel
def _publish(JointPrevious: cute.Tensor, Path: cute.Tensor, integration_status: cute.Tensor, rigid_anchor: cute.Tensor):
    block, w = cute.arch.block_idx()[0:2]
    at = block * 128 + cute.arch.thread_idx()[0]
    body, a = at // 12, at % 12
    if body < cute.size(Path, mode=[1]) and cutlass.Int32(integration_status[w, 2]) == 0:
        value = cutlass.Float32(rigid_anchor[w, body, a])
        for column in cutlass.range(cute.size(Path, mode=[2])):
            value = cute.math.fma(
                cutlass.Float32(Path[w, body, column, a]),
                cutlass.Float32(JointPrevious[w, column]),
                value,
            )
        rigid_anchor[w, body, a] = value



@cute.kernel
def _path(Kinds: cute.Tensor, Path: cute.Tensor, Rows: cute.Tensor, Tree: cute.Tensor, integration_status: cute.Tensor, joint_frames: cute.Tensor, rigid_anchor: cute.Tensor, rigid_trial: cute.Tensor):
    w = cute.arch.block_idx()[0]
    column = cute.arch.thread_idx()[0]
    if column == 0:
        Rows[w] = 0
    column_offset = cute.size(Path, mode=[1]) + 1 - cute.size(Path, mode=[2])
    # Stage node-local geometry in parallel; defer status updates to the
    # original topological position so failures preserve publication order.
    node_count = cute.size(Path, mode=[1])
    # JointBlockStep admits at most 30 bodies. SmemAllocator requires
    # static layouts; each named array has the same fixed node capacity.
    smem = SmemAllocator()
    frames_u = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((30, 2, 3, 3), order=(3, 2, 1, 0)))
    frames_anchor = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((30, 2, 3, 3), order=(3, 2, 1, 0)))
    frames_trial = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((30, 2, 3, 3), order=(3, 2, 1, 0)))
    points = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((30, 2, 3), order=(2, 1, 0)))
    relatives = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((30, 3, 3), order=(2, 1, 0)))
    origins = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((30, 3), order=(1, 0)))
    slides = smem.allocate_tensor(cutlass.Float32, cute.make_layout((30,)))
    invalid_nodes = smem.allocate_tensor(cutlass.Int32, cute.make_layout((30,)))
    for position in cutlass.range(column, node_count, 32):
        body = cutlass.Int32(Tree[position, 2])
        if cute.size(Path, mode=[2]) > 0 and not (position == 0 and column_offset != 1) and integration_status[w, 2] == 0:
            parent, joint = cutlass.Int32(Tree[body, 0]), cutlass.Int32(Tree[body, 1])
            U, F, FT = local_arrays(3, (2, 3, 3))
            point, point_trial = local_arrays(2, (2, 3))
            inverse = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
            valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
            relative = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
            origin = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            for side in cutlass.range_constexpr(2):
                owner = parent if side == 0 else body
                frames = joint_frames
                quaternion = view(
                    frames,
                    (4,),
                    offset=((w * cute.size(frames, mode=[1]) + joint) * 2 + side) * 7
                    + 3,
                )
                quaternion_matrix(quaternion, leading_slice(U, side))
                for i in cutlass.range_constexpr(3):
                    point[side, i], point_trial[side, i] = 0.0, 0.0
                    if owner < 0:
                        point[side, i] = cutlass.Float32(joint_frames[w, joint, side, i])
                        point_trial[side, i] = point[side, i]
                    else:
                        point[side, i] = rigid_anchor[w, owner, i]
                        point_trial[side, i] = rigid_trial[w, owner, i]
                    for j in cutlass.range_constexpr(3):
                        F[side, i, j], FT[side, i, j] = 0.0, 0.0
                        if owner < 0:
                            F[side, i, j], FT[side, i, j] = U[side, i, j], U[side, i, j]
                        else:
                            point[side, i] += (
                                rigid_anchor[w, owner, 3 + 3 * j + i]
                                * cutlass.Float32(joint_frames[w, joint, side, j])
                            )
                            point_trial[side, i] += (
                                rigid_trial[w, owner, 3 + 3 * j + i]
                                * cutlass.Float32(joint_frames[w, joint, side, j])
                            )
                            for k in cutlass.range_constexpr(3):
                                F[side, i, j] += (
                                    rigid_anchor[w, owner, 3 + 3 * k + i]
                                    * U[side, k, j]
                                )
                                FT[side, i, j] += (
                                    rigid_trial[w, owner, 3 + 3 * k + i]
                                    * U[side, k, j]
                                )
            inverse_frame(leading_slice(F, 0), inverse, valid)
            invalid = cutlass.Int32(valid[0] == 0)
            for i in cutlass.range_constexpr(3):
                origin[i] = 0.0
                for k in cutlass.range_constexpr(3):
                    origin[i] += inverse[i, k] * (point[1, k] - point[0, k])
                for j in cutlass.range_constexpr(3):
                    relative[i, j] = cutlass.Float32(i == j)
                    if cutlass.Int32(Kinds[body]) == 1 and j != 2:
                        relative[i, j] = 0.0
                        for k in cutlass.range_constexpr(3):
                            relative[i, j] += inverse[i, k] * F[1, k, j]
            slide = cutlass.Float32(0.0)
            if cutlass.Int32(Kinds[body]) == 2:
                inverse_frame(leading_slice(FT, 0), inverse, valid)
                invalid |= cutlass.Int32(valid[0] == 0)
                for i in cutlass.range_constexpr(3):
                    slide += inverse[2, i] * (
                        point_trial[1, i] - point_trial[0, i]
                    )
                slide -= origin[2]

            for side in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(3):
                    points[position, side, i] = point[side, i]
                    for j in cutlass.range_constexpr(3):
                        frames_u[position, side, i, j] = U[side, i, j]
                        frames_anchor[position, side, i, j] = F[side, i, j]
                        frames_trial[position, side, i, j] = FT[side, i, j]
            for i in cutlass.range_constexpr(3):
                origins[position, i] = origin[i]
                for j in cutlass.range_constexpr(3):
                    relatives[position, i, j] = relative[i, j]
            slides[position] = slide
            invalid_nodes[position] = invalid
    cute.arch.sync_threads()
    for position in cutlass.range(cute.size(Path, mode=[1])):
        body = cutlass.Int32(Tree[position, 2])
        if column < cute.size(Path, mode=[2]) and integration_status[w, 2] == 0:
            if position == 0 and column_offset != 1:
                for a in cutlass.range_constexpr(12):
                    Path[w, body, column, a] = 0.0
                if column_offset == 0:
                    for a in cutlass.range_constexpr(12):
                        if (column == 0 and a < 3) or (column == 1 and a >= 3):
                            Path[w, body, column, a] = (
                                cutlass.Float32(rigid_trial[w, body, a])
                                - cutlass.Float32(rigid_anchor[w, body, a])
                            )
            else:
                parent, joint = cutlass.Int32(Tree[body, 0]), cutlass.Int32(Tree[body, 1])
                own = column == body + 1 - column_offset
                U = leading_slice(frames_u, position)
                F = leading_slice(frames_anchor, position)
                FT = leading_slice(frames_trial, position)
                point = leading_slice(points, position)
                relative = leading_slice(relatives, position)
                origin = leading_slice(origins, position)
                motion = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                parent_path = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
                for a in cutlass.range_constexpr(12):
                    parent_path[a] = 0.0
                    if parent >= 0:
                        parent_path[a] = cutlass.Float32(Path[w, parent, column, a])
                slide = cutlass.Float32(slides[position])
                if cutlass.Int32(invalid_nodes[position]) != 0:
                    cute.arch.atomic_or(integration_status.iterator + w * cute.get(integration_status.stride, mode=[0]) + 2 * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(32))
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        motion[i, j] = 0.0
                        for k in cutlass.range_constexpr(3):
                            delta = cutlass.Float32(0.0)
                            for h in cutlass.range_constexpr(3):
                                delta += (
                                    parent_path[3 + 3 * h + i]
                                    * U[0, h, k]
                                )
                            motion[i, j] += delta * relative[k, j]
                        if own:
                            correction = cutlass.Float32(F[0, i, j] - F[1, i, j]
                            )
                            if cutlass.Int32(Kinds[body]) == 1 and j != 2:
                                correction = FT[1, i, j] - F[1, i, j]
                                for k in cutlass.range_constexpr(3):
                                    correction -= (
                                        FT[0, i, k] - F[0, i, k]
                                    ) * relative[k, j]
                            motion[i, j] += correction
                output_linear = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        value = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            value += motion[i, k] * U[1, j, k]
                        output_linear[i, j] = value
                        Path[w, body, column, 3 + 3 * j + i] = value
                    translation = cutlass.Float32(parent_path[i]
                    )
                    for j in cutlass.range_constexpr(3):
                        translation += (
                            parent_path[3 + 3 * j + i]
                            * cutlass.Float32(joint_frames[w, joint, 0, j])
                        )
                        translation -= (
                            cutlass.Float32(output_linear[i, j])
                            * cutlass.Float32(joint_frames[w, joint, 1, j])
                        )
                    if cutlass.Int32(Kinds[body]) == 2:
                        for j in cutlass.range_constexpr(3):
                            for k in cutlass.range_constexpr(3):
                                translation += (
                                    parent_path[3 + 3 * k + i]
                                    * U[0, k, j]
                                    * origin[j]
                                )
                            if own:
                                translation += F[0, i, j] * (slide if j == 2 else -origin[j])
                    elif own:
                        translation += point[0, i] - point[1, i]
                    Path[w, body, column, i] = translation
        cute.arch.sync_threads()



@cute.kernel
def _rows(Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Local: cute.Tensor, Path: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_Coefficients: cute.Tensor, candidates_Geometry: cute.Tensor, candidates_I: cute.Tensor, integration_displacement: cute.Tensor, integration_positions: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, iteration_Caps: cute.Tensor, plane_table: cute.Tensor, rigid_points: cute.Tensor, running0: cute.Tensor, running1: cute.Tensor, soft0: cute.Tensor, soft1: cute.Tensor):
    assert rigid_points is not None
    block, w = cute.arch.block_idx()[0:2]
    thread = block * 128 + cute.arch.thread_idx()[0]
    warp = block * 4 + cute.arch.thread_idx()[0] // 32
    lane = cute.arch.thread_idx()[0] % 32
    integers = leading_slice(candidates_I, w)
    if cutlass.Int32(integration_status[w, 2]) == 0:
        for tile in cutlass.range(cute.ceil_div(cute.size(soft0, mode=[1]), 16384)):
            vertex = tile * 16384 + thread
            if vertex < cute.size(soft0, mode=[1]):
                soft0[w, vertex] = 0.0
                soft1[w, vertex] = iteration_Caps[w, vertex]
        _initialize_rows(JointNext, JointPrevious, Work, running0, running1, w, thread)
        count = integers[Field.candidate_count]
        n = cute.size(integration_positions, mode=[1])
        total = 4 * count + n * cute.size(plane_table, mode=[1])
        allowance = (
            8e-7 * cutlass.Float32(integration_scalars[w, integers[Field.length_scale]])
        )
        for tile in cutlass.range(cute.ceil_div(total, 16384)):
            candidate = tile * 16384 + lane * 512 + warp
            vertex_a = cutlass.Int32(-1)
            vertex_b = cutlass.Int32(-1)
            if candidate < total:
                if candidate < 4 * count:
                    pair, side = candidate // 4, candidate % 4
                    first = integers[Field.dat_candidates] + 5 * pair
                    kind = integers[first]
                    vertex_a = integers[
                        first + 1 + (0 if kind == 0 else side // 2)
                    ]
                    vertex_b = integers[
                        first
                        + 1
                        + (min(side + 1, 3) if kind == 0 else 2 + side % 2)
                    ]
                else:
                    vertex_a = (candidate - 4 * count) % n
                    # Classify 32 successive entries of this same warp in parallel.
                    # Keep its original work assignment and surviving row order.
            selected = cutlass.Uint32(cute.arch.vote_ballot_sync(
                    candidate < total
                    and (
                        vertex_a >= cute.size(soft0, mode=[1])
                        or vertex_b >= cute.size(soft0, mode=[1])
                    )
                ),
            )
            while selected != 0:
                first_bit = selected & (cutlass.Uint32(0) - selected)
                leader = cute.arch.popc(first_bit - cutlass.Uint32(1))
                entry = cute.arch.shuffle_sync(candidate, leader)
                selected_a = cute.arch.shuffle_sync(vertex_a, leader)
                selected_b = cute.arch.shuffle_sync(vertex_b, leader)
                normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                raw = cutlass.Float32(0.0)
                ids = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
                soft = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                gap = cutlass.Float32(0.0)
                valid = cutlass.Boolean(True)
                if entry < 4 * count:
                    pair, side = entry // 4, entry % 4
                    first = integers[Field.dat_candidates] + 5 * pair
                    kind = integers[first]
                    valid = kind != 0 or side < 3
                    for k in cutlass.range_constexpr(3):
                        normal[k] = candidates_Geometry[w, pair, k]
                else:
                    plane = (entry - 4 * count) // n
                    gap = -cutlass.Float32(plane_table[w, plane, 7]) - cutlass.Float32(integration_scalars[w, integers[Field.collision_thickness] + selected_a])
                    for k in cutlass.range_constexpr(3):
                        normal[k] = cutlass.Float32(plane_table[w, plane, k])
                        gap += (
                            normal[k]
                            * integration_positions[w, selected_a, k]
                        )
                    if integers[Field.collision_vertex_mask] != 0:
                        valid = (
                            integers[
                                integers[Field.collision_vertex_mask]
                                + selected_a
                            ]
                            != 0
                        )
                has_body = cutlass.Boolean(False)
                for side in cutlass.range_constexpr(2):
                    vertex = selected_a if side == 0 else selected_b
                    ids[side], soft[side] = 0, 0.0
                    if vertex >= 0:
                        owner = integers[integers[Field.vertex_body] + vertex]
                        sign = cutlass.Float32(1 - 2 * side)
                        if owner >= 0:
                            has_body = True
                            if lane < cute.size(Path, mode=[2]):
                                local = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                                for k in cutlass.range_constexpr(3):
                                    local[k] = rigid_points[
                                        vertex - cute.size(soft0, mode=[1]),
                                        k,
                                        w,
                                    ]
                                raw -= sign * _point_motion(Path,
                                    w,
                                    owner,
                                    lane,
                                    local,
                                    normal,
                                )
                        else:
                            ids[side] = vertex
                            for k in cutlass.range_constexpr(3):
                                soft[side] -= (
                                    sign
                                    * normal[k]
                                    * integration_displacement[
                                        w, vertex, k
                                    ]
                                )
                if valid and has_body:
                    bound = cutlass.Float32(0.0)
                    if entry < 4 * count:
                        bound = integration_scalars[
                            w, integers[Field.dat_gamma]
                        ] * cutlass.Float32(
                            candidates_Coefficients[
                                w, entry // 4, entry % 4
                            ]
                        )
                    else:
                        if gap < -allowance:
                            cute.arch.atomic_or(integration_status.iterator + w * cute.get(integration_status.stride, mode=[0]) + 2 * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(32))
                        bound = cutlass.Float32(integration_scalars[
                            w, integers[Field.dat_gamma]
                        ]) * max(gap - allowance, 0.0)
                    _store_row(Bound, Budget, Local, Raw, Rows, Scale, Soft, SoftId, candidates_I, integration_scalars, integration_status, raw, bound, ids, soft, w)
                selected &= selected - cutlass.Uint32(1)



@cute.kernel
def _primitive(Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Local: cute.Tensor, Path: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_I: cute.Tensor, integration_integers: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, plane_table: cute.Tensor, rigid_anchor: cute.Tensor, running0: cute.Tensor, running1: cute.Tensor):
    block, w = cute.arch.block_idx()[0:2]
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    entry = 4 * block + tid // 32
    if block == 0:
        _initialize_rows(JointNext, JointPrevious, Work, running0, running1, w, tid)
    integers = leading_slice(integration_integers, w)
    geometry = integers[Field.shape_geometry]
    primitive_count = integers[geometry + ShapeField.count]
    if (
        entry < 2 * primitive_count * cute.size(plane_table, mode=[1])
        and cutlass.Int32(integration_status[w, 2]) == 0
    ):
        shape = (entry // 2) % primitive_count
        side = entry % 2
        plane = entry // (2 * primitive_count)
        scalars = leading_slice(integration_scalars, w)
        shape_entry = (
            integers[geometry + ShapeField.shapes]
            + ShapeField.shape_stride * shape
        )
        shape_data = (
            integers[geometry + ShapeField.data]
            + ShapeField.data_stride * shape
        )
        body = integers[shape_entry + 1]
        kind = integers[shape_entry]
        if kind == 2 or side == 0:
            state = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
            normal, center, u, v = local_arrays(4)
            radius = scalars[shape_data + 12]
            for a in cutlass.range_constexpr(12):
                state[a] = cutlass.Float32(rigid_anchor[w, body, a])
            for j in cutlass.range_constexpr(3):
                normal[j] = cutlass.Float32(plane_table[w, plane, j])
                center[j] = scalars[shape_data + j]
                if kind == 2:
                    center[j] += (
                        (1 - 2 * side)
                        * scalars[shape_data + 13]
                        * scalars[shape_data + 5 + 3 * j]
                    )
                u[j], v[j] = 0.0, 0.0
            gap = cutlass.Float32(-cutlass.Float32(plane_table[w, plane, 7])
                - scalars[integers[Field.collision_thickness]
                    + integers[integers[geometry + ShapeField.proxies] + shape]])
            for i in cutlass.range_constexpr(3):
                point = cutlass.Float32(state[i])
                for j in cutlass.range_constexpr(3):
                    point += state[3 + 3 * j + i] * center[j]
                    u[j] += state[3 + 3 * j + i] * normal[i]
                    if lane < cute.size(Path, mode=[2]):
                        v[j] += (
                            cutlass.Float32(Path[w, body, lane, 3 + 3 * j + i]) * normal[i]
                        )
                gap += normal[i] * point
            norm = cute.math.sqrt(dot(u, u))
            gap -= radius * norm
            allowance = (
                8e-7 * cutlass.Float32(integration_scalars[w, integers[Field.length_scale]])
            )
            norm_v = cute.math.sqrt(dot(v, v))
            total = cute.arch.warp_reduction_sum(norm_v)
            raw = cutlass.Float32(0.0)
            if lane < cute.size(Path, mode=[2]):
                raw = -_point_motion(Path,
                    w, body, lane, center, normal
                ) + radius * (dot(u, v) + 0.5 * total * norm_v) / max(
                    norm, 1e-30
                )
            ids = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
            soft = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            for i in cutlass.range_constexpr(2):
                ids[i], soft[i] = -1, 0.0
            bound = integration_scalars[
                w, integers[Field.dat_gamma]
            ] * max(gap - allowance, 0.0)
            _store_row(Bound, Budget, Local, Raw, Rows, Scale, Soft, SoftId, candidates_I, integration_scalars, integration_status, raw, bound, ids, soft, w)



@cute.kernel
def _coverage(Path: cute.Tensor, integration_displacement: cute.Tensor, integration_integers: cute.Tensor, rigid_curve: cute.Tensor, rigid_points: cute.Tensor, search_data_coverage: cute.Tensor):
    assert rigid_points is not None
    _block, w = cute.arch.block_idx()[0:2]
    vertex = _block * 128 + cute.arch.thread_idx()[0]
    if vertex < cute.size(integration_displacement, mode=[1]):
        I = integration_integers
        owner = cutlass.Int32(I[w, cutlass.Int32(I[w, Field.vertex_body]) + vertex])
        low, high, full = local_arrays(3)
        for k in cutlass.range_constexpr(3):
            low[k], high[k], full[k] = 0.0, 0.0, 0.0
        if owner >= 0:
            point = vertex - cutlass.Int32(I[w, Field.soft_vertex_count])
            for column in cutlass.range(cute.size(Path, mode=[2])):
                for k in cutlass.range_constexpr(3):
                    value = cutlass.Float32(cutlass.Float32(Path[w, owner, column, k])
                    )
                    lower = cutlass.Float32(value)
                    upper = cutlass.Float32(value)
                    for j in cutlass.range_constexpr(3):
                        coefficient = cutlass.Float32(cutlass.Float32(Path[w, owner, column, 3 + 3 * j + k]),
                        )
                        coordinate = cutlass.Float32(cutlass.Float32(rigid_points[point, j, w]),
                        )
                        lower = cute.math.fma(
                            coefficient,
                            coordinate,
                            lower,
                            rounding=cute.math.RoundingMode.DOWN,
                        )
                        upper = cute.math.fma(
                            coefficient,
                            coordinate,
                            upper,
                            rounding=cute.math.RoundingMode.UP,
                        )
                        value += coefficient * coordinate
                    low[k] = cute.math.add(
                        low[k], min(lower, 0.0), rounding=cute.math.RoundingMode.DOWN
                    )
                    high[k] = cute.math.add(
                        high[k], max(upper, 0.0), rounding=cute.math.RoundingMode.UP
                    )
                    full[k] += value
        padding = cutlass.Float32(0.0)
        radius2 = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr(3):
            chord = cutlass.Float32(integration_displacement[w, vertex, k])
            if owner >= 0:
                padding = max(
                    padding,
                    max(
                        cute.math.add(
                            min(chord, 0.0), -low[k], rounding=cute.math.RoundingMode.UP
                        ),
                        cute.math.add(
                            high[k], -max(chord, 0.0), rounding=cute.math.RoundingMode.UP
                        ),
                    ),
                )
                radius = max(abs(low[k]), abs(high[k]))
                radius2 = cute.math.fma(
                    radius, radius, radius2, rounding=cute.math.RoundingMode.UP
                )
            else:
                radius2 += chord * chord
            rigid_curve[w, vertex, k] = full[k] if owner >= 0 else chord
            search_data_coverage[w, vertex, k] = chord
        rigid_curve[w, vertex, 3] = 0.0
        radius_bound = nextafter(cute.math.sqrt(radius2), cutlass.Float32(3.402823e38))
        rigid_curve[w, vertex, 4] = radius_bound
        search_data_coverage[w, vertex, 3] = 8.0 * padding
        search_data_coverage[w, vertex, 4] = radius_bound



@cute.jit
def _warp_ratio(step, speed, candidate, lane):
    ratio = cutlass.Float32(step)
    rate = cutlass.Float32(speed)
    index = cutlass.Int32(candidate)
    for level in cutlass.range_constexpr(5):
        peer = lane ^ (1 << level)
        other_ratio = cute.arch.shuffle_sync(ratio, peer)
        other_rate = cute.arch.shuffle_sync(rate, peer)
        other_index = cute.arch.shuffle_sync(index, peer)
        if other_ratio < ratio or (
            other_ratio == ratio
            and (other_rate > rate or (other_rate == rate and other_index < index))
        ):
            ratio = other_ratio
            rate = other_rate
            index = other_index
    return ratio, rate, index



@cute.jit
def _select_ratio(
    candidate_step, candidate_rate, candidate, step, selected, counts, smem
):
    tid = cute.arch.thread_idx()[0]
    steps = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK_THREADS // 32,)))
    rates = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK_THREADS // 32,)))
    indices = smem.allocate_tensor(cutlass.Int32, cute.make_layout((BLOCK_THREADS // 32,)))
    for lane in cutlass.range(cute.arch.thread_idx()[0], BLOCK_THREADS, cute.arch.block_dim()[0]):
        ratio, rate, index = _warp_ratio(
            candidate_step[0], candidate_rate[0], candidate[0], lane % 32
        )
        if lane % 32 == 0:
            steps[lane // 32] = ratio
            rates[lane // 32] = rate
            indices[lane // 32] = index
    cute.arch.sync_threads()
    if tid < 32:
        ratio, rate, index = _warp_ratio(
            steps[tid], rates[tid], indices[tid], tid
        )
        if tid == 0:
            step[0] = ratio
            selected[3] = index
            if not cute.math.isfinite(ratio):
                counts[3] = 2
    cute.arch.sync_threads()



@cute.jit
def _restore_bound_rows(inverse, basis_rows, active, rows, nq):
    row, j = cute.arch.thread_idx()[0] // 32, cute.arch.thread_idx()[0] % 32
    if row < nq and j < nq:
        if active[row] >= rows:
            coordinate = (active[row] - rows) % nq
            sign = 1.0 if active[row] < rows + nq else -1.0
            inverse[coordinate, j] = sign * cutlass.Float32(row == j)
            basis_rows[row, j] = sign * cutlass.Float32(coordinate == j)



@cute.jit
def _row_coefficient(Local: cute.Tensor, row, column, rows, nq, w):
    result = cutlass.Float32(0.0)
    if row < rows:
        result = cutlass.Float32(Local[w, column, row])
    elif row < rows + nq:
        result = cutlass.Float32(row - rows == column)
    else:
        result = -cutlass.Float32(row - rows - nq == column)
    return result



@cute.jit
def _solve_joint_block(Basis: cute.Tensor, BasisBudget: cute.Tensor, BasisInverse: cute.Tensor, Local: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Work: cute.Tensor, candidates_I: cute.Tensor, integration_scalars: cute.Tensor, previous, updated, budget, counts, w, nq, save_basis, smem):
    tid = cute.arch.thread_idx()[0]
    rows = cutlass.Int32(Rows[w])
    allowance = (
        8e-7 * cutlass.Float32(integration_scalars[w, cutlass.Int32(candidates_I[w, Field.length_scale])])
    )
    gamma = (nq + 1) * 5.960464477539063e-8 / (1 - (nq + 1) * 5.960464477539063e-8)
    # A warp reads a column during refinement. Pad rows by one shared-memory bank.
    matrix_layout = cute.make_layout((32, 32), stride=(33, 1))
    inverse = smem.allocate_tensor(cutlass.Float32, matrix_layout)
    basis_rows = smem.allocate_tensor(cutlass.Float32, matrix_layout)
    active = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)))
    direction = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)))
    transformed = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)))
    selected = smem.allocate_tensor(cutlass.Int32, cute.make_layout((5,)))
    full_motion = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    step = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)))
    best = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)))
    closing_columns = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((1,)))
    reduction = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK_THREADS,)))
    reduced = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)))
    candidate = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
    candidate_step = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    candidate_rate = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    acc = cutlass.Float32(0)
    slack = cutlass.Float32(0)
    rate = cutlass.Float32(0)
    magnitude = cutlass.Float32(0)
    row_norm = cutlass.Float32(0)
    direction_norm = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)))
    if tid == 0:
        selected[0], selected[1] = 0, 0
        closing_columns[0] = 0
    for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
        updated[j] = previous[j]
        active[j] = rows + nq + j if cutlass.Int32(Work[w, 0]) == 0 else cutlass.Int32(Basis[w, j])
    i, j = cute.arch.thread_idx()[0] // 32, cute.arch.thread_idx()[0] % 32
    if i < nq and j < nq:
        inverse[i, j] = -cutlass.Float32(i == j) if cutlass.Int32(Work[w, 0]) == 0 else cutlass.Float32(BasisInverse[w, i, j])
        basis_rows[i, j] = _row_coefficient(Local,
            rows + nq + i if cutlass.Int32(Work[w, 0]) == 0 else cutlass.Int32(Basis[w, i]),
            j,
            rows,
            nq,
            w,
        )
    cute.arch.sync_threads()
    # Full-motion gate: the box objective has its exact maximum at all ones.
    for lane in cutlass.range(cute.arch.thread_idx()[0], BLOCK_THREADS, cute.arch.block_dim()[0]):
        reduction[lane] = cutlass.Float32(0)
        mask = cutlass.Uint32(0)
        for tile in cutlass.range(cute.ceil_div(rows, BLOCK_THREADS)):
            index = tile * BLOCK_THREADS + lane
            if index < rows:
                row = index
                acc = -budget[row]
                for j in cutlass.range(nq):
                    acc = cute.math.add(acc, cutlass.Float32(Local[w, j, row]), rounding=cute.math.RoundingMode.UP)
                    if cutlass.Float32(Local[w, j, row]) > 0:
                        mask = cutlass.Uint32(mask | (cutlass.Uint32(1) << j))
                reduction[lane] = max(reduction[lane], acc)
        mask = cute.arch.warp_redux_sync(mask, "or")
        if lane % 32 == 0:
            cute.arch.atomic_or(closing_columns.iterator, mask)
    cute.arch.sync_threads()
    for level in cutlass.range_constexpr(10):
        half = BLOCK_THREADS >> (level + 1)
        if tid < half:
            reduction[tid] = max(reduction[tid], reduction[tid + half])
        cute.arch.sync_threads()
    if tid == 0:
        reduced[0] = reduction[0]
    cute.arch.sync_threads()
    if tid == 0:
        full_motion[0] = cutlass.Int32(reduced[0] <= 0)
        if full_motion[0] != 0:
            selected[0] = 1
        else:
            counts[1] += 1
    cute.arch.sync_threads()
    # Replace active rows whose right-hand side changed.
    # The new monotone lower bounds all pass through the current feasible point.
    if cutlass.Int32(Work[w, 0]) != 0 and full_motion[0] == 0:
        for row in cutlass.range(nq):
            if active[row] < rows:
                if budget[active[row]] != cutlass.Float32(BasisBudget[w, row]):
                    if tid == 0:
                        best[0] = cutlass.Float32(-1)
                        selected[4] = 0
                        for i in cutlass.range(nq):
                            if abs(inverse[i, row]) > best[0]:
                                best[0] = abs(inverse[i, row])
                                selected[4] = i
                    cute.arch.sync_threads()
                    for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                        transformed[j] = -inverse[selected[4], j]
                        direction[j] = inverse[j, row]
                    cute.arch.sync_threads()
                    i, j = cute.arch.thread_idx()[0] // 32, cute.arch.thread_idx()[0] % 32
                    if i < nq and j < nq:
                        if j == row:
                            inverse[i, j] = direction[i] / transformed[row]
                        else:
                            inverse[i, j] -= (
                                direction[i] * transformed[j] / transformed[row]
                            )
                    if tid == 0:
                        active[row] = rows + nq + selected[4]
                    cute.arch.sync_threads()
                    _restore_bound_rows(inverse, basis_rows, active, rows, nq)
                    cute.arch.sync_threads()
    for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
        if selected[0] != 0:
            updated[j] = cutlass.Float32(1)
        elif (
            cutlass.Int32(Work[w, 0]) == 0
            and (closing_columns[0] & (cutlass.Uint32(1) << j)) == 0
        ):
            # This column can only open constraints, so its optimum is exactly 1.
            updated[j] = cutlass.Float32(1)
            active[j] = rows + j
            inverse[j, j] = cutlass.Float32(1)
            basis_rows[j, j] = cutlass.Float32(1)
    cute.arch.sync_threads()
    while selected[0] == 0 and selected[1] < 256 and counts[3] == 0:
        # Only basis columns participate in the small algebra. The full block
        # participates below when scanning actual contact constraints.
        pivot_column = cutlass.Int32(32)
        pivot_score = cutlass.Float32(0)
        if tid < 32:
            score = cutlass.Float32(0)
            row_id = cutlass.Int32(2147483647)
            if tid < nq:
                acc, rate, magnitude = cutlass.Float32(0), cutlass.Float32(0), cutlass.Float32(0)
                for i in cutlass.range(nq):
                    acc += inverse[i, tid]
                    magnitude += abs(inverse[i, tid])
                    rate += inverse[i, tid] * inverse[i, tid]
                if acc < -gamma * magnitude:
                    score = -acc / cute.math.sqrt(rate)
                row_id = active[tid]
            pivot_score = cute.arch.warp_reduction_max(score)
            # Keep the serial tie order: active constraint ID, then column index.
            tie = cutlass.Int32(row_id if score == pivot_score else 2147483647)
            chosen = cute.arch.warp_redux_sync(tie, "min")
            pivot_column = cute.arch.warp_redux_sync(
                cutlass.Int32(tid if score == pivot_score and row_id == chosen else 32), "min"
            )
        # All warps must have read the exit condition before thread 0 changes it.
        cute.arch.sync_threads()
        if tid == 0:
            selected[2] = pivot_column
            if pivot_score == 0:
                selected[0] = 1
        cute.arch.sync_threads()
        if selected[0] == 0:
            # With nq <= 31, only warp 0 exchanges these intermediate vectors.
            # The block barrier below publishes the final direction to row tests.
            for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                direction[j] = -inverse[j, selected[2]]
            cute.arch.sync_warp()
            # Refine B d = -e_leave using the original active rows. This only
            # corrects the search direction; the ratio test still owns motion.
            for row in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                acc = -cutlass.Float32(row == selected[2])
                for j in cutlass.range(nq):
                    acc = cute.math.fma(-basis_rows[row, j], direction[j], acc)
                transformed[row] = acc
            cute.arch.sync_warp()
            for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                acc = direction[j]
                for row in cutlass.range(nq):
                    acc = cute.math.fma(inverse[j, row], transformed[row], acc)
                direction[j] = acc
                inverse[j, selected[2]] = -acc
            if tid < 32:
                value = abs(acc) if tid < nq else cutlass.Float32(0)
                norm = cute.arch.warp_reduction_max(value)
                if tid == 0:
                    direction_norm[0] = norm
            cute.arch.sync_threads()
            # Ratio test streams only this joint block's rows; no FEM solve.
            for lane in cutlass.range(cute.arch.thread_idx()[0], BLOCK_THREADS, cute.arch.block_dim()[0]):
                reduction[lane] = cutlass.Float32(float("inf"))
                candidate[0] = 2147483647
                candidate_rate[0] = cutlass.Float32(0)
                for tile in cutlass.range(cute.ceil_div(rows + 2 * nq, BLOCK_THREADS)):
                    index = tile * BLOCK_THREADS + lane
                    constraint = index
                    eligible = cutlass.Boolean(index < rows + 2 * nq)
                    if eligible:
                        for j in cutlass.range(nq):
                            eligible = eligible and constraint != active[j]
                    if eligible:
                        slack = cutlass.Float32(1)
                        if constraint < rows:
                            slack = budget[constraint]
                        elif constraint >= rows + nq:
                            slack = -previous[constraint - rows - nq]
                        rate, row_norm = cutlass.Float32(0), cutlass.Float32(0)
                        magnitude = abs(slack)
                        if constraint < rows:
                            for j in cutlass.range(nq):
                                coefficient = cutlass.Float32(Local[w, j, constraint])
                                slack = cute.math.fma(-coefficient, updated[j], slack)
                                magnitude += abs(coefficient * updated[j])
                                row_norm += abs(coefficient)
                                rate = cute.math.fma(coefficient, direction[j], rate)
                            if slack <= 0:
                                # Recover cancellation before treating the row as tight.
                                high = cutlass.Float32(budget[constraint])
                                correction = cutlass.Float32(0)
                                for j in cutlass.range(nq):
                                    coefficient = -cutlass.Float32(Local[w, j, constraint])
                                    product = cute.math.mul(coefficient, updated[j])
                                    product_error = cute.math.fma(
                                        coefficient, updated[j], -product
                                    )
                                    total = cute.math.add(high, product)
                                    z = cute.math.add(total, -high)
                                    addition_error = cute.math.add(
                                        cute.math.add(high, -cute.math.add(total, -z)),
                                        cute.math.add(product, -z),
                                    )
                                    correction = cute.math.add(
                                        correction,
                                        cute.math.add(product_error, addition_error),
                                    )
                                    high = total
                                slack = cute.math.add(high, correction)
                        else:
                            coordinate = (constraint - rows) % nq
                            sign = 1.0 if constraint < rows + nq else -1.0
                            slack = cute.math.fma(-sign, updated[coordinate], slack)
                            magnitude += abs(updated[coordinate])
                            row_norm = cutlass.Float32(1)
                            rate = sign * direction[coordinate]
                        tolerance = cutlass.Float32(gamma * magnitude)
                        if constraint < rows:
                            tolerance = max(
                                tolerance, allowance * cutlass.Float32(Scale[w, constraint, 0])
                            )
                        if slack < -tolerance:
                            cute.arch.atomic_or(counts.iterator + 3 * cute.get(counts.stride, mode=[0]), cutlass.Int32(2))
                        if rate > gamma * row_norm * direction_norm[0]:
                            ratio = max(0.0, slack) / rate
                            if ratio < reduction[lane] or (
                                ratio == reduction[lane]
                                and (
                                    rate > candidate_rate[0]
                                    or (
                                        rate == candidate_rate[0]
                                        and constraint < candidate[0]
                                    )
                                )
                            ):
                                reduction[lane] = ratio
                                candidate_rate[0] = rate
                                candidate[0] = constraint
                candidate_step[0] = reduction[lane]
            _select_ratio(
                candidate_step, candidate_rate, candidate, step, selected, counts, smem
            )
            if counts[3] == 0:
                for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                    basis_rows[selected[2], j] = _row_coefficient(Local,
                        selected[3], j, rows, nq, w
                    )
                cute.arch.sync_warp()
                for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                    acc = cutlass.Float32(0)
                    for i in cutlass.range(nq):
                        acc += basis_rows[selected[2], i] * inverse[i, j]
                    transformed[j] = acc
                    updated[j] = cute.math.fma(step[0], direction[j], updated[j])
                cute.arch.sync_threads()
                # Rank-one inverse update after replacing the leaving basis row.
                i, j = cute.arch.thread_idx()[0] // 32, cute.arch.thread_idx()[0] % 32
                if i < nq and j < nq:
                    if j == selected[2]:
                        inverse[i, j] = -direction[i] / transformed[selected[2]]
                    else:
                        inverse[i, j] += (
                            direction[i] * transformed[j] / transformed[selected[2]]
                        )
                if tid == 0:
                    active[selected[2]] = selected[3]
                    selected[1] += 1
                    counts[2] += 1
                cute.arch.sync_threads()
                # A bound row is an exact signed coordinate vector. Preserve
                # its inverse identity rather than allowing rank-update drift
                # to move coordinates whose bounds remain active.
                _restore_bound_rows(inverse, basis_rows, active, rows, nq)
                cute.arch.sync_threads()
                # The ratio-test step owns the primal point. Re-solving the
                # active equalities here amplifies roundoff through the basis inverse
                # and can move it outside the other inequalities.
                for i in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                    if updated[i] < previous[i] - gamma or updated[i] > 1 + gamma:
                        cute.arch.atomic_or(counts.iterator + 3 * cute.get(counts.stride, mode=[0]), cutlass.Int32(16))
                    updated[i] = min(1.0, max(previous[i], updated[i]))
                cute.arch.sync_threads()
    for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
        if updated[j] < previous[j] - gamma or updated[j] > 1 + gamma:
            cute.arch.atomic_or(counts.iterator + 3 * cute.get(counts.stride, mode=[0]), cutlass.Int32(16))
        updated[j] = min(1.0, max(previous[j], updated[j]))
    cute.arch.sync_threads()
    if tid == 0 and selected[0] == 0 and counts[3] == 0:
        counts[3] = 4
    cute.arch.sync_threads()
    # Intermediate almost-parallel bases can lose accuracy in rank-one updates.
    # Rebuild the final small inverse before carrying it into another round.
    # Without scalar blocks, the sole local solve has no next-round consumer.
    if save_basis and counts[3] == 0 and full_motion[0] == 0:
        if tid < 32:
            # One lane owns a matrix column; pivot row swaps stay in registers.
            factor, result = local_arrays(2, (32,))
            pivot = cutlass.Int32(0)
            diagonal = cutlass.Float32(0)
            pivot_factor = cutlass.Float32(0)
            pivot_inverse = cutlass.Float32(0)
            for i in cutlass.range(nq):
                factor[i] = cutlass.Float32(0)
                result[i] = cutlass.Float32(i == tid)
                if tid < nq:
                    factor[i] = basis_rows[i, tid]
            for k in cutlass.range(nq):
                pivot = k
                diagonal = abs(factor[k])
                for i in cutlass.range(nq):
                    if i > k and abs(factor[i]) > diagonal:
                        diagonal = abs(factor[i])
                        pivot = i
                pivot = cute.arch.shuffle_sync(pivot, k)
                pivot_factor = factor[k]
                pivot_inverse = result[k]
                for i in cutlass.range(nq):
                    if pivot == i:
                        pivot_factor = factor[i]
                        pivot_inverse = result[i]
                for i in cutlass.range(nq):
                    if pivot == i:
                        factor[i] = factor[k]
                        result[i] = result[k]
                factor[k] = pivot_factor
                result[k] = pivot_inverse
                diagonal = cute.arch.shuffle_sync(factor[k], k)
                if tid == 0 and diagonal == 0:
                    counts[3] = 2
                factor[k] /= diagonal
                result[k] /= diagonal
                for i in cutlass.range(nq):
                    if i != k:
                        rate = cute.arch.shuffle_sync(factor[i], k)
                        result[i] = cute.math.fma(-rate, result[k], result[i])
                        if tid != k:
                            factor[i] = cute.math.fma(-rate, factor[k], factor[i])
                        else:
                            factor[i] = cutlass.Float32(0)
            if tid < nq:
                for i in cutlass.range(nq):
                    inverse[i, tid] = result[i]
        cute.arch.sync_threads()
    if save_basis and full_motion[0] == 0:
        for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
            Basis[w, j] = active[j]
            if active[j] < rows:
                BasisBudget[w, j] = budget[active[j]]
        i, j = cute.arch.thread_idx()[0] // 32, cute.arch.thread_idx()[0] % 32
        if i < nq and j < nq:
            BasisInverse[w, i, j] = inverse[i, j]
    cute.arch.sync_threads()



@cute.kernel
def _propagate(Basis: cute.Tensor, BasisBudget: cute.Tensor, BasisInverse: cute.Tensor, Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Local: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_Active: cute.Tensor, candidates_ActiveCount: cute.Tensor, candidates_Coefficients: cute.Tensor, candidates_I: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, running: cute.Tensor, next_running: cute.Tensor, accepted_soft: cute.Tensor, factors: cute.Tensor, nq: cutlass.Int32, save_basis: cutlass.Boolean, jobs: cutlass.Int32, handle: cutlass.Int64 = cutlass.Int64(0)):
    block, w = cute.arch.block_idx()[0:2]
    if (handle) != 0 and block == 0 and w == 0 and cute.arch.thread_idx()[0] == 0:
        active = cutlass.Boolean(False)
        for world in cutlass.range(cute.size(running, mode=[0])):
            active = active or (
                cutlass.Int32(running[world]) != 0
                and integration_status[world, 2] == 0
            )
        set_conditional(cutlass.Uint64(handle), cutlass.Uint32(active))
    enabled = cutlass.Int32(running[w]) != 0 and integration_status[w, 2] == 0
    if block == 0 and cute.arch.thread_idx()[0] == 0:
        next_running[w] = 0
    if enabled:
        if block == 0:
            smem = SmemAllocator()
            previous = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)))
            updated = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)))
            counts = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
            for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                previous[j] = cutlass.Float32(JointPrevious[w, j])
                updated[j] = JointNext[w, j]
            for j in cutlass.range(cute.arch.thread_idx()[0], 4, cute.arch.block_dim()[0]):
                counts[j] = cutlass.Int32(Work[w, j])
            budget = view(
                (Budget),
                (cute.size(Budget, mode=[1]),),
                offset=w * cute.size(Budget, mode=[1]),
            )
            solve = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
            cute.arch.sync_threads()
            if cute.arch.thread_idx()[0] == 0:
                full = cutlass.Boolean(True)
                solve[0] = cutlass.Int32(cutlass.Int32(Work[w, 0]) == 0)
                for j in cutlass.range(nq):
                    full = full and previous[j] == 1
                    if cutlass.Int32(Work[w, 0]) != 0:
                        row = Basis[w, j]
                        if row < cutlass.Int32(Rows[w]):
                            if budget[row] != BasisBudget[w, j]:
                                solve[0] = 1
                if full:
                    solve[0] = 0
            cute.arch.sync_threads()
            if cutlass.Int32(Rows[w]) == 0:
                for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                    updated[j] = cutlass.Float32(1)
            elif solve[0] != 0:
                _solve_joint_block(Basis, BasisBudget, BasisInverse, Local, Rows, Scale, Work, candidates_I, integration_scalars,
                    previous,
                    updated,
                    budget,
                    counts,
                    w,
                    nq,
                    save_basis,
                    smem,
                )
            for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
                JointNext[w, j] = updated[j]
            for j in cutlass.range(cute.arch.thread_idx()[0], 4, cute.arch.block_dim()[0]):
                Work[w, j] = counts[j]
        else:
            # Ordinary DAT stays distributed across contact work blocks.
            integers = view(
                (candidates_I),
                (cute.size(candidates_I, mode=[1]),),
                offset=w * cute.size(candidates_I, mode=[1]),
                dtype=cutlass.Int32,
            )
            ns = integers[Field.soft_vertex_count]
            for tile in cutlass.range(
                cute.ceil_div(
                    candidates_ActiveCount[w],
                    BLOCK_THREADS * jobs,
                )
            ):
                entry = (
                    tile * jobs + block - 1
                ) * BLOCK_THREADS + cute.arch.thread_idx()[0]
                if entry < candidates_ActiveCount[w]:
                    e = cutlass.Int32(candidates_Active[w, entry])
                    start = integers[Field.dat_candidates] + 5 * e
                    kind = integers[start]
                    for h in cutlass.range(4):
                        if kind != 0 or h < 3:
                            a = 0 if kind == 0 else h // 2
                            b = min(h + 1, 3) if kind == 0 else 2 + h % 2
                            va, vb = (
                                integers[start + 1 + a],
                                integers[start + 1 + b],
                            )
                            if va < ns and vb < ns:
                                ca, cb = (
                                    cutlass.Float32(candidates_Coefficients[w, e, 4 + a]),
                                    cutlass.Float32(candidates_Coefficients[w, e, 4 + b]),
                                )
                                za, zb = accepted_soft[w, va], accepted_soft[w, vb]
                                safe = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
                                pair_fraction(ca, cb, candidates_Coefficients[w, e, h], za, zb,
                                              integration_scalars[w, integers[Field.dat_gamma]], safe)
                                for endpoint in cutlass.range_constexpr(2):
                                    v, c = (va, ca) if endpoint == 0 else (vb, cb)
                                    if c < 0:
                                        limit = safe[0]
                                        if ca < 0 and cb < 0 and za != zb:
                                            # Rebalance this row's remaining gap when the endpoints
                                            # used different amounts of their previous offers.
                                            old = za if endpoint == 0 else zb
                                            other = zb if endpoint == 0 else za
                                            weight = -cb if endpoint == 0 else -ca
                                            down = cute.math.RoundingMode.DOWN
                                            budget = cute.math.mul(integration_scalars[w, integers[Field.dat_gamma]], candidates_Coefficients[w, e, h], rounding=down)
                                            budget = cute.math.fma(weight, cute.math.add(old, -other, rounding=down), budget, rounding=down)
                                            closing = cute.math.add(-ca, -cb, rounding=cute.math.RoundingMode.UP)
                                            limit = max(old, cute.math.div(budget, closing, rounding=down))
                                        if limit < 1:
                                            cute.arch.atomic_fmin(factors.iterator + cute.crd2idx((w, v), factors.layout), limit)
            for tile in cutlass.range(
                cute.ceil_div(cutlass.Int32(Rows[w]), BLOCK_THREADS * jobs)
            ):
                r = (
                    tile * jobs + block - 1
                ) * BLOCK_THREADS + cute.arch.thread_idx()[0]
                if r < cutlass.Int32(Rows[w]):
                    if cutlass.Float32(Soft[w, r, 0]) > 0 or cutlass.Float32(Soft[w, r, 1]) > 0:
                        for h in cutlass.range_constexpr(2):
                            if Soft[w, r, h] > 0:
                                v = cutlass.Int32(SoftId[w, r, h])
                                old = cutlass.Float32(accepted_soft[w, v])
                                budget = cutlass.Float32(Bound[w, r])
                                down = cute.math.RoundingMode.DOWN
                                for j in cutlass.range(nq):
                                    c = cutlass.Float32(Raw[w, j, r])
                                    z = cutlass.Float32(JointPrevious[w, j])
                                    # Equal shares cancel. Transfer only the difference
                                    # in accepted motion between the closing parties.
                                    delta = cute.math.add(old, -z, rounding=down) if c > 0 else z
                                    budget = cute.math.fma(abs(c), delta, budget, rounding=down)
                                for k in cutlass.range_constexpr(2):
                                    if k != h and Soft[w, r, k] != 0:
                                        c = cutlass.Float32(Soft[w, r, k])
                                        z = cutlass.Float32(accepted_soft[w, SoftId[w, r, k]])
                                        delta = cute.math.add(old, -z, rounding=down) if c > 0 else z
                                        budget = cute.math.fma(abs(c), delta, budget, rounding=down)
                                limit = min(1.0, cute.math.div(budget, Scale[w, r, 1], rounding=down))
                                cute.arch.atomic_fmin(factors.iterator + cute.crd2idx((w, v), factors.layout), max(old, limit))


@cute.kernel
def _finish(Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_I: cute.Tensor, integration_factors: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, iteration_Caps: cute.Tensor, running: cute.Tensor, next_running: cute.Tensor, accepted_soft: cute.Tensor, factors: cute.Tensor, nq: cutlass.Int32, jobs: cutlass.Int32):
    block, w = cute.arch.block_idx()[0:2]
    if cutlass.Int32(running[w]) != 0 and integration_status[w, 2] == 0:
        smem = SmemAllocator()
        change = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
        errors = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
        for lane in cutlass.range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            change[lane], errors[lane] = 0, 0
            for tile in cutlass.range(cute.ceil_div(cutlass.Int32(Rows[w]), 128 * jobs)):
                r = (tile * jobs + block) * 128 + lane
                if r < cutlass.Int32(Rows[w]):
                    acc = cutlass.Float32(-cutlass.Float32(Bound[w, r]))
                    upper = cutlass.Float32(-cutlass.Float32(Bound[w, r]))
                    for j in cutlass.range(nq):
                        acc = cute.math.fma(
                            cutlass.Float32(Raw[w, j, r]), JointNext[w, j], acc
                        )
                        upper = cute.math.fma(
                            cutlass.Float32(Raw[w, j, r]),
                            JointNext[w, j],
                            upper,
                            rounding=cute.math.RoundingMode.UP,
                        )
                    next_budget = cutlass.Float32(cutlass.Float32(Bound[w, r])
                    )
                    for h in cutlass.range_constexpr(2):
                        if cutlass.Float32(Soft[w, r, h]) != 0:
                            value = factors[w, SoftId[w, r, h]]
                            acc = cute.math.fma(cutlass.Float32(Soft[w, r, h]), value, acc)
                            upper = cute.math.fma(
                                cutlass.Float32(Soft[w, r, h]),
                                value,
                                upper,
                                rounding=cute.math.RoundingMode.UP,
                            )
                            if cutlass.Float32(Soft[w, r, h]) < 0:
                                next_budget -= cutlass.Float32(Soft[w, r, h]) * value
                    if Soft[w, r, 0] > 0 or Soft[w, r, 1] > 0:
                        # L*z + theta*slack, with the joint opening terms
                        # cancelled algebraically before FP32 evaluation.
                        closing = cutlass.Float32(0)
                        used = cutlass.Float32(0)
                        for j in cutlass.range(nq):
                            positive = max(0.0, Raw[w, j, r])
                            closing += positive
                            used = cute.math.fma(positive, JointNext[w, j], used)
                        if closing > 0:
                            fraction = used / closing
                            for h in cutlass.range_constexpr(2):
                                if Soft[w, r, h] > 0:
                                    accepted = factors[w, SoftId[w, r, h]]
                                    next_budget = cute.math.fma(Soft[w, r, h], fraction - accepted, next_budget)
                    next_budget *= Scale[w, r, 0]
                    Budget[w, r] = next_budget
                    allowance = (
                        8e-7
                        * cutlass.Float32(integration_scalars[
                            w,
                            candidates_I[w, Field.length_scale],
                        ])
                    )
                    if (
                        not cute.math.isfinite(acc)
                        or not cute.math.isfinite(allowance)
                        or not cute.math.isfinite(next_budget)
                    ):
                        errors[lane] = 1
                    elif not cute.math.isfinite(upper) or upper > allowance:
                        # Resolve cancellation only when the inexpensive
                        # directed interval cannot certify this row.
                        hi = cutlass.Float32(-cutlass.Float32(Bound[w, r]))
                        correction = cutlass.Float32(0)
                        finite = cutlass.Boolean(True)
                        for j in cutlass.range(nq + 2):
                            coefficient = cutlass.Float32(0)
                            term_value = cutlass.Float32(0)
                            if j < nq:
                                coefficient = cutlass.Float32(Raw[w, j, r])
                                term_value = JointNext[w, j]
                            else:
                                h = j - nq
                                coefficient = cutlass.Float32(Soft[w, r, h])
                                if coefficient != 0:
                                    term_value = factors[
                                        w, SoftId[w, r, h]
                                    ]
                            product = cute.math.mul(coefficient, term_value)
                            product_error = cute.math.fma(
                                coefficient, term_value, -product, rounding=cute.math.RoundingMode.UP
                            )
                            total = cute.math.add(hi, product)
                            z = cute.math.add(total, -hi)
                            e1 = cute.math.add(hi, -cute.math.add(total, -z))
                            e2 = cute.math.add(product, -z)
                            addition_error = cute.math.add(e1, e2)
                            correction = cute.math.add(
                                cute.math.add(
                                    correction, product_error, rounding=cute.math.RoundingMode.UP
                                ),
                                addition_error,
                                rounding=cute.math.RoundingMode.UP,
                            )
                            hi = total
                            finite = finite and cute.math.isfinite(hi) and cute.math.isfinite(correction)
                        certified_upper = cute.math.add(
                            hi, correction, rounding=cute.math.RoundingMode.UP
                        )
                        if (
                            not finite
                            or not cute.math.isfinite(certified_upper)
                            or certified_upper > allowance
                        ):
                            errors[lane] = 1
            for tile in cutlass.range(
                cute.ceil_div(cute.size(accepted_soft, mode=[1]), 128 * jobs)
            ):
                v = (tile * jobs + block) * 128 + lane
                if v < cute.size(accepted_soft, mode=[1]):
                    if abs(cutlass.Float32(factors[w, v]) - cutlass.Float32(accepted_soft[w, v])) >= 1e-12:
                        change[lane] = 1
                    integration_factors[w, v] = cutlass.Float32(factors[w, v])
                    accepted_soft[w, v] = iteration_Caps[w, v]
            if block == 0 and lane < nq:
                value = cutlass.Float32(JointNext[w, lane])
                if (
                    not cute.math.isfinite(value)
                    or value < cutlass.Float32(JointPrevious[w, lane]) - 1e-10
                    or value > 1 + 1e-10
                ):
                    errors[lane] = 1
                if abs(value - cutlass.Float32(JointPrevious[w, lane])) >= 1e-12:
                    change[lane] = 1
                JointPrevious[w, lane] = value
        cute.arch.sync_threads()
        for level in cutlass.range_constexpr(7):
            half = 128 >> (level + 1)
            lane = cute.arch.thread_idx()[0]
            if lane < half:
                change[lane] = max(change[lane], change[lane + half])
                errors[lane] = max(errors[lane], errors[lane + half])
            cute.arch.sync_threads()
        if cute.arch.thread_idx()[0] == 0 and change[0] != 0:
            cute.arch.atomic_or(next_running.iterator + w * cute.get(next_running.stride, mode=[0]), cutlass.Int32(1))
        if cute.arch.thread_idx()[0] == 0:
            if errors[0] != 0:
                cute.arch.atomic_or(integration_status.iterator + w * cute.get(integration_status.stride, mode=[0]) + 2 * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(32))
            if block == 0:
                Work[w, 0] = cutlass.Int32(Work[w, 0]) + 1
                if cutlass.Int32(Work[w, 3]) != 0:
                    cute.arch.atomic_or(integration_status.iterator + w * cute.get(integration_status.stride, mode=[0]) + 2 * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(32))



@variants(())
@cute.jit
def publish(
    JointPrevious: cute.Tensor,
    Path: cute.Tensor,
    integration_status: cute.Tensor,
    rigid_anchor: cute.Tensor,
    stream: cuda.CUstream,
):
    _publish(JointPrevious, Path, integration_status, rigid_anchor).launch(grid=[cute.ceil_div(cute.size(Path, mode=[1]) * 12, 128), cute.size(Path, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def path(
    Kinds: cute.Tensor,
    Path: cute.Tensor,
    Rows: cute.Tensor,
    Tree: cute.Tensor,
    integration_status: cute.Tensor,
    joint_frames: cute.Tensor,
    rigid_anchor: cute.Tensor,
    rigid_trial: cute.Tensor,
    stream: cuda.CUstream,
):
    _path(Kinds, Path, Rows, Tree, integration_status, joint_frames, rigid_anchor, rigid_trial).launch(grid=[cute.size(Path, mode=[0]), 1, 1], block=[32, 1, 1], stream=stream)


@variants(())
@cute.jit
def rows(
    Bound: cute.Tensor,
    Budget: cute.Tensor,
    JointNext: cute.Tensor,
    JointPrevious: cute.Tensor,
    Local: cute.Tensor,
    Path: cute.Tensor,
    Raw: cute.Tensor,
    Rows: cute.Tensor,
    Scale: cute.Tensor,
    Soft: cute.Tensor,
    SoftId: cute.Tensor,
    Work: cute.Tensor,
    candidates_Coefficients: cute.Tensor,
    candidates_Geometry: cute.Tensor,
    candidates_I: cute.Tensor,
    integration_displacement: cute.Tensor,
    integration_positions: cute.Tensor,
    integration_scalars: cute.Tensor,
    integration_status: cute.Tensor,
    iteration_Caps: cute.Tensor,
    plane_table: cute.Tensor,
    rigid_points: cute.Tensor,
    running0: cute.Tensor,
    running1: cute.Tensor,
    soft0: cute.Tensor,
    soft1: cute.Tensor,
    stream: cuda.CUstream,
):
    _rows(Bound, Budget, JointNext, JointPrevious, Local, Path, Raw, Rows, Scale, Soft, SoftId, Work, candidates_Coefficients, candidates_Geometry, candidates_I, integration_displacement, integration_positions, integration_scalars, integration_status, iteration_Caps, plane_table, rigid_points, running0, running1, soft0, soft1).launch(grid=[128, cute.size(Local, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def primitive(
    Bound: cute.Tensor,
    Budget: cute.Tensor,
    JointNext: cute.Tensor,
    JointPrevious: cute.Tensor,
    Local: cute.Tensor,
    Path: cute.Tensor,
    Raw: cute.Tensor,
    Rows: cute.Tensor,
    Scale: cute.Tensor,
    Soft: cute.Tensor,
    SoftId: cute.Tensor,
    Work: cute.Tensor,
    candidates_I: cute.Tensor,
    integration_integers: cute.Tensor,
    integration_scalars: cute.Tensor,
    integration_status: cute.Tensor,
    plane_table: cute.Tensor,
    rigid_anchor: cute.Tensor,
    running0: cute.Tensor,
    running1: cute.Tensor,
    primitive_count: cutlass.Int32,
    stream: cuda.CUstream,
):
    _primitive(Bound, Budget, JointNext, JointPrevious, Local, Path, Raw, Rows, Scale, Soft, SoftId, Work, candidates_I, integration_integers, integration_scalars, integration_status, plane_table, rigid_anchor, running0, running1).launch(grid=[cute.ceil_div(2 * primitive_count * cute.size(plane_table, mode=[1]), 4), cute.size(Local, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def coverage(
    Path: cute.Tensor,
    integration_displacement: cute.Tensor,
    integration_integers: cute.Tensor,
    rigid_curve: cute.Tensor,
    rigid_points: cute.Tensor,
    search_data_coverage: cute.Tensor,
    stream: cuda.CUstream,
):
    _coverage(Path, integration_displacement, integration_integers, rigid_curve, rigid_points, search_data_coverage).launch(grid=[cute.ceil_div(cute.size(integration_displacement, mode=[1]), 128), cute.size(integration_displacement, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def propagate(
    Basis: cute.Tensor,
    BasisBudget: cute.Tensor,
    BasisInverse: cute.Tensor,
    Bound: cute.Tensor,
    Budget: cute.Tensor,
    JointNext: cute.Tensor,
    JointPrevious: cute.Tensor,
    Local: cute.Tensor,
    Raw: cute.Tensor,
    Rows: cute.Tensor,
    Scale: cute.Tensor,
    Soft: cute.Tensor,
    SoftId: cute.Tensor,
    Work: cute.Tensor,
    candidates_Active: cute.Tensor,
    candidates_ActiveCount: cute.Tensor,
    candidates_Coefficients: cute.Tensor,
    candidates_I: cute.Tensor,
    integration_scalars: cute.Tensor,
    integration_status: cute.Tensor,
    running: cute.Tensor,
    next_running: cute.Tensor,
    accepted_soft: cute.Tensor,
    factors: cute.Tensor,
    nq: cutlass.Int32,
    save_basis: cutlass.Boolean,
    jobs: cutlass.Int32,
    handle: cutlass.Int64,
    stream: cuda.CUstream,
):
    _propagate(Basis, BasisBudget, BasisInverse, Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, Work, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, running, next_running, accepted_soft, factors, nq, save_basis, jobs, handle).launch(grid=[jobs + 1, cute.size(Local, mode=[0]), 1], block=[1024, 1, 1], stream=stream)


@variants(())
@cute.jit
def finish(
    Bound: cute.Tensor,
    Budget: cute.Tensor,
    JointNext: cute.Tensor,
    JointPrevious: cute.Tensor,
    Raw: cute.Tensor,
    Rows: cute.Tensor,
    Scale: cute.Tensor,
    Soft: cute.Tensor,
    SoftId: cute.Tensor,
    Work: cute.Tensor,
    candidates_I: cute.Tensor,
    integration_factors: cute.Tensor,
    integration_scalars: cute.Tensor,
    integration_status: cute.Tensor,
    iteration_Caps: cute.Tensor,
    running: cute.Tensor,
    next_running: cute.Tensor,
    accepted_soft: cute.Tensor,
    factors: cute.Tensor,
    nq: cutlass.Int32,
    jobs: cutlass.Int32,
    stream: cuda.CUstream,
):
    _finish(Bound, Budget, JointNext, JointPrevious, Raw, Rows, Scale, Soft, SoftId, Work, candidates_I, integration_factors, integration_scalars, integration_status, iteration_Caps, running, next_running, accepted_soft, factors, nq, jobs).launch(grid=[jobs, cute.size(Raw, mode=[0]), 1], block=[128, 1, 1], stream=stream)

def aot_exports():
    for function in (publish, path, rows, primitive, coverage, propagate, finish):
        yield function, (), "model_joint_block_" + function.__name__

def aot_arguments(function, choices):
    import inspect
    ranks = iter({
        publish: (2, 4, 2, 3),
        path: (1, 4, 1, 2, 2, 4, 3, 3),
        rows: (2, 2, 2, 2, 3, 4, 3, 1, 3, 3, 3, 2, 3, 3, 2, 3, 3, 2, 2, 2, 3, 3, 1, 1, 2, 2),
        primitive: (2, 2, 2, 2, 3, 4, 3, 1, 3, 3, 3, 2, 2, 2, 2, 2, 3, 3, 1, 1),
        coverage: (4, 3, 2, 3, 3, 3),
        propagate: (2, 2, 3, 2, 2, 2, 2, 3, 3, 1, 3, 3, 3, 2, 2, 1, 3, 2, 2, 2, 1, 1, 2, 2),
        finish: (2, 2, 2, 2, 3, 1, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2),
    }[function])
    integers = {'Work', 'running0', 'Tree', 'Basis', 'candidates_Active', 'running', 'next_running', 'integration_integers', 'Kinds', 'SoftId', 'candidates_I', 'running1', 'candidates_ActiveCount', 'integration_status', 'Rows'}
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        if parameter.annotation is cute.Tensor:
            rank = next(ranks)
            values.append(cute.runtime.make_fake_tensor(
                cutlass.Int32 if name in integers else cutlass.Float32,
                tuple(cute.sym_int32() for _ in range(rank)),
                (*[cute.sym_int64() for _ in range(rank - 1)], 1),
            ))
        elif parameter.annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            values.append(parameter.annotation(0))
    return tuple(values)
