"""Native joint block kernels and explicit pointer launch ABI."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.backend import set_conditional
from enjade.aot.declarations import kernel_exports, tensor_arguments, variants
from enjade.common.fields import Field, ShapeField
from enjade.common.math import dot, nextafter
from enjade.common.views import leading_slice, local_arrays, view
from enjade.contact.dat_joint import binary_bound, eliminate_pair, joint_tile_slot
from enjade.contact.geometry import pair_fraction
from enjade.contact.views import block_any

BLOCK_THREADS = 1024

@cute.jit
def _joint_index(world, column, row):
    return world, row >> 5, joint_tile_slot(column, row)


@cute.jit
def _contact_budget(headers, scalars, w, bound):
    push = scalars[w, headers[w, Field.dat_bound_push]]
    return max(0.0, cute.math.add(bound, -push, rounding=cute.math.RoundingMode.DOWN))


@cute.jit
def _store_row(Bound: cute.Tensor, Budget: cute.Tensor, Local: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, candidates_I: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, raw, bound, soft_ids, soft_values, w, extra):
    lane = cute.arch.thread_idx()[0] % 32
    bound = _contact_budget(candidates_I, integration_scalars, w, bound)
    columns = cute.size(Local, mode=[2]) // 32
    own = max(raw, 0) if lane < columns else 0.0
    joint_closing = cute.arch.warp_reduction_sum(own + max(extra, 0.0))
    closing = cutlass.Float32(joint_closing)
    for h in cutlass.range_constexpr(2):
        closing += max(soft_values[h], 0)
    if closing > bound:
        row = cutlass.Int32(0)
        if lane == 0:
            row = cute.arch.atomic_add(Rows.iterator + w * cute.get(Rows.stride, mode=[0]), 1)
        row = cute.arch.shuffle_sync(row, 0)
        if row < cute.size(Bound, mode=[1]):
            theta = joint_closing / closing
            coefficient = max(raw, 0) - theta * max(-raw, 0) if lane < columns else 0.0
            scale = max(cute.arch.warp_reduction_max(max(abs(coefficient), abs(extra))), 1e-30)
            factor = cutlass.Float32(theta / scale)
            normalized = cutlass.Float32(coefficient / scale)
            budget = cutlass.Float32(factor * bound)
            if lane < columns:
                Raw[_joint_index(w, lane, row)] = raw
                Local[_joint_index(w, lane, row)] = normalized
            if lane + 32 < columns:
                Raw[_joint_index(w, lane + 32, row)] = extra
                Local[_joint_index(w, lane + 32, row)] = extra / scale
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
def _publish(JointPrevious: cute.Tensor, Path: cute.Tensor, columns: cute.Tensor,
             integration_status: cute.Tensor, rigid_anchor: cute.Tensor):
    block, w = cute.arch.block_idx()[0:2]
    at = block * 128 + cute.arch.thread_idx()[0]
    publish_coordinate(JointPrevious, Path, columns, integration_status, rigid_anchor, w, at)


@cute.jit
def publish_coordinate(JointPrevious, Path, columns, integration_status, rigid_anchor, w, at):
    body, a = at // 12, at % 12
    if body < cute.size(Path, mode=[1]) and cutlass.Int32(integration_status[w, 2]) == 0:
        column = columns[body]
        if column >= 0:
            rigid_anchor[w, body, a] = cute.math.fma(
                cutlass.Float32(Path[w, body, column, a]),
                cutlass.Float32(JointPrevious[w, column]),
                cutlass.Float32(rigid_anchor[w, body, a]),
            )



@cute.kernel
def _maximal_path(Path: cute.Tensor, Rows: cute.Tensor, columns: cute.Tensor,
                  anchor: cute.Tensor, trial: cute.Tensor):
    at = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    world = cute.arch.block_idx()[1]
    if at == 0:
        Rows[world] = 0
    # Path is zero-initialized. Only the column owned by this body can
    # ever be written, and the body-to-column mapping is fixed at binding.
    body, axis = at // 12, at % 12
    if body < cute.size(Path, mode=[1]):
        column = columns[body]
        if column >= 0:
            Path[world, body, column, axis] = trial[world, body, axis] - anchor[world, body, axis]


@variants(())
@cute.jit
def maximal_path(Path: cute.Tensor, Rows: cute.Tensor, columns: cute.Tensor,
                 anchor: cute.Tensor, trial: cute.Tensor, stream: cuda.CUstream):
    entries = cute.size(Path, mode=[1]) * 12
    _maximal_path(Path, Rows, columns, anchor, trial).launch(
        grid=[(entries + 127) // 128, cute.size(Path, mode=[0]), 1], block=[128, 1, 1], stream=stream)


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
                    _store_row(Bound, Budget, Local, Raw, Rows, Scale, Soft, SoftId, candidates_I, integration_scalars, integration_status, raw, bound, ids, soft, w, cutlass.Float32(0))
                selected &= selected - cutlass.Uint32(1)



@cute.kernel
def _mixed_rows(Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId,
                Work, coefficients, headers, scalars, status, caps, columns, running0, running1,
                soft0, soft1, terminal):
    block, w = cute.arch.block_idx()[0:2]
    tid = cute.arch.thread_idx()[0]
    thread = block * 128 + tid
    lane = tid % 32
    ns = cute.size(soft0, mode=[1])
    I = leading_slice(headers, w)
    if status[w, 2] == 0:
        _initialize_rows(JointNext, JointPrevious, Work, running0, running1, w, thread)
        for v in cutlass.range(thread, ns, 128 * cute.arch.grid_dim()[0]):
            soft0[w, v], soft1[w, v] = 0.0, caps[w, v]
        # The affine path has one independent fraction per moving body.
        # DAT has already evaluated full support motion (including shear)
        # and reduced every plane limit to its owner's minimum fraction.
        nb = cute.size(columns, mode=[0])
        nv = cute.size(caps, mode=[1]) - nb
        count = I[Field.candidate_count]
        for entry in cutlass.range(block * 4 + tid // 32, nb + 4 * count, 4 * cute.arch.grid_dim()[0]):
            ids, = local_arrays(1, (2,), cutlass.Int32)
            soft, = local_arrays(1, (2,), cutlass.Float32)
            for h in cutlass.range_constexpr(2):
                ids[h], soft[h] = 0, 0.0
            bound = cutlass.Float32(0)
            nq = cute.size(JointPrevious, mode=[1])
            valid = cutlass.Boolean(False)
            if entry < nb:
                # Apply the safety margin in scene length units.
                scale = scalars[w, I[Field.length_scale]]
                cap = caps[w, nv + entry]
                bound = cute.math.mul(cap, scale, rounding=cute.math.RoundingMode.DOWN)
                valid = columns[entry] >= 0 and cap < 1
                ids[0], soft[0] = columns[entry], scale
            else:
                pair, side = (entry - nb) // 4, (entry - nb) % 4
                base = I[Field.dat_candidates] + 5 * pair
                vt = I[base] == 0
                left = 0 if vt else side // 2
                right = min(3, side + 1) if vt else 2 + side % 2
                # VT includes a shape against all three triangle vertices.
                # EE includes four endpoint pairs, also used by shape pairs.
                has_body = cutlass.Boolean(False)
                for h in cutlass.range_constexpr(2):
                    index = left if h == 0 else right
                    vertex = I[base + 1 + index]
                    owner = I[I[Field.vertex_body] + vertex]
                    closing = -coefficients[w, pair, 4 + index]
                    if owner >= 0:
                        has_body = True
                        column = columns[owner]
                        if column >= 0:
                            ids[h], soft[h] = column, closing
                    else:
                        ids[h], soft[h] = nq + vertex, closing
                # Intermediate point/point rows run in the active-pair pass.
                duplicate = not vt and side != 0 and I[base + 1] == I[base + 2] and I[base + 3] == I[base + 4]
                valid = (has_body or terminal != 0) and (not vt or side < 3) and not duplicate
                bound = cute.math.mul(scalars[w, I[Field.dat_gamma]], coefficients[w, pair, side],
                                      rounding=cute.math.RoundingMode.DOWN)
            if valid and lane == 0:
                limit = _contact_budget(headers, scalars, w, bound)
                # Preserve LP endpoint order. Jacobi accumulates bodies in
                # ascending column order before applying point contributions.
                if terminal == 0:
                    if ids[0] == ids[1] and ids[0] < nq:
                        soft[0] += soft[1]
                        soft[1] = 0.
                    if ids[0] > ids[1]:
                        ids[0], ids[1] = ids[1], ids[0]
                        soft[0], soft[1] = soft[1], soft[0]
                closing = max(soft[0], 0.) + max(soft[1], 0.)
                if closing > limit:
                    row = cute.arch.atomic_add(Rows.iterator + w * Rows.stride[0], 1)
                    if row < cute.size(Bound, mode=[1]):
                        Bound[w, row] = limit
                        for h in cutlass.range_constexpr(2):
                            SoftId[w, row, h], Soft[w, row, h] = ids[h], soft[h]
                        if terminal == 0:
                            joint = cutlass.Float32(0)
                            for h in cutlass.range_constexpr(2):
                                if ids[h] < nq:
                                    joint += max(soft[h], 0.)
                            theta = joint / closing
                            norm = cutlass.Float32(1e-30)
                            for h in cutlass.range_constexpr(2):
                                raw = soft[h] if ids[h] < nq else cutlass.Float32(0)
                                Raw[_joint_index(w, h, row)] = raw
                                if ids[h] < nq:
                                    Soft[w, row, h] = 0.
                                soft[h] = max(raw, 0.) - theta * max(-raw, 0.)
                                norm = max(norm, abs(soft[h]))
                            for h in cutlass.range_constexpr(2):
                                Local[_joint_index(w, h, row)] = soft[h] / norm
                            factor = theta / norm
                            Scale[w, row, 0], Scale[w, row, 1] = factor, closing
                            Budget[w, row] = factor * limit
                    else:
                        cute.arch.atomic_or(status.iterator + w * status.stride[0] + 2, cutlass.Int32(1))


@variants(())
@cute.jit
def mixed_rows(Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor,
               Local: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor,
               Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor,
               candidates_Coefficients: cute.Tensor, candidates_I: cute.Tensor,
               integration_scalars: cute.Tensor, integration_status: cute.Tensor,
               iteration_Caps: cute.Tensor, columns: cute.Tensor, running0: cute.Tensor,
               running1: cute.Tensor, soft0: cute.Tensor, soft1: cute.Tensor,
               terminal: cutlass.Int32, stream: cuda.CUstream):
    _mixed_rows(Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId,
                Work, candidates_Coefficients, candidates_I, integration_scalars, integration_status,
                iteration_Caps, columns, running0, running1, soft0, soft1, terminal).launch(
        grid=[128, cute.size(Local, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _primitive(Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Local: cute.Tensor, Path: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_I: cute.Tensor, integration_integers: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, plane_table: cute.Tensor, rigid_anchor: cute.Tensor, running0: cute.Tensor, running1: cute.Tensor, candidates_Coefficients, columns):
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
            # Handle a second warp of motion columns.
            tail, = local_arrays(1)
            for j in cutlass.range_constexpr(3):
                tail[j] = 0.0
                if lane + 32 < cute.size(Path, mode=[2]):
                    for i in cutlass.range_constexpr(3):
                        tail[j] += Path[w, body, lane + 32, 3 + 3*j + i] * normal[i]
            norm_tail = cute.math.sqrt(dot(tail, tail))
            total = cute.arch.warp_reduction_sum(norm_v + norm_tail)
            extra = cutlass.Float32(0)
            if lane + 32 < cute.size(Path, mode=[2]):
                extra = -_point_motion(Path, w, body, lane + 32, center, normal) + radius * (
                    dot(u, tail) + 0.5 * total * norm_tail) / max(norm, 1e-30)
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
            # Rigid-only rows have no soft ids. Use them for the stable
            # (kind, source) order of the terminal simplex.
            ids[0], ids[1] = 0, entry
            bound = integration_scalars[
                w, integers[Field.dat_gamma]
            ] * max(gap - allowance, 0.0)
            _store_row(Bound, Budget, Local, Raw, Rows, Scale, Soft, SoftId, candidates_I, integration_scalars, integration_status, raw, bound, ids, soft, w, extra)

    if cutlass.const_expr(columns is not None):
        # A rigid pair duplicates both supports in the EE record. One row
        # suffices because each body has one maximal-path motion fraction.
        I = leading_slice(candidates_I, w)
        for pair in cutlass.range(block * 4 + tid // 32, I[Field.candidate_count],
                                  cute.arch.grid_dim()[0] * 4):
            base = I[Field.dat_candidates] + 5 * pair
            a = I[I[Field.vertex_body] + I[base + 1]]
            b = I[I[Field.vertex_body] + I[base + 3]]
            raw = cutlass.Float32(0)
            if lane == columns[a]:
                raw -= candidates_Coefficients[w, pair, 4]
            if lane == columns[b]:
                raw -= candidates_Coefficients[w, pair, 6]
            bound = integration_scalars[w, I[Field.dat_gamma]] * candidates_Coefficients[w, pair, 0]
            ids, = local_arrays(1, (2,), cutlass.Int32)
            soft, = local_arrays(1, (2,), cutlass.Float32)
            for i in cutlass.range_constexpr(2):
                ids[i], soft[i] = -1, 0.0
            ids[0], ids[1] = I[base + 1] + 1, I[base + 3]
            _store_row(Bound, Budget, Local, Raw, Rows, Scale, Soft, SoftId,
                       candidates_I, integration_scalars, integration_status, raw,
                       bound, ids, soft, w, cutlass.Float32(0))


@cute.kernel
def _coverage(Path: cute.Tensor, columns: cute.Tensor, integration_displacement: cute.Tensor, integration_integers: cute.Tensor, rigid_curve: cute.Tensor, rigid_points: cute.Tensor, search_data_coverage: cute.Tensor):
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
            # A maximal path has exactly one nonzero column per moving body.
            # Static owners contribute a zero interval.
            column = columns[owner]
            if column >= 0:
                for k in cutlass.range_constexpr(3):
                    value = cutlass.Float32(Path[w, owner, column, k])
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
def _set_propagation_active(handle, running, integration_status, block, w):
    if handle != 0 and block == 0 and w == 0 and cute.arch.thread_idx()[0] == 0:
        active = cutlass.Boolean(False)
        for world in cutlass.range(cute.size(running, mode=[0])):
            active = active or (
                cutlass.Int32(running[world]) != 0
                and integration_status[world, 2] == 0
            )
        set_conditional(cutlass.Uint64(handle), cutlass.Uint32(active))


@cute.kernel
def _propagate(compact: cutlass.Constexpr, Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Local: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_Active: cute.Tensor, candidates_ActiveCount: cute.Tensor, candidates_Coefficients: cute.Tensor, candidates_I: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, running: cute.Tensor, next_running: cute.Tensor, accepted_soft: cute.Tensor, factors: cute.Tensor, nq: cutlass.Int32, jobs: cutlass.Int32, handle: cutlass.Int64 = cutlass.Int64(0)):
    block, w = cute.arch.block_idx()[0:2]
    _set_propagation_active(handle, running, integration_status, block, w)
    _offer(compact, Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, running, next_running, accepted_soft, factors, nq, jobs, False)


@cute.jit
def _propagate_caps(caps, frozen, previous, w, lane, nq, nnz, positives, pos, neg, a, b, rhs):
    sweep, changing = cutlass.Int32(0), cutlass.Boolean(True)
    while sweep < nq and changing:
        contracted = cutlass.Boolean(False)
        if lane < nq:
            frozen[lane] = caps[lane]
        cute.arch.sync_threads()
        if nnz <= 2 and positives == 1 and (sweep == 0 or b > 0):
            limit = binary_bound(a, b, rhs, frozen[neg], False)
            if limit < frozen[pos]:
                proposed = max(limit, previous[w, pos])
                contracted = proposed < frozen[pos]
                cute.arch.atomic_fmin(caps.iterator + pos, proposed)
        # A fixed point of the simultaneous bounds stays fixed.
        changing = block_any(contracted)
        sweep += 1


@cute.jit
def _body_column(compact: cutlass.Constexpr, ids, w, row, slot, nq):
    # A point slot has zero body coefficient and needs a safe dummy load.
    column = slot
    if cutlass.const_expr(compact):
        column = min(ids[w, row, slot], nq - 1)
    return column


@cute.jit
def _offer(compact: cutlass.Constexpr, Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, running, next_running, accepted_soft, factors, nq, jobs, points_only: cutlass.Constexpr, cache=None, initial=None):
    size = cutlass.Int32(2) if cutlass.const_expr(compact) else nq
    point_offset = nq if cutlass.const_expr(compact) else cutlass.Int32(0)
    block, w = cute.arch.block_idx()[0:2]
    enabled = cutlass.Int32(running[w]) != 0 and integration_status[w, 2] == 0
    if block == 0 and cute.arch.thread_idx()[0] == 0:
        next_running[w] = 0
    if enabled:
        if block == 0 and not points_only:
            lane = cute.arch.thread_idx()[0]
            smem = SmemAllocator()
            caps = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)))
            frozen = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)))
            reject = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
            if cutlass.const_expr(cache is None):
                keys = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1 if points_only else BLOCK_THREADS,)))
                heads = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1 if points_only else 256,)))
            else:
                records, limits, keys, heads = cache
            if lane < nq:
                caps[lane] = 1.0
            if lane == 0:
                reject[0] = cutlass.Int32(Rows[w] > BLOCK_THREADS)
            cute.arch.sync_threads()
            if Rows[w] <= BLOCK_THREADS and Rows[w] > 0:
                pos, neg = cutlass.Int32(0), cutlass.Int32(0)
                a, b, rhs = cutlass.Float32(0), cutlass.Float32(0), cutlass.Float32(0)
                nnz = cutlass.Int32(0)
                positives = cutlass.Int32(0)
                down = cute.math.RoundingMode.DOWN
                up = cute.math.RoundingMode.UP
                if lane < Rows[w]:
                    rhs = Budget[w, lane]
                classify = cutlass.Boolean(True)
                if cutlass.const_expr(cache is not None):
                    classify = initial
                if classify:
                    if lane < Rows[w]:
                        for slot in cutlass.range(size):
                            j = _body_column(compact, SoftId, w, lane, slot, nq)
                            c = cutlass.Float32(Local[_joint_index(w, slot, lane)])
                            if c > 0:
                                if positives == 1:
                                    neg, b = pos, a
                                positives += 1
                                pos, a = j, c
                            if c < 0:
                                neg, b = j, -c
                            if c != 0:
                                nnz += 1
                    if cutlass.const_expr(cache is not None):
                        records[0] = pos | (neg << 6) | (nnz << 12) | (positives << 19)
                        records[1] = a.bitcast(cutlass.Int32)
                        records[2] = b.bitcast(cutlass.Int32)
                else:
                    if cutlass.const_expr(cache is not None):
                        code = records[0]
                        pos, neg = code & 63, (code >> 6) & 63
                        nnz, positives = (code >> 12) & 127, code >> 19
                        a, b = records[1].bitcast(cutlass.Float32), records[2].bitcast(cutlass.Float32)
                if cutlass.const_expr(not points_only):
                    # Match reverse implications by ordered column pair. Products
                    # of the FP32 coefficients are exact in FP64.
                    paired = nnz == 2 and positives == 1
                    shared = nnz == 2 and positives == 2
                    # Group both orientations by unordered column pair.
                    # Hash collisions are filtered by the full directed key.
                    lo, hi = min(pos, neg), max(pos, neg)
                    bucket = (hi * 67 + lo) & 255
                    shared_key = nq * nq + hi * nq + lo
                    build = cutlass.Boolean(True)
                    if cutlass.const_expr(cache is not None):
                        build = initial
                    if build:
                        for i in cutlass.range(lane, 256, cute.arch.block_dim()[0]):
                            heads[i] = -1
                        cute.arch.sync_threads()
                        if paired or shared:
                            key = pos * nq + neg if paired else shared_key
                            prev = cute.arch.atomic_exch(heads.iterator + bucket, lane)
                            # 1024 rows plus the end marker fit in eleven bits.
                            keys[lane] = (key << 11) | (prev + 1)
                        cute.arch.sync_threads()
                    if paired:
                        reuse = cutlass.Boolean(False)
                        fixed = cutlass.Boolean(False)
                        limit = cutlass.Float64(1)
                        if cutlass.const_expr(cache is not None):
                            # After the first commit the RHS of joint-only rows
                            # is exactly Bound * Scale. Mixed rows always refresh.
                            if not initial:
                                limit = cutlass.Float64(limits[0])
                                reuse = limit >= 0
                                fixed = Soft[w, lane, 0] == 0 and Soft[w, lane, 1] == 0
                        if not reuse:
                            limit = cutlass.Float64(1)
                            other = cutlass.Int32(heads[bucket])
                            while other >= 0:
                                entry = keys[other]
                                match = entry >> 11
                                if match == neg * nq + pos or match == shared_key:
                                    if cutlass.const_expr(cache is not None):
                                        fixed = fixed and Soft[w, other, 0] == 0 and Soft[w, other, 1] == 0
                                    first, second = neg, pos
                                    if cutlass.const_expr(compact):
                                        # A matching key guarantees both columns are present.
                                        first, second = cutlass.Int32(neg > pos), cutlass.Int32(pos > neg)
                                    c = cutlass.Float64(Local[_joint_index(w, first, other)])
                                    d = -cutlass.Float64(Local[_joint_index(w, second, other)])
                                    limit = min(limit, eliminate_pair(
                                        cutlass.Float64(a), cutlass.Float64(b), cutlass.Float64(rhs),
                                        c, d, cutlass.Float64(Budget[w, other]), True))
                                other = (entry & 2047) - 1
                            if cutlass.const_expr(cache is not None):
                                limits[0] = cutlass.Float32(limit) if fixed and limit >= 0 else cutlass.Float32(-1)
                        if limit < 1:
                            cute.arch.atomic_fmin(caps.iterator + pos, max(JointPrevious[w, pos], cutlass.Float32(limit)))
                    cute.arch.sync_threads()
                _propagate_caps(caps, frozen, JointPrevious, w, lane, nq, nnz, positives, pos, neg, a, b, rhs)
                if cutlass.const_expr(not points_only):
                    # A shared budget is not an implication. Back-substitute
                    # at the propagated corner, preserving the cheaper column.
                    if lane < nq:
                        frozen[lane] = caps[lane]
                    cute.arch.sync_threads()
                    changed = cutlass.Boolean(False)
                    if nnz == 2 and positives == 2:
                        x, y = (pos, neg) if a <= b else (neg, pos)
                        low, high = min(a, b), max(a, b)
                        ycap = max(JointPrevious[w, y], binary_bound(high, -low, rhs, frozen[x], False))
                        if ycap < frozen[y]:
                            cute.arch.atomic_fmin(caps.iterator + y, ycap)
                            changed = cutlass.Boolean(True)
                        xcap = max(JointPrevious[w, x], binary_bound(low, -high, rhs, JointPrevious[w, y], False))
                        if xcap < frozen[x]:
                            cute.arch.atomic_fmin(caps.iterator + x, xcap)
                            changed = cutlass.Boolean(True)
                    if block_any(changed):
                        _propagate_caps(caps, frozen, JointPrevious, w, lane, nq, nnz, positives, pos, neg, a, b, rhs)
                if lane < Rows[w]:
                    # Certify every row, including those omitted from tightening.
                    residual = -rhs
                    if nnz <= 2 and positives == 1:
                        budget = cute.math.fma(b, caps[neg], rhs, rounding=down)
                        residual = cute.math.fma(a, caps[pos], -budget, rounding=up)
                    else:
                        for slot in cutlass.range(size):
                            j = _body_column(compact, SoftId, w, lane, slot, nq)
                            residual = cute.math.fma(Local[_joint_index(w, slot, lane)], caps[j], residual, rounding=up)
                    if not (residual <= 0):
                        cute.arch.atomic_or(reject.iterator, cutlass.Int32(1))
                cute.arch.sync_threads()
            if reject[0] != 0:
                # Share residual slack among closing columns. Opening columns
                # contribute only their already accepted motion in this sweep.
                if lane < nq:
                    frozen[lane] = JointPrevious[w, lane]
                    caps[lane] = 1.0
                cute.arch.sync_threads()
                for row in cutlass.range(lane, Rows[w], BLOCK_THREADS):
                    slack = cutlass.Float32(Budget[w, row])
                    demand = cutlass.Float32(0)
                    for slot in cutlass.range(size):
                        j = _body_column(compact, SoftId, w, row, slot, nq)
                        c = cutlass.Float32(Local[_joint_index(w, slot, row)])
                        slack = cute.math.fma(-c, frozen[j], slack, rounding=cute.math.RoundingMode.DOWN)
                        remaining = cute.math.add(1.0, -frozen[j], rounding=cute.math.RoundingMode.UP)
                        demand = cute.math.fma(max(c, 0.0), remaining, demand, rounding=cute.math.RoundingMode.UP)
                    if demand > 0 and slack < demand:
                        step = cute.math.div(max(slack, 0.0), demand, rounding=cute.math.RoundingMode.DOWN)
                        for slot in cutlass.range(size):
                            j = _body_column(compact, SoftId, w, row, slot, nq)
                            if Local[_joint_index(w, slot, row)] > 0:
                                room = cute.math.add(1.0, -frozen[j], rounding=cute.math.RoundingMode.DOWN)
                                limit = cute.math.fma(step, room, frozen[j], rounding=cute.math.RoundingMode.DOWN)
                                cute.arch.atomic_fmin(caps.iterator + j, limit)
                cute.arch.sync_threads()
            if lane < nq:
                JointNext[w, lane] = caps[lane]
        if block != 0:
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
                                safe = pair_fraction(ca, cb, candidates_Coefficients[w, e, h], za, zb,
                                              integration_scalars[w, integers[Field.dat_gamma]])
                                for endpoint in cutlass.range_constexpr(2):
                                    v, c = (va, ca) if endpoint == 0 else (vb, cb)
                                    if c < 0:
                                        limit = safe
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
                                v = cutlass.Int32(SoftId[w, r, h] - point_offset)
                                old = cutlass.Float32(accepted_soft[w, v])
                                budget = cutlass.Float32(Bound[w, r])
                                down = cute.math.RoundingMode.DOWN
                                for slot in cutlass.range(size):
                                    j = _body_column(compact, SoftId, w, r, slot, nq)
                                    c = cutlass.Float32(Raw[_joint_index(w, slot, r)])
                                    z = cutlass.Float32(JointPrevious[w, j])
                                    # Equal shares cancel. Transfer only the difference
                                    # in accepted motion between the closing parties.
                                    delta = cute.math.add(old, -z, rounding=down) if c > 0 else z
                                    budget = cute.math.fma(abs(c), delta, budget, rounding=down)
                                for k in cutlass.range_constexpr(2):
                                    if k != h and Soft[w, r, k] != 0:
                                        c = cutlass.Float32(Soft[w, r, k])
                                        z = cutlass.Float32(accepted_soft[w, SoftId[w, r, k] - point_offset])
                                        delta = cute.math.add(old, -z, rounding=down) if c > 0 else z
                                        budget = cute.math.fma(abs(c), delta, budget, rounding=down)
                                limit = min(1.0, cute.math.div(budget, Scale[w, r, 1], rounding=down))
                                cute.arch.atomic_fmin(factors.iterator + cute.crd2idx((w, v), factors.layout), max(old, limit))


@cute.kernel
def _finish(compact: cutlass.Constexpr, Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_I: cute.Tensor, integration_factors: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, iteration_Caps: cute.Tensor, running: cute.Tensor, next_running: cute.Tensor, accepted_soft: cute.Tensor, factors: cute.Tensor, nq: cutlass.Int32, jobs: cutlass.Int32):
    _commit(compact, Bound, Budget, JointNext, JointPrevious, Raw, Rows, Scale, Soft, SoftId, Work, candidates_I, integration_factors, integration_scalars, integration_status, iteration_Caps, running, next_running, accepted_soft, factors, nq, jobs, 128)


@cute.jit
def _commit(compact: cutlass.Constexpr, Bound, Budget, JointNext, JointPrevious, Raw, Rows, Scale, Soft, SoftId, Work, candidates_I, integration_factors, integration_scalars, integration_status, iteration_Caps, running, next_running, accepted_soft, factors, nq, jobs, width: cutlass.Constexpr):
    size = cutlass.Int32(2) if cutlass.const_expr(compact) else nq
    point_offset = nq if cutlass.const_expr(compact) else cutlass.Int32(0)
    block, w = cute.arch.block_idx()[0:2]
    if cutlass.Int32(running[w]) != 0 and integration_status[w, 2] == 0:
        lane = cute.arch.thread_idx()[0]
        changed, failed = cutlass.Boolean(False), cutlass.Boolean(False)
        for tile in cutlass.range(cute.ceil_div(cutlass.Int32(Rows[w]), width * jobs)):
            r = (tile * jobs + block) * width + lane
            if r < cutlass.Int32(Rows[w]):
                acc = cutlass.Float32(-cutlass.Float32(Bound[w, r]))
                upper = cutlass.Float32(-cutlass.Float32(Bound[w, r]))
                closing, used = cutlass.Float32(0), cutlass.Float32(0)
                for slot in cutlass.range(size):
                    j = _body_column(compact, SoftId, w, r, slot, nq)
                    coefficient = Raw[_joint_index(w, slot, r)]
                    fraction_j = JointNext[w, j]
                    positive = max(0.0, coefficient)
                    closing += positive
                    used = cute.math.fma(positive, fraction_j, used)
                    acc = cute.math.fma(
                        coefficient, fraction_j, acc
                    )
                    upper = cute.math.fma(
                        coefficient,
                        fraction_j,
                        upper,
                        rounding=cute.math.RoundingMode.UP,
                    )
                next_budget = cutlass.Float32(cutlass.Float32(Bound[w, r])
                )
                for h in cutlass.range_constexpr(2):
                    if cutlass.Float32(Soft[w, r, h]) != 0:
                        value = factors[w, SoftId[w, r, h] - point_offset]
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
                    if closing > 0:
                        fraction = used / closing
                        for h in cutlass.range_constexpr(2):
                            if Soft[w, r, h] > 0:
                                accepted = factors[w, SoftId[w, r, h] - point_offset]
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
                    failed = cutlass.Boolean(True)
                elif not cute.math.isfinite(upper) or upper > allowance:
                    # Resolve cancellation only when the inexpensive
                    # directed interval cannot certify this row.
                    hi = cutlass.Float32(-cutlass.Float32(Bound[w, r]))
                    correction = cutlass.Float32(0)
                    finite = cutlass.Boolean(True)
                    for slot in cutlass.range(size + 2):
                        coefficient = cutlass.Float32(0)
                        term_value = cutlass.Float32(0)
                        if slot < size:
                            j = _body_column(compact, SoftId, w, r, slot, nq)
                            coefficient = cutlass.Float32(Raw[_joint_index(w, slot, r)])
                            term_value = JointNext[w, j]
                        else:
                            h = slot - size
                            coefficient = cutlass.Float32(Soft[w, r, h])
                            if coefficient != 0:
                                term_value = factors[
                                    w, SoftId[w, r, h] - point_offset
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
                        failed = cutlass.Boolean(True)
        for tile in cutlass.range(
            cute.ceil_div(cute.size(accepted_soft, mode=[1]), width * jobs)
        ):
            v = (tile * jobs + block) * width + lane
            if v < cute.size(accepted_soft, mode=[1]):
                if abs(cutlass.Float32(factors[w, v]) - cutlass.Float32(accepted_soft[w, v])) >= 1e-12:
                    changed = cutlass.Boolean(True)
                integration_factors[w, v] = cutlass.Float32(factors[w, v])
                accepted_soft[w, v] = iteration_Caps[w, v]
        if block == 0 and lane < nq:
            value = cutlass.Float32(JointNext[w, lane])
            if (
                not cute.math.isfinite(value)
                or value < cutlass.Float32(JointPrevious[w, lane]) - 1e-10
                or value > 1 + 1e-10
            ):
                failed = cutlass.Boolean(True)
            if abs(value - cutlass.Float32(JointPrevious[w, lane])) >= 1e-12:
                changed = cutlass.Boolean(True)
            JointPrevious[w, lane] = value
        changes = cute.arch.vote_ballot_sync(changed)
        errors = cute.arch.vote_ballot_sync(failed)
        if lane % 32 == 0:
            if changes != 0:
                cute.arch.atomic_or(next_running.iterator + w * cute.get(next_running.stride, mode=[0]), cutlass.Int32(1))
            if errors != 0:
                cute.arch.atomic_or(integration_status.iterator + w * cute.get(integration_status.stride, mode=[0]) + 2 * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(32))
        if lane == 0:
            if block == 0:
                Work[w, 0] = cutlass.Int32(Work[w, 0]) + 1
                if cutlass.Int32(Work[w, 3]) != 0:
                    cute.arch.atomic_or(integration_status.iterator + w * cute.get(integration_status.stride, mode=[0]) + 2 * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(32))



@variants(())
@cute.jit
def publish(
    JointPrevious: cute.Tensor,
    Path: cute.Tensor,
    columns: cute.Tensor,
    integration_status: cute.Tensor,
    rigid_anchor: cute.Tensor,
    stream: cuda.CUstream,
):
    _publish(JointPrevious, Path, columns, integration_status, rigid_anchor).launch(grid=[cute.ceil_div(cute.size(Path, mode=[1]) * 12, 128), cute.size(Path, mode=[0]), 1], block=[128, 1, 1], stream=stream)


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


@variants((False,), (True,))
@cute.jit
def primitive(
    pairs: cutlass.Constexpr,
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
    candidates_Coefficients: cute.Tensor,
    columns: cute.Tensor,
    primitive_count: cutlass.Int32,
    stream: cuda.CUstream,
):
    _primitive(Bound, Budget, JointNext, JointPrevious, Local, Path, Raw, Rows, Scale, Soft, SoftId, Work, candidates_I, integration_integers, integration_scalars, integration_status, plane_table, rigid_anchor, running0, running1, candidates_Coefficients if pairs else None, columns if pairs else None).launch(grid=[max(8 if pairs else 1, cute.ceil_div(2 * primitive_count * cute.size(plane_table, mode=[1]), 4)), cute.size(Local, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def coverage(
    Path: cute.Tensor,
    columns: cute.Tensor,
    integration_displacement: cute.Tensor,
    integration_integers: cute.Tensor,
    rigid_curve: cute.Tensor,
    rigid_points: cute.Tensor,
    search_data_coverage: cute.Tensor,
    stream: cuda.CUstream,
):
    _coverage(Path, columns, integration_displacement, integration_integers, rigid_curve, rigid_points, search_data_coverage).launch(grid=[cute.ceil_div(cute.size(integration_displacement, mode=[1]), 128), cute.size(integration_displacement, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@variants((False,), (True,))
@cute.jit
def propagate(
    compact: cutlass.Constexpr,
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
    jobs: cutlass.Int32,
    handle: cutlass.Int64,
    stream: cuda.CUstream,
):
    _propagate(compact, Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, Work, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, running, next_running, accepted_soft, factors, nq, jobs, handle).launch(grid=[1 + (jobs if cute.size(accepted_soft, mode=[1]) > 0 else 0), cute.size(Local, mode=[0]), 1], block=[1024, 1, 1], stream=stream)


@variants((False,), (True,))
@cute.jit
def finish(
    compact: cutlass.Constexpr,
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
    _finish(compact, Bound, Budget, JointNext, JointPrevious, Raw, Rows, Scale, Soft, SoftId, Work, candidates_I, integration_factors, integration_scalars, integration_status, iteration_Caps, running, next_running, accepted_soft, factors, nq, jobs).launch(grid=[jobs, cute.size(Raw, mode=[0]), 1], block=[128, 1, 1], stream=stream)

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
        result = cutlass.Float32(Local[_joint_index(w, column, row)])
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
                    acc = cute.math.add(acc, cutlass.Float32(Local[_joint_index(w, j, row)]), rounding=cute.math.RoundingMode.UP)
                    if cutlass.Float32(Local[_joint_index(w, j, row)]) > 0:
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
                                coefficient = cutlass.Float32(Local[_joint_index(w, j, constraint)])
                                slack = cute.math.fma(-coefficient, updated[j], slack)
                                magnitude += abs(coefficient * updated[j])
                                row_norm += abs(coefficient)
                                rate = cute.math.fma(coefficient, direction[j], rate)
                            if slack <= 0:
                                # Recover cancellation before treating the row as tight.
                                high = cutlass.Float32(budget[constraint])
                                correction = cutlass.Float32(0)
                                for j in cutlass.range(nq):
                                    coefficient = -cutlass.Float32(Local[_joint_index(w, j, constraint)])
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
def _primal_propagate(Basis: cute.Tensor, BasisBudget: cute.Tensor, BasisInverse: cute.Tensor, Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Local: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_Active: cute.Tensor, candidates_ActiveCount: cute.Tensor, candidates_Coefficients: cute.Tensor, candidates_I: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, running: cute.Tensor, next_running: cute.Tensor, accepted_soft: cute.Tensor, factors: cute.Tensor, nq: cutlass.Int32, save_basis: cutlass.Boolean, jobs: cutlass.Int32, handle: cutlass.Int64 = cutlass.Int64(0)):
    block, w = cute.arch.block_idx()[0:2]
    _set_propagation_active(handle, running, integration_status, block, w)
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
            _offer(False, Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, running, next_running, accepted_soft, factors, nq, jobs, True)


@variants(())
@cute.jit
def primal_propagate(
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
    _primal_propagate(Basis, BasisBudget, BasisInverse, Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, Work, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, running, next_running, accepted_soft, factors, nq, save_basis, jobs, handle).launch(grid=[jobs + 1, cute.size(Local, mode=[0]), 1], block=[1024, 1, 1], stream=stream)


@cute.kernel
def _resident(
    width: cutlass.Constexpr,
    compact: cutlass.Constexpr,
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
    jobs: cutlass.Int32,
    integration_factors: cute.Tensor,
    iteration_Caps: cute.Tensor,
    passes: cutlass.Int32,
):
    from enjade.solver.pcg import _grid_sync

    # Single-world cooperative grid. The original offer and commit arithmetic
    # is retained, including the alternating conservative point caps.
    mem = SmemAllocator()
    # Classification and fixed pair limits are private to their row lane.
    # Only the reverse index is queried by other threads.
    records = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
    limits = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    keys = mem.allocate_tensor(cutlass.Int32, cute.make_layout((BLOCK_THREADS,)))
    heads = mem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)))
    step = cutlass.Int32(0)
    # With no limiting rows or active point pairs, the plane caps and unit
    # body fractions are already feasible. No inter-block reduction is needed.
    if cute.size(accepted_soft, mode=[1]) > 0 and Rows[0] == 0 and candidates_ActiveCount[0] == 0:
        idx = cute.arch.block_idx()[0] * width + cute.arch.thread_idx()[0]
        if idx < nq:
            JointPrevious[0, idx] = 1.0
        for v in cutlass.range(idx, cute.size(accepted_soft, mode=[1]), width * cute.arch.grid_dim()[0]):
            integration_factors[0, v] = iteration_Caps[0, v]
        step = passes
    while step < passes and running[0] != 0 and integration_status[0, 2] == 0:
        for phase in cutlass.range_constexpr(2):
            old = running if phase == 0 else next_running
            new = next_running if phase == 0 else running
            src = accepted_soft if phase == 0 else factors
            dst = factors if phase == 0 else accepted_soft
            _offer(compact, Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, old, new, src, dst, nq, jobs, False, (records, limits, keys, heads), step + phase == 0)
            if cutlass.const_expr(width == BLOCK_THREADS):
                _grid_sync()
            else:
                cute.arch.sync_threads()
            _commit(compact, Bound, Budget, JointNext, JointPrevious, Raw, Rows, Scale, Soft, SoftId, Work, candidates_I, integration_factors, integration_scalars, integration_status, iteration_Caps, old, new, src, dst, nq, jobs + 1, width)
            if cutlass.const_expr(width == BLOCK_THREADS):
                _grid_sync()
            else:
                cute.arch.sync_threads()
        step += 2


@variants(*((width, compact) for width in (128, 256, 512, 1024) for compact in (False, True)))
@cute.jit
def resident(
    width: cutlass.Constexpr,
    compact: cutlass.Constexpr,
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
    jobs: cutlass.Int32,
    integration_factors: cute.Tensor,
    iteration_Caps: cute.Tensor,
    passes: cutlass.Int32,
    stream: cuda.CUstream,
):
    _resident(width, compact, Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, Work, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, running, next_running, accepted_soft, factors, nq, jobs, integration_factors, iteration_Caps, passes).launch(
        grid=[jobs + 1, 1, 1], block=[width, 1, 1], cooperative=width == BLOCK_THREADS,
        min_blocks_per_mp=1, stream=stream)


def aot_exports():
    return kernel_exports("model_joint_block", publish, maximal_path, rows, mixed_rows, primitive, coverage, propagate, finish, resident, primal_propagate)


def aot_arguments(function, choices):
    ranks = iter({
        maximal_path: (4, 1, 1, 3, 3),
        publish: (2, 4, 1, 2, 3),
        rows: (2, 2, 2, 2, 3, 4, 3, 1, 3, 3, 3, 2, 3, 3, 2, 3, 3, 2, 2, 2, 3, 3, 1, 1, 2, 2),
        mixed_rows: (2, 2, 2, 2, 3, 3, 1, 3, 3, 3, 2, 3, 2, 2, 2, 2, 1, 1, 1, 2, 2),
        primitive: (2, 2, 2, 2, 3, 4, 3, 1, 3, 3, 3, 2, 2, 2, 2, 2, 3, 3, 1, 1, 3, 1),
        coverage: (4, 1, 3, 2, 3, 3, 3),
        resident: (2, 2, 2, 2, 3, 3, 1, 3, 3, 3, 2, 2, 1, 3, 2, 2, 2, 1, 1, 2, 2, 2, 2),
        propagate: (2, 2, 2, 2, 3, 3, 1, 3, 3, 3, 2, 2, 1, 3, 2, 2, 2, 1, 1, 2, 2),
        primal_propagate: (2, 2, 3, 2, 2, 2, 2, 3, 3, 1, 3, 3, 3, 2, 2, 1, 3, 2, 2, 2, 1, 1, 2, 2),
        finish: (2, 2, 2, 2, 3, 1, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2),
    }[function])
    integers = {'Basis', 'columns', 'Work', 'running0', 'candidates_Active', 'running', 'next_running', 'integration_integers', 'SoftId', 'candidates_I', 'running1', 'candidates_ActiveCount', 'integration_status', 'Rows'}

    def layout(name):
        return next(ranks), "i" if name in integers else "f"

    return tensor_arguments(function, choices, layout)
