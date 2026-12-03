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
def _maximal_path(Path: cute.Tensor, Rows: cute.Tensor, columns: cute.Tensor,
                  anchor: cute.Tensor, trial: cute.Tensor):
    at = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    world = cute.arch.block_idx()[1]
    width = cute.size(Path, mode=[2])
    body = at // (width * 12)
    if at == 0:
        Rows[world] = 0
    if body < cute.size(Path, mode=[1]):
        column, axis = (at // 12) % width, at % 12
        value = cutlass.Float32(0)
        if column == columns[body]:
            value = trial[world, body, axis] - anchor[world, body, axis]
        Path[world, body, column, axis] = value


@variants(())
@cute.jit
def maximal_path(Path: cute.Tensor, Rows: cute.Tensor, columns: cute.Tensor,
                 anchor: cute.Tensor, trial: cute.Tensor, stream: cuda.CUstream):
    entries = cute.size(Path, mode=[1]) * cute.size(Path, mode=[2]) * 12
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



@cute.kernel
def _propagate(Bound: cute.Tensor, Budget: cute.Tensor, JointNext: cute.Tensor, JointPrevious: cute.Tensor, Local: cute.Tensor, Raw: cute.Tensor, Rows: cute.Tensor, Scale: cute.Tensor, Soft: cute.Tensor, SoftId: cute.Tensor, Work: cute.Tensor, candidates_Active: cute.Tensor, candidates_ActiveCount: cute.Tensor, candidates_Coefficients: cute.Tensor, candidates_I: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, running: cute.Tensor, next_running: cute.Tensor, accepted_soft: cute.Tensor, factors: cute.Tensor, nq: cutlass.Int32, jobs: cutlass.Int32, handle: cutlass.Int64 = cutlass.Int64(0)):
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
            lane = cute.arch.thread_idx()[0]
            smem = SmemAllocator()
            caps = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)))
            frozen = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)))
            reject = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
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
                    for j in cutlass.range(nq):
                        c = cutlass.Float32(Local[w, j, lane])
                        if c > 0:
                            positives += 1
                            pos, a = j, c
                        if c < 0:
                            neg, b = j, -c
                        if c != 0:
                            nnz += 1
                # Only a two-term implication can contract a column here.
                for sweep in cutlass.range(nq):
                    if lane < nq:
                        frozen[lane] = caps[lane]
                    cute.arch.sync_threads()
                    if nnz <= 2 and positives == 1 and (sweep == 0 or b > 0):
                        bound = cute.math.fma(b, frozen[neg], rhs, rounding=down)
                        limit = cute.math.div(bound, a, rounding=down)
                        if limit < frozen[pos]:
                            cute.arch.atomic_fmin(caps.iterator + pos, max(limit, JointPrevious[w, pos]))
                    cute.arch.sync_threads()
                if lane < Rows[w]:
                    # Certify every row, including those omitted from tightening.
                    residual = -rhs
                    if nnz <= 2 and positives == 1:
                        budget = cute.math.fma(b, caps[neg], rhs, rounding=down)
                        residual = cute.math.fma(a, caps[pos], -budget, rounding=up)
                    else:
                        for j in cutlass.range(nq):
                            residual = cute.math.fma(Local[w, j, lane], caps[j], residual, rounding=up)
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
                    for j in cutlass.range(nq):
                        c = cutlass.Float32(Local[w, j, row])
                        slack = cute.math.fma(-c, frozen[j], slack, rounding=cute.math.RoundingMode.DOWN)
                        remaining = cute.math.add(1.0, -frozen[j], rounding=cute.math.RoundingMode.UP)
                        demand = cute.math.fma(max(c, 0.0), remaining, demand, rounding=cute.math.RoundingMode.UP)
                    if demand > 0 and slack < demand:
                        step = cute.math.div(max(slack, 0.0), demand, rounding=cute.math.RoundingMode.DOWN)
                        for j in cutlass.range(nq):
                            if Local[w, j, row] > 0:
                                room = cute.math.add(1.0, -frozen[j], rounding=cute.math.RoundingMode.DOWN)
                                limit = cute.math.fma(step, room, frozen[j], rounding=cute.math.RoundingMode.DOWN)
                                cute.arch.atomic_fmin(caps.iterator + j, limit)
                cute.arch.sync_threads()
            if lane < nq:
                JointNext[w, lane] = caps[lane]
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
    _propagate(Bound, Budget, JointNext, JointPrevious, Local, Raw, Rows, Scale, Soft, SoftId, Work, candidates_Active, candidates_ActiveCount, candidates_Coefficients, candidates_I, integration_scalars, integration_status, running, next_running, accepted_soft, factors, nq, jobs, handle).launch(grid=[jobs + 1, cute.size(Local, mode=[0]), 1], block=[1024, 1, 1], stream=stream)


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
    for function in (publish, maximal_path, rows, primitive, coverage, propagate, finish):
        yield function, (), "model_joint_block_" + function.__name__

def aot_arguments(function, choices):
    import inspect
    ranks = iter({
        maximal_path: (4, 1, 1, 3, 3),
        publish: (2, 4, 2, 3),
        rows: (2, 2, 2, 2, 3, 4, 3, 1, 3, 3, 3, 2, 3, 3, 2, 3, 3, 2, 2, 2, 3, 3, 1, 1, 2, 2),
        primitive: (2, 2, 2, 2, 3, 4, 3, 1, 3, 3, 3, 2, 2, 2, 2, 2, 3, 3, 1, 1),
        coverage: (4, 3, 2, 3, 3, 3),
        propagate: (2, 2, 2, 2, 3, 3, 1, 3, 3, 3, 2, 2, 1, 3, 2, 2, 2, 1, 1, 2, 2),
        finish: (2, 2, 2, 2, 3, 1, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2),
    }[function])
    integers = {'columns', 'Work', 'running0', 'candidates_Active', 'running', 'next_running', 'integration_integers', 'SoftId', 'candidates_I', 'running1', 'candidates_ActiveCount', 'integration_status', 'Rows'}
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
