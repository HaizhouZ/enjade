# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Search-cache ownership and fixed native call sequences."""
from __future__ import annotations
import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from vertex_lab.aot.backend import warp_bitor
from vertex_lab.aot.declarations import variants
from vertex_lab.common.device import warp_increment
from vertex_lab.common.math import dot
from vertex_lab.common.views import leading_slice, local_arrays, view
from vertex_lab.contact.geometry import mesh_ids, pair_geometry, projected_gap, local_pair_radius, search_bound, shape_pair_eligible, swept_shape_bounds, vertex_shape
from vertex_lab.contact.bvh import diagonal_bounds, update_leaf_dop, body_box_bound, body_box_diagonal
from vertex_lab.contact.views import MotionBoundsData
from vertex_lab.model.body_math import pair_ownership
from vertex_lab.common.fields import Field

@cute.jit
def _retain_row(w, e, primary, *, arg_integration_status: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Counts: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_control: cute.Tensor):
    _cap = cute.size(arg_pages_Raw, mode=[1])
    counters = view(arg_pages_control, (6,), offset=w * 6, dtype=cutlass.Int32)
    group_counts = view(
        arg_pages_Counts,
        (cute.size(arg_pages_Counts, mode=[1]),),
        offset=w * cute.size(arg_pages_Counts, mode=[1]),
        dtype=cutlass.Int32,
    )
    reserved, order = local_arrays(2, (1,), cutlass.Int32)
    warp_increment(counters, 1, reserved)
    warp_increment(group_counts, primary, order)
    row = cutlass.Int32(reserved[0])
    ordinal = cutlass.Int32(order[0])
    if row < _cap:
        for k in cutlass.range_constexpr(4):
            arg_pages_Raw[w, row, k] = cutlass.Int32(arg_pages_Canonical[w, e, k])
        arg_pages_Queue[w, row, 0] = primary
        arg_pages_Queue[w, row, 1] = ordinal
    else:
        cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(5))


@cute.jit
def _pair_dirty(world, kind: cutlass.Constexpr, left, right, result, *, arg_integration_integers: cute.Tensor, arg_pages_vertex_dirty: cute.Tensor):
    _ni = cute.size(arg_integration_integers, mode=[1])
    I = view(
        arg_integration_integers,
        (_ni,),
        offset=world * _ni,
        dtype=cutlass.Int32,
    )
    result[0] = 0
    if kind == 0:
        result[0] = cutlass.Int32(arg_pages_vertex_dirty[world, left])
        for j in cutlass.range_constexpr(3):
            result[0] = max(
                result[0],
                cutlass.Int32(arg_pages_vertex_dirty[
                    world, cutlass.Int32(I[cutlass.Int32(I[Field.surface_tri_indices]) + 3 * right + j])
                ]),
            )
    else:
        for j in cutlass.range_constexpr(2):
            result[0] = max(
                result[0],
                cutlass.Int32(arg_pages_vertex_dirty[
                    world, cutlass.Int32(I[cutlass.Int32(I[Field.surface_edge_indices]) + 4 * left + j + 2])
                ]),
            )
            result[0] = max(
                result[0],
                cutlass.Int32(arg_pages_vertex_dirty[
                    world, cutlass.Int32(I[cutlass.Int32(I[Field.surface_edge_indices]) + 4 * right + j + 2])
                ]),
            )


@cute.jit
def _edge_direction(ids, direction, own_node, node, world, accepted, slack: cutlass.Float32, predict: cutlass.Int32, *, arg_Bounds: cute.Tensor, arg_Tree: cute.Tensor, arg_data_node_dirty: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor):
    _nn = cute.size(arg_Tree, mode=[1])
    _total_nodes = cute.size(arg_data_node_dirty, mode=[1])
    I = leading_slice(arg_integration_integers, world)
    F = leading_slice(arg_integration_scalars, world)
    Q = leading_slice(arg_integration_positions, world)
    Delta = arg_data_search_delta
    target_node = node if direction == 0 else own_node
    dirty = cutlass.Int32(arg_data_node_dirty[
            world, _total_nodes - _nn + target_node
        ])
    for h in cutlass.range_constexpr(2):
        v = cutlass.Int32(ids[2 * direction + h])
        dirty = max(dirty, cutlass.Int32(arg_data_vertex_dirty[world, v]))
    accepted[0] = cutlass.Int32(dirty != 0)
    for k in cutlass.range(3):
        lower = cutlass.Float32(cutlass.Float32(float("inf")))
        upper = cutlass.Float32(-cutlass.Float32(float("inf")))
        for h in cutlass.range_constexpr(2):
            v = cutlass.Int32(ids[2 * direction + h])
            future = (cutlass.Float32(F[cutlass.Int32(I[Field.inertia]) + v * 3 + k]) if predict != 0 else cutlass.Float32(Q[v, k]) + Delta[world, v, k])
            bend = Delta[world, v, 3] if cute.size(Delta, mode=[2]) >= 4 else 0.0
            lower = min(lower, min(cutlass.Float32(Q[v, k]), future) - bend)
            upper = max(upper, max(cutlass.Float32(Q[v, k]), future) + bend)
        margin = cutlass.Float32(arg_integration_settings[world, 1])
        if lower > cutlass.Float32(arg_Bounds[
            world, target_node, 1, k
        ]) + margin + 2 * slack + 1e-6 * max(
            1.0, abs(lower)
        ) or upper < cutlass.Float32(arg_Bounds[
            world, target_node, 0, k
        ]) - margin - 2 * slack - 1e-6 * max(1.0, abs(upper)):
            accepted[0] = 0


@cute.jit
def _separating_gap(kind: cutlass.Constexpr, ids, Q, normal, gap, scale):
    values = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    scale[0] = 1.0
    for h in cutlass.range_constexpr(4):
        values[h] = 0.0
        for k in cutlass.range_constexpr(3):
            values[h] += cutlass.Float32(Q[cutlass.Int32(ids[h]), k]) * normal[k]
            scale[0] = max(cutlass.Float32(scale[0]), abs(cutlass.Float32(Q[cutlass.Int32(ids[h]), k])))
    projected_gap(kind, values, gap)


@cute.jit
def _filter(world, kind: cutlass.Constexpr, left, right, analytic: cutlass.Constexpr, slack: cutlass.Float32, triangles: cutlass.Int32, predict: cutlass.Int32, *, arg_data_Counts: cute.Tensor, arg_data_Queue: cute.Tensor, arg_data_Raw: cute.Tensor, arg_data_cache_motion: cute.Tensor, arg_data_control: cute.Tensor, arg_data_rest: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    integers = leading_slice(arg_integration_integers, world)
    scalars = leading_slice(arg_integration_scalars, world)
    positions = leading_slice(arg_integration_positions, world)
    rest = leading_slice(arg_data_rest, world)
    count = leading_slice(arg_integration_status, world)
    settings = leading_slice(arg_integration_settings, world)
    ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    mesh_ids(integers, kind, left, right, ids)
    radius = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    local_pair_radius(
        kind,
        left,
        right,
        integers,
        arg_data_cache_motion,
        world,
        cutlass.Float32(settings[1]),
        radius,
        analytic=analytic,
    )
    ownership = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
    pair_ownership(integers, ids, ownership)
    eligible = (
        shape_pair_eligible(kind, left, right, integers) if analytic else True
    )
    valid = cutlass.Int32(ownership[0] == 0 and eligible)
    for a in cutlass.range_constexpr(1 if kind == 0 else 2):
        for b in cutlass.range_constexpr(1 if kind == 0 else 2, 4):
            if cutlass.Int32(ids[a]) == cutlass.Int32(ids[b]):
                valid = 0
    if valid != 0 and cutlass.Int32(ownership[1]) != 0 and cutlass.Float32(settings[8]) > 0:
        xr = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
        weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        distance = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        for h in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(3):
                xr[h, k] = cutlass.Float32(rest[cutlass.Int32(ids[h]), k])
        pair_geometry(
            kind,
            xr,
            weights,
            normal,
            distance,
            cutlass.Float32(scalars[cutlass.Int32(integers[Field.dat_eps])]),
        )
        if distance[0] < cutlass.Float32(settings[8]):
            valid = 0
    axis = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    if valid != 0:
        x = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
        weights_now = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        distance_now, gap, scale = local_arrays(3, (1,), cutlass.Float32)
        for h in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(3):
                x[h, k] = cutlass.Float32(positions[cutlass.Int32(ids[h]), k])
        sa = vertex_shape(integers, cutlass.Int32(ids[0])) if analytic else -1
        sb = vertex_shape(integers, cutlass.Int32(ids[1])) if analytic else -1
        if analytic and kind == 0 and (sa >= 0 or sb >= 0):
            for k in cutlass.range_constexpr(3):
                axis[k] = x[0, k] - x[1, k]
            norm2 = dot(axis, axis)
            for k in cutlass.range_constexpr(3):
                axis[k] /= max(cute.math.sqrt(norm2), 1e-30)
        else:
            pair_geometry(
                kind,
                x,
                weights_now,
                axis,
                distance_now,
                cutlass.Float32(scalars[cutlass.Int32(integers[Field.dat_eps])]),
            )
        for k in cutlass.range_constexpr(3):
            axis[k] = (cutlass.Float32(axis[k]) if abs(cutlass.Float32(axis[k])) < cutlass.Float32(float("inf")) else 0.0)
        _separating_gap(kind, ids, positions, axis, gap, scale)
        length = cute.math.sqrt(dot(axis, axis))
        one_norm = abs(cutlass.Float32(axis[0])) + abs(cutlass.Float32(axis[1])) + abs(cutlass.Float32(axis[2]))
        if predict == 0 and cutlass.Float32(gap[0]) > cutlass.Float32(radius[
            0
        ]) * length + 2 * slack * one_norm + 1e-06 * cutlass.Float32(scale[0]) * max(
            1.0, one_norm
        ):
            valid = 0
    if valid != 0:
        row = cutlass.Int32(0)
        counter = view(arg_data_control, (6,), offset=world * 6, dtype=cutlass.Int32)
        reserved = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
        warp_increment(counter, 1, reserved)
        row = cutlass.Int32(reserved[0])
        if row < cute.size(arg_data_Raw, mode=[1]):
            primary = (right if kind == 0 else triangles + left)
            arg_data_Raw[world, row, 3] = (left if kind == 0 else right)
            arg_data_Queue[world, row, 0] = primary
            arg_data_Queue[world, row, 1] = cute.arch.atomic_add(arg_data_Counts.iterator + (world) * cute.get(arg_data_Counts.stride, mode=[0]) + (primary) * cute.get(arg_data_Counts.stride, mode=[1]), cutlass.Int32(1))
            for k in cutlass.range_constexpr(3):
                arg_data_Raw[world, row, k] = (cutlass.Float32(axis[k])).bitcast(cutlass.Int32)
        else:
            cute.arch.atomic_or(count.iterator + (2) * cute.get(count.stride, mode=[0]), cutlass.Int32(5))


@cute.jit
def _dirty_leaf(state, kind: cutlass.Constexpr, primitive, *, arg_data_vertex_dirty: cute.Tensor):
    I = state.integers
    changed = cutlass.Int32(0)
    for h in cutlass.range_constexpr(3 if kind == 0 else 2):
        vertex = (
            cutlass.Int32(I[cutlass.Int32(I[Field.surface_tri_indices]) + primitive * 3 + h])
            if kind == 0
            else cutlass.Int32(I[cutlass.Int32(I[Field.surface_edge_indices]) + primitive * 4 + h + 2])
        )
        changed = max(changed, cutlass.Int32(arg_data_vertex_dirty[state.world, vertex]))
    return changed


@cute.jit
def _coordinate_support(motion, vertex, axis, side, start, end, body_box: cutlass.Constexpr):
    if cutlass.const_expr(body_box):
        value = body_box_bound(motion, vertex, axis, axis, 0, side, start, end)
        if motion.analytic and vertex_shape(motion.integers, vertex) >= 0:
            value = search_bound(motion, vertex, axis, side, start, end)
    else:
        value = search_bound(motion, vertex, axis, side, start, end)
    return value


@cute.jit
def _diagonal_support(motion, Q, F, vertex, axis, predict, result, body_box: cutlass.Constexpr):
    if cutlass.const_expr(body_box):
        body_box_diagonal(motion, Q, F, vertex, axis, predict, result)
    else:
        diagonal_bounds(motion, Q, F, vertex, axis, predict, result)


@cute.jit
def _grow_leaf_geometry(state, node, kind: cutlass.Constexpr, primitive, lo, hi, slack: cutlass.Float32, body_box: cutlass.Constexpr, *, arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor, arg_integration_positions: cute.Tensor):
    I = state.integers
    world = state.world
    positions = leading_slice(arg_integration_positions, world)
    update_leaf_dop(
        kind,
        primitive,
        state,
        positions,
        None,
        0,
        arg_Dop,
        False,
        slack,
        body_box,
    )
    outside = cutlass.Int32(0)
    for k in cutlass.range_constexpr(3):
        lo[k] = cutlass.Float32(float("inf"))
        hi[k] = -cutlass.Float32(float("inf"))
        for h in cutlass.range_constexpr(3 if kind == 0 else 2):
            v = (
                cutlass.Int32(I[cutlass.Int32(I[Field.surface_tri_indices]) + primitive * 3 + h])
                if kind == 0
                else cutlass.Int32(I[cutlass.Int32(I[Field.surface_edge_indices]) + primitive * 4 + h + 2])
            )
            x = cutlass.Float32(positions[v, k])
            end = x + state.displacement[world, v, k]
            lo[k] = min(cutlass.Float32(lo[k]), _coordinate_support(state, v, k, 0, x, end, body_box))
            hi[k] = max(cutlass.Float32(hi[k]), _coordinate_support(state, v, k, 1, x, end, body_box))
        if (
            cutlass.Float32(lo[k]) < cutlass.Float32(arg_Bounds[world, node, 0, k])
            or cutlass.Float32(hi[k]) > cutlass.Float32(arg_Bounds[world, node, 1, k])
        ):
            outside = 1
        lo[k] -= slack
        hi[k] += slack
    return outside


@cute.jit
def _grow_level(Box, Flags, world, level, packed: cutlass.Constexpr, *, arg_LevelRanges: cute.Tensor, arg_Levels: cute.Tensor, arg_Tree: cute.Tensor):
    _nn = cute.size(arg_Tree, mode=[1])
    count, start = cutlass.Int32(arg_LevelRanges[level, 0]), cutlass.Int32(arg_LevelRanges[level, 1])
    for entry in cutlass.range(cute.arch.thread_idx()[0], cute.ceil_div(count, 32) * 32, cute.arch.block_dim()[0]):
        parent_node = cutlass.Int32(entry)
        if packed:
            if entry < count:
                parent_node = cutlass.Int32(arg_Levels[world, start + entry])
        if entry < count and parent_node < _nn:
            if packed or cutlass.Int32(arg_Levels[world, parent_node]) == level:
                child_a = cutlass.Int32(arg_Tree[world, parent_node, 0])
                child_b = cutlass.Int32(arg_Tree[world, parent_node, 1])
                for k in cutlass.range_constexpr(3):
                    Box[parent_node, 0, k] = min(
                        Box[parent_node, 0, k],
                        min(Box[child_a, 0, k], Box[child_b, 0, k]),
                    )
                    Box[parent_node, 1, k] = max(
                        Box[parent_node, 1, k],
                        max(Box[child_a, 1, k], Box[child_b, 1, k]),
                    )
                Flags[parent_node] = (
                    Flags[parent_node] | Flags[child_a] | Flags[child_b]
                )
    cute.arch.sync_threads()


@cute.kernel
def _group_commit(tile: cutlass.Constexpr, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Changed: cute.Tensor, arg_pages_Counts: cute.Tensor, arg_pages_DependencyMask: cute.Tensor, arg_pages_Free: cute.Tensor, arg_pages_Heads: cute.Tensor, arg_pages_Lengths: cute.Tensor, arg_pages_Mask: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_State: cute.Tensor, arg_pages_control: cute.Tensor, arg_pages_node_dirty: cute.Tensor, arg_pages_vertex_dirty: cute.Tensor, jobs: cutlass.Int32, triangles: cutlass.Int32):
    _pages = cute.size(arg_pages_Pages, mode=[1])
    _nodes = cute.size(arg_pages_node_dirty, mode=[1])
    _groups = cute.size(arg_pages_Counts, mode=[1])
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    t = cute.arch.thread_idx()[0]
    lane = t % 32
    warp = t // 32
    dirty_mask = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)))
    if cutlass.Int32((arg_pages_control)[w, 0]) != 0:
        if t < 32:
            dirty_mask[t] = cutlass.Int32((arg_pages_DependencyMask)[w, t])
        cute.arch.sync_threads()
        for step in cutlass.range(cute.ceil_div(_nodes, jobs * tile)):
            x = (step * jobs + bx) * tile + t
            if x < _nodes:
                (arg_pages_node_dirty)[w, x] = 0
        if cutlass.Int32((arg_pages_control)[w, 5]) != 0:
            for step in cutlass.range(cute.ceil_div(_pages, jobs * tile)):
                page = (step * jobs + bx) * tile + t
                if page < _pages:
                    (arg_pages_Free)[w, page] = _pages - 1 - page
                    (arg_pages_Pages)[w, page, 0] = -1
                    (arg_pages_Pages)[w, page, 1] = -1
                    (arg_pages_Pages)[w, page, 2] = 0
            if bx == 0 and t == 0:
                (arg_pages_State)[w, 0] = _pages
                (arg_pages_State)[w, 1] = 0
                (arg_pages_State)[w, 2] = 0
        for step in cutlass.range(cute.ceil_div(_groups, jobs * (tile // 32))):
            primary = (step * jobs + bx) * (tile // 32) + warp
            if primary < _groups:
                affected = cutlass.Int32(cutlass.Int32((arg_pages_control)[w, 5] != 0))
                affected = affected | cute.arch.vote_any_sync(
                    (cutlass.Int32((arg_pages_Mask)[w, primary, lane]) & cutlass.Int32(dirty_mask[lane])) != 0
                )
                if lane == 0:
                    (arg_pages_Changed)[w, primary] = affected
                if cutlass.Int32((arg_pages_control)[w, 5]) != 0:
                    if lane == 0:
                        (arg_pages_Heads)[w, primary] = -1
                        (arg_pages_Lengths)[w, primary] = 0
                elif affected != 0:
                    page = cutlass.Int32((arg_pages_Heads)[w, primary])
                    while page >= 0:
                        if lane < cutlass.Int32((arg_pages_Pages)[w, page, 2]):
                            e = page * 16 + lane
                            secondary = cutlass.Int32((arg_pages_Canonical)[w, e, 3])
                            changed = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                            if primary < triangles:
                                _pair_dirty(
                                    w, 0, secondary, primary, changed, arg_integration_integers=arg_integration_integers, arg_pages_vertex_dirty=arg_pages_vertex_dirty)
                            else:
                                _pair_dirty(
                                    w,
                                    1,
                                    primary - triangles,
                                    secondary,
                                    changed, arg_integration_integers=arg_integration_integers, arg_pages_vertex_dirty=arg_pages_vertex_dirty)
                            if cutlass.Int32(changed[0]) == 0:
                                _retain_row(w, e, primary, arg_integration_status=arg_integration_status, arg_pages_Canonical=arg_pages_Canonical, arg_pages_Counts=arg_pages_Counts, arg_pages_Queue=arg_pages_Queue, arg_pages_Raw=arg_pages_Raw, arg_pages_control=arg_pages_control)
                        page = cutlass.Int32((arg_pages_Pages)[w, page, 0])


@variants((128,))
@cute.jit
def group_commit(
    tile: cutlass.Constexpr,
    arg_integration_integers: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_pages_Canonical: cute.Tensor,
    arg_pages_Changed: cute.Tensor,
    arg_pages_Counts: cute.Tensor,
    arg_pages_DependencyMask: cute.Tensor,
    arg_pages_Free: cute.Tensor,
    arg_pages_Heads: cute.Tensor,
    arg_pages_Lengths: cute.Tensor,
    arg_pages_Mask: cute.Tensor,
    arg_pages_Pages: cute.Tensor,
    arg_pages_Queue: cute.Tensor,
    arg_pages_Raw: cute.Tensor,
    arg_pages_State: cute.Tensor,
    arg_pages_control: cute.Tensor,
    arg_pages_node_dirty: cute.Tensor,
    arg_pages_vertex_dirty: cute.Tensor,
    jobs: cutlass.Int32,
    triangles: cutlass.Int32,
    stream: cuda.CUstream,
):
    if jobs > 0 and cute.size(arg_pages_control, mode=[0]) > 0:
        _group_commit(tile, arg_integration_integers, arg_integration_status, arg_pages_Canonical, arg_pages_Changed, arg_pages_Counts, arg_pages_DependencyMask, arg_pages_Free, arg_pages_Heads, arg_pages_Lengths, arg_pages_Mask, arg_pages_Pages, arg_pages_Queue, arg_pages_Raw, arg_pages_State, arg_pages_control, arg_pages_node_dirty, arg_pages_vertex_dirty, jobs, triangles).launch(grid=[jobs, cute.size(arg_pages_control, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _group_prefix_tiles(tile: cutlass.Constexpr, arg_integration_status: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Changed: cute.Tensor, arg_pages_Counts: cute.Tensor, arg_pages_Free: cute.Tensor, arg_pages_Heads: cute.Tensor, arg_pages_Lengths: cute.Tensor, arg_pages_Mask: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_State: cute.Tensor, arg_pages_control: cute.Tensor):
    _groups = cute.size(arg_pages_Counts, mode=[1])
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    t = cute.arch.thread_idx()[0]
    lane = t % 32
    primary = bx * (tile // 32) + t // 32
    if cutlass.Int32((arg_pages_control)[w, 0]) != 0 and primary < _groups:
        # Query arrivals may touch a group with no old dirty dependency.
        copy_old = cutlass.Int32(cutlass.Int32(
                cutlass.Int32((arg_pages_Changed)[w, primary]) == 0
                and cutlass.Int32((arg_pages_Counts)[w, primary]) > 0
            ))
        if cutlass.Int32((arg_pages_Changed)[w, primary]) != 0 or copy_old != 0:
            (arg_pages_Mask)[w, primary, lane] = 0
            page = cutlass.Int32((arg_pages_Heads)[w, primary])
            while page >= 0:
                next_page = cutlass.Int32((arg_pages_Pages)[w, page, 0])
                if copy_old != 0 and lane < cutlass.Int32((arg_pages_Pages)[w, page, 2]):
                    _retain_row(w, page * 16 + lane, primary, arg_integration_status=arg_integration_status, arg_pages_Canonical=arg_pages_Canonical, arg_pages_Counts=arg_pages_Counts, arg_pages_Queue=arg_pages_Queue, arg_pages_Raw=arg_pages_Raw, arg_pages_control=arg_pages_control)
                cute.arch.sync_warp()
                if lane == 0:
                    slot = cute.arch.atomic_add(arg_pages_State.iterator + (w) * cute.get(arg_pages_State.stride, mode=[0]) + (0) * cute.get(arg_pages_State.stride, mode=[1]), cutlass.Int32(1))
                    (arg_pages_Free)[w, slot] = page
                    (arg_pages_Pages)[w, page, 2] = 0
                    (arg_pages_Pages)[w, page, 1] = -1
                page = next_page
            if lane == 0:
                (arg_pages_Changed)[w, primary] = 1
                (arg_pages_Heads)[w, primary] = -1
                cute.arch.atomic_add(arg_pages_State.iterator + (w) * cute.get(arg_pages_State.stride, mode=[0]) + (2) * cute.get(arg_pages_State.stride, mode=[1]), -cutlass.Int32((arg_pages_Lengths)[w, primary]))
                (arg_pages_Lengths)[w, primary] = 0


@variants((256,))
@cute.jit
def group_prefix_tiles(
    tile: cutlass.Constexpr,
    arg_integration_status: cute.Tensor,
    arg_pages_Canonical: cute.Tensor,
    arg_pages_Changed: cute.Tensor,
    arg_pages_Counts: cute.Tensor,
    arg_pages_Free: cute.Tensor,
    arg_pages_Heads: cute.Tensor,
    arg_pages_Lengths: cute.Tensor,
    arg_pages_Mask: cute.Tensor,
    arg_pages_Pages: cute.Tensor,
    arg_pages_Queue: cute.Tensor,
    arg_pages_Raw: cute.Tensor,
    arg_pages_State: cute.Tensor,
    arg_pages_control: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(arg_pages_Counts, mode=[1]) > 0 and cute.size(arg_pages_Counts, mode=[0]) > 0:
        _group_prefix_tiles(tile, arg_integration_status, arg_pages_Canonical, arg_pages_Changed, arg_pages_Counts, arg_pages_Free, arg_pages_Heads, arg_pages_Lengths, arg_pages_Mask, arg_pages_Pages, arg_pages_Queue, arg_pages_Raw, arg_pages_State, arg_pages_control).launch(grid=[cute.ceil_div(cute.size(arg_pages_Counts, mode=[1]), tile // 32), cute.size(arg_pages_Counts, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _group_prefix_offsets(tile: cutlass.Constexpr, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_status: cute.Tensor, arg_pages_Changed: cute.Tensor, arg_pages_Counts: cute.Tensor, arg_pages_Free: cute.Tensor, arg_pages_Heads: cute.Tensor, arg_pages_Lengths: cute.Tensor, arg_pages_Mask: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_State: cute.Tensor, arg_pages_control: cute.Tensor, capacity: cutlass.Int32, triangles: cutlass.Int32):
    _ni = cute.size(arg_integration_integers, mode=[1])
    _n = cute.size(arg_integration_positions, mode=[1])
    _groups = cute.size(arg_pages_Counts, mode=[1])
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    I = view(
        (arg_integration_integers),
        (_ni,),
        offset=w * _ni,
        dtype=cutlass.Int32,
    )
    for t in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
        primary = bx * tile + t
        if primary < _groups:
            if cutlass.Int32(arg_pages_control[w, 0]) != 0 and cutlass.Int32(arg_pages_Changed[w, primary]) != 0:
                count = cutlass.Int32((arg_pages_Counts)[w, primary])
                needed = cute.ceil_div(count, 16)
                end = cute.arch.atomic_add(arg_pages_State.iterator + (w) * cute.get(arg_pages_State.stride, mode=[0]) + (0) * cute.get(arg_pages_State.stride, mode=[1]), -needed)
                old_total = cute.arch.atomic_add(arg_pages_State.iterator + (w) * cute.get(arg_pages_State.stride, mode=[0]) + (2) * cute.get(arg_pages_State.stride, mode=[1]), count)
                if end >= needed and old_total + count <= capacity:
                    (arg_pages_Lengths)[w, primary] = count
                    previous = cutlass.Int32(-1)
                    for j in cutlass.range(needed):
                        page = cutlass.Int32((arg_pages_Free)[w, end - 1 - j])
                        if j == 0:
                            (arg_pages_Heads)[w, primary] = page
                        else:
                            (arg_pages_Pages)[w, previous, 0] = page
                        (arg_pages_Pages)[w, page, 0] = -1
                        (arg_pages_Pages)[w, page, 1] = primary
                        (arg_pages_Pages)[w, page, 2] = min(16, count - j * 16)
                        cute.arch.atomic_max(arg_pages_State.iterator + (w) * cute.get(arg_pages_State.stride, mode=[0]) + (1) * cute.get(arg_pages_State.stride, mode=[1]), page + 1)
                        previous = page
                else:
                    cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(5))
                if count > 0:
                    for k in cutlass.range_constexpr(3):
                        if primary < triangles or k < 2:
                            vertex = (cutlass.Int32(I[cutlass.Int32(I[Field.surface_tri_indices]) + 3 * primary + k]) if primary < triangles else cutlass.Int32(I[
                                    cutlass.Int32(I[Field.surface_edge_indices])
                                    + 4 * (primary - triangles)
                                    + 2
                                    + k
                                ]))
                            bucket = vertex * 1024 // _n
                            word = bucket // 32
                            bit = cutlass.Int32(cutlass.Uint32(1) << (bucket % 32))
                            (arg_pages_Mask)[w, primary, word] = cutlass.Int32((arg_pages_Mask)[
                                w, primary, word
                            ]) | bit


@variants((256,))
@cute.jit
def group_prefix_offsets(
    tile: cutlass.Constexpr,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_pages_Changed: cute.Tensor,
    arg_pages_Counts: cute.Tensor,
    arg_pages_Free: cute.Tensor,
    arg_pages_Heads: cute.Tensor,
    arg_pages_Lengths: cute.Tensor,
    arg_pages_Mask: cute.Tensor,
    arg_pages_Pages: cute.Tensor,
    arg_pages_State: cute.Tensor,
    arg_pages_control: cute.Tensor,
    capacity: cutlass.Int32,
    triangles: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cute.size(arg_pages_Counts, mode=[1]) > 0 and cute.size(arg_pages_Counts, mode=[0]) > 0:
        _group_prefix_offsets(tile, arg_integration_integers, arg_integration_positions, arg_integration_status, arg_pages_Changed, arg_pages_Counts, arg_pages_Free, arg_pages_Heads, arg_pages_Lengths, arg_pages_Mask, arg_pages_Pages, arg_pages_State, arg_pages_control, capacity, triangles).launch(grid=[cute.ceil_div(cute.size(arg_pages_Counts, mode=[1]), tile), cute.size(arg_pages_Counts, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _group_scatter(tile: cutlass.Constexpr, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Heads: cute.Tensor, arg_pages_Mask: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_Sizes: cute.Tensor, arg_pages_control: cute.Tensor, jobs: cutlass.Int32, triangles: cutlass.Int32):
    _ni = cute.size(arg_integration_integers, mode=[1])
    _n = cute.size(arg_integration_positions, mode=[1])
    _cap = cute.size(arg_pages_Raw, mode=[1])
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    I = view(
        (arg_integration_integers),
        (_ni,),
        offset=w * _ni,
        dtype=cutlass.Int32,
    )
    if bx == 0:
        for k in cutlass.range(cute.arch.thread_idx()[0], 2, cute.arch.block_dim()[0]):
            (arg_pages_Sizes)[w, k] = 0
    if cutlass.Int32((arg_pages_control)[w, 0]) != 0:
        for step in cutlass.range(
            cute.ceil_div(min(cutlass.Int32((arg_pages_control)[w, 1]), _cap), jobs * tile)
        ):
            for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
                row = (step * jobs + bx) * tile + j
                if row < min(cutlass.Int32((arg_pages_control)[w, 1]), _cap):
                    primary = cutlass.Int32((arg_pages_Queue)[w, row, 0])
                    ordinal = cutlass.Int32((arg_pages_Queue)[w, row, 1])
                    page = cutlass.Int32((arg_pages_Heads)[w, primary])
                    for skip in cutlass.range(ordinal // 16):
                        if page >= 0:
                            page = cutlass.Int32((arg_pages_Pages)[w, page, 0])
                    if page >= 0:
                        for k in cutlass.range_constexpr(4):
                            (arg_pages_Canonical)[w, page * 16 + ordinal % 16, k] = (
                                arg_pages_Raw
                            )[w, row, k]
                        secondary = cutlass.Int32((arg_pages_Raw)[w, row, 3])
                        ids = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
                        ids[0] = secondary
                        if primary >= triangles:
                            for k in cutlass.range_constexpr(2):
                                ids[k] = cutlass.Int32(I[
                                    cutlass.Int32(I[Field.surface_edge_indices])
                                    + 4 * secondary
                                    + 2
                                    + k
                                ])
                        for k in cutlass.range_constexpr(2):
                            if primary >= triangles or k == 0:
                                bucket = cutlass.Int32(ids[k]) * 1024 // _n
                                bit = cutlass.Uint32(1) << (bucket % 32)
                                active = cutlass.Uint32(cute.arch.activemask())
                                peers = cute.arch.match_sync(active, primary * 32 + bucket // 32, "any")
                                merged = warp_bitor(bit, peers)
                                leader = 31 - cute.arch.clz(peers & (~peers + cutlass.Uint32(1)))
                                if cute.arch.thread_idx()[0] % 32 == leader:
                                    cute.arch.atomic_or(arg_pages_Mask.iterator + (w) * cute.get(arg_pages_Mask.stride, mode=[0]) + (primary) * cute.get(arg_pages_Mask.stride, mode=[1]) + (bucket // 32) * cute.get(arg_pages_Mask.stride, mode=[2]), cutlass.Int32(merged))


@variants((128,))
@cute.jit
def group_scatter(
    tile: cutlass.Constexpr,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_pages_Canonical: cute.Tensor,
    arg_pages_Heads: cute.Tensor,
    arg_pages_Mask: cute.Tensor,
    arg_pages_Pages: cute.Tensor,
    arg_pages_Queue: cute.Tensor,
    arg_pages_Raw: cute.Tensor,
    arg_pages_Sizes: cute.Tensor,
    arg_pages_control: cute.Tensor,
    jobs: cutlass.Int32,
    triangles: cutlass.Int32,
    stream: cuda.CUstream,
):
    if jobs > 0 and cute.size(arg_pages_control, mode=[0]) > 0:
        _group_scatter(tile, arg_integration_integers, arg_integration_positions, arg_pages_Canonical, arg_pages_Heads, arg_pages_Mask, arg_pages_Pages, arg_pages_Queue, arg_pages_Raw, arg_pages_Sizes, arg_pages_control, jobs, triangles).launch(grid=[jobs, cute.size(arg_pages_control, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _group_filter(tile: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_settings: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_Sizes: cute.Tensor, arg_pages_State: cute.Tensor, arg_pages_control: cute.Tensor, arg_pages_search_motion: cute.Tensor, jobs: cutlass.Int32, triangles: cutlass.Int32, predict: cutlass.Int32):
    _worlds = cute.size(arg_integration_integers, mode=[0])
    _ni = cute.size(arg_integration_integers, mode=[1])
    _n = cute.size(arg_integration_positions, mode=[1])
    _cap = cute.size(arg_pages_Raw, mode=[1])

    AllI = view(
        (arg_integration_integers), (_worlds * _ni,), dtype=cutlass.Int32
    )
    Q = view(
        (arg_integration_positions), (_worlds * _n, 3), dtype=cutlass.Float32
    )
    Physical = view(
        arg_integration_settings, (_worlds * 14,), dtype=cutlass.Float32
    )
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    I = view(AllI, (_ni,), offset=w * _ni, dtype=cutlass.Int32)
    counter = view((arg_pages_Sizes), (2,), offset=w * 2, dtype=cutlass.Int32)
    points = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((tile // 16, 3, 3), order=(2, 1, 0)))
    if bx == 0:
        for once in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
            (arg_pages_control)[w, 1] = cutlass.Int32((arg_pages_State)[w, 2])
    for step in cutlass.range(
        cute.ceil_div(cutlass.Int32((arg_pages_State)[w, 1]), jobs * (tile // 16))
    ):
        for j in cutlass.range(cute.arch.thread_idx()[0], tile // 16, cute.arch.block_dim()[0]):
            page = (step * jobs + bx) * (tile // 16) + j
            if page < cutlass.Int32(arg_pages_State[w, 1]):
                if cutlass.Int32(arg_pages_Pages[w, page, 2]) > 0:
                    p = cutlass.Int32((arg_pages_Pages)[w, page, 1])
                    for h in cutlass.range_constexpr(3):
                        v = cutlass.Int32(0)
                        if p < triangles:
                            v = cutlass.Int32(I[cutlass.Int32(I[Field.surface_tri_indices]) + 3 * p + h])
                        elif h < 2:
                            v = cutlass.Int32(I[
                                cutlass.Int32(I[Field.surface_edge_indices])
                                + 4 * (p - triangles)
                                + 2
                                + h
                            ])
                        for k in cutlass.range_constexpr(3):
                            points[j, h, k] = cutlass.Float32(Q[w * _n + v, k])
        cute.arch.sync_threads()
        for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
            g = j // 16
            page = (step * jobs + bx) * (tile // 16) + g
            if page < cutlass.Int32((arg_pages_State)[w, 1]):
                if j % 16 < cutlass.Int32((arg_pages_Pages)[w, page, 2]):
                    p = cutlass.Int32((arg_pages_Pages)[w, page, 1])
                    e = page * 16 + j % 16
                    record = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                    for component in cutlass.range_constexpr(4):
                        record[component] = cutlass.Int32((arg_pages_Canonical)[w, e, component])
                    secondary = cutlass.Int32(record[3])
                    kind = cutlass.Int32(p >= triangles)
                    axis = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    values = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                    scale = cutlass.Float32(1.0)
                    for k in cutlass.range_constexpr(3):
                        raw_axis = (cutlass.Int32(record[k])).bitcast(cutlass.Float32)
                        axis[k] = (raw_axis if abs(raw_axis) < cutlass.Float32(float("inf")) else 0.0)
                    for h in cutlass.range_constexpr(4):
                        values[h] = 0.0
                        for k in cutlass.range_constexpr(3):
                            coord = cutlass.Float32(0.0)
                            if kind == 0:
                                if h == 0:
                                    coord = cutlass.Float32(Q[w * _n + secondary, k])
                                else:
                                    coord = points[g, h - 1, k]
                            else:
                                if h < 2:
                                    coord = points[g, h, k]
                                else:
                                    secondary_vertex = cutlass.Int32(I[
                                        cutlass.Int32(I[Field.surface_edge_indices])
                                        + 4 * secondary
                                        + h
                                    ])
                                    coord = cutlass.Float32(Q[w * _n + secondary_vertex, k])
                            values[h] += coord * cutlass.Float32(axis[k])
                            scale = max(scale, abs(coord))
                    gap = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
                    projected_gap(kind, values, gap)
                    length = cute.math.sqrt(dot(axis, axis))
                    one_norm = abs(cutlass.Float32(axis[0])) + abs(cutlass.Float32(axis[1])) + abs(cutlass.Float32(axis[2]))
                    radius = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
                    local_pair_radius(
                        kind,
                        (secondary if kind == 0 else p - triangles),
                        (p if kind == 0 else secondary),
                        I,
                        arg_pages_search_motion,
                        w,
                        cutlass.Float32(Physical[w * 14 + 1]),
                        radius,
                        analytic=analytic,
                    )
                    if predict != 0 or not (
                        cutlass.Float32(gap[0])
                        > cutlass.Float32(radius[0]) * length
                        + 1e-6 * scale * max(1.0, one_norm)
                    ):
                        index = cutlass.Int32(0)
                        reserved = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                        warp_increment(counter, kind, reserved)
                        index = cutlass.Int32(reserved[0])
                        target = (index if kind == 0 else _cap - 1 - index)
                        (arg_pages_Queue)[w, target, 0] = (secondary if kind == 0 else p - triangles)
                        (arg_pages_Queue)[w, target, 1] = (p if kind == 0 else secondary)

        cute.arch.sync_threads()


@variants((128, False), (128, True))
@cute.jit
def group_filter(
    tile: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_pages_Canonical: cute.Tensor,
    arg_pages_Pages: cute.Tensor,
    arg_pages_Queue: cute.Tensor,
    arg_pages_Raw: cute.Tensor,
    arg_pages_Sizes: cute.Tensor,
    arg_pages_State: cute.Tensor,
    arg_pages_control: cute.Tensor,
    arg_pages_search_motion: cute.Tensor,
    jobs: cutlass.Int32,
    triangles: cutlass.Int32,
    predict: cutlass.Int32,
    stream: cuda.CUstream,
):
    if jobs > 0 and cute.size(arg_pages_control, mode=[0]) > 0:
        _group_filter(tile, analytic, arg_integration_integers, arg_integration_positions, arg_integration_settings, arg_pages_Canonical, arg_pages_Pages, arg_pages_Queue, arg_pages_Raw, arg_pages_Sizes, arg_pages_State, arg_pages_control, arg_pages_search_motion, jobs, triangles, predict).launch(grid=[jobs, cute.size(arg_pages_control, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _coverage_publish(arg_data_Counts: cute.Tensor, arg_data_DependencyMask: cute.Tensor, arg_data_control: cute.Tensor, arg_data_guard_partial: cute.Tensor, arg_data_saved_settings: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_history_control: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, force: cutlass.Int32, prepared: cutlass.Int32):
    _worlds = cute.size(arg_integration_integers, mode=[0])
    _groups = cute.size(arg_data_Counts, mode=[1])
    _blocks = cute.size(arg_data_guard_partial, mode=[1])
    Settings = view(
        arg_integration_settings, (_worlds * 14,), dtype=cutlass.Float32
    )
    world = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    warp = tid // 32
    warp_changed = SmemAllocator().allocate_tensor(
        cutlass.Int32, cute.make_ordered_layout((4,), order=(0,))
    )
    changed = cutlass.Int32(0)
    for stripe in cutlass.range(cute.ceil_div(_blocks, 128)):
        part = stripe * 128 + tid
        if part < _blocks:
            changed = max(changed, cutlass.Int32(arg_data_guard_partial[world, part, 0]))
    for level in cutlass.range_constexpr(5):
        changed = max(changed, cute.arch.shuffle_sync_down(changed, 16 >> level))
    if lane == 0:
        warp_changed[warp] = changed
    cute.arch.sync_threads()
    any_changed = max(max(cutlass.Int32(warp_changed[0]), cutlass.Int32(warp_changed[1])),
                      max(cutlass.Int32(warp_changed[2]), cutlass.Int32(warp_changed[3])))
    forced = cutlass.Int32(arg_data_guard_partial[world, 0, 1])
    for j in cutlass.range(cute.arch.thread_idx()[0], 14, cute.arch.block_dim()[0]):
        if forced != 0:
            arg_data_saved_settings[world, j] = cutlass.Float32(Settings[world * 14 + j])
    for owner in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        arg_data_control[world, 0] = any_changed
        arg_data_control[world, 5] = forced
        if any_changed != 0:
            arg_data_control[world, 4] = (0 if forced != 0 else cutlass.Int32(arg_data_control[world, 1]))
            arg_data_control[world, 1] = 0
            arg_data_control[world, 2] = 1
            arg_data_control[world, 3] = (
                (0 if force != 0 else cutlass.Int32(arg_data_control[world, 3]))
                + 1
            )
    if any_changed != 0:
        tid = cute.arch.thread_idx()[0]
        for stripe in cutlass.range(8):
            bucket = stripe * 128 + tid
            dirty = cutlass.Int32(0)
            for v in cutlass.range(
                cute.ceil_div(bucket * cute.size(arg_data_vertex_dirty, mode=[1]), 1024),
                cute.ceil_div(
                    (bucket + 1) * cute.size(arg_data_vertex_dirty, mode=[1]), 1024
                ),
            ):
                dirty = dirty | cutlass.Int32(arg_data_vertex_dirty[world, v])
            bits = cutlass.Uint32(cute.arch.vote_ballot_sync(dirty != 0))
            if tid % 32 == 0:
                arg_data_DependencyMask[world, stripe * 4 + tid // 32] = (
                    cutlass.Int32(bits)
                )
        for chunk in cutlass.range(cute.ceil_div(_groups, 256)):
            for j in cutlass.range(cute.arch.thread_idx()[0], 256, cute.arch.block_dim()[0]):
                g = chunk * 256 + j
                if g < _groups:
                    arg_data_Counts[world, g] = 0
    for owner in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        if prepared != 0:
            arg_integration_status[world, 0] = 0
            arg_integration_status[world, 1] = 0
            if cutlass.Int32(arg_history_control[world, 0]) < 2147483647:
                arg_history_control[world, 0] = cutlass.Int32(arg_history_control[world, 0]) + 1
            else:
                cute.arch.atomic_or(arg_integration_status.iterator + (world) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))
            arg_history_control[world, 2] = 0
            arg_history_control[world, 3] = 0
            arg_integration_integers[world, Field.dat_vertex_count] = 0


@variants(())
@cute.jit
def coverage_publish(
    arg_data_Counts: cute.Tensor,
    arg_data_DependencyMask: cute.Tensor,
    arg_data_control: cute.Tensor,
    arg_data_guard_partial: cute.Tensor,
    arg_data_saved_settings: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    force: cutlass.Int32,
    prepared: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cute.size(arg_integration_integers, mode=[0]) > 0 and 1 > 0:
        _coverage_publish(arg_data_Counts, arg_data_DependencyMask, arg_data_control, arg_data_guard_partial, arg_data_saved_settings, arg_data_vertex_dirty, arg_history_control, arg_integration_integers, arg_integration_settings, arg_integration_status, force, prepared).launch(grid=[cute.size(arg_integration_integers, mode=[0]), 1, 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _dat_guard_tiles(tile: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_body_motion: cute.Tensor, arg_data_anchor: cute.Tensor, arg_data_cache_motion: cute.Tensor, arg_data_control: cute.Tensor, arg_data_coverage: cute.Tensor, arg_data_guard_partial: cute.Tensor, arg_data_saved_settings: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_search_motion: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, slack: cutlass.Float32, force: cutlass.Int32, dynamic_radius: cutlass.Int32):
    _worlds = cute.size(arg_integration_integers, mode=[0])
    _ni = cute.size(arg_integration_integers, mode=[1])
    _n = cute.size(arg_integration_positions, mode=[1])
    Q = view(
        arg_integration_positions,
        (_worlds * _n, 3),
        dtype=cutlass.Float32,
    )
    Settings = view(
        arg_integration_settings, (_worlds * 14,), dtype=cutlass.Float32
    )
    D = view(
        arg_integration_displacement,
        (_worlds * _n, 3),
        dtype=cutlass.Float32,
    )
    block = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    tid = cute.arch.thread_idx()[0]
    lane, warp = tid % 32, tid // 32
    # Separate arrays keep the first reduction live while other warps finish
    # reading it and start publishing the second reduction.
    smem = SmemAllocator()
    warp_forced = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)))
    warp_changed = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)))
    settings_changed = cutlass.Int32(force) | cutlass.Int32(
        cutlass.Int32(arg_data_control[world, 2]) == 0
    )
    for j in cutlass.range(tid, tile, cute.arch.block_dim()[0]):
        if j < 14:
            if cutlass.Float32(Settings[world * 14 + j]) != cutlass.Float32(arg_data_saved_settings[world, j]):
                settings_changed = 1
    for level in cutlass.range_constexpr(5):
        settings_changed = max(settings_changed, cute.arch.shuffle_sync_down(settings_changed, 16 >> level))
    if lane == 0:
        warp_forced[warp] = settings_changed
    cute.arch.sync_threads()
    forced = max(max(cutlass.Int32(warp_forced[0]), cutlass.Int32(warp_forced[1])),
                 max(cutlass.Int32(warp_forced[2]), cutlass.Int32(warp_forced[3])))
    thread_changed = cutlass.Int32(0)
    for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
        v = block * tile + j
        vertex_changed = cutlass.Int32(0)
        if v < _n:
            arg_data_vertex_dirty[world, v] = 0
        enabled = cutlass.Boolean(False)
        if v < _n:
            mask = cutlass.Int32(arg_integration_integers[world, Field.collision_vertex_mask])
            enabled = True
            if mask != 0:
                enabled = cutlass.Int32(arg_integration_integers[world, mask + v]) != 0
        if enabled:
            vertex_changed = forced
            for k in cutlass.range_constexpr(3):
                if (
                    abs(
                        cutlass.Float32(Q[world * _n + v, k])
                        - cutlass.Float32(arg_data_anchor[world, v, k])
                    )
                    > slack
                ):
                    vertex_changed = 1
            shape_bounds = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
            shape = cutlass.Int32(-1)
            if analytic:
                ii = view(
                    arg_integration_integers,
                    (_ni,),
                    offset=world * _ni,
                    dtype=cutlass.Int32,
                )
                ff = view(
                    arg_integration_scalars,
                    (cute.size(arg_integration_scalars, mode=[1]),),
                    offset=world * cute.size(arg_integration_scalars, mode=[1]),
                    dtype=cutlass.Float32,
                )
                shape = vertex_shape(ii, v)
                if shape >= 0:
                    swept_shape_bounds(
                        ii,
                        ff,
                        arg_body_anchor,
                        arg_body_motion,
                        world,
                        shape,
                        shape_bounds,
                    )
                    for k in cutlass.range_constexpr(3):
                        if (
                            shape_bounds[0, k]
                            < cutlass.Float32(arg_data_search_delta[world, v, 4 + k])
                            - slack
                            or shape_bounds[1, k]
                            > cutlass.Float32(arg_data_search_delta[world, v, 7 + k])
                            + slack
                        ):
                            vertex_changed = 1
            length2 = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(3):
                if (
                    abs(
                        cutlass.Float32(Q[world * _n + v, k])
                        + (D[world * _n + v, k] if dynamic_radius != 0 else 0.0)
                        - cutlass.Float32(arg_data_anchor[world, v, k])
                        - cutlass.Float32(arg_data_search_delta[world, v, k])
                    )
                    > slack
                ):
                    vertex_changed = 1
                if dynamic_radius != 0:
                    length2 += (
                        D[world * _n + v, k] * D[world * _n + v, k]
                    )
            length = cutlass.Float32(cute.math.sqrt(length2))
            if curved:
                length = max(length, cutlass.Float32(arg_data_coverage[world, v, 4]))
                if (
                    cutlass.Float32(arg_data_coverage[world, v, 3]) / 8
                    > cutlass.Float32(arg_data_search_delta[world, v, 3])
                ):
                    vertex_changed = 1
                if cutlass.Int32(vertex_changed) != 0:
                    arg_data_search_delta[world, v, 3] = (
                        cutlass.Float32(arg_data_coverage[world, v, 3]) / 8
                    )
            arg_data_search_motion[world, v] = length
            arg_data_vertex_dirty[world, v] = cutlass.Int32(vertex_changed)
            if cutlass.Int32(vertex_changed) != 0:
                arg_data_cache_motion[world, v] = length
                if analytic and shape >= 0:
                    for side in cutlass.range_constexpr(2):
                        for k in cutlass.range_constexpr(3):
                            arg_data_search_delta[
                                world, v, 4 + 3 * side + k
                            ] = shape_bounds[side, k]
            if cutlass.Int32(vertex_changed) != 0:
                for k in cutlass.range_constexpr(3):
                    arg_data_anchor[world, v, k] = cutlass.Float32(Q[world * _n + v, k])
                    arg_data_search_delta[world, v, k] = (D[world * _n + v, k] if dynamic_radius != 0 else 0.0)
        thread_changed = max(thread_changed, vertex_changed)
    for level in cutlass.range_constexpr(5):
        thread_changed = max(thread_changed, cute.arch.shuffle_sync_down(thread_changed, 16 >> level))
    if lane == 0:
        warp_changed[warp] = thread_changed
    cute.arch.sync_threads()
    if tid == 0:
        any_changed = max(max(cutlass.Int32(warp_changed[0]), cutlass.Int32(warp_changed[1])),
                          max(cutlass.Int32(warp_changed[2]), cutlass.Int32(warp_changed[3])))
        arg_data_guard_partial[world, block, 0] = any_changed
        arg_data_guard_partial[world, block, 1] = forced


@variants((256, False, False), (256, True, False), (256, True, True))
@cute.jit
def dat_guard_tiles(
    tile: cutlass.Constexpr,
    curved: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_body_anchor: cute.Tensor,
    arg_body_motion: cute.Tensor,
    arg_data_anchor: cute.Tensor,
    arg_data_cache_motion: cute.Tensor,
    arg_data_control: cute.Tensor,
    arg_data_coverage: cute.Tensor,
    arg_data_guard_partial: cute.Tensor,
    arg_data_saved_settings: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_data_search_motion: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor,
    arg_integration_displacement: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    slack: cutlass.Float32,
    force: cutlass.Int32,
    dynamic_radius: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cute.size(arg_integration_positions, mode=[1]) > 0 and cute.size(arg_integration_positions, mode=[0]) > 0:
        _dat_guard_tiles(tile, curved, analytic, arg_body_anchor, arg_body_motion, arg_data_anchor, arg_data_cache_motion, arg_data_control, arg_data_coverage, arg_data_guard_partial, arg_data_saved_settings, arg_data_search_delta, arg_data_search_motion, arg_data_vertex_dirty, arg_integration_displacement, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, slack, force, dynamic_radius).launch(grid=[cute.ceil_div(cute.size(arg_integration_positions, mode=[1]), tile), cute.size(arg_integration_positions, mode=[0]), 1], block=[min(128, tile), 1, 1], stream=stream)

@cute.kernel
def _parents(arg_Parents: cute.Tensor, arg_Tree: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    for _lane in cutlass.range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        node = _block * 128 + _lane
        if node < cute.size(arg_Tree, mode=[1]):
            if cutlass.Int32(arg_Tree[w, node, 3]) < 0:
                for side in cutlass.range_constexpr(2):
                    child = cutlass.Int32(arg_Tree[w, node, side])
                    if child >= 0:
                        arg_Parents[w, child] = node


@variants(())
@cute.jit
def parents(
    arg_Parents: cute.Tensor,
    arg_Tree: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(arg_Tree, mode=[1]) > 0 and cute.size(arg_Tree, mode=[0]) > 0:
        _parents(arg_Parents, arg_Tree).launch(grid=[cute.ceil_div(cute.size(arg_Tree, mode=[1]), 128), cute.size(arg_Tree, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _group_query(kind: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr, body_box: cutlass.Constexpr, arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor, arg_QueryPlan: cute.Tensor, arg_Wide: cute.Tensor, arg_data_control: cute.Tensor, arg_data_node_dirty: cute.Tensor, arg_data_query_rows: cute.Tensor, arg_data_query_sizes: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, jobs: cutlass.Int32, node_offset: cutlass.Int32, slack: cutlass.Float32, predict: cutlass.Int32):
    _ni = cute.size(arg_integration_integers, mode=[1])
    _n = cute.size(arg_integration_positions, mode=[1])
    _nf = cute.size(arg_integration_scalars, mode=[1])
    _cache_cap = cute.size(arg_data_query_rows, mode=[1])
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    tid = cute.arch.thread_idx()[0]
    lane, group = tid % 8, tid // 8
    query = bx * 16 + group
    mask = cutlass.Uint32(255) << ((tid % 32 // 8) * 8)
    Stack = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((16, 80), order=(1, 0)))
    Projection = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((16, 6, 2), order=(2, 1, 0)))
    if (
        query < jobs
        and cutlass.Int32(arg_data_control[world, 0]) != 0
        and (
            kind != 0
            or query
            < cutlass.Int32(arg_integration_integers[
                world, Field.collision_vertex_count
            ])
        )
    ):
        I = view(
            arg_integration_integers,
            (_ni,),
            offset=world * _ni,
            dtype=cutlass.Int32,
        )
        F = view(
            arg_integration_scalars,
            (_nf,),
            offset=world * _nf,
            dtype=cutlass.Float32,
        )
        Q = view(
            arg_integration_positions,
            (_n, 3),
            offset=world * _n * 3,
            dtype=cutlass.Float32,
        )
        Count = view(
            arg_integration_status, (3,), offset=world * 3, dtype=cutlass.Int32
        )
        motion = MotionBoundsData(
            I, (arg_data_search_delta), world, curved, analytic
        )
        left = cutlass.Int32((arg_QueryPlan)[world, query, 0])
        own = cutlass.Int32((arg_QueryPlan)[world, query, 1]) - 1 if kind == 1 else -1
        dirty = cutlass.Int32(0)
        for h in cutlass.range_constexpr(1 if kind == 0 else 2):
            v = (
                left
                if kind == 0
                else cutlass.Int32(I[cutlass.Int32(I[Field.surface_edge_indices]) + left * 4 + h + 2])
            )
            dirty = max(dirty, cutlass.Int32((arg_data_vertex_dirty)[world, v]))
        if kind == 1:
            dirty = max(
                dirty, cutlass.Int32((arg_data_node_dirty)[world, (node_offset) + own])
            )
        low = cutlass.Float32(cutlass.Float32(float("inf")))
        high = cutlass.Float32(-cutlass.Float32(float("inf")))
        if lane < 3:
            if kind == 0:
                end = (cutlass.Float32(F[cutlass.Int32(I[Field.inertia]) + left * 3 + lane]) if (predict) != 0 else cutlass.Float32(Q[left, lane])
                    + cutlass.Float32((arg_data_search_delta)[world, left, lane]))
                low = _coordinate_support(motion, left, lane, 0, cutlass.Float32(Q[left, lane]), end, body_box)
                high = _coordinate_support(motion, left, lane, 1, cutlass.Float32(Q[left, lane]), end, body_box)
            else:
                low = cutlass.Float32((arg_Bounds)[world, own, 0, lane])
                high = cutlass.Float32((arg_Bounds)[world, own, 1, lane])
        if lane < 6:
            extent = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            if kind == 0:
                _diagonal_support(
                    motion, Q, F, left, lane, (predict), extent, body_box
                )
            else:
                extent[0] = cutlass.Float32((arg_Dop)[world, left, lane, 0])
                extent[1] = cutlass.Float32((arg_Dop)[world, left, lane, 1])
            pad = 2 * (
                cutlass.Float32((arg_integration_settings)[world, 1])
                + 2 * (slack)
            )
            Projection[group, lane, 0] = cutlass.Float32(extent[0]) - pad
            Projection[group, lane, 1] = cutlass.Float32(extent[1]) + pad
        cute.arch.sync_warp(mask)
        top = cutlass.Int32(0)
        node = cutlass.Int32(0)
        while node >= 0:
            child = cutlass.Int32((arg_Wide)[world, node, 0, lane])
            hit = cutlass.Boolean(child >= 0)
            right = cutlass.Int32(-1)
            if child >= 0:
                right = cutlass.Int32((arg_Wide)[world, node, 1, lane])
                if (
                    dirty == 0
                    and cutlass.Int32((arg_data_node_dirty)[
                        world, (node_offset) + child
                    ])
                    == 0
                ):
                    hit = False
                if kind == 1:
                    escape = (child + 1 if right >= 0 else -right - 1)
                    if escape <= own + 1:
                        hit = False
            for k in cutlass.range_constexpr(3):
                lo = cute.arch.shuffle_sync(low, k, mask=mask, mask_and_clamp=0x181f)
                hi = cute.arch.shuffle_sync(high, k, mask=mask, mask_and_clamp=0x181f)
                if hit:
                    lower = cutlass.Float32((arg_Bounds)[world, child, 0, k])
                    upper = cutlass.Float32((arg_Bounds)[world, child, 1, k])
                    scale = max(1.0, max(abs(lo), abs(hi)))
                    if kind == 1:
                        scale = max(scale, max(abs(lower), abs(upper)))
                    pad = (
                        cutlass.Float32((arg_integration_settings)[world, 1])
                        + 2 * (slack)
                        + 1e-6 * scale
                    )
                    if lo > upper + pad or hi < lower - pad:
                        hit = False
            valid = cutlass.Boolean(hit and right >= 0)
            if valid:
                ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                mesh_ids(I, kind, left, right, ids)
                ownership = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
                pair_ownership(I, ids, ownership)
                valid = cutlass.Int32(ownership[0]) == 0
                if analytic:
                    eligible = shape_pair_eligible(kind, left, right, I)
                    valid = valid and eligible
                for a in cutlass.range_constexpr(1 if kind == 0 else 2):
                    for b in cutlass.range_constexpr(1 if kind == 0 else 2, 4):
                        if cutlass.Int32(ids[a]) == cutlass.Int32(ids[b]):
                            valid = False
                if valid:
                    for axis in cutlass.range_constexpr(6):
                        extent = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                        for side in cutlass.range_constexpr(2):
                            extent[side] = cutlass.Float32((arg_Dop)[world, right, axis, side])
                        if (
                            cutlass.Float32(Projection[group, axis, 0]) > cutlass.Float32(extent[1])
                            or cutlass.Float32(Projection[group, axis, 1]) < cutlass.Float32(extent[0])
                        ):
                            valid = False
            bits = (
                cute.arch.vote_ballot_sync(cutlass.Boolean(valid), mask) >> ((tid % 32 // 8) * 8)
            ) & cutlass.Uint32(255)
            rank = cutlass.Int32(cute.arch.popc(bits & ((cutlass.Uint32(1) << lane) - cutlass.Uint32(1))))
            if bits != 0:
                start = cutlass.Int32(0)
                if lane == 0:
                    start = cute.arch.atomic_add(arg_data_query_sizes.iterator + (world) * cute.get(arg_data_query_sizes.stride, mode=[0]), cutlass.Int32(cute.arch.popc(bits)))
                start = cute.arch.shuffle_sync(start, 0, mask=mask, mask_and_clamp=0x181f)
                if valid:
                    if start + rank < _cache_cap:
                        (arg_data_query_rows)[world, start + rank, 0] = (
                            left if kind == 0 else own
                        )
                        (arg_data_query_rows)[world, start + rank, 1] = (
                            right if kind == 0 else child
                        )
                    else:
                        cute.arch.atomic_or(Count.iterator + (2) * cute.get(Count.stride, mode=[0]), cutlass.Int32(5))
            branch = hit and right < 0
            branches = (
                cute.arch.vote_ballot_sync(cutlass.Boolean(branch), mask) >> ((tid % 32 // 8) * 8)
            ) & cutlass.Uint32(255)
            rank = cutlass.Int32(cute.arch.popc(branches & ((cutlass.Uint32(1) << lane) - cutlass.Uint32(1))))
            if branch:
                if top + rank < 80:
                    Stack[group, top + rank] = child
                else:
                    cute.arch.atomic_or(Count.iterator + (2) * cute.get(Count.stride, mode=[0]), cutlass.Int32(5))
            top += cutlass.Int32(cute.arch.popc(branches))
            cute.arch.sync_warp(mask)
            if top > 0 and top <= 80:
                top -= 1
                node = cutlass.Int32(Stack[group, top])
            else:
                node = -1
            # Finish every lane's pop before another lane reuses the stack slot.
            cute.arch.sync_warp(mask)


@variants((0, False, False), (0, True, False), (0, True, True), (1, False, False), (1, True, False), (1, True, True))
@cute.jit
def group_query(
    kind: cutlass.Constexpr,
    curved: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_Bounds: cute.Tensor,
    arg_Dop: cute.Tensor,
    arg_QueryPlan: cute.Tensor,
    arg_Wide: cute.Tensor,
    arg_data_control: cute.Tensor,
    arg_data_node_dirty: cute.Tensor,
    arg_data_query_rows: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    jobs: cutlass.Int32,
    node_offset: cutlass.Int32,
    slack: cutlass.Float32,
    predict: cutlass.Int32,
    stream: cuda.CUstream,
):
    if jobs > 0 and cute.size(arg_integration_integers, mode=[0]) > 0:
        _group_query(kind, curved, analytic, False, arg_Bounds, arg_Dop, arg_QueryPlan, arg_Wide, arg_data_control, arg_data_node_dirty, arg_data_query_rows, arg_data_query_sizes, arg_data_search_delta, arg_data_vertex_dirty, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, jobs, node_offset, slack, predict).launch(grid=[cute.ceil_div(jobs, 16), cute.size(arg_integration_integers, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _group_pair_filter(kind: cutlass.Constexpr, tile: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_Bounds: cute.Tensor, arg_Tree: cute.Tensor, arg_data_Counts: cute.Tensor, arg_data_Queue: cute.Tensor, arg_data_Raw: cute.Tensor, arg_data_cache_motion: cute.Tensor, arg_data_control: cute.Tensor, arg_data_node_dirty: cute.Tensor, arg_data_query_rows: cute.Tensor, arg_data_query_sizes: cute.Tensor, arg_data_rest: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, jobs: cutlass.Int32, slack: cutlass.Float32, triangles: cutlass.Int32, predict: cutlass.Int32):
    _nn = cute.size(arg_Tree, mode=[1])
    _cache_cap = cute.size(arg_data_query_rows, mode=[1])
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    I = leading_slice(arg_integration_integers, world)
    Tree = view(
        arg_Tree, (_nn, 4), offset=world * _nn * 4, dtype=cutlass.Int32
    )
    for step in cutlass.range(
        cute.ceil_div(
            min(cutlass.Int32((arg_data_query_sizes)[world]), _cache_cap),
            (jobs) * tile,
        )
    ):
        for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
            row = (step * (jobs) + bx) * tile + j
            if row < min(cutlass.Int32((arg_data_query_sizes)[world]), _cache_cap):
                left = cutlass.Int32((arg_data_query_rows)[
                        world, row, 0
                    ])
                right = cutlass.Int32((arg_data_query_rows)[
                        world, row, 1
                    ])
                accepted = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                accepted[0] = 1
                if kind == 1:
                    own_node = cutlass.Int32(left)
                    node = cutlass.Int32(right)
                    left = cutlass.Int32(Tree[own_node, 3])
                    right = cutlass.Int32(Tree[node, 3])
                    ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                    for h in cutlass.range_constexpr(2):
                        ids[h] = cutlass.Int32(I[
                            cutlass.Int32(I[Field.surface_edge_indices]) + 4 * left + h + 2
                        ])
                        ids[h + 2] = cutlass.Int32(I[
                            cutlass.Int32(I[Field.surface_edge_indices]) + 4 * right + h + 2
                        ])
                    hit = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                    accepted[0] = 0
                    for direction in cutlass.range_constexpr(2):
                        _edge_direction(
                            ids, direction, own_node, node, world, hit, slack, predict, arg_Bounds=arg_Bounds, arg_Tree=arg_Tree, arg_data_node_dirty=arg_data_node_dirty, arg_data_search_delta=arg_data_search_delta, arg_data_vertex_dirty=arg_data_vertex_dirty, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings)
                        accepted[0] = max(accepted[0], hit[0])
                    first = min(left, right)
                    right = max(left, right)
                    left = first
                if accepted[0] != 0:
                    _filter(world, kind, left, right, analytic, slack=slack, triangles=triangles, predict=predict, arg_data_Counts=arg_data_Counts, arg_data_Queue=arg_data_Queue, arg_data_Raw=arg_data_Raw, arg_data_cache_motion=arg_data_cache_motion, arg_data_control=arg_data_control, arg_data_rest=arg_data_rest, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)


@variants((0, 128, False), (1, 128, False), (0, 128, True), (1, 128, True))
@cute.jit
def group_pair_filter(
    kind: cutlass.Constexpr,
    tile: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_Bounds: cute.Tensor,
    arg_Tree: cute.Tensor,
    arg_data_Counts: cute.Tensor,
    arg_data_Queue: cute.Tensor,
    arg_data_Raw: cute.Tensor,
    arg_data_cache_motion: cute.Tensor,
    arg_data_control: cute.Tensor,
    arg_data_node_dirty: cute.Tensor,
    arg_data_query_rows: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_rest: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    jobs: cutlass.Int32,
    slack: cutlass.Float32,
    triangles: cutlass.Int32,
    predict: cutlass.Int32,
    stream: cuda.CUstream,
):
    if jobs > 0 and cute.size(arg_integration_integers, mode=[0]) > 0:
        _group_pair_filter(kind, tile, analytic, arg_Bounds, arg_Tree, arg_data_Counts, arg_data_Queue, arg_data_Raw, arg_data_cache_motion, arg_data_control, arg_data_node_dirty, arg_data_query_rows, arg_data_query_sizes, arg_data_rest, arg_data_search_delta, arg_data_vertex_dirty, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, jobs, slack, triangles, predict).launch(grid=[jobs, cute.size(arg_integration_integers, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _query_grow_warp(kind: cutlass.Constexpr, tile: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor, arg_Leaf: cute.Tensor, arg_Parents: cute.Tensor, arg_Tree: cute.Tensor, arg_data_control: cute.Tensor, arg_data_node_dirty: cute.Tensor, arg_data_query_sizes: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, node_offset: cutlass.Int32, slack: cutlass.Float32):
    _worlds = cute.size(arg_integration_integers, mode=[0])
    _ni = cute.size(arg_integration_integers, mode=[1])
    _nn = cute.size(arg_Tree, mode=[1])
    _leaves = cute.size(arg_Leaf, mode=[1])
    AllI = view(
        arg_integration_integers, (_worlds * _ni,), dtype=cutlass.Int32
    )
    Tree = view(arg_Tree, (_worlds * _nn, 4), dtype=cutlass.Int32)
    Bounds = view(arg_Bounds, (_worlds * _nn, 2, 3), dtype=cutlass.Float32)
    SignedBounds = view(arg_Bounds, (_worlds * _nn, 2, 3), dtype=cutlass.Int32)
    UnsignedBounds = view(
        arg_Bounds, (_worlds * _nn, 2, 3), dtype=cutlass.Uint32
    )
    Leaf = view(arg_Leaf, (_worlds * _leaves,), dtype=cutlass.Int32)
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    if bx == 0:
        (arg_data_query_sizes)[world] = 0
    I = view(AllI, (_ni,), offset=world * _ni, dtype=cutlass.Int32)
    bounds_state = MotionBoundsData(
        I, (arg_data_search_delta), world, curved, analytic
    )
    for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
        item = bx * tile + j
        if item < _leaves and cutlass.Int32((arg_data_control)[world, 0]) != 0:
            node = cutlass.Int32(Leaf[world * _leaves + item])
            primitive = cutlass.Int32(Tree[world * _nn + node, 3])
            changed = _dirty_leaf(bounds_state, kind, primitive, arg_data_vertex_dirty=arg_data_vertex_dirty)
            if changed != 0:
                lo, hi = local_arrays(2)
                outside = _grow_leaf_geometry(
                    bounds_state, node, kind, primitive, lo, hi, slack, False, arg_Bounds=arg_Bounds, arg_Dop=arg_Dop, arg_integration_positions=arg_integration_positions)
                # One thread owns this leaf; atomics are only needed
                # above it, where different leaves can meet.
                (arg_data_node_dirty)[world, (node_offset) + node] = 1
                if outside != 0:
                    for k in cutlass.range_constexpr(3):
                        lo[k] = min(
                            cutlass.Float32(Bounds[world * _nn + node, 0, k]), cutlass.Float32(lo[k])
                        )
                        hi[k] = max(
                            cutlass.Float32(Bounds[world * _nn + node, 1, k]), cutlass.Float32(hi[k])
                        )
                        Bounds[world * _nn + node, 0, k] = cutlass.Float32(lo[k])
                        Bounds[world * _nn + node, 1, k] = cutlass.Float32(hi[k])
                node = cutlass.Int32((arg_Parents)[world, node])
                while node >= 0:
                    cute.arch.atomic_or(arg_data_node_dirty.iterator + (world) * cute.get(arg_data_node_dirty.stride, mode=[0]) + ((node_offset) + node) * cute.get(arg_data_node_dirty.stride, mode=[1]), cutlass.Int32(1))
                    if outside != 0:
                        for k in cutlass.range_constexpr(3):
                            # IEEE float order: positive bits use signed
                            # order; negative bits use reversed unsigned
                            # order. Test sign bits to include signed zero.
                            low_bits = (cutlass.Float32(lo[k])).bitcast(cutlass.Int32)
                            high_bits = (cutlass.Float32(hi[k])).bitcast(cutlass.Int32)
                            if low_bits >= 0:
                                cute.arch.atomic_min(SignedBounds.iterator + (world * _nn + node) * cute.get(SignedBounds.stride, mode=[0]) + (0) * cute.get(SignedBounds.stride, mode=[1]) + (k) * cute.get(SignedBounds.stride, mode=[2]), low_bits)
                            else:
                                cute.arch.atomic_max(UnsignedBounds.iterator + (world * _nn + node) * cute.get(UnsignedBounds.stride, mode=[0]) + (0) * cute.get(UnsignedBounds.stride, mode=[1]) + (k) * cute.get(UnsignedBounds.stride, mode=[2]), (cutlass.Float32(lo[k])).bitcast(cutlass.Uint32))
                            if high_bits >= 0:
                                cute.arch.atomic_max(SignedBounds.iterator + (world * _nn + node) * cute.get(SignedBounds.stride, mode=[0]) + (1) * cute.get(SignedBounds.stride, mode=[1]) + (k) * cute.get(SignedBounds.stride, mode=[2]), high_bits)
                            else:
                                cute.arch.atomic_min(UnsignedBounds.iterator + (world * _nn + node) * cute.get(UnsignedBounds.stride, mode=[0]) + (1) * cute.get(UnsignedBounds.stride, mode=[1]) + (k) * cute.get(UnsignedBounds.stride, mode=[2]), (cutlass.Float32(hi[k])).bitcast(cutlass.Uint32))
                    node = cutlass.Int32((arg_Parents)[world, node])


@variants((0, 128, False, False), (0, 128, True, False), (0, 128, True, True), (1, 128, False, False), (1, 128, True, False), (1, 128, True, True))
@cute.jit
def query_grow_warp(
    kind: cutlass.Constexpr,
    tile: cutlass.Constexpr,
    curved: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_Bounds: cute.Tensor,
    arg_Dop: cute.Tensor,
    arg_Leaf: cute.Tensor,
    arg_Parents: cute.Tensor,
    arg_Tree: cute.Tensor,
    arg_data_control: cute.Tensor,
    arg_data_node_dirty: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    node_offset: cutlass.Int32,
    slack: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(arg_Leaf, mode=[0]) > 0 and cute.size(arg_Leaf, mode=[0]) > 0:
        _query_grow_warp(kind, tile, curved, analytic, arg_Bounds, arg_Dop, arg_Leaf, arg_Parents, arg_Tree, arg_data_control, arg_data_node_dirty, arg_data_query_sizes, arg_data_search_delta, arg_data_vertex_dirty, arg_integration_integers, arg_integration_positions, node_offset, slack).launch(grid=[max(1, cute.ceil_div(cute.size(arg_Leaf, mode=[1]), tile)), cute.size(arg_Leaf, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _query_grow_small(kind: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr, body_box: cutlass.Constexpr, arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor, arg_Leaf: cute.Tensor, arg_LevelRanges: cute.Tensor, arg_Levels: cute.Tensor, arg_Tree: cute.Tensor, arg_data_control: cute.Tensor, arg_data_node_dirty: cute.Tensor, arg_data_query_sizes: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, node_offset: cutlass.Int32, slack: cutlass.Float32):
    _worlds = cute.size(arg_integration_integers, mode=[0])
    _ni = cute.size(arg_integration_integers, mode=[1])
    _nn = cute.size(arg_Tree, mode=[1])
    _leaves = cute.size(arg_Leaf, mode=[1])
    _depth = cute.size(arg_LevelRanges, mode=[0])
    AllI = view(
        arg_integration_integers, (_worlds * _ni,), dtype=cutlass.Int32
    )
    Tree = view(arg_Tree, (_worlds * _nn, 4), dtype=cutlass.Int32)
    Leaf = view(arg_Leaf, (_worlds * _leaves,), dtype=cutlass.Int32)
    Bounds = view(arg_Bounds, (_worlds * _nn, 2, 3), dtype=cutlass.Float32)
    world = cute.arch.block_idx()[0]
    padded = cute.ceil_div(_nn, 32) * 32
    Box = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Float32), cute.make_layout((padded, 2, 3), stride=(6, 3, 1)))
    Flags = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32) + 6 * padded, cute.make_layout((padded,)))
    for once in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        (arg_data_query_sizes)[world] = 0
    if cutlass.Int32((arg_data_control)[world, 0]) != 0:
        for _parallel_idx in cutlass.range(cute.arch.thread_idx()[0], (padded) * (2) * (3), cute.arch.block_dim()[0]):
            node = (_parallel_idx // ((2) * (3)))
            side = ((_parallel_idx // ((3))) % (2))
            k = (_parallel_idx % (3))
            Box[node, side, k] = (cutlass.Float32(Bounds[world * _nn + node, side, k]) if node < _nn else 0.0)
        for node in cutlass.range(cute.arch.thread_idx()[0], padded, cute.arch.block_dim()[0]):
            Flags[node] = (cutlass.Int32((arg_data_node_dirty)[world, (node_offset) + node]) if node < _nn else 0)
        cute.arch.sync_threads()
        I = view(AllI, (_ni,), offset=world * _ni, dtype=cutlass.Int32)
        bounds_state = MotionBoundsData(
            I, (arg_data_search_delta), world, curved, analytic
        )
        for item in cutlass.range(cute.arch.thread_idx()[0], _leaves, cute.arch.block_dim()[0]):
            if item < _leaves and cutlass.Int32((arg_data_control)[world, 0]) != 0:
                leaf_node = cutlass.Int32(Leaf[world * _leaves + item])
                primitive = cutlass.Int32(Tree[world * _nn + leaf_node, 3])
                changed = _dirty_leaf(bounds_state, kind, primitive, arg_data_vertex_dirty=arg_data_vertex_dirty)
                if changed != 0:
                    lo, hi = local_arrays(2)
                    outside = _grow_leaf_geometry(
                        bounds_state, leaf_node, kind, primitive, lo, hi, slack, body_box, arg_Bounds=arg_Bounds, arg_Dop=arg_Dop, arg_integration_positions=arg_integration_positions)
                    Flags[leaf_node] = 1
                    if outside != 0:
                        for k in cutlass.range_constexpr(3):
                            Box[leaf_node, 0, k] = min(
                                Box[leaf_node, 0, k], cutlass.Float32(lo[k])
                            )
                            Box[leaf_node, 1, k] = max(
                                Box[leaf_node, 1, k], cutlass.Float32(hi[k])
                            )
        cute.arch.sync_threads()
        for level in cutlass.range(1, _depth):
            _grow_level(
                Box,
                Flags,
                world,
                level,
                True, arg_LevelRanges=arg_LevelRanges, arg_Levels=arg_Levels, arg_Tree=arg_Tree)
        for _parallel_idx in cutlass.range(cute.arch.thread_idx()[0], (padded) * (2) * (3), cute.arch.block_dim()[0]):
            node = (_parallel_idx // ((2) * (3)))
            side = ((_parallel_idx // ((3))) % (2))
            k = (_parallel_idx % (3))
            if node < _nn:
                Bounds[world * _nn + node, side, k] = Box[node, side, k]
        for node in cutlass.range(cute.arch.thread_idx()[0], padded, cute.arch.block_dim()[0]):
            if node < _nn:
                (arg_data_node_dirty)[world, (node_offset) + node] = (
                    Flags[node]
                )


@variants((0, True, False), (1, True, False), (0, True, True), (1, True, True), (0, False, False), (1, False, False))
@cute.jit
def query_grow_small(
    kind: cutlass.Constexpr,
    curved: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_Bounds: cute.Tensor,
    arg_Dop: cute.Tensor,
    arg_Leaf: cute.Tensor,
    arg_LevelRanges: cute.Tensor,
    arg_Levels: cute.Tensor,
    arg_Tree: cute.Tensor,
    arg_data_control: cute.Tensor,
    arg_data_node_dirty: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    node_offset: cutlass.Int32,
    slack: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(arg_Tree, mode=[0]) > 0 and 1 > 0:
        _query_grow_small(kind, curved, analytic, False, arg_Bounds, arg_Dop, arg_Leaf, arg_LevelRanges, arg_Levels, arg_Tree, arg_data_control, arg_data_node_dirty, arg_data_query_sizes, arg_data_search_delta, arg_data_vertex_dirty, arg_integration_integers, arg_integration_positions, node_offset, slack).launch(grid=[cute.size(arg_Tree, mode=[0]), 1, 1], block=[128, 1, 1], smem=cute.ceil_div(cute.size(arg_Tree, mode=[1]), 32) * 32 * 28, stream=stream)

@cute.kernel
def _refit(kind: cutlass.Constexpr, leaf: cutlass.Constexpr, tile: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr, body_box: cutlass.Constexpr, arg_ArgAllLevel: cute.Tensor, arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor, arg_Tree: cute.Tensor, arg_data_query_sizes: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, predict: cutlass.Int32):
    _worlds = cute.size(arg_integration_integers, mode=[0])
    _ni = cute.size(arg_integration_integers, mode=[1])
    _n = cute.size(arg_integration_positions, mode=[1])
    _nf = cute.size(arg_integration_scalars, mode=[1])
    _nn = cute.size(arg_Tree, mode=[1])
    _count = cute.size(arg_ArgAllLevel, mode=[1])
    AllI = view(
        arg_integration_integers, (_worlds * _ni,), dtype=cutlass.Int32
    )
    AllF = view(
        arg_integration_scalars, (_worlds * _nf,), dtype=cutlass.Float32
    )
    AllQ = view(
        arg_integration_positions,
        (_worlds * _n, 3),
        dtype=cutlass.Float32,
    )
    AllTree = view(arg_Tree, (_worlds * _nn, 4), dtype=cutlass.Int32)
    AllBounds = view(arg_Bounds, (_worlds * _nn, 2, 3), dtype=cutlass.Float32)
    AllLevel = view(arg_ArgAllLevel, (_worlds * _count,), dtype=cutlass.Int32)
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    if bx == 0:
        arg_data_query_sizes[world] = 0
    I = view(AllI, (_ni,), offset=world * _ni, dtype=cutlass.Int32)
    bounds_state = MotionBoundsData(
        I, arg_data_search_delta, world, curved, analytic
    )
    F = view(AllF, (_nf,), offset=world * _nf, dtype=cutlass.Float32)
    Q = view(AllQ, (_n, 3), offset=world * (_n * 3), dtype=cutlass.Float32)
    Tree = view(
        AllTree, (_nn, 4), offset=world * (_nn * 4), dtype=cutlass.Int32
    )
    Level = view(
        AllLevel, (_count,), offset=world * _count, dtype=cutlass.Int32
    )
    Bounds = view(
        AllBounds,
        (_nn, 2, 3),
        offset=world * (_nn * 2 * 3),
        dtype=cutlass.Float32,
    )
    for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
        index = bx * tile + j
        if index < _count:
            node = cutlass.Int32(Level[index])
            if leaf:
                update_leaf_dop(
                    kind,
                    cutlass.Int32(Tree[node, 3]),
                    bounds_state,
                    Q,
                    F,
                    predict,
                    arg_Dop,
                    True,
                    0.0,
                    body_box,
                )
            for k in cutlass.range_constexpr(3):
                if leaf:
                    primitive = cutlass.Int32(Tree[node, 3])
                    lo = cutlass.Float32(cutlass.Float32(float("inf")))
                    hi = cutlass.Float32(-cutlass.Float32(float("inf")))
                    for h in cutlass.range_constexpr(3 if kind == 0 else 2):
                        vertex = cutlass.Int32(I[
                                cutlass.Int32(I[Field.surface_tri_indices]) + primitive * 3 + h
                            ]
                            if kind == 0
                            else cutlass.Int32(I[
                                cutlass.Int32(I[Field.surface_edge_indices])
                                + primitive * 4
                                + h
                                + 2
                            ]))
                        future = cutlass.Float32((cutlass.Float32(F[cutlass.Int32(I[Field.inertia]) + vertex * 3 + k]) if predict != 0 else cutlass.Float32(Q[vertex, k])
                                + cutlass.Float32(arg_data_search_delta[world, vertex, k])))
                        lo = min(
                            lo,
                            _coordinate_support(
                                bounds_state, vertex, k, 0, cutlass.Float32(Q[vertex, k]), future, body_box
                            ),
                        )
                        hi = max(
                            hi,
                            _coordinate_support(
                                bounds_state, vertex, k, 1, cutlass.Float32(Q[vertex, k]), future, body_box
                            ),
                        )
                    Bounds[node, 0, k] = lo
                    Bounds[node, 1, k] = hi
                else:
                    a = cutlass.Int32(Tree[node, 0])
                    b = cutlass.Int32(Tree[node, 1])
                    Bounds[node, 0, k] = min(cutlass.Float32(Bounds[a, 0, k]), cutlass.Float32(Bounds[b, 0, k]))
                    Bounds[node, 1, k] = max(cutlass.Float32(Bounds[a, 1, k]), cutlass.Float32(Bounds[b, 1, k]))


@variants((0, False, 128, False, False), (0, False, 128, True, False), (0, False, 128, True, True), (0, True, 128, False, False), (0, True, 128, True, False), (0, True, 128, True, True), (1, False, 128, False, False), (1, False, 128, True, False), (1, False, 128, True, True), (1, True, 128, False, False), (1, True, 128, True, False), (1, True, 128, True, True))
@cute.jit
def refit(
    kind: cutlass.Constexpr,
    leaf: cutlass.Constexpr,
    tile: cutlass.Constexpr,
    curved: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_ArgAllLevel: cute.Tensor,
    arg_Bounds: cute.Tensor,
    arg_Dop: cute.Tensor,
    arg_Tree: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    predict: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cute.size(arg_ArgAllLevel, mode=[0]) > 0 and cute.size(arg_ArgAllLevel, mode=[0]) > 0:
        _refit(kind, leaf, tile, curved, analytic, False, arg_ArgAllLevel, arg_Bounds, arg_Dop, arg_Tree, arg_data_query_sizes, arg_data_search_delta, arg_integration_integers, arg_integration_positions, arg_integration_scalars, predict).launch(grid=[max(1, cute.ceil_div(cute.size(arg_ArgAllLevel, mode=[1]), tile)), cute.size(arg_ArgAllLevel, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

def aot_exports():
    for function in (group_commit, group_prefix_tiles, group_prefix_offsets, group_scatter, group_filter, coverage_publish, dat_guard_tiles, parents, group_query, group_pair_filter, query_grow_warp, query_grow_small, refit):
        for selected in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in selected)
            yield function, selected, "contact_dat_search_" + function.__name__ + ("_" + suffix if suffix else "")


def aot_arguments(function, selected):
    import inspect
    ranks = iter({
        group_commit: (2, 2, 3, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 2, 2, 2, 2),
        group_prefix_tiles: (2, 3, 2, 2, 2, 2, 2, 3, 3, 3, 3, 2, 2),
        group_prefix_offsets: (2, 3, 2, 2, 2, 2, 2, 2, 3, 3, 2, 2),
        group_scatter: (2, 3, 3, 2, 3, 3, 3, 3, 2, 2),
        group_filter: (2, 3, 2, 3, 3, 3, 3, 2, 2, 2, 2),
        coverage_publish: (2, 2, 2, 3, 2, 2, 2, 2, 2, 2),
        dat_guard_tiles: (3, 3, 3, 2, 2, 3, 3, 2, 3, 2, 2, 3, 2, 3, 2, 2),
        parents: (2, 3),
        group_query: (4, 4, 3, 4, 2, 2, 3, 1, 3, 2, 2, 3, 2, 2, 2),
        group_pair_filter: (4, 3, 2, 3, 3, 2, 2, 2, 3, 1, 3, 3, 2, 2, 3, 2, 2, 2),
        query_grow_warp: (4, 4, 2, 2, 3, 2, 2, 1, 3, 2, 2, 3),
        query_grow_small: (4, 4, 2, 2, 2, 3, 2, 2, 1, 3, 2, 2, 3),
        refit: (2, 4, 4, 3, 1, 3, 2, 3, 2),
    }[function])
    integer_fields = {'arg_pages_Heads', 'arg_data_Counts', 'arg_integration_status', 'arg_ArgAllLevel', 'arg_data_vertex_dirty', 'arg_Tree', 'arg_QueryPlan', 'arg_data_guard_partial', 'arg_pages_Counts', 'arg_pages_Raw', 'arg_Leaf', 'arg_data_query_sizes', 'arg_history_control', 'arg_data_control', 'arg_pages_Sizes', 'arg_Wide', 'arg_pages_vertex_dirty', 'arg_pages_Changed', 'arg_data_Raw', 'arg_pages_Pages', 'arg_data_DependencyMask', 'arg_pages_Mask', 'arg_integration_integers', 'arg_pages_DependencyMask', 'arg_pages_State', 'arg_LevelRanges', 'arg_pages_Lengths', 'arg_data_node_dirty', 'arg_pages_node_dirty', 'arg_pages_Queue', 'arg_pages_Canonical', 'arg_Levels', 'arg_pages_Free', 'arg_Parents', 'arg_pages_control', 'arg_data_query_rows', 'arg_data_Queue'}
    values = list(selected)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(selected):]:
        if parameter.annotation is cute.Tensor:
            rank = next(ranks)
            values.append(cute.runtime.make_fake_tensor(
                cutlass.Int32 if name in integer_fields else cutlass.Float32,
                tuple(cute.sym_int32() for _ in range(rank)),
                (*[cute.sym_int64() for _ in range(rank - 1)], 1),
            ))
        elif parameter.annotation is cutlass.Int32:
            values.append(cutlass.Int32(0))
        elif parameter.annotation is cutlass.Int64:
            values.append(cutlass.Int64(0))
        elif parameter.annotation is cutlass.Float32:
            values.append(cutlass.Float32(0.0))
        elif parameter.annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            raise TypeError(f"Unsupported search argument: {function.__name__}.{name}")
    return tuple(values)
