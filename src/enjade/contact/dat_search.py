# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# ruff: noqa: E741
"""Search-cache ownership and fixed native call sequences."""
from __future__ import annotations
import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
from enjade.contact.views import element_ptr
from enjade.aot.backend import set_conditional, warp_bitor
from enjade.aot.declarations import batched_kernel, kernel_launcher, kernel_exports, tensor_arguments, variants
from enjade.common.device import warp_increment
from enjade.common.math import dot
from enjade.common.views import leading_slice, local_arrays
from enjade.contact.geometry import mesh_ids, pair_geometry, projected_gap, local_pair_radius, search_bound, shape_pair_eligible, swept_shape_bounds, vertex_extent, vertex_shape
from enjade.contact.views import block_any
from enjade.contact.bvh import outside_root, SegmentBounds, diagonal_bounds, leaf_vertex, update_leaf_dop, body_box_bound
from enjade.contact.views import MotionBoundsData, ShapeStateData
from enjade.contact.geometry import _shape_segment, segment_witness
from enjade.contact.views import mesh_eligible, search_layout
from enjade.common.fields import Field

@cute.jit
def _retain_row(w, e, primary, *, arg_integration_status: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Counts: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_control: cute.Tensor):
    _cap = cute.size(arg_pages_Raw, mode=[1])
    counters = leading_slice(arg_pages_control, w)
    row = warp_increment(counters, 1)
    if row < _cap:
        # Only published rows own ordinals. On overflow, counting a discarded
        # row creates a live canonical slot that scatter never initializes.
        ordinal = cute.arch.atomic_add(element_ptr(arg_pages_Counts, w, primary), cutlass.Int32(1))
        for k in cutlass.range_constexpr(4):
            arg_pages_Raw[w, row, k] = cutlass.Int32(arg_pages_Canonical[w, e, k])
        arg_pages_Queue[w, row, 0] = primary
        arg_pages_Queue[w, row, 1] = ordinal
    else:
        cute.arch.atomic_or(element_ptr(arg_integration_status, w, 2), cutlass.Int32(5))


@cute.jit
def _edge_direction(ids, direction, own_node, node, world, slack: cutlass.Float32, predict: cutlass.Int32, *, arg_Bounds: cute.Tensor, arg_Tree: cute.Tensor, arg_data_node_dirty: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor):
    _nn = cute.size(arg_Tree, mode=[1])
    _total_nodes = cute.size(arg_data_node_dirty, mode=[1])
    I = leading_slice(arg_integration_integers, world)
    F = leading_slice(arg_integration_scalars, world)
    Q = leading_slice(arg_integration_positions, world)
    Delta = arg_data_search_delta
    target_node = node if direction == 0 else own_node
    dirty = cutlass.Int32(arg_data_node_dirty[world, _total_nodes - _nn + target_node])
    for h in cutlass.range_constexpr(2):
        v = cutlass.Int32(ids[2 * direction + h])
        dirty = max(dirty, cutlass.Int32(arg_data_vertex_dirty[world, v]))
    accepted = dirty != 0
    for k in cutlass.range_constexpr(3):
        lower = cutlass.Float32(cutlass.Float32(float("inf")))
        upper = cutlass.Float32(-cutlass.Float32(float("inf")))
        for h in cutlass.range_constexpr(2):
            v = cutlass.Int32(ids[2 * direction + h])
            future = (cutlass.Float32(F[cutlass.Int32(I[Field.inertia]) + v * 3 + k]) if predict != 0 else cutlass.Float32(Q[v, k]) + Delta[world, v, k])
            bend = Delta[world, v, 3] if cute.size(Delta, mode=[2]) >= 4 else 0.0
            lower = min(lower, min(cutlass.Float32(Q[v, k]), future) - bend)
            upper = max(upper, max(cutlass.Float32(Q[v, k]), future) + bend)
        margin = cutlass.Float32(arg_integration_settings[world, 1])
        hi = arg_Bounds[world, target_node, 1, k] + margin + 2 * slack
        lo = arg_Bounds[world, target_node, 0, k] - margin - 2 * slack
        if lower > hi + 1e-6 * max(1.0, abs(lower)) or upper < lo - 1e-6 * max(1.0, abs(upper)):
            accepted = False
    return accepted


@cute.jit
def _separated(kind, values, axis, scale, radius, slack):
    length = cute.math.sqrt(dot(axis, axis))
    one_norm = abs(axis[0]) + abs(axis[1]) + abs(axis[2])
    limit = radius * length + 2 * slack * one_norm + 1e-6 * scale * max(1.0, one_norm)
    return projected_gap(kind, values) > limit


@cute.jit
def _segment_separated(delta, a, b, margin, slack, start=SegmentBounds.start):
    # Use the existing EE projection test on the two capsule axes. The
    # witness proposes an axis only. Both complete segments must separate.
    p, q, r, s, left, right, axis = local_arrays(7)
    scale = cutlass.Float32(1)
    for k in cutlass.range_constexpr(3):
        p[k], q[k] = delta[a, start + k], delta[a, start + 3 + k]
        r[k], s[k] = delta[b, start + k], delta[b, start + 3 + k]
        scale = max(scale, abs(p[k]), abs(q[k]), abs(r[k]), abs(s[k]))
    segment_witness(p, q, r, s, left, right)
    for k in cutlass.range_constexpr(3):
        axis[k] = left[k] - right[k]
    values, = local_arrays(1, (4,))
    values[0], values[1] = dot(p, axis), dot(q, axis)
    values[2], values[3] = dot(r, axis), dot(s, axis)
    return _separated(1, values, axis, scale, delta[a, start + 6] + delta[b, start + 6] + margin, slack)


@cute.jit
def _filter(world, kind: cutlass.Constexpr, left, right, analytic: cutlass.Constexpr, slack: cutlass.Float32, triangles: cutlass.Int32, predict: cutlass.Int32, motion, *, arg_data_Counts: cute.Tensor, arg_data_Queue: cute.Tensor, arg_data_Raw: cute.Tensor, arg_data_cache_motion: cute.Tensor, arg_data_control: cute.Tensor, arg_data_rest: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    integers = leading_slice(arg_integration_integers, world)
    scalars = leading_slice(arg_integration_scalars, world)
    positions = leading_slice(arg_integration_positions, world)
    rest = leading_slice(arg_data_rest, world)
    count = leading_slice(arg_integration_status, world)
    settings = leading_slice(arg_integration_settings, world)
    ids, = local_arrays(1, (4,), cutlass.Int32)
    mesh_ids(integers, kind, left, right, ids)
    radius = local_pair_radius(kind, left, right, integers, arg_data_cache_motion, world,
                               cutlass.Float32(settings[1]), analytic=analytic)
    ownership, = local_arrays(1, (2,), cutlass.Int32)
    eligible = shape_pair_eligible(kind, left, right, integers) if analytic else True
    valid = cutlass.Int32(mesh_eligible(integers, kind, ids, ownership) and eligible)
    x, = local_arrays(1, (4, 3))
    weights, = local_arrays(1, (4,))
    axis, = local_arrays(1)
    distance, = local_arrays(1, (1,))
    values, = local_arrays(1, (4,))
    scale = cutlass.Float32(1)
    eps = scalars[integers[Field.dat_eps]]
    if valid != 0 and ownership[1] != 0 and settings[8] > 0:
        for h in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(3):
                x[h, k] = rest[ids[h], k]
        pair_geometry(kind, x, weights, axis, distance, eps)
        if distance[0] < settings[8]:
            valid = 0
    if valid != 0:
        for h in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(3):
                x[h, k] = positions[ids[h], k]
        sa = vertex_shape(integers, cutlass.Int32(ids[0])) if analytic else -1
        sb = vertex_shape(integers, cutlass.Int32(ids[1])) if analytic else -1
        if analytic and kind == 0 and (sa >= 0 or sb >= 0):
            for k in cutlass.range_constexpr(3):
                axis[k] = x[0, k] - x[1, k]
            norm2 = dot(axis, axis)
            for k in cutlass.range_constexpr(3):
                axis[k] /= max(cute.math.sqrt(norm2), 1e-30)
        else:
            pair_geometry(kind, x, weights, axis, distance, eps)
        for k in cutlass.range_constexpr(3):
            axis[k] = axis[k] if cute.math.isfinite(axis[k]) else 0.0
        for h in cutlass.range_constexpr(4):
            values[h] = 0.0
            for k in cutlass.range_constexpr(3):
                values[h] += x[h, k] * axis[k]
                scale = max(scale, abs(x[h, k]))
        if predict == 0 and _separated(kind, values, axis, scale, radius, slack):
            valid = 0
    if valid != 0:
        row = warp_increment(leading_slice(arg_data_control, world), 1)
        if row < cute.size(arg_data_Raw, mode=[1]):
            if cutlass.const_expr(motion is not None):
                # Terminal Hybrid DAT consumes this queue once. Test both radii
                # against the same separating axis without materializing pages.
                live = local_pair_radius(kind, left, right, integers, motion, world,
                                         cutlass.Float32(settings[1]), analytic=analytic)
                if not _separated(kind, values, axis, scale, live, 0.0):
                    off = warp_increment(leading_slice(arg_data_Counts, world), kind)
                    dest = off if kind == 0 else cute.size(arg_data_Raw, mode=[1]) - 1 - off
                    arg_data_Queue[world, dest, 0] = left
                    arg_data_Queue[world, dest, 1] = right
            else:
                primary = (right if kind == 0 else triangles + left)
                arg_data_Raw[world, row, 3] = (left if kind == 0 else right)
                arg_data_Queue[world, row, 0] = primary
                arg_data_Queue[world, row, 1] = cute.arch.atomic_add(element_ptr(arg_data_Counts, world, primary), cutlass.Int32(1))
                for k in cutlass.range_constexpr(3):
                    arg_data_Raw[world, row, k] = (cutlass.Float32(axis[k])).bitcast(cutlass.Int32)
        else:
            cute.arch.atomic_or(element_ptr(count, 2), cutlass.Int32(5))


@cute.jit
def _dirty_leaf(state, kind: cutlass.Constexpr, primitive, *, arg_data_vertex_dirty: cute.Tensor):
    I = state.integers
    changed = cutlass.Int32(0)
    for h in cutlass.range_constexpr(3 if kind == 0 else 2):
        vertex = leaf_vertex(I, kind, primitive, h)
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
def _vertex_interval(state, v, k, Q, F, predict, body_box: cutlass.Constexpr):
    x = Q[v, k]
    end = x + state.displacement[state.world, v, k]
    if cutlass.const_expr(F is not None):
        if predict != 0:
            end = F[state.integers[Field.inertia] + 3 * v + k]
    return (_coordinate_support(state, v, k, 0, x, end, body_box),
            _coordinate_support(state, v, k, 1, x, end, body_box))


@cute.jit
def _leaf_interval(state, kind: cutlass.Constexpr, primitive, k, Q, F, predict, body_box: cutlass.Constexpr):
    first = leaf_vertex(state.integers, kind, primitive, 0)
    lo, hi = _vertex_interval(state, first, k, Q, F, predict, body_box)
    for h in cutlass.range_constexpr(1, 3 if kind == 0 else 2):
        v = leaf_vertex(state.integers, kind, primitive, h)
        if not state.analytic or v != first:
            lower, upper = _vertex_interval(state, v, k, Q, F, predict, body_box)
            lo, hi = min(lo, lower), max(hi, upper)
    return lo, hi


@cute.jit
def _grow_leaf_geometry(state, node, kind: cutlass.Constexpr, primitive, lo, hi, slack,
                        body_box: cutlass.Constexpr, box, dop, positions):
    positions = leading_slice(positions, state.world)
    update_leaf_dop(kind, primitive, state, positions, None, 0, dop, False, slack, body_box)
    outside = cutlass.Int32(0)
    for k in cutlass.range_constexpr(3):
        lo[k], hi[k] = _leaf_interval(state, kind, primitive, k, positions, None, 0, body_box)
        if lo[k] < box[node, 0, k] or hi[k] > box[node, 1, k]:
            outside = 1
        lo[k] -= slack
        hi[k] += slack
    if outside != 0:
        for k in cutlass.range_constexpr(3):
            lo[k] = min(box[node, 0, k], lo[k])
            hi[k] = max(box[node, 1, k], hi[k])
            box[node, 0, k], box[node, 1, k] = lo[k], hi[k]
    return outside


@cute.jit
def _page_pair(primary, secondary, triangles):
    edge = primary >= triangles
    return cutlass.Int32(edge), primary - triangles if edge else secondary, secondary if edge else primary


@cute.jit
def _retain_clean_page(I, w, primary, page, lane, triangles, *, arg_integration_status: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Counts: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_control: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_vertex_dirty: cute.Tensor):
    if lane < arg_pages_Pages[w, page, 2]:
        e = page * 16 + lane
        ids, = local_arrays(1, (4,), cutlass.Int32)
        kind, left, right = _page_pair(primary, arg_pages_Canonical[w, e, 3], triangles)
        mesh_ids(I, kind, left, right, ids)
        changed = cutlass.Int32(0)
        for k in cutlass.range_constexpr(4):
            changed = max(changed, arg_pages_vertex_dirty[w, ids[k]])
        if changed == 0:
            _retain_row(w, e, primary, arg_integration_status=arg_integration_status, arg_pages_Canonical=arg_pages_Canonical, arg_pages_Counts=arg_pages_Counts, arg_pages_Queue=arg_pages_Queue, arg_pages_Raw=arg_pages_Raw, arg_pages_control=arg_pages_control)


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
    if arg_pages_control[w, 0] != 0:
        reset = arg_pages_control[w, 5] != 0
        if t < 32:
            dirty_mask[t] = arg_pages_DependencyMask[w, t]
        cute.arch.sync_threads()
        for x in cutlass.range(bx * tile + t, _nodes, jobs * tile):
            arg_pages_node_dirty[w, x] = 0
        lazy = cute.size(arg_pages_control, mode=[1]) > 7
        if reset and not lazy:
            for page in cutlass.range(bx * tile + t, _pages, jobs * tile):
                arg_pages_Free[w, page] = _pages - 1 - page
                arg_pages_Pages[w, page, 0] = -1
                arg_pages_Pages[w, page, 1] = -1
                arg_pages_Pages[w, page, 2] = 0
        if bx == 0 and t == 0:
            if reset:
                arg_pages_State[w, 0] = _pages
                arg_pages_State[w, 1] = 0
                arg_pages_State[w, 2] = 0
            if lazy:
                # Snapshot the virgin/free boundary before concurrent pops
                # advance the high-water mark in group_prefix_offsets.
                arg_pages_control[w, 7] = arg_pages_State[w, 1]
        I = leading_slice(arg_integration_integers, w)
        # A large fan of VT contacts may share a single primary triangle.
        # Traverse published pages in parallel if group walks cannot fill
        # the launch. Fall back to chains for fragmented high-water ranges.
        split = cutlass.Boolean(False)
        pages = cutlass.Int32(0)
        if not reset and _groups < jobs * (tile // 32):
            pages = arg_pages_State[w, 1]
            split = pages >= 2 * _groups and pages <= arg_pages_State[w, 2]
        for primary in cutlass.range(bx * (tile // 32) + warp, _groups, jobs * (tile // 32)):
            dirty = (arg_pages_Mask[w, primary, lane] & dirty_mask[lane]) != 0
            affected = cutlass.Int32(reset) | cute.arch.vote_any_sync(dirty)
            if lane == 0:
                arg_pages_Changed[w, primary] = affected
                if reset:
                    arg_pages_Heads[w, primary] = -1
                    arg_pages_Lengths[w, primary] = 0
            if not reset and not split and affected != 0:
                page = arg_pages_Heads[w, primary]
                while page >= 0:
                    _retain_clean_page(I, w, primary, page, lane, triangles, arg_integration_status=arg_integration_status, arg_pages_Canonical=arg_pages_Canonical, arg_pages_Counts=arg_pages_Counts, arg_pages_Queue=arg_pages_Queue, arg_pages_Raw=arg_pages_Raw, arg_pages_control=arg_pages_control, arg_pages_Pages=arg_pages_Pages, arg_pages_vertex_dirty=arg_pages_vertex_dirty)
                    page = arg_pages_Pages[w, page, 0]
        if split:
            for page in cutlass.range(bx * (tile // 32) + warp, pages, jobs * (tile // 32)):
                primary = arg_pages_Pages[w, page, 1]
                if primary >= 0 and arg_pages_Pages[w, page, 2] > 0:
                    # Changed is produced concurrently by other CTAs. Recompute
                    # its predicate from the immutable mask snapshot.
                    dirty = (arg_pages_Mask[w, primary, lane] & dirty_mask[lane]) != 0
                    if cute.arch.vote_any_sync(dirty):
                        _retain_clean_page(I, w, primary, page, lane, triangles, arg_integration_status=arg_integration_status, arg_pages_Canonical=arg_pages_Canonical, arg_pages_Counts=arg_pages_Counts, arg_pages_Queue=arg_pages_Queue, arg_pages_Raw=arg_pages_Raw, arg_pages_control=arg_pages_control, arg_pages_Pages=arg_pages_Pages, arg_pages_vertex_dirty=arg_pages_vertex_dirty)


group_commit = batched_kernel(_group_commit, "arg_pages_control", (128,), jobs="jobs", guard=True)

@cute.kernel
def _group_prefix_tiles(tile: cutlass.Constexpr, arg_integration_status: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Changed: cute.Tensor, arg_pages_Counts: cute.Tensor, arg_pages_Free: cute.Tensor, arg_pages_Heads: cute.Tensor, arg_pages_Lengths: cute.Tensor, arg_pages_Mask: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_State: cute.Tensor, arg_pages_control: cute.Tensor):
    _groups = cute.size(arg_pages_Counts, mode=[1])
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    t = cute.arch.thread_idx()[0]
    lane = t % 32
    primary = bx * (tile // 32) + t // 32
    if cutlass.Int32(arg_pages_control[w, 0]) != 0 and primary < _groups:
        # Query arrivals may touch a group with no old dirty dependency.
        changed = arg_pages_Changed[w, primary] != 0
        copy_old = not changed and arg_pages_Counts[w, primary] > 0
        if changed or copy_old:
            arg_pages_Mask[w, primary, lane] = 0
            page = cutlass.Int32(arg_pages_Heads[w, primary])
            while page >= 0:
                next_page = cutlass.Int32(arg_pages_Pages[w, page, 0])
                if copy_old and lane < cutlass.Int32(arg_pages_Pages[w, page, 2]):
                    _retain_row(w, page * 16 + lane, primary, arg_integration_status=arg_integration_status, arg_pages_Canonical=arg_pages_Canonical, arg_pages_Counts=arg_pages_Counts, arg_pages_Queue=arg_pages_Queue, arg_pages_Raw=arg_pages_Raw, arg_pages_control=arg_pages_control)
                cute.arch.sync_warp()
                if lane == 0:
                    slot = cute.arch.atomic_add(element_ptr(arg_pages_State, w, 0), cutlass.Int32(1))
                    arg_pages_Free[w, slot] = page
                    arg_pages_Pages[w, page, 2] = 0
                    arg_pages_Pages[w, page, 1] = -1
                page = next_page
            if lane == 0:
                arg_pages_Changed[w, primary] = 1
                arg_pages_Heads[w, primary] = -1
                cute.arch.atomic_add(element_ptr(arg_pages_State, w, 2), -cutlass.Int32(arg_pages_Lengths[w, primary]))
                arg_pages_Lengths[w, primary] = 0


group_prefix_tiles = batched_kernel(_group_prefix_tiles, "arg_pages_Counts", (256,), tile=8, threads=256, guard=True)

@cute.jit
def _primary_vertex(I, primary, triangles, k):
    v = cutlass.Int32(0)
    if primary < triangles:
        v = I[I[Field.surface_tri_indices] + 3 * primary + k]
    else:
        v = I[I[Field.surface_edge_indices] + 4 * (primary - triangles) + 2 + k]
    return v


@cute.kernel
def _group_prefix_offsets(tile: cutlass.Constexpr, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_status: cute.Tensor, arg_pages_Changed: cute.Tensor, arg_pages_Counts: cute.Tensor, arg_pages_Free: cute.Tensor, arg_pages_Heads: cute.Tensor, arg_pages_Lengths: cute.Tensor, arg_pages_Mask: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_State: cute.Tensor, arg_pages_control: cute.Tensor, capacity: cutlass.Int32, triangles: cutlass.Int32):
    _n = cute.size(arg_integration_positions, mode=[1])
    _groups = cute.size(arg_pages_Counts, mode=[1])
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    I = leading_slice(arg_integration_integers, w)
    for t in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
        primary = bx * tile + t
        if primary < _groups:
            if cutlass.Int32(arg_pages_control[w, 0]) != 0 and cutlass.Int32(arg_pages_Changed[w, primary]) != 0:
                count = cutlass.Int32(arg_pages_Counts[w, primary])
                needed = cute.ceil_div(count, 16)
                end = cute.arch.atomic_add(element_ptr(arg_pages_State, w, 0), -needed)
                old_total = cute.arch.atomic_add(element_ptr(arg_pages_State, w, 2), count)
                if end >= needed and old_total + count <= capacity:
                    arg_pages_Lengths[w, primary] = count
                    previous = cutlass.Int32(-1)
                    for j in cutlass.range(needed):
                        # The untouched bottom of the stack is the implicit
                        # reversed sequence. Only recycled slots need a read.
                        page = cute.size(arg_pages_Pages, mode=[1]) - end + j
                        if cute.size(arg_pages_control, mode=[1]) <= 7:
                            page = cutlass.Int32(arg_pages_Free[w, end - 1 - j])
                        elif page < arg_pages_control[w, 7]:
                            page = cutlass.Int32(arg_pages_Free[w, end - 1 - j])
                        if j == 0:
                            arg_pages_Heads[w, primary] = page
                        else:
                            arg_pages_Pages[w, previous, 0] = page
                        arg_pages_Pages[w, page, 0] = -1
                        arg_pages_Pages[w, page, 1] = primary
                        arg_pages_Pages[w, page, 2] = min(16, count - j * 16)
                        cute.arch.atomic_max(element_ptr(arg_pages_State, w, 1), page + 1)
                        previous = page
                else:
                    cute.arch.atomic_or(element_ptr(arg_integration_status, w, 2), cutlass.Int32(5))
                if count > 0:
                    for k in cutlass.range_constexpr(3):
                        if primary < triangles or k < 2:
                            vertex = _primary_vertex(I, primary, triangles, k)
                            bucket = vertex * 1024 // _n
                            word = bucket // 32
                            bit = cutlass.Int32(cutlass.Uint32(1) << (bucket % 32))
                            arg_pages_Mask[w, primary, word] = cutlass.Int32(arg_pages_Mask[
                                w, primary, word
                            ]) | bit


group_prefix_offsets = batched_kernel(_group_prefix_offsets, "arg_pages_Counts", (256,), tile=256, threads=256, guard=True)

@cute.kernel
def _group_scatter(tile: cutlass.Constexpr, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Heads: cute.Tensor, arg_pages_Mask: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_Sizes: cute.Tensor, arg_pages_control: cute.Tensor, jobs: cutlass.Int32, triangles: cutlass.Int32):
    _n = cute.size(arg_integration_positions, mode=[1])
    _cap = cute.size(arg_pages_Raw, mode=[1])
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    I = leading_slice(arg_integration_integers, w)
    t = cute.arch.thread_idx()[0]
    if bx == 0 and t < 2:
        arg_pages_Sizes[w, t] = 0
    if arg_pages_control[w, 0] != 0:
        for row in cutlass.range(bx * tile + t, min(arg_pages_control[w, 1], _cap), jobs * tile):
            primary = cutlass.Int32(arg_pages_Queue[w, row, 0])
            ordinal = cutlass.Int32(arg_pages_Queue[w, row, 1])
            page = cutlass.Int32(arg_pages_Heads[w, primary])
            for skip in cutlass.range(ordinal // 16):
                if page >= 0:
                    page = cutlass.Int32(arg_pages_Pages[w, page, 0])
            if page >= 0:
                for k in cutlass.range_constexpr(4):
                    arg_pages_Canonical[w, page * 16 + ordinal % 16, k] = arg_pages_Raw[w, row, k]
                secondary = arg_pages_Raw[w, row, 3]
                for k in cutlass.range_constexpr(2):
                    if primary >= triangles or k == 0:
                        vertex = secondary
                        if primary >= triangles:
                            vertex = I[I[Field.surface_edge_indices] + 4 * secondary + 2 + k]
                        bucket = vertex * 1024 // _n
                        bit = cutlass.Uint32(1) << (bucket % 32)
                        active = cutlass.Uint32(cute.arch.activemask())
                        peers = cute.arch.match_sync(active, primary * 32 + bucket // 32, "any")
                        merged = warp_bitor(bit, peers)
                        leader = 31 - cute.arch.clz(peers & (~peers + cutlass.Uint32(1)))
                        if cute.arch.thread_idx()[0] % 32 == leader:
                            cute.arch.atomic_or(element_ptr(arg_pages_Mask, w, primary, bucket // 32), cutlass.Int32(merged))


group_scatter = batched_kernel(_group_scatter, "arg_pages_control", (128,), jobs="jobs", guard=True)

@cute.kernel
def _group_filter(tile: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_integration_integers: cute.Tensor, arg_pages_point_motion: cute.Tensor, arg_integration_settings: cute.Tensor, arg_pages_Canonical: cute.Tensor, arg_pages_Pages: cute.Tensor, arg_pages_Queue: cute.Tensor, arg_pages_Raw: cute.Tensor, arg_pages_Sizes: cute.Tensor, arg_pages_State: cute.Tensor, arg_pages_control: cute.Tensor, arg_pages_search_motion: cute.Tensor, jobs: cutlass.Int32, triangles: cutlass.Int32, predict: cutlass.Int32, segments: cutlass.Int32):
    _cap = cute.size(arg_pages_Raw, mode=[1])
    points = arg_pages_point_motion
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    I = leading_slice(arg_integration_integers, w)
    counter = leading_slice(arg_pages_Sizes, w)
    t = cute.arch.thread_idx()[0]
    if bx == 0 and t == 0:
        arg_pages_control[w, 1] = arg_pages_State[w, 2]
    pages = arg_pages_State[w, 1]
    # Each half warp traverses one 16-row page. Common primary
    # coordinates are broadcast by the warp loads, without a CTA barrier.
    for page in cutlass.range(bx * (tile // 16) + t // 16, pages, jobs * (tile // 16)):
        if t % 16 < arg_pages_Pages[w, page, 2]:
            p = arg_pages_Pages[w, page, 1]
            e = page * 16 + t % 16
            secondary = arg_pages_Canonical[w, e, 3]
            kind, left, right = _page_pair(p, secondary, triangles)
            axis, = local_arrays(1, (3,), cutlass.Float32)
            values, = local_arrays(1, (4,), cutlass.Float32)
            scale = cutlass.Float32(1.0)
            for k in cutlass.range_constexpr(3):
                raw_axis = (arg_pages_Canonical[w, e, k]).bitcast(cutlass.Float32)
                axis[k] = (raw_axis if abs(raw_axis) < cutlass.Float32(float("inf")) else 0.0)
            ids, = local_arrays(1, (4,), cutlass.Int32)
            mesh_ids(I, kind, left, right, ids)
            for h in cutlass.range_constexpr(4):
                values[h] = 0.0
                for k in cutlass.range_constexpr(3):
                    coord = cutlass.Float32(points[w, ids[h], k])
                    values[h] += coord * cutlass.Float32(axis[k])
                    scale = max(scale, abs(coord))
            margin = arg_integration_settings[w, 1]
            if cutlass.const_expr(analytic):
                radius = local_pair_radius(kind, left, right, I, arg_pages_search_motion, w, margin, analytic=True)
            else:
                # The same four vertices supply both the projection and the motion bound.
                a = points[w, ids[0], 3]
                b = points[w, ids[1], 3]
                c = points[w, ids[2], 3]
                d = points[w, ids[3], 3]
                high = max(max(0.0, c), d)
                radius = (margin + a + max(b, high) if kind == 0
                          else margin + max(max(0.0, a), b) + high)
            keep = predict != 0 or not _separated(kind, values, axis, scale, radius, 0.0)
            if cutlass.const_expr(analytic):
                # Cached pages include slack. Test both live swept segments
                # before paying for the affine distance solve.
                if keep and predict == 0 and segments != 0:
                    margin = max(arg_integration_settings[w, 0], arg_integration_settings[w, 1])
                    keep = not _segment_separated(leading_slice(points, w), ids[0], ids[1], margin, 0.0, 4)
            if keep:
                index = warp_increment(counter, kind)
                target = (index if kind == 0 else _cap - 1 - index)
                arg_pages_Queue[w, target, 0] = left
                arg_pages_Queue[w, target, 1] = right



group_filter = batched_kernel(_group_filter, "arg_pages_control", (128, False), (128, True), jobs="jobs", guard=True)

@cute.kernel
def _coverage_publish(arg_data_Counts: cute.Tensor, arg_data_DependencyMask: cute.Tensor, arg_data_control: cute.Tensor, arg_data_guard_partial: cute.Tensor, arg_data_saved_settings: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_history_control: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, force: cutlass.Int32, prepared: cutlass.Int32, arg_data_query_sizes: cute.Tensor | None, arg_data_rebuild_stats: cute.Tensor | None, arg_data_State: cute.Tensor | None, arg_data_Sizes: cute.Tensor | None, page_limit: cutlass.Int32, handle: cutlass.Int64):
    world = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    changed = cutlass.Boolean(False)
    for part in cutlass.range(tid, cute.size(arg_data_guard_partial, mode=[1]), 128):
        changed |= arg_data_guard_partial[world, part, 0] != 0
    any_changed = cutlass.Int32(block_any(changed))
    forced = arg_data_guard_partial[world, 0, 1]
    _publish_coverage(world, tid, any_changed, forced,
        arg_data_Counts, arg_data_DependencyMask, arg_data_control,
        arg_data_saved_settings, arg_data_vertex_dirty, arg_history_control,
        arg_integration_integers, arg_integration_settings, arg_integration_status,
        force, prepared, arg_data_query_sizes,
        arg_data_rebuild_stats, arg_data_State, arg_data_Sizes,
        page_limit, handle)


@cute.jit
def _publish_coverage(world, tid, any_changed, forced,
    arg_data_Counts: cute.Tensor, arg_data_DependencyMask: cute.Tensor,
    arg_data_control: cute.Tensor, arg_data_saved_settings: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor, arg_history_control: cute.Tensor,
    arg_integration_integers: cute.Tensor, arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor, force: cutlass.Int32,
    prepared: cutlass.Int32, arg_data_query_sizes: cute.Tensor | None,
    arg_data_rebuild_stats: cute.Tensor | None, arg_data_State: cute.Tensor | None,
    arg_data_Sizes: cute.Tensor | None, page_limit: cutlass.Int32,
    handle: cutlass.Int64, segments: cutlass.Constexpr = False,
):
    if tid < 14 and forced != 0:
        arg_data_saved_settings[world, tid] = arg_integration_settings[world, tid]
    if tid == 0:
        if cutlass.const_expr(arg_data_rebuild_stats is not None):
            assert arg_data_query_sizes is not None
            if any_changed == 0:
                arg_data_query_sizes[world] = 0
            arg_data_rebuild_stats[world, any_changed] += 1
            # Ordinary IF for broad-only consumers. The combined mesh
            # queue uses the same decision for rebuild and cached workloads.
            if cutlass.const_expr(segments):
                # The following assembly needs the phase even on a cache hit.
                arg_data_control[world, 6] = force
            route = any_changed
            if (segments or page_limit > 0) and any_changed == 0:
                assert arg_data_Sizes is not None and arg_data_State is not None
                # Without scatter the two output queue heads still need clearing.
                arg_data_Sizes[world, 0] = 0
                arg_data_Sizes[world, 1] = 0
                # Slot 1 is the page high-water mark. Slot 2 counts live pairs.
                live = arg_data_State[world, 2 if segments else 1]
                if live > page_limit:
                    route = cutlass.Int32(2)
                    arg_data_rebuild_stats[world, 2] += 1
            if handle != 0:
                set_conditional(cutlass.Uint64(handle), cutlass.Uint32(route))
        arg_data_control[world, 0] = any_changed
        if segments and force != 0 and any_changed != 0:
            forced = cutlass.Int32(1)
        arg_data_control[world, 5] = forced
        if any_changed != 0:
            arg_data_control[world, 4] = (0 if forced != 0 else cutlass.Int32(arg_data_control[world, 1]))
            arg_data_control[world, 1] = 0
            arg_data_control[world, 2] = 1
            arg_data_control[world, 3] = 1 if force != 0 else arg_data_control[world, 3] + 1
    if any_changed != 0:
        vertices = cute.size(arg_data_vertex_dirty, mode=[1])
        for bucket in cutlass.range(tid, 1024, cute.arch.block_dim()[0]):
            dirty = cutlass.Int32(0)
            for v in cutlass.range(cute.ceil_div(bucket * vertices, 1024),
                                   cute.ceil_div((bucket + 1) * vertices, 1024)):
                dirty |= arg_data_vertex_dirty[world, v]
            bits = cutlass.Uint32(cute.arch.vote_ballot_sync(dirty != 0))
            if tid % 32 == 0:
                arg_data_DependencyMask[world, bucket // 32] = (cutlass.Int32(bits))
        for g in cutlass.range(tid, cute.size(arg_data_Counts, mode=[1]), cute.arch.block_dim()[0]):
            arg_data_Counts[world, g] = 0
    if tid == 0 and prepared != 0:
        arg_integration_status[world, 0] = 0
        arg_integration_status[world, 1] = 0
        if cutlass.Int32(arg_history_control[world, 0]) < 2147483647:
            arg_history_control[world, 0] = cutlass.Int32(arg_history_control[world, 0]) + 1
        else:
            cute.arch.atomic_or(element_ptr(arg_integration_status, world, 2), cutlass.Int32(2))
        arg_history_control[world, 2] = 0
        arg_history_control[world, 3] = 0
        arg_integration_integers[world, Field.dat_vertex_count] = 0


@variants(())
@kernel_launcher(_coverage_publish, omit=("arg_data_query_sizes", "arg_data_rebuild_stats", "arg_data_State", "arg_data_Sizes", "page_limit", "handle"))
@cute.jit
def coverage_publish(*args):
    a = coverage_publish.arguments(*args)
    _coverage_publish(*args[:-1], None, None, None, None, cutlass.Int32(0), cutlass.Int64(0)).launch(
        grid=(cute.size(a.arg_integration_integers, mode=[0]), 1, 1), block=(128, 1, 1), stream=a.stream)


@variants(())
@kernel_launcher(_coverage_publish, omit=("force", "prepared"))
@cute.jit
def publish_incremental(*args):
    a = publish_incremental.arguments(*args)
    _coverage_publish(*args[:-7], cutlass.Int32(0), cutlass.Int32(0), *args[-7:-1]).launch(
        grid=(1, 1, 1), block=(128, 1, 1), stream=a.stream)


@cute.jit
def _affine_sweep(state, world, body, shape):
    # The capsule axis already follows A. Bound the transformed ball by
    # sqrt(||A^T A||_inf) * radius and the displacement of every material
    # point by ||delta A||_F * its maximum distance from the body origin.
    stretch2 = cutlass.Float32(0)
    motion2 = cutlass.Float32(0)
    for i in cutlass.range_constexpr(3):
        row = cutlass.Float32(0)
        for j in cutlass.range_constexpr(3):
            entry = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                entry += state.pose[world, body, 3 + 3*i + k] * state.pose[world, body, 3 + 3*j + k]
            row += abs(entry)
            delta = state.motion[world, body, 3 + 3*i + j]
            motion2 += delta * delta
        stretch2 = max(stretch2, row)
    return cute.math.sqrt(stretch2), state.radii[shape] * cute.math.sqrt(motion2)


@cute.jit
def _proxy_motion(I, vertex, length, stretch):
    # local_pair_radius adds the rest extent. Include any expansion of
    # the offset from the proxy to the shape under the affine map.
    return length + max(0.0, stretch - 1.0) * vertex_extent(I, vertex)


@cute.kernel
def _segment_coverage(
    arg_body_anchor: cute.Tensor, arg_body_motion: cute.Tensor,
    arg_data_anchor: cute.Tensor, arg_data_cache_motion: cute.Tensor,
    arg_data_search_delta: cute.Tensor, arg_data_search_motion: cute.Tensor,
    arg_data_point_motion: cute.Tensor, arg_integration_displacement: cute.Tensor,
    arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor,
    arg_data_Counts: cute.Tensor, arg_data_DependencyMask: cute.Tensor,
    arg_data_control: cute.Tensor, arg_data_saved_settings: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor, arg_history_control: cute.Tensor,
    arg_integration_integers: cute.Tensor, arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_rebuild_stats: cute.Tensor, arg_data_State: cute.Tensor,
    arg_body_factor: cute.Tensor, arg_body_curve: cute.Tensor,
    arg_candidates_I: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_plane_data_table: cute.Tensor,
    arg_integration_factors: cute.Tensor, arg_iteration_Caps: cute.Tensor,
    arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor,
    arg_data_query_rows: cute.Tensor, arg_data_Queue: cute.Tensor,
    arg_data_Sizes: cute.Tensor, triangles: cutlass.Int32, plane_count: cutlass.Int32, slack: cutlass.Float32, force: cutlass.Int32,
    handle: cutlass.Int64,
):
    """Check packed proxy coverage and publish the normal page-cache decision."""
    from enjade.contact.dat_refine import _initialize_vertex, _plane_accept_point, _publish_factors

    world = cute.arch.block_idx()[0]
    tid, stride = cute.arch.thread_idx()[0], cute.arch.block_dim()[0]
    I = leading_slice(arg_integration_integers, world)
    Q = leading_slice(arg_integration_positions, world)
    D = leading_slice(arg_integration_displacement, world)
    anchor = leading_slice(arg_data_anchor, world)
    cached = leading_slice(arg_data_search_delta, world)
    size = cute.size(arg_iteration_Next, mode=[1])
    # _unknown maps every proxy to an owner after the vertex slots.
    # The rigid-only solver never limits the vertex slots themselves.
    start = cute.size(arg_integration_factors, mode=[1])
    for index in cutlass.range(tid, 2 + size - start, stride):
        v = index if index < 2 else start + index - 2
        _initialize_vertex(
            world, v,
            arg_candidates_ActiveCount=arg_candidates_ActiveCount, arg_integration_integers=arg_integration_integers,
            arg_integration_status=arg_integration_status, arg_iteration_Caps=arg_iteration_Caps,
            arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous,
            arg_search_data_Sizes=arg_data_Sizes,
        )
    # Joint DAT reads its own packed header, separate from integration.
    if triangles > 0 and tid == 0:
        arg_candidates_I[world, Field.candidate_count] = 0
    # block_any below also synchronizes the DAT initialization.
    settings_changed = arg_data_control[world, 2] == 0
    if tid < 14:
        settings_changed |= arg_integration_settings[world, tid] != arg_data_saved_settings[world, tid]
    forced = cutlass.Int32(block_any(settings_changed))
    changed = cutlass.Boolean(False)
    half = stride // 2
    count = I[Field.collision_vertex_count]
    # Plane DAT and proxy coverage read the same anchor independently.
    # Assign disjoint warps and join once when publishing the factors.
    for j in cutlass.range(tid if tid < half else count, count, half):
        v = I[I[Field.collision_vertices] + j]
        _plane_accept_point(
            world, v,
            True, plane_count,
            I[Field.body_count], arg_body_anchor=arg_body_anchor,
            arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion,
            arg_candidates_I=arg_integration_integers, arg_integration_displacement=arg_integration_displacement,
            arg_integration_factors=arg_integration_factors, arg_integration_scalars=arg_integration_scalars,
            arg_iteration_Caps=arg_iteration_Caps, arg_iteration_Next=arg_iteration_Next,
            arg_plane_data_table=arg_plane_data_table,
        )
    for j in cutlass.range(tid - half if tid >= half else count, count, half):
        v = I[I[Field.collision_vertices] + j]
        vertex_changed = forced
        # A sphere is a zero-length capsule. Cache its two endpoint
        # supports alongside the existing swept box in search_delta.
        F = leading_slice(arg_integration_scalars, world)
        state = ShapeStateData.from_packed(I, F, arg_body_anchor, motion=arg_body_motion)
        shape = vertex_shape(I, v)
        body = state.shapes[shape, 1]
        origin, center, axis, p, q, linear, angular = local_arrays(7)
        scale = max(cutlass.Float32(1), F[I[Field.length_scale]])
        for k in cutlass.range_constexpr(3):
            # Express every proxy in the same translated frame. Only
            # the anchor is shifted, never the proposed body motion.
            origin[k] = arg_body_anchor[world, 0, k]
            linear[k], angular[k] = arg_body_motion[world, body, k], arg_body_motion[world, body, k+3]
            scale = max(scale, abs(origin[k]), abs(arg_body_anchor[world, body, k]))
        _shape_segment(state, world, shape, origin, center, axis, p, q)
        affine = cute.size(arg_body_anchor, mode=[2]) == 12
        theta = cutlass.Float32(0)
        stretch = cutlass.Float32(1)
        sweep_bound = cutlass.Float32(0)
        if affine:
            stretch, sweep_bound = _affine_sweep(state, world, body, shape)
        else:
            theta = cute.math.sqrt(dot(angular, angular))
            sweep_bound = state.radii[shape] * theta * (1 + 0.5 * theta)
        length = cute.math.sqrt(dot(linear, linear)) + sweep_bound
        pad = 256 * 2**-23 * (scale + state.radii[shape] * max(1.0, stretch) + length)
        radius = state.data[shape, 12] * stretch + F[I[Field.collision_thickness] + v]
        gamma = F[I[Field.dat_gamma]]
        lo, hi = local_arrays(2)
        for k in cutlass.range_constexpr(3):
            sweep = sweep_bound
            if not affine:
                # Rotation about k cannot move a point along k.
                u, v_angle = angular[(k+1)%3], angular[(k+2)%3]
                sweep = state.radii[shape] * (cute.math.sqrt(u*u + v_angle*v_angle) + 0.5 * theta * theta)
            extent = radius + (sweep + pad) / gamma
            lo[k] = min(p[k], q[k]) - extent + min(0.0, linear[k]) / gamma
            hi[k] = max(p[k], q[k]) + extent + max(0.0, linear[k]) / gamma
            if lo[k] < cached[v, 4+k] - slack or hi[k] > cached[v, 7+k] + slack:
                vertex_changed = 1
        radius += (length + pad) / gamma
        # The same per-coordinate slack covers the BVH box and
        # arbitrary cached projections in _separated.
        # When a correction shrinks the radius its unused part
        # also covers Euclidean endpoint drift outside the slack box.
        extra = max(0.0, radius - cached[v, SegmentBounds.radius])
        spare = max(0.0, cached[v, SegmentBounds.radius] - radius)
        dp, dq = local_arrays(2)
        for k in cutlass.range_constexpr(3):
            dp[k] = max(0.0, abs(p[k] - cached[v, SegmentBounds.start + k]) - slack + extra)
            dq[k] = max(0.0, abs(q[k] - cached[v, SegmentBounds.end + k]) - slack + extra)
        if not (max(dot(dp, dp), dot(dq, dq)) <= spare * spare):
            vertex_changed = 1
        if affine:
            length = _proxy_motion(I, v, length, stretch)
        if vertex_changed != 0:
            arg_data_cache_motion[world, v] = length
            cached[v, SegmentBounds.radius] = radius
            for k in cutlass.range_constexpr(3):
                cached[v, SegmentBounds.start + k], cached[v, SegmentBounds.end + k] = p[k], q[k]
                cached[v, 4+k], cached[v, 7+k] = lo[k], hi[k]
                anchor[v, k], cached[v, k] = Q[v, k], D[v, k]
        arg_data_search_motion[world, v] = length
        arg_data_vertex_dirty[world, v] = vertex_changed
        for k in cutlass.range_constexpr(3):
            arg_data_point_motion[world, v, k] = Q[v, k]
            arg_data_point_motion[world, v, 4 + k] = p[k]
            arg_data_point_motion[world, v, 7 + k] = q[k]
        arg_data_point_motion[world, v, 10] = radius
        arg_data_point_motion[world, v, 3] = length
        changed |= vertex_changed != 0
    any_changed = cutlass.Int32(block_any(changed))
    # Publish the plane-only factors before traversal, including cache
    # misses. A nonempty page pass overwrites them after pair refinement.
    if arg_data_State[world, 2] == 0 or any_changed:
        for v in cutlass.range(start + tid, size, stride):
            _publish_factors(
                world, v,
                arg_body_factor=arg_body_factor, arg_candidates_I=arg_integration_integers,
                arg_integration_factors=arg_integration_factors, arg_iteration_Next=arg_iteration_Next,
            )
    page_limit, prepared = cutlass.Int32(0), cutlass.Int32(0)
    _publish_coverage(world, tid, any_changed, forced,
        arg_data_Counts, arg_data_DependencyMask, arg_data_control,
        arg_data_saved_settings, arg_data_vertex_dirty, arg_history_control,
        arg_integration_integers, arg_integration_settings, arg_integration_status,
        force, prepared, arg_data_query_sizes,
        arg_data_rebuild_stats, arg_data_State, arg_data_Sizes,
        page_limit, handle, True)
    if triangles > 0:
        cute.arch.sync_threads()
        _round_queue(
            arg_integration_integers, arg_integration_settings,
            arg_data_search_delta, arg_data_point_motion,
            arg_data_control, arg_data_State, arg_data_query_rows,
            arg_data_Queue, arg_data_Sizes, triangles, slack,
        )


segment_coverage = batched_kernel(_segment_coverage, "arg_integration_integers", tile=None, threads=128)


@cute.jit
def _round_queue(
    arg_integration_integers: cute.Tensor, arg_integration_settings: cute.Tensor,
    arg_data_search_delta: cute.Tensor, arg_data_point_motion: cute.Tensor,
    arg_data_control: cute.Tensor, arg_data_State: cute.Tensor,
    arg_data_query_rows: cute.Tensor, arg_data_Queue: cute.Tensor,
    arg_data_Sizes: cute.Tensor, triangles: cutlass.Int32, slack: cutlass.Float32,
):
    """One CTA owns the entire swept pair list for a small primitive world."""
    w = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    I = leading_slice(arg_integration_integers, w)
    faces = I[Field.surface_tri_indices]
    margin = max(arg_integration_settings[w, 0], arg_integration_settings[w, 1])
    state = leading_slice(arg_data_State, w)
    cached = leading_slice(arg_data_search_delta, w)
    pairs = leading_slice(arg_data_query_rows, w)
    # Rebuild from the same saved sweeps and slack used by the BVH.
    # Ownership accepts only a < b. The host bounds n*(n-1)/2 by both
    # queue capacities. No overflow truncation or sorting is needed.
    if arg_data_control[w, 0] != 0:
        if tid == 0:
            state[2] = 0
        cute.arch.sync_threads()
        for slot in cutlass.range(tid, triangles * triangles, 128):
            i, j = slot // triangles, slot % triangles
            a, b = I[faces + 3*i], I[faces + 3*j]
            if shape_pair_eligible(0, a, j, I):
                overlap = cutlass.Boolean(True)
                for k in cutlass.range_constexpr(3):
                    if (cached[a, 4+k] > cached[b, 7+k] + margin + 2*slack
                            or cached[b, 4+k] > cached[a, 7+k] + margin + 2*slack):
                        overlap = False
                if overlap:
                    ids, = local_arrays(1, (4,), cutlass.Int32)
                    ownership, = local_arrays(1, (2,), cutlass.Int32)
                    mesh_ids(I, 0, a, j, ids)
                    if mesh_eligible(I, 0, ids, ownership):
                        if not _segment_separated(cached, a, b, margin, slack):
                            pos = warp_increment(state, 2)
                            pairs[pos, 0], pairs[pos, 1] = a, j
        cute.arch.sync_threads()
    points = leading_slice(arg_data_point_motion, w)
    sizes = leading_slice(arg_data_Sizes, w)
    for slot in cutlass.range(tid, state[2], 128):
        a, j = pairs[slot, 0], pairs[slot, 1]
        b = I[faces + 3*j]
        if not _segment_separated(points, a, b, margin, 0.0, 4):
            pos = warp_increment(sizes, 0)
            arg_data_Queue[w, pos, 0], arg_data_Queue[w, pos, 1] = a, j


@cute.kernel
def _dat_guard_tiles(tile: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_body_motion: cute.Tensor, arg_data_anchor: cute.Tensor, arg_data_cache_motion: cute.Tensor, arg_data_control: cute.Tensor, arg_data_coverage: cute.Tensor, arg_data_guard_partial: cute.Tensor, arg_data_saved_settings: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_search_motion: cute.Tensor, arg_data_point_motion: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, slack: cutlass.Float32, force: cutlass.Int32, dynamic_radius: cutlass.Int32):
    block, world, _ = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    _n = cute.size(arg_integration_positions, mode=[1])
    Q = leading_slice(arg_integration_positions, world)
    D = leading_slice(arg_integration_displacement, world)
    settings_changed = force != 0 or arg_data_control[world, 2] == 0
    if tid < 14:
        settings_changed |= arg_integration_settings[world, tid] != arg_data_saved_settings[world, tid]
    forced = cutlass.Int32(block_any(settings_changed))
    thread_changed = cutlass.Int32(0)
    for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
        v = block * tile + j
        # Analytic proxies can be sparse among the display vertices. Iterate
        # the same packed membership list as query_plan. Keep vertex indices
        # for all writes so the dependency mask and per-leaf lookups agree.
        if cutlass.const_expr(analytic):
            packed = arg_integration_integers[world, Field.collision_vertices]
            if packed != 0 and v < _n:
                v = arg_integration_integers[world, packed + v]
        vertex_changed = cutlass.Int32(0)
        enabled = cutlass.Boolean(False)
        if v < _n:
            # A negative entry invalidates a changed carrier even when the
            # accepted motion is inside the cached bounding box.
            vertex_changed = cutlass.Int32(arg_data_vertex_dirty[world, v] < 0)
            arg_data_vertex_dirty[world, v] = 0
            mask = cutlass.Int32(arg_integration_integers[world, Field.collision_vertex_mask])
            enabled = True
            if mask != 0:
                enabled = cutlass.Int32(arg_integration_integers[world, mask + v]) != 0
        if enabled:
            vertex_changed |= forced
            anchor = leading_slice(arg_data_anchor, world)
            cached = leading_slice(arg_data_search_delta, world)
            shape_bounds = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
            shape = cutlass.Int32(-1)
            if cutlass.const_expr(analytic):
                ii = leading_slice(arg_integration_integers, world)
                shape_motion = cutlass.Float32(0)
                stretch = cutlass.Float32(1)
                ff = leading_slice(arg_integration_scalars, world)
                shape = vertex_shape(ii, v)
                if shape >= 0:
                    if cute.size(arg_body_anchor, mode=[2]) == 12:
                        state = ShapeStateData.from_packed(ii, ff, arg_body_anchor, motion=arg_body_motion)
                        body = state.shapes[shape, 1]
                        stretch, sweep = _affine_sweep(state, world, body, shape)
                        translation, = local_arrays(1)
                        for k in cutlass.range_constexpr(3):
                            translation[k] = arg_body_motion[world, body, k]
                        shape_motion = cute.math.sqrt(dot(translation, translation)) + sweep
                    swept_shape_bounds(ii, ff, arg_body_anchor, arg_body_motion, world, shape, shape_bounds)
                    for k in cutlass.range_constexpr(3):
                        if shape_bounds[0, k] < cached[v, 4 + k] - slack or shape_bounds[1, k] > cached[v, 7 + k] + slack:
                            vertex_changed = 1
            length2 = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                step = D[v, k] if dynamic_radius != 0 else 0.0
                if abs(Q[v, k] - anchor[v, k]) > slack or abs(Q[v, k] + step - anchor[v, k] - cached[v, k]) > slack:
                    vertex_changed = 1
                length2 += step * step
            length = cute.math.sqrt(length2)
            if curved:
                length = max(length, arg_data_coverage[world, v, 4])
                curvature = arg_data_coverage[world, v, 3] / 8
                if curvature > cached[v, 3]:
                    vertex_changed = 1
                if vertex_changed != 0:
                    cached[v, 3] = curvature
            if cutlass.const_expr(analytic):
                if shape >= 0 and cute.size(arg_body_anchor, mode=[2]) == 12:
                    length = _proxy_motion(ii, v, max(length, shape_motion), stretch)
            arg_data_search_motion[world, v] = length
            arg_data_vertex_dirty[world, v] = cutlass.Int32(vertex_changed)
            if cutlass.Int32(vertex_changed) != 0:
                arg_data_cache_motion[world, v] = length
                if analytic and shape >= 0:
                    for side in cutlass.range_constexpr(2):
                        for k in cutlass.range_constexpr(3):
                            cached[v, 4 + 3 * side + k] = shape_bounds[side, k]
                for k in cutlass.range_constexpr(3):
                    anchor[v, k] = Q[v, k]
                    cached[v, k] = (D[v, k] if dynamic_radius != 0 else 0.0)
        if v < _n:
            for k in cutlass.range_constexpr(3):
                arg_data_point_motion[world, v, k] = Q[v, k]
            arg_data_point_motion[world, v, 3] = arg_data_search_motion[world, v]
        thread_changed = max(thread_changed, vertex_changed)
    any_changed = cutlass.Int32(block_any(thread_changed != 0))
    if tid == 0:
        arg_data_guard_partial[world, block, 0] = any_changed
        arg_data_guard_partial[world, block, 1] = forced


dat_guard_tiles = batched_kernel(_dat_guard_tiles, "arg_integration_positions", (256, False, False), (256, True, False), (256, True, True), tile=256, guard=True)

@cute.kernel
def _wide_parents(arg_Parents: cute.Tensor, arg_Levels: cute.Tensor, arg_Wide: cute.Tensor):
    """Only reachable internal nodes own children in the collapsed topology."""
    block, w, _ = cute.arch.block_idx()
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < cute.size(arg_Levels, mode=[1]):
        node = arg_Levels[w, index]
        for lane in cutlass.range_constexpr(8):
            child = arg_Wide[w, node, 0, lane]
            if child >= 0:
                arg_Parents[w, child] = node


wide_parents = batched_kernel(_wide_parents, "arg_Levels", guard=True)


@cute.kernel
def _group_query(kind: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr, body_box: cutlass.Constexpr, arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor, arg_QueryPlan: cute.Tensor, arg_Wide: cute.Tensor, arg_data_control: cute.Tensor, arg_data_node_dirty: cute.Tensor, arg_data_query_rows: cute.Tensor, arg_data_query_sizes: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, jobs: cutlass.Int32, node_offset: cutlass.Int32, slack: cutlass.Float32, predict: cutlass.Int32, frontier: cutlass.Int32):
    _cache_cap = cute.size(arg_data_query_rows, mode=[1])
    bx, world, _ = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    lane, group = tid % 8, tid // 8
    query = bx * 16 + group
    mask = cutlass.Uint32(255) << ((tid % 32 // 8) * 8)
    Stack = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((16, 80), order=(1, 0)))
    Projection = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((16, 6, 2), order=(2, 1, 0)))
    I = leading_slice(arg_integration_integers, world)
    limit = min(jobs, I[Field.collision_vertex_count]) if kind == 0 else jobs
    if query < limit and arg_data_control[world, 0] != 0:
        padding = arg_integration_settings[world, 1] + 2 * slack
        F = leading_slice(arg_integration_scalars, world)
        Q = leading_slice(arg_integration_positions, world)
        Count = leading_slice(arg_integration_status, world)
        motion = MotionBoundsData(I, (arg_data_search_delta), world, curved, analytic)
        left = cutlass.Int32(arg_QueryPlan[world, query, 0])
        own = cutlass.Int32(arg_QueryPlan[world, query, 1]) - 1 if kind == 1 else -1
        if cutlass.const_expr(kind == 0):
            dirty = max(arg_data_vertex_dirty[world, left], arg_data_control[world, 5])
        else:
            dirty = _dirty_leaf(motion, kind, left, arg_data_vertex_dirty=arg_data_vertex_dirty)
            dirty = max(dirty, arg_data_node_dirty[world, node_offset + own])
        low = cutlass.Float32(cutlass.Float32(float("inf")))
        high = cutlass.Float32(-cutlass.Float32(float("inf")))
        if lane < 3:
            if kind == 0:
                low, high = _vertex_interval(motion, left, lane, Q, F, predict, body_box)
            else:
                low = cutlass.Float32(arg_Bounds[world, own, 0, lane])
                high = cutlass.Float32(arg_Bounds[world, own, 1, lane])
        # A sample can be buried inside its material yet cross a moving
        # obstacle. Cull only when the current refit certifies separation.
        active = cutlass.Boolean(True)
        if cutlass.const_expr(kind == 0):
            if frontier != 0:
                outside = cutlass.Boolean(False)
                if lane < 3:
                    outside = outside_root(low, high, arg_Bounds[world, 0, 0, lane],
                                           arg_Bounds[world, 0, 1, lane], padding)
                active = (cute.arch.vote_ballot_sync(outside, mask) & mask) == 0
        if active and lane < 6:
            extent, = local_arrays(1, (2,), cutlass.Float32)
            if kind == 0:
                diagonal_bounds(motion, Q, F, left, lane, predict, extent, body_box)
            else:
                extent[0] = cutlass.Float32(arg_Dop[world, left, lane, 0])
                extent[1] = cutlass.Float32(arg_Dop[world, left, lane, 1])
            Projection[group, lane, 0] = extent[0] - 2 * padding
            Projection[group, lane, 1] = extent[1] + 2 * padding
        cute.arch.sync_warp(mask)
        # Every visited node uses the same query bounds.
        bounds = cute.make_rmem_tensor(cute.make_layout((3, 2)), cutlass.Float32)
        for k in cutlass.range_constexpr(3):
            bounds[k, 0] = cute.arch.shuffle_sync(low, k, mask=mask, mask_and_clamp=0x181f)
            bounds[k, 1] = cute.arch.shuffle_sync(high, k, mask=mask, mask_and_clamp=0x181f)
        top = cutlass.Int32(0)
        node = cutlass.Int32(0) if active else cutlass.Int32(-1)
        while node >= 0:
            child = cutlass.Int32(arg_Wide[world, node, 0, lane])
            hit = cutlass.Boolean(child >= 0)
            right = cutlass.Int32(-1)
            if child >= 0:
                if dirty == 0:
                    hit = arg_data_node_dirty[world, node_offset + child] != 0
                if kind == 1:
                    right = cutlass.Int32(arg_Wide[world, node, 1, lane])
                    escape = (child + 1 if right >= 0 else -right - 1)
                    if escape <= own + 1:
                        hit = False
            for k in cutlass.range_constexpr(3):
                lo, hi = bounds[k, 0], bounds[k, 1]
                if hit:
                    lower = cutlass.Float32(arg_Bounds[world, child, 0, k])
                    upper = cutlass.Float32(arg_Bounds[world, child, 1, k])
                    scale = max(1.0, max(abs(lo), abs(hi)))
                    if kind == 1:
                        scale = max(scale, max(abs(lower), abs(upper)))
                    pad = padding + 1e-6 * scale
                    if lo > upper + pad or hi < lower - pad:
                        hit = False
            # VT only needs the leaf tag after spatial rejection.
            if kind == 0 and hit:
                right = cutlass.Int32(arg_Wide[world, node, 1, lane])
            valid = cutlass.Boolean(hit and right >= 0)
            if valid:
                ids, = local_arrays(1, (4,), cutlass.Int32)
                mesh_ids(I, kind, left, right, ids)
                ownership, = local_arrays(1, (2,), cutlass.Int32)
                valid = mesh_eligible(I, kind, ids, ownership)
                if analytic:
                    valid = valid and shape_pair_eligible(kind, left, right, I)
                if valid:
                    for axis in cutlass.range_constexpr(6):
                        if (Projection[group, axis, 0] > arg_Dop[world, right, axis, 1]
                                or Projection[group, axis, 1] < arg_Dop[world, right, axis, 0]):
                            valid = False
                if cutlass.const_expr(kind == 0 and analytic):
                    if valid and predict == 0 and cute.size(arg_data_search_delta, mode=[2]) == SegmentBounds.width:
                        margin = max(arg_integration_settings[world, 0], arg_integration_settings[world, 1])
                        valid = not _segment_separated(
                            leading_slice(arg_data_search_delta, world), ids[0], ids[1], margin, slack)
            bits = (
                cute.arch.vote_ballot_sync(cutlass.Boolean(valid), mask) >> ((tid % 32 // 8) * 8)
            ) & cutlass.Uint32(255)
            rank = cutlass.Int32(cute.arch.popc(bits & ((cutlass.Uint32(1) << lane) - cutlass.Uint32(1))))
            if bits != 0:
                start = cutlass.Int32(0)
                if lane == 0:
                    start = cute.arch.atomic_add(element_ptr(arg_data_query_sizes, world), cutlass.Int32(cute.arch.popc(bits)))
                start = cute.arch.shuffle_sync(start, 0, mask=mask, mask_and_clamp=0x181f)
                if valid:
                    if start + rank < _cache_cap:
                        arg_data_query_rows[world, start + rank, 0] = (left if kind == 0 else own)
                        arg_data_query_rows[world, start + rank, 1] = right if kind == 0 else child
                    else:
                        cute.arch.atomic_or(element_ptr(Count, 2), cutlass.Int32(5))
            branch = hit and right < 0
            branches = (
                cute.arch.vote_ballot_sync(cutlass.Boolean(branch), mask) >> ((tid % 32 // 8) * 8)
            ) & cutlass.Uint32(255)
            rank = cutlass.Int32(cute.arch.popc(branches & ((cutlass.Uint32(1) << lane) - cutlass.Uint32(1))))
            # Visit the last child directly, stacking only deferred siblings.
            # The highest lane is the same child the LIFO traversal popped first.
            if branches != 0:
                last = cutlass.Int32(31 - cute.arch.clz(branches))
                pending = cutlass.Int32(cute.arch.popc(branches)) - 1
                if top + pending >= 80:
                    if lane == 0:
                        cute.arch.atomic_or(element_ptr(Count, 2), cutlass.Int32(5))
                    node = -1
                else:
                    if branch and lane != last:
                        Stack[group, top + rank] = child
                    top += pending
                    node = cute.arch.shuffle_sync(child, last, mask=mask, mask_and_clamp=0x181f)
            elif top > 0:
                top -= 1
                cute.arch.sync_warp(mask)
                node = cutlass.Int32(Stack[group, top])
                cute.arch.sync_warp(mask)
            else:
                node = -1


@cute.kernel
def _group_pair_filter(kind: cutlass.Constexpr, tile: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_Bounds: cute.Tensor, arg_Tree: cute.Tensor, arg_data_Counts: cute.Tensor, arg_data_Queue: cute.Tensor, arg_data_Raw: cute.Tensor, arg_data_cache_motion: cute.Tensor, arg_data_control: cute.Tensor, arg_data_node_dirty: cute.Tensor, arg_data_query_rows: cute.Tensor, arg_data_query_sizes: cute.Tensor, arg_data_rest: cute.Tensor, arg_data_search_delta: cute.Tensor, arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_data_search_motion: cute.Tensor | None, arg_data_Sizes: cute.Tensor | None, jobs: cutlass.Int32, slack: cutlass.Float32, triangles: cutlass.Int32, predict: cutlass.Int32):
    bx, world, _ = cute.arch.block_idx()
    I = leading_slice(arg_integration_integers, world)
    Tree = leading_slice(arg_Tree, world)
    # Page insertion reserves an ordinal per primitive. The disposable
    # terminal queue has only two counters, one per feature kind.
    counters = arg_data_Counts if cutlass.const_expr(arg_data_Sizes is None) else arg_data_Sizes
    count = min(arg_data_query_sizes[world], cute.size(arg_data_query_rows, mode=[1]))
    for row in cutlass.range(bx * tile + cute.arch.thread_idx()[0], count, jobs * tile):
        left, right = arg_data_query_rows[world, row, 0], arg_data_query_rows[world, row, 1]
        accepted = cutlass.Boolean(True)
        if cutlass.const_expr(kind == 1):
            own_node, node = left, right
            left, right = Tree[own_node, 3], Tree[node, 3]
            ids, = local_arrays(1, (4,), cutlass.Int32)
            mesh_ids(I, kind, left, right, ids)
            accepted = cutlass.Boolean(False)
            for direction in cutlass.range_constexpr(2):
                # Either orientation suffices. Keep the reverse test for
                # ownership and rounding cases rejected in the first one.
                if not accepted:
                    accepted = _edge_direction(ids, direction, own_node, node, world, slack, predict, arg_Bounds=arg_Bounds, arg_Tree=arg_Tree, arg_data_node_dirty=arg_data_node_dirty, arg_data_search_delta=arg_data_search_delta, arg_data_vertex_dirty=arg_data_vertex_dirty, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings)
            left, right = min(left, right), max(left, right)
        if accepted:
            _filter(world, kind, left, right, analytic, motion=arg_data_search_motion, slack=slack, triangles=triangles, predict=predict, arg_data_Counts=counters, arg_data_Queue=arg_data_Queue, arg_data_Raw=arg_data_Raw, arg_data_cache_motion=arg_data_cache_motion, arg_data_control=arg_data_control, arg_data_rest=arg_data_rest, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)


@variants((0, 128, False), (1, 128, False), (0, 128, True), (1, 128, True))
@kernel_launcher(_group_pair_filter, omit=("arg_data_search_motion", "arg_data_Sizes"))
@cute.jit
def group_pair_filter(*args):
    a = group_pair_filter.arguments(*args)
    _group_pair_filter(*args[:-5], None, None, *args[-5:-1]).launch(
        grid=(a.jobs, cute.size(a.arg_integration_integers, mode=[0]), 1),
        block=(a.tile, 1, 1), stream=a.stream)


@variants((0, 128, False), (1, 128, False))
@kernel_launcher(_group_pair_filter)
@cute.jit
def terminal_filter(*args):
    a = terminal_filter.arguments(*args)
    _group_pair_filter(*args[:-1]).launch(
        grid=(a.jobs, cute.size(a.arg_integration_integers, mode=[0]), 1),
        block=(a.tile, 1, 1), stream=a.stream)


@cute.kernel
def _grow_ancestors(
    kind: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr,
    arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor, arg_Leaf: cute.Tensor,
    arg_Tree: cute.Tensor, arg_data_control: cute.Tensor, arg_data_node_dirty: cute.Tensor,
    arg_data_query_sizes: cute.Tensor, arg_data_search_delta: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor, arg_Parents: cute.Tensor | None,
    node_offset: cutlass.Int32, slack: cutlass.Float32,
):
    """Grid uses leaves alone. Large BVHs propagate changes via eight-way parents."""
    tile = cute.arch.block_dim()[0]
    bx, world, _ = cute.arch.block_idx()
    _leaves = cute.size(arg_Leaf, mode=[1])
    bounds = leading_slice(arg_Bounds, world)
    signed = cute.recast_tensor(bounds, cutlass.Int32)
    unsigned = cute.recast_tensor(bounds, cutlass.Uint32)
    if bx == 0 and cute.arch.thread_idx()[0] == 0:
        arg_data_query_sizes[world] = 0
    I = leading_slice(arg_integration_integers, world)
    bounds_state = MotionBoundsData(I, (arg_data_search_delta), world, curved, analytic)
    item = bx * tile + cute.arch.thread_idx()[0]
    if item < _leaves and cutlass.Int32(arg_data_control[world, 0]) != 0:
        node = arg_Leaf[world, item]
        primitive = arg_Tree[world, node, 3]
        changed = _dirty_leaf(bounds_state, kind, primitive, arg_data_vertex_dirty=arg_data_vertex_dirty)
        if changed != 0:
            lo, hi = local_arrays(2)
            outside = _grow_leaf_geometry(bounds_state, node, kind, primitive, lo, hi, slack,
                                          False, bounds, arg_Dop, arg_integration_positions)
            arg_data_node_dirty[world, node_offset + node] = 1
            if cutlass.const_expr(arg_Parents is not None):
                node = cutlass.Int32(arg_Parents[world, node])
                while node >= 0:
                    dirty = cute.crd2idx((world, node_offset + node), arg_data_node_dirty.layout)
                    cute.arch.atomic_or(arg_data_node_dirty.iterator + dirty, cutlass.Int32(1))
                    if outside != 0:
                        for k in cutlass.range_constexpr(3):
                            # Negative IEEE floats are ordered by reversed unsigned bits.
                            a = cute.crd2idx((node, 0, k), bounds.layout)
                            b = cute.crd2idx((node, 1, k), bounds.layout)
                            low, high = lo[k].bitcast(cutlass.Int32), hi[k].bitcast(cutlass.Int32)
                            if low >= 0:
                                cute.arch.atomic_min(signed.iterator + a, low)
                            else:
                                cute.arch.atomic_max(unsigned.iterator + a, low.bitcast(cutlass.Uint32))
                            if high >= 0:
                                cute.arch.atomic_max(signed.iterator + b, high)
                            else:
                                cute.arch.atomic_min(unsigned.iterator + b, high.bitcast(cutlass.Uint32))
                    node = cutlass.Int32(arg_Parents[world, node])



_MODES = tuple((k, curved, analytic) for k in (0, 1)
               for curved, analytic in ((False, False), (True, False), (True, True)))
grow_ancestors = batched_kernel(_grow_ancestors, "arg_Leaf", *_MODES)


@variants(*_MODES)
@kernel_launcher(_grow_ancestors, omit=("arg_Parents",))
@cute.jit
def grow_leaves(*args):
    a = grow_leaves.arguments(*args)
    _grow_ancestors(*args[:-3], None, *args[-3:-1]).launch(
        grid=[cute.ceil_div(cute.size(a.arg_Leaf, mode=[1]), 128), cute.size(a.arg_Leaf, mode=[0]), 1],
        block=[128, 1, 1], stream=a.stream)


@cute.jit
def _refit_leaf(state, node, kind: cutlass.Constexpr, primitive, box, dop, Q, F, predict,
                body_box: cutlass.Constexpr):
    update_leaf_dop(kind, primitive, state, Q, F, predict, dop, True, 0.0, body_box)
    for k in cutlass.range_constexpr(3):
        box[node, 0, k], box[node, 1, k] = _leaf_interval(state, kind, primitive, k, Q, F, predict, body_box)


@cute.jit
def _wide_parent(box, flags, wide, node, bounds, dirty_nodes, node_offset, shared: cutlass.Constexpr):
    """Reduce one BVH8 node in an eight-lane group. Missing slots have empty bounds."""
    tid = cute.arch.thread_idx()[0]
    lane = tid % 8
    mask = cutlass.Uint32(255) << (tid % 32 - lane)
    child = wide[node, 0, lane]
    if cutlass.const_expr(flags is not None):
        dirty = cutlass.Int32(0)
        if child >= 0:
            dirty = flags[child]
        bits = cute.arch.vote_ballot_sync(dirty != 0, mask)
        if lane == 0:
            dirty = cutlass.Int32((bits & mask) != 0)
            flags[node] = dirty
            dirty_nodes[node_offset + node] = dirty
    for k in cutlass.range_constexpr(3):
        lower, upper = cutlass.Float32(float("inf")), cutlass.Float32(-float("inf"))
        if child >= 0:
            lower, upper = box[child, 0, k], box[child, 1, k]
        for step in cutlass.range_constexpr(3):
            lower = min(lower, cute.arch.shuffle_sync_down(lower, 4 >> step, mask=mask, mask_and_clamp=0x181f))
            upper = max(upper, cute.arch.shuffle_sync_down(upper, 4 >> step, mask=mask, mask_and_clamp=0x181f))
        if lane == 0:
            # Monotone leaf growth makes the union monotone between resets.
            if cutlass.const_expr(shared):
                box[node, 0, k], box[node, 1, k] = lower, upper
            bounds[node, 0, k], bounds[node, 1, k] = lower, upper


@cute.kernel
def _refit_wide(
    kind: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr,
    reset: cutlass.Constexpr, body_box: cutlass.Constexpr,
    arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor, arg_Leaf: cute.Tensor,
    arg_LevelRanges: cute.Tensor, arg_Levels: cute.Tensor, arg_Tree: cute.Tensor,
    arg_Wide: cute.Tensor, arg_data_control: cute.Tensor, arg_data_node_dirty: cute.Tensor,
    arg_data_query_sizes: cute.Tensor, arg_data_search_delta: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor, arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor,
    node_offset: cutlass.Int32, slack: cutlass.Float32, predict: cutlass.Int32,
):
    """Fuse leaf geometry and all BVH8 levels when one block can hold the tree."""
    w = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    threads = cute.arch.block_dim()[0]
    nodes = cute.size(arg_Tree, mode=[1])
    base = cute.arch.get_dyn_smem(cutlass.Float32)
    box = cute.make_tensor(base, cute.make_layout((nodes, 2, 3), stride=(6, 3, 1)))
    flags = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32) + 6 * nodes, cute.make_layout((nodes,)))
    bounds = leading_slice(arg_Bounds, w)
    dirty_nodes = leading_slice(arg_data_node_dirty, w)
    wide = leading_slice(arg_Wide, w)
    I = leading_slice(arg_integration_integers, w)
    Q = leading_slice(arg_integration_positions, w)
    F = leading_slice(arg_integration_scalars, w)
    state = MotionBoundsData(I, arg_data_search_delta, w, curved, analytic)
    if tid == 0:
        arg_data_query_sizes[w] = 0
    if reset or arg_data_control[w, 0] != 0:
        for item in cutlass.range(tid, cute.size(arg_Leaf, mode=[1]), threads):
            node = arg_Leaf[w, item]
            primitive = arg_Tree[w, node, 3]
            dirty = cutlass.Int32(0)
            if cutlass.const_expr(reset):
                _refit_leaf(state, node, kind, primitive, box, arg_Dop, Q, F, predict, body_box)
            else:
                for k in cutlass.range_constexpr(3):
                    box[node, 0, k] = bounds[node, 0, k]
                    box[node, 1, k] = bounds[node, 1, k]
                dirty = _dirty_leaf(state, kind, primitive, arg_data_vertex_dirty=arg_data_vertex_dirty)
                if dirty != 0:
                    lo, hi = local_arrays(2)
                    _grow_leaf_geometry(state, node, kind, primitive, lo, hi, slack,
                                        body_box, box, arg_Dop, arg_integration_positions)
                    dirty_nodes[node_offset + node] = dirty
                flags[node] = dirty
            if reset or dirty != 0:
                for k in cutlass.range_constexpr(3):
                    bounds[node, 0, k] = box[node, 0, k]
                    bounds[node, 1, k] = box[node, 1, k]

        for level in cutlass.range(cute.size(arg_LevelRanges, mode=[0])):
            cute.arch.sync_threads()
            count, start = arg_LevelRanges[level, 0], arg_LevelRanges[level, 1]
            for group in cutlass.range(tid // 8, count, threads // 8):
                node = arg_Levels[w, start + group]
                _wide_parent(box, None if reset else flags, wide, node, bounds, dirty_nodes, node_offset, True)


@cute.kernel
def _refit_leaves(
    kind: cutlass.Constexpr, curved: cutlass.Constexpr, analytic: cutlass.Constexpr,
    body_box: cutlass.Constexpr, arg_Bounds: cute.Tensor, arg_Dop: cute.Tensor,
    arg_Leaf: cute.Tensor, arg_Tree: cute.Tensor, arg_data_query_sizes: cute.Tensor,
    arg_data_search_delta: cute.Tensor, arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, predict: cutlass.Int32,
):
    bx, w, _ = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    if bx == 0 and tid == 0:
        arg_data_query_sizes[w] = 0
    item = bx * cute.arch.block_dim()[0] + tid
    if item < cute.size(arg_Leaf, mode=[1]):
        node = arg_Leaf[w, item]
        state = MotionBoundsData(leading_slice(arg_integration_integers, w), arg_data_search_delta, w, curved, analytic)
        _refit_leaf(state, node, kind, arg_Tree[w, node, 3], leading_slice(arg_Bounds, w), arg_Dop,
                    leading_slice(arg_integration_positions, w), leading_slice(arg_integration_scalars, w),
                    predict, body_box)


@cute.kernel
def _refit_levels(arg_Bounds: cute.Tensor, arg_Wide: cute.Tensor, arg_Levels: cute.Tensor,
                  arg_LevelRanges: cute.Tensor, first: cutlass.Int32, end: cutlass.Int32, jobs: cutlass.Int32):
    """One global level per launch until the remaining levels fit a single block."""
    bx, w, _ = cute.arch.block_idx()
    groups = cute.arch.block_dim()[0] // 8
    item = bx * groups + cute.arch.thread_idx()[0] // 8
    bounds = leading_slice(arg_Bounds, w)
    wide = leading_slice(arg_Wide, w)
    for level in cutlass.range(first, end):
        count, start = arg_LevelRanges[level, 0], arg_LevelRanges[level, 1]
        for i in cutlass.range(item, count, jobs * groups):
            _wide_parent(bounds, None, wide, arg_Levels[w, start + i], bounds, None, 0, False)
        cute.arch.sync_threads()


refit_levels = batched_kernel(_refit_levels, "arg_Bounds", jobs="jobs")


def search_launchers(*, body_box):
    """Share the BVH8 schedule between chord and coordinate-box support."""
    @kernel_launcher(_refit_leaves, omit=("body_box",))
    @cute.jit
    def refit_leaves(*args):
        a = refit_leaves.arguments(*args)
        _refit_leaves(*args[:3], body_box, *args[3:-1]).launch(
            grid=[cute.ceil_div(cute.size(a.arg_Leaf, mode=[1]), 128), cute.size(a.arg_Leaf, mode=[0]), 1],
            block=[128, 1, 1], stream=a.stream)

    @kernel_launcher(_refit_wide, omit=("body_box",))
    @cute.jit
    def refit_wide(*args):
        a = refit_wide.arguments(*args)
        _refit_wide(*args[:4], body_box, *args[4:-1]).launch(
            grid=[cute.size(a.arg_Tree, mode=[0]), 1, 1], block=[128, 1, 1],
            smem=cute.size(a.arg_Tree, mode=[1]) * 28, stream=a.stream)

    @kernel_launcher(_group_query, omit=("body_box",))
    @cute.jit
    def group_query(*args):
        a = group_query.arguments(*args)
        if a.jobs > 0 and cute.size(a.arg_integration_integers, mode=[0]) > 0:
            _group_query(*args[:3], body_box, *args[3:-1]).launch(
                grid=[cute.ceil_div(a.jobs, 16), cute.size(a.arg_integration_integers, mode=[0]), 1], block=[128, 1, 1], stream=a.stream)

    modes = ((0, True, False), (1, True, False)) if body_box else _MODES
    resets = (True,) if body_box else (True, False)
    updates = ((*mode, reset) for mode in modes for reset in resets)
    return variants(*modes)(refit_leaves), variants(*updates)(refit_wide), variants(*modes)(group_query)


refit_leaves, refit_wide, group_query = search_launchers(body_box=False)


def aot_exports():
    return kernel_exports(
        "contact_dat_search", group_commit, group_prefix_tiles, group_prefix_offsets, group_scatter,
        group_filter, coverage_publish, segment_coverage, dat_guard_tiles, group_query, group_pair_filter,
        terminal_filter, publish_incremental, wide_parents, grow_ancestors, grow_leaves,
        refit_leaves, refit_levels, refit_wide,
    )


def aot_arguments(function, selected):
    def layout(name):
        return (2, "i") if name in ("arg_data_rebuild_stats", "arg_data_Sizes", "arg_data_State") else search_layout(name)
    return tensor_arguments(function, selected, layout, enabled=lambda name: True)
