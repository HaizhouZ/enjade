"""Hybrid DAT row screening, upper-bound tightening and working-set admission."""
from __future__ import annotations

import cutlass
from cutlass import cute

from enjade.contact.views import block_any, shared_arrays, grid_stride
from enjade.contact.dat_joint import column
from enjade.common.views import local_arrays
from enjade.contact.dat_joint import scan_endpoint_segments, endpoint_threads, tighten_final, _float_up, binary_bound, eliminate_pair
from enjade.contact.dat_simplex import full_prepare, Groups, Width, label_root, merge_labels, _first_lane, _before_lane
from enjade.common.math import nextafter
from enjade.aot.backend import set_conditional
from cutlass.utils import SmemAllocator


@cute.kernel
def start_vars(upper: cute.Tensor, x: cute.Tensor, lookahead: cute.Tensor,
               degree: cute.Tensor, grad: cute.Tensor, n: cutlass.Int32):
    t, step = grid_stride()
    for j in cutlass.range(t, n, step):
        x[j] = upper[j]
        lookahead[j] = upper[j]
        degree[j] = 0.0
        grad[j] = 0.0


@cute.kernel
def setup_rows(bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
               count: cute.Tensor, upper: cute.Tensor, degree: cute.Tensor,
               pattern: cute.Tensor, scale: cute.Tensor, endpoint: cute.Tensor,
               inverse_scale: cute.Tensor, sigma: cute.Tensor, dual: cute.Tensor):
    m = count[0]
    t, step = grid_stride()
    for i in cutlass.range(t, m, step):
        row_scale = cutlass.Float64(0.0)
        a = local_arrays(1, (14,), cutlass.Float32)[0]
        mask, pos = cutlass.Uint32(0), cutlass.Uint32(0)
        end = -rhs[i]
        for k in cutlass.range_constexpr(14):
            v = matrix[k * m + i]
            row_scale = max(row_scale, abs(v))
            a[k] = cutlass.Float32(v)
            if v != 0.0:
                mask |= cutlass.Uint32(1) << k
                if v > 0.0:
                    pos |= cutlass.Uint32(1) << k
                end = cute.math.fma(v, cutlass.Float64(upper[column(bases, i, k)]), end)
        inv = cutlass.Float32(0.0)
        if row_scale > 1.0e-30:
            inv = cutlass.Float32(1.0 / row_scale)
        l1 = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr(14):
            mag = abs(a[k]) * inv
            if mag > 0.0:
                l1 += mag
                cute.arch.atomic_add(degree.iterator + column(bases, i, k) * degree.stride[0], mag)
        pattern[i] = mask | (pos << 16)
        scale[i] = row_scale
        endpoint[i] = end
        inverse_scale[i] = inv
        sigma[i] = cutlass.Float32(0.0)
        if l1 > 0.0:
            sigma[i] = cutlass.Float32(0.99) / l1
        dual[i] = 0.0


@cute.kernel
def dual_sweep(bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
               count: cute.Tensor, inverse_scale: cute.Tensor, sigma: cute.Tensor,
               dual: cute.Tensor, lookahead: cute.Tensor, grad: cute.Tensor):
    m = count[0]
    t, step = grid_stride()
    for i in cutlass.range(t, m, step):
        inv = inverse_scale[i]
        residual = -cutlass.Float32(rhs[i]) * inv
        coeff = local_arrays(1, (14,), cutlass.Float32)[0]
        for k in cutlass.range_constexpr(14):
            a = cutlass.Float32(matrix[k * m + i]) * inv
            coeff[k] = a
            if a != 0.0:
                residual = cute.math.fma(a, lookahead[column(bases, i, k)], residual)
        y = max(cutlass.Float32(0.0), dual[i] + sigma[i] * residual)
        dual[i] = y
        if y > 0.0:
            for k in cutlass.range_constexpr(14):
                if coeff[k] != 0.0:
                    cute.arch.atomic_add(grad.iterator + column(bases, i, k) * grad.stride[0], y * coeff[k])


@cute.kernel
def primal_sweep(upper: cute.Tensor, cost: cute.Tensor, degree: cute.Tensor,
                 grad: cute.Tensor, x: cute.Tensor, lookahead: cute.Tensor,
                 n: cutlass.Int32):
    t, step = grid_stride()
    for j in cutlass.range(t, n, step):
        old = x[j]
        next_x = min(upper[j], max(cutlass.Float32(0.0),
                     old + cutlass.Float32(0.99) * (cost[j] - grad[j]) /
                     max(degree[j], cutlass.Float32(1.0e-10))))
        x[j] = next_x
        lookahead[j] = cutlass.Float32(2.0) * next_x - old
        grad[j] = 0.0


@cute.jit
def predict_face(bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                 count: cute.Tensor, upper: cute.Tensor, cost: cute.Tensor,
                 degree: cute.Tensor, grad: cute.Tensor, x: cute.Tensor,
                 lookahead: cute.Tensor, pattern: cute.Tensor, scale: cute.Tensor,
                 endpoint: cute.Tensor, inverse_scale: cute.Tensor, sigma: cute.Tensor,
                 dual: cute.Tensor, n: cutlass.Int32, sweeps: cutlass.Constexpr,
                 workers: cutlass.Int32, stream):
    start_vars(upper, x, lookahead, degree, grad, n).launch(grid=[min(workers, 32), 1, 1], block=[128, 1, 1], stream=stream)
    setup_rows(bases, matrix, rhs, count, upper, degree, pattern, scale, endpoint,
               inverse_scale, sigma, dual).launch(grid=[min(workers, 192), 1, 1], block=[128, 1, 1], stream=stream)
    for _ in cutlass.range_constexpr(sweeps):
        dual_sweep(bases, matrix, rhs, count, inverse_scale, sigma, dual, lookahead,
                   grad).launch(grid=[min(workers, 192), 1, 1], block=[128, 1, 1], stream=stream)
        primal_sweep(upper, cost, degree, grad, x, lookahead, n).launch(
            grid=[min(workers, 32), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def reset(n, parents, counts, leaders, has_corner: cutlass.Constexpr):
    t, step = grid_stride()
    for j in cutlass.range(t, n, step):
        parents[j] = j
        counts[j] = 0
        if cutlass.const_expr(has_corner):
            leaders[j] = cutlass.Uint64(0xffffffffffffffff)


@cute.kernel
def positive_edges(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                   rhs: cute.Tensor, cap: cute.Tensor, parents: cute.Tensor,
                   corner: cute.Tensor, tolerance: cutlass.Float64,
                   state: cute.Tensor, check_corner: cutlass.Constexpr):
    """Join positive columns of rows violated even at the supplied bound."""
    m = live[0]
    t, step = grid_stride()
    for i in cutlass.range(t, m, step):
        lower = -rhs[i]
        excess = lower
        first = cutlass.Int32(-1)
        for k in cutlass.range_constexpr(14):
            a = matrix[k * m + i]
            if a != 0.0:
                j = column(bases, i, k)
                if cutlass.const_expr(check_corner):
                    term = cute.math.mul(a, cutlass.Float64(corner[j]), rounding=cute.math.RoundingMode.UP)
                    excess = cute.math.add(excess, term, rounding=cute.math.RoundingMode.UP)
                term = cute.math.mul(a, cutlass.Float64(cap[j]), rounding=cute.math.RoundingMode.DOWN)
                lower = cute.math.add(lower, term, rounding=cute.math.RoundingMode.DOWN)
                if a > 0.0 and cap[j] > 0.0 and first < 0:
                    first = j
        if cutlass.const_expr(check_corner):
            if not (excess <= tolerance):
                cute.arch.atomic_exch(state.iterator, cutlass.Int32(0))
        if lower > 0.0 and first >= 0:
            for k in cutlass.range_constexpr(14):
                v = matrix[k * m + i]
                if v > 0.0:
                    j = column(bases, i, k)
                    if cap[j] > 0.0:
                        merge_labels(parents, first, j)


@cute.kernel
def count_roots(n: cutlass.Int32, parents: cute.Tensor, counts: cute.Tensor):
    t, step = grid_stride()
    for j in cutlass.range(t, n, step):
        root = label_root(parents, j)
        cute.arch.atomic_add(counts.iterator + root * counts.stride[0], cutlass.Int32(1))


@cute.kernel
def live_price(bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
               x: cute.Tensor, upper: cute.Tensor, precise: cute.Tensor,
               live: cute.Tensor, round_: cute.Tensor, status: cute.Tensor,
               keep: cute.Tensor, pattern: cute.Tensor, scale: cute.Tensor,
               endpoint: cute.Tensor, dual: cute.Tensor, pred_x: cute.Tensor,
               best: cute.Tensor, keys: cute.Tensor, missing: cute.Tensor,
               tolerance: cutlass.Float64):
    m = live[0]
    t, step = grid_stride()
    for i in cutlass.range(t, m, step):
        if not cute.math.isfinite(rhs[i]):
            cute.arch.atomic_exch(status.iterator, cutlass.Int32(1))
        before_rounding = -rhs[i]
        gap = -rhs[i]
        roundoff = cutlass.Float64(0.0)
        packed = pattern[i]
        seed = round_[0] == 0
        retained = keep[i] != 0
        row_scale = scale[i]
        if seed:
            gap = endpoint[i]
            before_rounding = gap
        else:
            for k in cutlass.range_constexpr(14):
                if packed & (cutlass.Uint32(1) << k):
                    v = matrix[k * m + i]
                    j = column(bases, i, k)
                    value = x[j]
                    if not retained:
                        y = precise[9 + j]
                        if cutlass.Float32(y) != value:
                            y = cutlass.Float64(value)
                        before_rounding = cute.math.fma(v, y, before_rounding)
                    gap = cute.math.fma(v, cutlass.Float64(value), gap)
                    if retained and value > 0.0 and value < upper[j]:
                        roundoff += abs(v) * cutlass.Float64(nextafter(value, cutlass.Float32(float("inf"))) - value)
        if not cute.math.isfinite(gap) or (retained and gap > tolerance):
            cute.arch.atomic_exch(status.iterator, cutlass.Int32(1))
        retain = retained and gap >= -max(1.0e-10 * row_scale, 2.0 * roundoff)
        miss = not retained and (before_rounding > 1.0e-10 * row_scale or gap > tolerance)
        complete = round_[0] >= 12
        if complete:
            keep[i] = cutlass.Uint8(retained or miss)
        else:
            keep[i] = cutlass.Uint8(retain)
        key = cutlass.Uint64(0)
        if ((seed and dual[i] > 0.0) or miss) and row_scale > 0.0:
            if miss:
                cute.arch.atomic_add(missing.iterator, cutlass.Int32(1))
            if not complete and (not seed or dual[i] != 0.0):
                score = dual[i]
                if not seed:
                    exceeded = cutlass.Float64(0.0)
                    if gap > tolerance:
                        exceeded = gap
                    score = cutlass.Float32(max(before_rounding, exceeded) / row_scale)
                key = ((cutlass.Uint64(score.bitcast(cutlass.Uint32)) << 32) |
                       cutlass.Uint64(~cutlass.Uint32(i)))
                for k in cutlass.range_constexpr(14):
                    if packed & (cutlass.Uint32(1) << k):
                        positive = (packed & (cutlass.Uint32(1) << (16 + k))) != 0
                        j = column(bases, i, k)
                        value = x[j]
                        if seed:
                            value = pred_x[j]
                        if ((positive and value > 0.0) or (not positive and value < upper[j])) and key > best[j]:
                            cute.arch.atomic_max(best.iterator + j * best.stride[0], key)
        keys[i] = key


@cute.kernel
def live_nominate(live: cute.Tensor, bases: cute.Tensor, pattern: cute.Tensor,
                  best: cute.Tensor, keys: cute.Tensor, keep: cute.Tensor):
    t, step = grid_stride()
    for i in cutlass.range(t, live[0], step):
        if keys[i] != 0:
            for k in cutlass.range_constexpr(14):
                if pattern[i] & (cutlass.Uint32(1) << k):
                    if best[column(bases, i, k)] == keys[i]:
                        keep[i] = cutlass.Uint8(2)


@cute.kernel
def live_pairs(count: cute.Tensor, rows: cute.Tensor, pattern: cute.Tensor,
               bases: cute.Tensor, pair_keys: cute.Tensor):
    t, step = grid_stride()
    for p in cutlass.range(t, count[0], step):
        i = rows[p]
        for side in cutlass.range_constexpr(2):
            value = cutlass.Int32(-1)
            if pattern[i] & (cutlass.Uint32(127) << (7 * side)):
                value = column(bases, i, 7 * side)
            pair_keys[2 * p + side] = value


@cute.kernel
def live_pack(live: cute.Tensor, count: cute.Tensor, rows: cute.Tensor,
              bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
              pattern: cute.Tensor, endpoint: cute.Tensor, scale: cute.Tensor,
              upper: cute.Tensor, out_bases: cute.Tensor, out_matrix: cute.Tensor,
              out_rhs: cute.Tensor, subset_mask: cute.Tensor, seed: cute.Tensor,
              n: cutlass.Int32, maximum: cutlass.Int32):
    m = count[0]
    t, step = grid_stride()
    if m <= maximum:
        for i in cutlass.range(t, m, step):
            j = rows[i]
            for side in cutlass.range_constexpr(2):
                base = cutlass.Int32(bases[2 * j + side])
                if base < -1:
                    offset = 2 * maximum + 14 * i + 7 * side
                    for h in cutlass.range_constexpr(7):
                        out_bases[offset + h] = bases[-1 - base + h]
                    base = -1 - offset
                out_bases[2 * i + side] = base
            out_rhs[i] = rhs[j]
            packed = pattern[j]
            subset_mask[i] = packed
            for h in cutlass.range_constexpr(14):
                out_matrix[h * m + i] = matrix[h * live[0] + j]
            if endpoint[j] > 1.0e-10 * scale[j]:
                unit = True
                for k in cutlass.range_constexpr(14):
                    if packed & (cutlass.Uint32(1) << k):
                        unit = unit and upper[column(bases, j, k)] == 1.0
                if unit:
                    added = cutlass.Int32(0)
                    for k in cutlass.range_constexpr(14):
                        if packed & (cutlass.Uint32(1) << (16 + k)):
                            col = column(bases, j, k)
                            old = cute.arch.atomic_or(seed.iterator + (9 + col) * seed.stride[0], cutlass.Int32(2))
                            if old == 0:
                                added += 1
                    if added:
                        cute.arch.atomic_add(seed.iterator + (9 + n) * seed.stride[0], added)


@cute.kernel
def restrict_components(rows: cute.Tensor, count: cute.Tensor, keep: cute.Tensor,
                        pair_keys: cute.Tensor, component_limit: cutlass.Int32,
                        n: cutlass.Int32, capacity: cutlass.Constexpr, scratch: cute.Tensor):
    """Bound component width while preserving the selected-row order."""
    smem = SmemAllocator()
    index_type = cutlass.Uint16 if capacity else cutlass.Int32
    size_type = cutlass.Int32 if capacity <= 6144 else cutlass.Uint16
    if cutlass.const_expr(capacity == 0):
        # Nomination has finished. Its uint64 buffer holds two int32 arrays.
        ptr = cute.recast_ptr(scratch.iterator, dtype=cutlass.Int32)
        parent = cute.make_tensor(ptr, cute.make_layout((n,)))
        size = cute.make_tensor(ptr + n, cute.make_layout((n,)))
    else:
        parent = smem.allocate_tensor(index_type, cute.make_layout((capacity,)))
        size = smem.allocate_tensor(size_type, cute.make_layout((capacity,)))
    aa, bb, tags = shared_arrays(smem, 3, cutlass.Int32, cute.make_layout((128,)))
    edge_bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((4,)))
    lengths = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    t = cute.arch.thread_idx()[0]
    count_value = count[0]
    if cutlass.const_expr(capacity <= 6144):
        for j in cutlass.range(t, n, 128):
            size[j] = j
        cute.arch.sync_threads()
        for k in cutlass.range(t, count_value, 128):
            if keep[rows[k]] == 1:
                a, b = pair_keys[2 * k], pair_keys[2 * k + 1]
                if a >= 0 and b >= 0:
                    merge_labels(size, a, b)
        cute.arch.sync_threads()
        for j in cutlass.range(t, n, 128):
            parent[j] = index_type(label_root(size, j))
        cute.arch.sync_threads()
        for j in cutlass.range(t, n, 128):
            size[j] = 0
        cute.arch.sync_threads()
        for j in cutlass.range(t, n, 128):
            cute.arch.atomic_add(size.iterator + cutlass.Int32(parent[j]), cutlass.Int32(1))
    else:
        for j in cutlass.range(t, n, 128):
            parent[j], size[j] = index_type(j), index_type(1)
    cute.arch.sync_threads()
    dest = cutlass.Int32(0)
    first_pass = 2 if capacity <= 6144 else 1
    for phase in cutlass.range(first_pass, 3):
        for first in cutlass.range(0, count_value, 128):
            k = first + t
            row, a, b, tag = cutlass.Int32(0), cutlass.Int32(-1), cutlass.Int32(-1), cutlass.Int32(0)
            if k < count_value:
                row = rows[k]
                a, b = pair_keys[2 * k], pair_keys[2 * k + 1]
                tag = cutlass.Int32(keep[row])
            aa[t], bb[t], tags[t] = a, b, tag
            cute.arch.sync_threads()
            join = False
            if tag == phase and a >= 0 and b >= 0 and a != b:
                a, b = label_root(parent, a), label_root(parent, b)
                if a != b:
                    if phase == 2 and cutlass.Int32(size[a]) + cutlass.Int32(size[b]) > component_limit:
                        tags[t] = -1
                    else:
                        aa[t], bb[t] = a, b
                        join = True
            mask = cute.arch.vote_ballot_sync(join)
            if t % 32 == 0:
                edge_bits[t // 32] = mask
            cute.arch.sync_threads()
            if t == 0:
                # Visit only nominated edges in the original row order.
                for w in cutlass.range(4):
                    bits = edge_bits[w]
                    while bits != 0:
                        i = 32 * w + _first_lane(bits)
                        bits &= bits - cutlass.Uint32(1)
                        a, b = label_root(parent, aa[i], True), label_root(parent, bb[i], True)
                        if a != b:
                            total = cutlass.Int32(size[a]) + cutlass.Int32(size[b])
                            if phase == 2 and total > component_limit:
                                tags[i] = -1
                            else:
                                if size[a] < size[b]:
                                    a, b = b, a
                                parent[b], size[a] = index_type(a), size_type(total)
            cute.arch.sync_threads()
            if phase == 2:
                if k < count_value and tags[t] < 0:
                    keep[row] = cutlass.Uint8(0)
                mask = cute.arch.vote_ballot_sync(k < count_value and tags[t] > 0)
                warp, lane = t // 32, t % 32
                if lane == 0:
                    lengths[warp] = cute.arch.popc(mask)
                cute.arch.sync_threads()
                prefix, total = cutlass.Int32(0), cutlass.Int32(0)
                for w in cutlass.range_constexpr(4):
                    if w < warp:
                        prefix += lengths[w]
                    total += lengths[w]
                if mask & (cutlass.Uint32(1) << lane):
                    rows[dest + prefix + _before_lane(mask, lane)] = row
                dest += total
            cute.arch.sync_threads()
    if t == 0:
        count[0] = dest


@cute.kernel
def input_gate(live: cute.Tensor, capacity: cutlass.Int32, status: cute.Tensor,
               round_: cute.Tensor, handle: cutlass.Uint64):
    """Set the graph entry condition."""
    enabled = live[0] >= 4096 and live[0] <= capacity
    status[0] = cutlass.Int32(not enabled)
    round_[0] = 0
    set_conditional(handle, cutlass.Uint32(enabled))


@cute.kernel
def next_subset(missing: cute.Tensor, temp_status: cute.Tensor, status: cute.Tensor,
                count: cute.Tensor, maximum: cutlass.Int32, round_: cute.Tensor,
                handle: cutlass.Uint64):
    """Set the next-subset graph condition."""
    k = missing[0]
    bad = (temp_status[0] != 0 or status[0] != 0 or count[0] > maximum or
           (k != 0 and (count[0] == 0 or round_[0] >= 24)))
    status[0] = cutlass.Int32(bad)
    again = k != 0 and not bad
    if again:
        round_[0] += 1
    set_conditional(handle, cutlass.Uint32(again))


@cute.kernel
def fallback_gate(status: cute.Tensor, round_: cute.Tensor, stats: cute.Tensor,
                  handle: cutlass.Uint64):
    """Record fallback state and set its graph condition."""
    cute.arch.atomic_add(stats.iterator, cutlass.Int32(1))
    cute.arch.atomic_add(stats.iterator + stats.stride[0], cutlass.Int32(status[0] != 0))
    cute.arch.atomic_add(stats.iterator + 2 * stats.stride[0], round_[0])
    set_conditional(handle, cutlass.Uint32(status[0] != 0))


@cute.jit
def _pair_caps(m, bases, matrix, rhs, parent, gain, bias, upper, leader=None):
    """Intersect each shared budget with the selected implication in either direction."""
    cute.arch.sync_threads()
    for i in cutlass.range(cute.arch.thread_idx()[0], m, cute.arch.block_dim()[0]):
        x, y, nnz = cutlass.Int32(-1), cutlass.Int32(-1), cutlass.Int32(0)
        e, c = cutlass.Float64(0), cutlass.Float64(0)
        for k in cutlass.range_constexpr(14):
            v = matrix[k * m + i]
            if v != 0:
                nnz += 1
                x, e = y, c
                y, c = column(bases, i, k), v
        if nnz == 2 and e > 0 and c > 0 and x != y:
            for side in cutlass.range_constexpr(2):
                j, other, u, v = (x, y, e, c) if side == 0 else (y, x, c, e)
                slot = j
                if cutlass.const_expr(leader is not None):
                    slot = leader[j]
                if slot != 2147483647:
                    if parent[slot] == other:
                        bound = eliminate_pair(cutlass.Float64(1), gain[slot], bias[slot],
                                               v, -u, rhs[i], False)
                        ptr = cute.recast_ptr(upper.iterator + slot, dtype=cutlass.Uint64)
                        cute.arch.atomic_min(ptr, max(cutlass.Float64(0), bound).bitcast(cutlass.Uint64))
    cute.arch.sync_threads()


@cute.jit
def _compose_upper(hi, g, d, parent_hi, parent_g, parent_d):
    up = cute.math.RoundingMode.UP
    return (min(hi, cute.math.fma(g, parent_hi, d, rounding=up)),
            cute.math.mul(g, parent_g, rounding=up),
            cute.math.fma(g, parent_d, d, rounding=up))


@cute.jit
def eliminate_upper_corner(m, n, bases: cute.Tensor, matrix: cute.Tensor,
                           rhs: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
                           output: cute.Tensor, tolerance, capacity,
                           leader: cute.Tensor, parent: cute.Tensor,
                           upper: cute.Tensor, gain: cute.Tensor, bias: cute.Tensor):
    """Compose selected upper inequalities and certify against every row."""
    t = cute.arch.thread_idx()[0]
    passes = cutlass.Int32(0)
    success = False
    predecessors, = local_arrays(1, (4,), cutlass.Int32)
    valid_shape = m > 0 and m <= 1024 and m <= capacity and n >= 1 and n <= 4096
    if valid_shape:
        bad, miss, shrinks = False, False, False
        for j in cutlass.range(t, n, 256):
            leader[j] = 2147483647
            bad = bad or not (cap[j] >= 0.0 and cute.math.isfinite(cap[j]) and cost[j] >= 0.0 and cute.math.isfinite(cost[j]))
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(4):
            i = t + 256 * k
            predecessors[k] = -1
            if i < m:
                j, p = cutlass.Int32(-1), cutlass.Int32(-1)
                positive, negative = cutlass.Int32(0), cutlass.Int32(0)
                a, b = cutlass.Float64(0.0), cutlass.Float64(0.0)
                bound = rhs[i]
                excess = -bound
                bad = bad or not cute.math.isfinite(bound)
                for h in cutlass.range_constexpr(14):
                    v = matrix[h * m + i]
                    if v != 0.0:
                        c = column(bases, i, h)
                        bad = bad or c < 0 or c >= n or not cute.math.isfinite(v)
                        if c >= 0 and c < n:
                            term = cute.math.mul(v, cutlass.Float64(cap[c]), rounding=cute.math.RoundingMode.UP)
                            excess = cute.math.add(excess, term, rounding=cute.math.RoundingMode.UP)
                        if v > 0.0:
                            positive += 1
                            a, j = v, c
                        else:
                            negative += 1
                            b, p = -v, c
                miss = miss or not (excess <= tolerance)
                upper[i], bias[i], gain[i] = 0.0, 0.0, 0.0
                parent[i] = -1
                if positive == 1 and negative <= 1 and j >= 0 and j < n and p < n and p != j:
                    cute.arch.atomic_min(leader.iterator + j, i)
                    pc = cutlass.Float64(0.0)
                    if p >= 0:
                        pc = cutlass.Float64(cap[p])
                    implied, g, d = binary_bound(a, b, bound, pc, True)
                    bound_hi = min(cutlass.Float64(cap[j]), implied)
                    bias[i], gain[i] = d, g
                    bad = bad or not cute.math.isfinite(g) or not cute.math.isfinite(d)
                    upper[i] = bound_hi
                    shrinks = shrinks or bound_hi < cap[j]
                    parent[i] = p
                    predecessors[k] = p
                if positive == 2 and negative == 0:
                    shrinks = True
        any_bad = block_any(bad)
        any_miss = block_any(miss)
        any_shrinks = block_any(shrinks)
        if not any_bad and not any_miss:
            for j in cutlass.range(t, n, 256):
                output[j] = cap[j]
            success = True
        elif not any_bad and any_shrinks:
            _pair_caps(m, bases, matrix, rhs, parent, gain, bias, upper, leader)
            for k in cutlass.range_constexpr(4):
                i, p = t + 256 * k, predecessors[k]
                if i < m and p >= 0:
                    parent[i] = -1
                    if leader[p] != 2147483647:
                        parent[i] = leader[p]
            cute.arch.sync_threads()
            span = cutlass.Int32(1)
            hi, ga, bi = local_arrays(3, (4,), cutlass.Float64)
            next_parent = local_arrays(1, (4,), cutlass.Int32)[0]
            active = True
            while span < m and active:
                active = False
                for k in cutlass.range_constexpr(4):
                    i = t + 256 * k
                    p = cutlass.Int32(-1)
                    if i < m:
                        p = parent[i]
                    next_parent[k] = -2
                    if p >= 0:
                        active = True
                        hi[k], ga[k], bi[k] = _compose_upper(upper[i], gain[i], bias[i], upper[p], gain[p], bias[p])
                        next_parent[k] = parent[p]
                        bad = bad or not cute.math.isfinite(hi[k]) or not cute.math.isfinite(ga[k]) or not cute.math.isfinite(bi[k]) or hi[k] < 0.0
                active = block_any(active)
                if active:
                    for k in cutlass.range_constexpr(4):
                        if next_parent[k] != -2:
                            i = t + 256 * k
                            upper[i], gain[i], bias[i], parent[i] = hi[k], ga[k], bi[k], next_parent[k]
                    cute.arch.sync_threads()
                    passes += 1
                    span *= 2
            for i in cutlass.range(t, m, 256):
                excess = -rhs[i]
                for h in cutlass.range_constexpr(14):
                    v = matrix[h * m + i]
                    if v != 0.0:
                        j = column(bases, i, h)
                        l = leader[j]
                        x = cap[j]
                        if l != 2147483647:
                            x = _float_up(upper[l])
                        bad = bad or not (x >= 0.0 and x <= cap[j])
                        term = cute.math.mul(v, cutlass.Float64(x), rounding=cute.math.RoundingMode.UP)
                        excess = cute.math.add(excess, term, rounding=cute.math.RoundingMode.UP)
                bad = bad or not (excess <= tolerance)
            any_bad = block_any(bad)
            if not any_bad:
                for j in cutlass.range(t, n, 256):
                    value = cap[j]
                    if leader[j] != 2147483647:
                        value = _float_up(upper[leader[j]])
                    output[j] = value
                success = True
    return success, passes


@cute.kernel
def enter(q, cost, output, status, state, capacity, tolerance, handle):
    """Dispatch the packed spatial problem, certifying small inputs in place."""
    smem = SmemAllocator()
    leader = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)))
    parent = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)))
    upper, gain, bias = shared_arrays(smem, 3, cutlass.Float64, cute.make_layout((1024,)))
    t = cute.arch.thread_idx()[0]
    rows, n = q.mixed_count[0], q.points
    packed = status[2] == 0 and rows >= 0 and rows <= capacity
    corner, passes = False, cutlass.Int32(0)
    if packed and rows == 0:
        # The upper corner maximizes the nonnegative objective on an empty LP.
        bad = cutlass.Boolean(False)
        for j in cutlass.range(t, n, cute.arch.block_dim()[0]):
            value = q.caps[j]
            bad = bad or not (value >= 0. and cute.math.isfinite(value) and cost[j] >= 0. and cute.math.isfinite(cost[j]))
            output[j] = value
        failed = block_any(bad)
        if t == 0 and failed:
            cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(32))
        corner = True
    elif packed and n <= 4096 and rows <= 1024:
        corner, passes = eliminate_upper_corner(rows, n, q.owner_bases, q.soft, q.bound, q.caps,
                                                cost, output, tolerance, capacity, leader, parent,
                                                upper, gain, bias)
    if t == 0:
        native = packed and rows < 4096 and not (rows <= 1024 and n <= 4096)
        decision = cutlass.Int32(0)  # working_set
        if corner:
            decision = 2  # certified
        elif native:
            decision = 4  # native_direct
        elif packed and rows >= 4096:
            decision = 5  # screen_rows
        state[0] = decision
        state[1], state[2], state[4] = 0, 0, 0
        state[3] = passes
        set_conditional(handle, cutlass.Uint32(not corner and not native))


@cute.kernel
def compose_selected(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                     rhs: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
                     leaders: cute.Tensor, corner: cute.Tensor, state: cute.Tensor,
                     n: cutlass.Int32):
    """Compose the selected single-positive inequalities by pointer doubling."""
    smem = SmemAllocator()
    parent = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)))
    gain, bias, upper = shared_arrays(smem, 3, cutlass.Float64, cute.make_layout((1024,)))
    j = cute.arch.thread_idx()[0]
    m = live[0]
    p = cutlass.Int32(-1)
    g, d, hi = cutlass.Float64(0.0), cutlass.Float64(0.0), cutlass.Float64(0.0)
    bad = False
    if j < n:
        hi = cutlass.Float64(cap[j])
        bad = not (hi >= 0.0 and cute.math.isfinite(hi) and cost[j] >= 0.0 and cute.math.isfinite(cost[j]))
        if leaders[j] != cutlass.Uint64(0xffffffffffffffff):
            i = cutlass.Int32(cutlass.Uint32(leaders[j]))
            a, b = cutlass.Float64(0.0), cutlass.Float64(0.0)
            for h in cutlass.range_constexpr(14):
                v = matrix[h * m + i]
                if v > 0.0:
                    a = v
                if v < 0.0:
                    b = -v
                    p = column(bases, i, h)
            pc = cutlass.Float64(0.0)
            if p >= 0:
                pc = cutlass.Float64(cap[p])
            implied, g, d = binary_bound(a, b, rhs[i], pc, True)
            hi = min(hi, implied)
        parent[j], gain[j], bias[j], upper[j] = p, g, d, hi
    _pair_caps(m, bases, matrix, rhs, parent, gain, bias, upper)
    if j < n:
        hi = upper[j]
    passes = cutlass.Int32(0)
    span = cutlass.Int32(1)
    active = True
    while span < n and active:
        active = block_any(p >= 0)
        if active:
            if p >= 0:
                hi, g, d = _compose_upper(hi, g, d, upper[p], gain[p], bias[p])
                p = parent[p]
            cute.arch.sync_threads()
            if j < n:
                upper[j], parent[j], gain[j], bias[j] = hi, p, g, d
            passes += 1
            span *= 2
    if j < n:
        value = _float_up(hi)
        corner[j] = value
        bad = bad or not (value >= 0.0 and value <= cap[j] and cute.math.isfinite(d) and cute.math.isfinite(g))
    invalid = block_any(bad)
    if j == 0:
        state[0] = cutlass.Int32(0 if invalid else 2)
        state[3] = passes


@cute.kernel
def check_width(n: cutlass.Int32, counts: cute.Tensor, threshold: cutlass.Int32,
                state: cute.Tensor, corner: cute.Tensor, x: cute.Tensor,
                has_corner: cutlass.Constexpr):
    smem = SmemAllocator()
    largest = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    t = cute.arch.thread_idx()[0]
    certified = False
    if cutlass.const_expr(has_corner):
        certified = state[0] == 2
    if certified:
        for j in cutlass.range(t, n, cute.arch.block_dim()[0]):
            x[j] = corner[j]
    else:
        w = cutlass.Int32(0)
        for j in cutlass.range(t, n, cute.arch.block_dim()[0]):
            w = max(w, counts[j])
        if t == 0:
            largest[0] = 0
        cute.arch.sync_threads()
        cute.arch.atomic_max(largest.iterator, w)
        cute.arch.sync_threads()
        if t == 0:
            state[4] = largest[0]
            state[0] = cutlass.Int32(0 if largest[0] > threshold else 3)


@cute.kernel
def state_gate(state: cute.Tensor, expected: cutlass.Int32, handle: cutlass.Uint64):
    if cute.arch.thread_idx()[0] == 0:
        set_conditional(handle, cutlass.Uint32(state[0] == expected))


@cute.kernel
def initialize_batch(work: cute.Tensor, map_: cute.Tensor, n: cutlass.Int32):
    t, step = grid_stride()
    for j in cutlass.range(t, n, step):
        map_[j] = 0
    if t == 0:
        for k in cutlass.range_constexpr(5):
            work[k] = 0


@cute.kernel
def classify_batch(work: cute.Tensor, kept: cute.Tensor, backing: cute.Tensor,
                   maximum: cutlass.Int32, decision: cute.Tensor):
    """Classify a prepared batch using the SpatialGroups backing layout."""
    smem = SmemAllocator()
    all_ = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    t = cute.arch.thread_idx()[0]
    # backing is an Int32 view: five header words, then the n-sized arrays.
    groups, enabled = backing[0], backing[1]
    n, stop, status = work[0], work[2], work[3]
    m = kept[0]
    peak = cutlass.Int32(0)
    wide_rows = False
    if stop == 0 and n != 0 and m != 0:
        if enabled != 0:
            for g in cutlass.range(t, groups, cute.arch.block_dim()[0]):
                width = backing[5 + 3 * n + g]
                count = backing[5 + 4 * n + g]
                peak = max(peak, width)
                wide_rows = wide_rows or (width > maximum and count > 5 * 16 * 128)
        else:
            peak = n
    if t == 0:
        all_[0] = 0
    cute.arch.sync_threads()
    cute.arch.atomic_max(all_.iterator, peak)
    cute.arch.sync_threads()
    wide = block_any(wide_rows)
    if t == 0:
        row_overflow = enabled == 0 and all_[0] > 64 and m > 5 * 16 * 128
        reserved = all_[0] > maximum and enabled == 1 and not wide
        decision[0] = cutlass.Int32(1 if status == 0 and (all_[0] <= maximum or reserved) and not row_overflow else 0)
        decision[1] = all_[0]
        decision[2] = m


@cute.jit
def dat_screen_and_certify_batch(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                                 rhs: cute.Tensor, source: cute.Tensor, cost: cute.Tensor,
                                 working: cute.Tensor, parents: cute.Tensor, counts: cute.Tensor,
                                 leaders: cute.Tensor, corner: cute.Tensor, x: cute.Tensor,
                                 state: cute.Tensor,
                                 n: cutlass.Int32, limit: cutlass.Int32,
                                 tolerance: cutlass.Float64,
                                 has_corner: cutlass.Constexpr, workers: cutlass.Int32, stream):
    reset(n, parents, counts, leaders, has_corner).launch(grid=[min(workers, 32), 1, 1], block=[128, 1, 1], stream=stream)
    tighten_final(live, bases, matrix, rhs, source, working, leaders, has_corner).launch(
        grid=[min(workers, 128), 1, 1], block=[128, 1, 1], stream=stream)
    if cutlass.const_expr(has_corner):
        compose_selected(live, bases, matrix, rhs, source, cost, leaders, corner, state, n).launch(
            grid=[1, 1, 1], block=[n, 1, 1], stream=stream)
    positive_edges(live, bases, matrix, rhs, working, parents, corner, tolerance,
                   state, has_corner).launch(grid=[min(workers, 128), 1, 1], block=[128, 1, 1], stream=stream)
    count_roots(n, parents, counts).launch(grid=[min(workers, 32), 1, 1], block=[128, 1, 1], stream=stream)
    check_width(n, counts, limit, state, corner, x, has_corner).launch(
        grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.jit
def dat_dispatch_entry(q, cost, output, status, state, threads: cutlass.Constexpr,
                       capacity, tolerance, handle: cutlass.Uint64, stream):
    enter(q, cost, output, status, state, capacity, tolerance, handle).launch(
        grid=[1, 1, 1], block=[threads, 1, 1], stream=stream)


@cute.jit
def dat_prepare_batch(q, w, mapping, x, c, masks, backing, coefficient_words,
                      cache, pricing, maximum, decision, workers: cutlass.Int32, stream):
    initialize_batch(w.header, mapping, q.points + 9).launch(
        grid=[min(workers, 32), 1, 1], block=[128, 1, 1], stream=stream)
    full_prepare(q, w, mapping, x, c, masks, backing, coefficient_words, cache, pricing).launch(
        grid=[Groups, 1, 1], block=[Width, 1, 1], cooperative=True, stream=stream)
    header = cute.make_tensor(cute.recast_ptr(backing.iterator, dtype=cutlass.Int32),
                              cute.make_layout((2 * cute.size(backing),)))
    classify_batch(w.header, c.kept, header, maximum, decision).launch(
        grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def compact_flags(keep, rows, totals, capacity, scatter: cutlass.Constexpr):
    """Assign consecutive ranges to warps so compaction preserves original row IDs."""
    t = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    warp, lane = t // 32, t % 32
    span = cute.ceil_div(capacity, 32 * 4 * cute.arch.grid_dim()[0]) * 32
    offset = cutlass.Int32(0)
    if cutlass.const_expr(scatter):
        offset = totals[warp]
    for base in cutlass.range(warp * span, min(capacity, (warp + 1) * span), 32):
        i = base + lane
        selected = cutlass.Boolean(False)
        if i < capacity:
            selected = keep[i] != 0
        flags = cute.arch.vote_ballot_sync(selected)
        if cutlass.const_expr(scatter):
            if selected:
                rows[offset + _before_lane(flags, lane)] = i
        offset += cutlass.Int32(cute.arch.popc(flags))
    if cutlass.const_expr(not scatter):
        if lane == 0:
            totals[warp] = offset


@cute.kernel
def clear_selection(best, missing, seed, n, pack: cutlass.Constexpr):
    t, step = grid_stride()
    if cutlass.const_expr(pack):
        for j in cutlass.range(t, n + 10, step):
            seed[j] = 0
    else:
        if t == 0:
            missing[0] = 0
        for j in cutlass.range(t, n, step):
            best[j] = cutlass.Uint64(0)


@cute.jit
def live_select(bases, matrix, rhs, x, upper, precise, live, round_, status, keep, pattern,
                scale, endpoint, dual, pred_x, best, keys, missing, rows, count, pair_keys,
                out_bases, out_matrix, out_rhs, subset_mask, seed, totals, n: cutlass.Int32,
                maximum, component_limit, tolerance, width: cutlass.Constexpr, workers: cutlass.Int32, stream):
    block = [128, 1, 1]
    clear_selection(best, missing, seed, n, False).launch(grid=[min(workers, 32), 1, 1], block=block, stream=stream)
    live_price(bases, matrix, rhs, x, upper, precise, live, round_, status, keep, pattern,
               scale, endpoint, dual, pred_x, best, keys, missing, tolerance).launch(
        grid=[min(workers, 192), 1, 1], block=block, stream=stream)
    live_nominate(live, bases, pattern, best, keys, keep).launch(
        grid=[min(workers, 192), 1, 1], block=block, stream=stream)
    capacity = cute.size(keep)
    compact_flags(keep, rows, totals, capacity, False).launch(grid=[min(workers, 128), 1, 1], block=block, stream=stream)
    scan_endpoint_segments(totals, 4 * min(workers, 128), count).launch(
        grid=[1, 1, 1], block=[endpoint_threads, 1, 1], stream=stream)
    compact_flags(keep, rows, totals, capacity, True).launch(grid=[min(workers, 128), 1, 1], block=block, stream=stream)
    live_pairs(count, rows, pattern, bases, pair_keys).launch(grid=[min(workers, 32), 1, 1], block=block, stream=stream)
    restrict_components(rows, count, keep, pair_keys, component_limit, n, width, best).launch(
        grid=[1, 1, 1], block=block, stream=stream)
    clear_selection(best, missing, seed, n, True).launch(grid=[min(workers, 32), 1, 1], block=block, stream=stream)
    live_pack(live, count, rows, bases, matrix, rhs, pattern, endpoint, scale, upper,
              out_bases, out_matrix, out_rhs, subset_mask, seed, n, maximum).launch(
        grid=[min(workers, 64), 1, 1], block=block, stream=stream)


@cute.jit
def live_gate(live, capacity, status, round_, missing, temp_status, count, maximum, stats,
              op: cutlass.Constexpr, handle, stream):
    if cutlass.const_expr(op == 0):
        input_gate(live, capacity, status, round_, handle).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    elif cutlass.const_expr(op == 1):
        next_subset(missing, temp_status, status, count, maximum, round_, handle).launch(
            grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    else:
        fallback_gate(status, round_, stats, handle).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


COMPONENT_WIDTHS = (1024, 4096, 6144, 11264, 0)

def component_width(n):
    for capacity in COMPONENT_WIDTHS:
        if n <= capacity:
            return capacity
    return 0


def _simplex_bank(points, capacity):
    """The direct solver touches only a prefix of the worst-case LP workspace."""
    from enjade.common import runtime as gpu
    from . import dat_simplex as lp

    bound = max(capacity, 2 * points) if capacity >= 4096 else capacity
    return gpu.empty(lp.workspace_words(points + 9, bound), dtype="float64", sparse=bound >= 1 << 18)


def bind_admission(owners, values, rhs, live, source, unit, status, tolerance, bind, *, budget=None, bank=None, ordered_rigid=False):
    """Bind full, restricted and direct solves to the same device-side admission graph."""
    import numpy as np

    from enjade.common import runtime as gpu
    from enjade.solver._hybrid_dat.bounded_admission import Admission, AdmissionGraph
    from . import dat_simplex as lp

    i32, i64 = cutlass.Int32, cutlass.Int64
    n, capacity = unit.numel(), rhs.numel()
    if budget is None:
        from enjade.solver._schedule.policy import MeshBudget

        budget = MeshBudget.device(gpu.device_properties(), 1)
    workers = i32(budget.workers(max(n + 10, capacity)))
    nv, cap, small = n + 9, min(100000, capacity), 2 * n
    tol = cutlass.Float64(tolerance)
    buffers = []

    def alloc(count, dtype="int32"):
        tensor = gpu.empty(count, dtype=dtype)
        buffers.append(tensor)
        return tensor

    def fp(count):
        return alloc(count, "float32")

    def dp(count):
        return alloc(count, "float64")

    # The large-row screen and iterative working set cannot run below
    # 4096 rows. In that case the full solver reads the source directly.
    large = capacity >= 4096
    can_direct = n > 4096 or capacity > 1024
    # Below the large working-set threshold, enter() sends more than
    # 1024 live rows to Direct. The full branch therefore stays small
    # even if spare capacity makes both routes reachable in one graph.
    compact_rigid = ordered_rigid and nv <= lp.CompactColumns and not large
    # enqueue_large refreshes the entire packed buffer before its first use.
    packed = gpu.empty_like(source) if large else source
    precise = dp(nv)
    state, stats = gpu.zeros(5, dtype="int32"), gpu.zeros(6, dtype="int32")
    pricing = lp.PricingWorkspace(dp(16 * 64), dp(16 * 128), alloc(16 * 128), alloc(16), alloc(16))
    work = lp.Work(alloc(5), alloc(lp.N), alloc(32), dp(32), dp(32 * 20))
    mapping, x = alloc(nv), fp(nv)
    row_bound = max(capacity, small) if large else capacity
    words = (row_bound + 31) // 32
    compact, masks = lp.Compact(alloc(words), alloc(1)), alloc(words, "uint32")
    backing = _simplex_bank(n, capacity) if bank is None else bank
    if backing.numel() < lp.workspace_words(nv, row_bound):
        raise ValueError("Insufficient simplex workspace")
    buffers.append(backing)
    full = lp.Input(owners, values, rhs, packed, live, i32(n), precise, None)
    direct = full._replace(caps=source)
    common = work, mapping, x, compact, masks, backing
    # Sibling conditionals close before the next capture begins.
    # Only nested bodies require distinct streams.
    outer, retry = gpu.conditional_stream(), gpu.conditional_stream()
    route = bind(dat_dispatch_entry, direct, source[nv:], unit, status, state, 256,
                 i32(capacity), tol, conditional=True)

    def bind_gate(tag):
        return bind(state_gate, state, i32(int(tag)), blocks=1, threads=1, conditional=True)

    def bind_core(q, basis, flags, counters):
        size = i64(q.soft.numel())
        components = bind(lp.dat_solve_prepared, q, *common, size, basis, pricing, unit, flags, counters, tol)

        def price(blocks):
            return bind(lp.price_grid, q, work, compact, x, mapping, masks, backing, basis, i32(blocks))

        if compact_rigid and basis is not None:
            # A single CTA can keep both inverse banks in shared memory.
            # Retain the cooperative solve for larger row sets.
            def rigid_price(blocks):
                if blocks == 1:
                    return bind(lp.price_rigid, q, work, compact, x, mapping, masks, backing)
                return price(blocks)

            pricing_pass = gpu.by_contact_count(compact.kept, rigid_price, 2, rows_per_block=2 * lp.Width)
        else:
            maximum = Groups // 2 if basis is None else Groups
            pricing_pass = gpu.by_contact_count(compact.kept, price, maximum)
        return components, pricing_pass

    def bind_solve(q, basis, result, flags, counters, stream):
        size = i64(q.soft.numel())
        components, pricing_pass = bind_core(q, basis, flags, counters)
        finish = bind(full_prepare, q, *common, size, basis, pricing,
                      blocks=Groups, threads=Width, cooperative=True)
        publish = bind(lp.certify_and_publish, q, work, x, unit, flags, counters, tol, workers)

        def solve():
            components()
            pricing_pass()
            publish()

        if compact_rigid:
            # Coupled joint rows usually force the subset solver to restart.
            # Start from the full row set and retain the final certificate.
            initialize = bind(initialize_batch, work.header, mapping, i32(nv), blocks=1)

            def complete():
                initialize()
                finish()
                solve()
            return complete, solve

        front = bind(lp.subset_front, q, *common, unit, flags, counters, tol,
                     result, basis, pricing, blocks=Groups, threads=Width, cooperative=True, conditional=True)

        def run():
            with gpu.conditional(gpu.ConditionalMode.IF, stream, front):
                finish()
                solve()
        return run, solve

    full_solve, prepared = bind_solve(full, lp.COLD_BASIS, None, status, stats, retry)

    def bind_large():
        phase, gate, nested = (gpu.conditional_stream() for _ in range(3))
        screen_rows = bind_gate(Admission.SCREEN_ROWS)
        measure_groups = bind_gate(Admission.MEASURE_GROUPS)
        full_batch = bind_gate(Admission.FULL_BATCH)
        working_set = bind_gate(Admission.WORKING_SET)
        temporary = gpu.zeros(3, dtype="int32")
        screen = bind(dat_screen_and_certify_batch, live, owners, values, rhs, source,
                      source[nv:], packed, alloc(n), alloc(n), alloc(n, "uint64"), fp(n),
                      unit, state, i32(n), i32(256), tol, 0 < n <= 1024, workers)
        prepare = bind(dat_prepare_batch, full, *common, i64(values.numel()), lp.COLD_BASIS, pricing, i32(256), state, workers)

        # input_gate admits the iterative working set only up to cap rows.
        # Beyond that prefix its scratch can borrow coefficient storage. The
        # full and direct solves never access these tensors, even on fallback.
        # Keep the common workspace and all gate operands independent.
        offset = lp.TERMS * cap

        def scratch(count, dtype="int32"):
            nonlocal offset
            # Round to a whole number of FP64 words and preserve alignment.
            words = (count * np.dtype(dtype).itemsize + 255) // 256 * 32
            if offset + words > values.numel():
                return alloc(count, dtype)
            start = offset
            offset += words
            return values[start:offset].view(dtype)[:count]

        selected, missing, step, error, gate_stats = (alloc(k) for k in (1, 1, 1, 1, 3))
        gate_stats.zero_()
        keep, ids = scratch(cap, "uint8"), scratch(cap)
        subset_owners = scratch((16 if owners.numel() > 2 * capacity else 2) * small)
        subset_values, subset_rhs = scratch(lp.TERMS * small, "float64"), scratch(small, "float64")
        pattern, subset_mask = scratch(cap, "uint32"), scratch(small, "uint32")
        seed, epoch, wide = scratch(n + 10), scratch(nv), scratch(15 * nv)
        position = alloc(cap)
        position.fill_(-1)
        cache = lp.BasisCache(epoch, *(scratch(nv) for _ in range(4)),
                              *(scratch(k * nv, "float64") for k in (1, 1, 64)),
                              step, ids, gpu.zeros(6, dtype="int32"), wide, scratch(256 * nv, "float64"), position)
        subset = lp.Input(subset_owners, subset_values, subset_rhs, packed, selected, i32(n), precise, subset_mask)
        subset_solve, _ = bind_solve(subset, cache, seed, temporary,
                                     gpu.zeros(6, dtype="int32"), nested)
        # The PDHG weights die before nomination, which consumes the keys
        # before pair construction. All three phases share two words per row.
        keys = scratch(cap, "uint64")
        pairs = keys.view("int32")
        weights = keys.view("float32")
        inverse, sigma = weights[:cap], weights[cap:]
        dual, degree, grad, prediction, lookahead = (scratch(k, "float32") for k in (cap, n, n, n, n))
        scale, endpoint = scratch(cap, "float64"), scratch(cap, "float64")
        predict = bind(predict_face, owners, values, rhs, live, packed, packed[nv:], degree, grad,
                       prediction, lookahead, pattern, scale, endpoint, inverse, sigma, dual, i32(n), 16, workers)
        select = bind(live_select, owners, values, rhs, unit, packed, precise, live, step, error,
                      keep, pattern, scale, endpoint, dual, prediction, scratch(n, "uint64"), keys,
                      missing, ids, selected, pairs, subset_owners, subset_values, subset_rhs, subset_mask,
                      seed, scratch(512), i32(n), i32(small), i32(64), tol, component_width(n), workers)
        admit, repeat, fallback = (
            bind(live_gate, live, i32(cap), error, step, missing, temporary[2:], selected,
                 i32(small), gate_stats, op, conditional=True)
            for op in range(3)
        )

        def enqueue_large():
            branch = gpu.ConditionalMode.IF
            packed.copy_(source)
            with gpu.conditional(branch, phase, screen_rows):
                screen()
            with gpu.conditional(branch, phase, measure_groups):
                prepare()
            with gpu.conditional(branch, phase, full_batch):
                prepared()
            with gpu.conditional(branch, phase, working_set):
                with gpu.conditional(branch, gate, admit):
                    epoch.zero_()
                    wide.zero_()
                    keep.zero_()
                    unit.copy_(packed[:n])
                    temporary.zero_()
                    predict()
                    select()
                    with gpu.conditional(gpu.ConditionalMode.WHILE, retry, repeat) as handle:
                        subset_solve()
                        select()
                        repeat(handle)
                with gpu.conditional(branch, gate, fallback):
                    full_solve()
        return enqueue_large

    after_screen = bind_large() if large else full_solve
    direct_counts = gpu.zeros(5, dtype="int32")
    if can_direct:
        native_direct = bind_gate(Admission.NATIVE_DIRECT)
        direct_components, direct_price = bind_core(direct, None, status, stats)
        direct_prepare = bind(lp.direct_prepare, direct, work, mapping, x, masks, state,
                              blocks=Groups, threads=Width, cooperative=True)
        direct_finish = bind(lp.direct_finish, direct, work, mapping, x, masks, unit, status,
                             stats, tol, state, direct_counts, blocks=Groups, threads=Width,
                             cooperative=True, conditional=True)

    def enqueue():
        with gpu.conditional(gpu.ConditionalMode.IF, outer, route):
            after_screen()
        if can_direct:
            with gpu.conditional(gpu.ConditionalMode.WHILE, outer, native_direct) as handle:
                direct_prepare()
                direct_components()
                direct_price()
                direct_finish(handle)

    graph = AdmissionGraph(enqueue, state, stats, direct_counts, buffers)
    return graph, graph.solve
