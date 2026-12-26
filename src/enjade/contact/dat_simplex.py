"""Cooperative dual simplex for the packed spatial DAT inequalities."""

from typing import NamedTuple

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from enjade.common.grid_sync import _grid_sync
from enjade.aot.backend import set_conditional
from enjade.contact.views import block_any, shared_arrays, grid_stride
from enjade.contact.dat_joint import column as endpoint_column
from enjade.common.views import view, local_arrays

N = 768
CompactColumns = 40
Width = 128
Groups = 16
CacheSlots = 5
TERMS = 14
INT_MAX = 0x7FFFFFFF
RowCacheThreads = 64
ResidentColumns = 64


class Input(NamedTuple):
    owner_bases: cute.Tensor
    soft: cute.Tensor
    bound: cute.Tensor
    caps: cute.Tensor
    mixed_count: cute.Tensor
    points: cutlass.Int32
    precise: cute.Tensor
    ids: cute.Tensor


class Compact(NamedTuple):
    warp_offset: cute.Tensor
    kept: cute.Tensor


class Work(NamedTuple):
    # n, steps, stop, status, closure marker (-1 for restricted direct rows)
    header: cute.Tensor
    variable: cute.Tensor
    candidate: cute.Tensor
    best: cute.Tensor
    packets: cute.Tensor


@cute.jit
def _first_lane(bits):
    return cutlass.Int32(31 - cute.arch.clz(bits & (cutlass.Uint32(0) - bits)))


@cute.jit
def choose(a, b, minimize: cutlass.Constexpr):
    """Break ties in the original constraint order."""
    prefer = b[0] < a[0] if minimize else b[0] > a[0]
    value, row, owner = a
    if prefer or (b[0] == a[0] and b[1] < a[1]):
        value, row, owner = b
    return value, row, owner


@cute.jit
def _winning_lanes(tied, bit, key, minimize: cutlass.Constexpr):
    active = (tied & bit) != 0
    if cutlass.const_expr(minimize):
        best = cute.arch.warp_redux_sync(key if active else cutlass.Uint32(0xffffffff), "umin")
    else:
        best = cute.arch.warp_redux_sync(key if active else cutlass.Uint32(0), "umax")
    return cute.arch.vote_ballot_sync(active and key == best)


@cute.jit
def ranked_warp(c, minimize: cutlass.Constexpr):
    """Rank nonnegative FP64 scores by high word, low word and original row ID."""
    value, row, owner = c
    tied = cute.arch.vote_ballot_sync(row != INT_MAX)
    one = cutlass.Uint32(1)
    bit = one << cutlass.Uint32(cute.arch.thread_idx()[0] % 32)
    if tied != 0:
        if (tied & (tied - one)) != 0:
            bits = value.bitcast(cutlass.Uint64)
            high = cutlass.Uint32(bits >> cutlass.Uint64(32)) & cutlass.Uint32(0x7fffffff)
            tied = _winning_lanes(tied, bit, high, minimize)
            if (tied & (tied - one)) != 0:
                low = cutlass.Uint32(bits & cutlass.Uint64(0xffffffff))
                tied = _winning_lanes(tied, bit, low, minimize)
            if (tied & (tied - one)) != 0:
                tied = _winning_lanes(tied, bit, cutlass.Uint32(row), True)
        lane = _first_lane(tied)
        value = cute.arch.shuffle_sync(value, lane)
        row = cute.arch.shuffle_sync(row, lane)
        owner = cute.arch.shuffle_sync(owner, lane)
    else:
        value = cutlass.Float64(1.e300 if minimize else -1.)
        row, owner = cutlass.Int32(INT_MAX), cutlass.Int32(-1)
    return value, row, owner


def _nominees(mem):
    layout = cute.make_layout((Width // 32,))
    return tuple(mem.allocate_tensor(dtype, layout) for dtype in (cutlass.Float64, cutlass.Int32, cutlass.Int32))


def zip_nominees(choices):
    """Read a candidate per warp from the three shared arrays."""
    scores, ids, owners = choices
    return tuple((scores[i], ids[i], owners[i]) for i in range(Width // 32))


@cute.jit
def group_best(c, choices, minimize: cutlass.Constexpr):
    t = cute.arch.thread_idx()[0]
    value, row, owner = ranked_warp(c, minimize)
    scores, ids, owners = choices
    if t % 32 == 0:
        warp = t // 32
        scores[warp], ids[warp], owners[warp] = value, row, owner
    cute.arch.sync_threads()
    candidates = zip_nominees(choices)
    best = candidates[0]
    for h in cutlass.range_constexpr(1, Width // 32):
        best = choose(best, candidates[h], minimize)
    return best


@cute.jit
def select_exchange(d, direction, second, basic, pick, alt, leave, other, nominees):
    """Try the two axis blockers first, then walk the boundary if necessary."""
    t = cute.arch.thread_idx()[0]
    vertex = (cutlass.Float64(-1), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
    x, y, face = leave[0], cutlass.Float64(0), leave[2]
    f0, f1 = leave[2], other[2]
    aa, ab, ba, bb = direction[f0], second[f0], direction[f1], second[f1]
    det = aa * bb - ab * ba
    certified = cutlass.Boolean(False)
    if f0 != f1 and det > 1.e-10 and bb * pick[0] >= ba * alt[0] and aa * alt[0] >= ab * pick[0]:
        cx = (basic[f0] * bb - ab * basic[f1]) / det
        cy = (aa * basic[f1] - ba * basic[f0]) / det
        bad = cx <= 1.e-12 or cy <= 1.e-12
        for a in cutlass.range(t, d, Width):
            bad |= direction[a] * cx + second[a] * cy - basic[a] > 2.e-13
        certified = not block_any(bad)
        if certified:
            if abs(ba) > abs(aa):
                f0, f1 = f1, f0
            vertex = (cx * pick[0] + cy * alt[0], f0 * d + f1, f0)

    hop = cutlass.Int32(0)
    walk = not certified
    while walk and hop <= d:
        dx = -second[face] / direction[face]
        walk = pick[0] * dx + alt[0] > 0.
        if walk:
            hit = (cutlass.Float64(1.e300), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
            for a in cutlass.range(t, d + 1, Width):
                if a != face:
                    u, v, rhs = cutlass.Float64(-1), cutlass.Float64(0), cutlass.Float64(0)
                    if a < d:
                        u, v, rhs = direction[a], second[a], basic[a]
                    den = u * dx + v
                    if den > 1.e-12:
                        rem = rhs - u * x - v * y
                        hit = choose(hit, (max(cutlass.Float64(0), rem) / den, a, a), True)
            hit = group_best(hit, nominees, True)
            cute.arch.sync_threads()
            walk = hit[1] != INT_MAX and hit[2] != d
            if walk:
                x += dx * hit[0]
                y += hit[0]
                first, last = face, hit[2]
                if abs(direction[last]) > abs(direction[first]):
                    first, last = last, first
                if x > 1.e-12 and y > 1.e-12 and abs(direction[first]) > 1.e-10:
                    if abs(second[last] - direction[last] * second[first] / direction[first]) > 1.e-10:
                        vertex = choose(vertex, (x * pick[0] + y * alt[0], first * d + last, first), False)
                face = hit[2]
                walk = direction[face] > 1.e-10
        hop += 1
    gain1, gain2 = leave[0] * pick[0], other[0] * alt[0]
    first, last = cutlass.Int32(-1), cutlass.Int32(-1)
    if vertex[1] != INT_MAX and vertex[0] > max(gain1, gain2) + 1.e-12:
        first, last = vertex[2], vertex[1] % d
    return first, last, gain2 > gain1


@cute.jit
def inverse_rank_two(old, d1, d2, p1, p2):
    return cute.math.fma(-d1, p1, cute.math.fma(-d2, p2, old))


@cute.jit
def _cap(q, j):
    value = cutlass.Float64(1)
    if j >= 9:
        value = cutlass.Float64(q.caps[j - 9])
    return value


@cute.jit
def _cost(q, j):
    """The objective weights follow the point bounds in the packed array."""
    return cutlass.Float64(q.caps[q.points + j])


@cute.jit
def _column(q, row, k):
    return 9 + endpoint_column(q.owner_bases, row, k)


@cute.jit
def raw_index(rank, warps, offset, masks):
    lo, hi = cutlass.Int32(0), warps
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if offset[mid] <= rank:
            lo = mid
        else:
            hi = mid
    bits = cutlass.Uint32(masks[lo])
    for _ in cutlass.range(rank - offset[lo]):
        bits &= bits - cutlass.Uint32(1)
    return 32 * lo + _first_lane(bits)


@cute.jit
def decode_to(q, raw, mapping, columns, values, start, pitch, cache=None):
    """Contract fixed terms into the RHS and scatter only active coefficients."""
    rhs, scale, count = -q.bound[raw], cutlass.Float64(0), cutlass.Int32(0)
    signature = cutlass.Uint32(0)
    for k in cutlass.range_constexpr(TERMS):
        a = q.soft[k * q.mixed_count[0] + raw]
        if a != 0:
            j = _column(q, raw, k)
            if cutlass.const_expr(cache is None):
                rhs = cute.math.fma(a, _cap(q, j), rhs)
            else:
                rhs += a * _cap(q, j)
            col = mapping[j]
            if col >= 0:
                store = True
                if cutlass.const_expr(cache is not None):
                    short_col, short_val, full_col, full_val, store, slot = cache
                    signature |= cutlass.Uint32(1) << (col % 32)
                    if count < 2:
                        short_col[slot, count], short_val[slot, count] = col, a
                    t = cute.arch.thread_idx()[0]
                    if slot == 0 and t < RowCacheThreads:
                        full_col[count, t], full_val[count, t] = cutlass.Uint16(col), a
                if store:
                    columns[start + count * pitch] = cutlass.Uint16(col)
                    values[start + count * pitch] = a
                count += 1
                scale = max(scale, abs(a))
    if scale > 0:
        scale = 1. / scale
    return count, rhs, scale, signature


@cute.jit
def _pack_row(q, mapping, rows, raw, i):
    count, rhs, scale, _ = decode_to(q, raw, mapping, rows.cols, rows.values, i, rows.pitch)
    rows.raw[i], rows.count[i], rows.rhs[i], rows.scale[i] = raw, count, rhs, scale
    return count


@cute.jit
def _read_relaxed(array, j):
    return cute.arch.load(array.iterator + j, cutlass.Int32, sem="relaxed", scope="gpu")


@cute.jit
def merge_labels(parent, a, b):
    """Link larger labels to smaller ones, following any concurrent link."""
    while a != b:
        hi, lo = max(a, b), min(a, b)
        previous = cute.arch.atomic_min(parent.iterator + hi * parent.stride[0], lo)
        a, b = (lo if previous == hi else previous), lo


@cute.jit
def label_root(parent, a, compress: cutlass.Constexpr = False):
    """Compress paths only in the single-writer phase of admission."""
    while parent[a] != a:
        if cutlass.const_expr(compress):
            parent[a] = parent[cutlass.Int32(parent[a])]
        a = cutlass.Int32(parent[a])
    return a


@cute.jit
def group_root(parent, i):
    # Each successful link decreases the parent index.
    root = _read_relaxed(parent, i)
    while root != i:
        i = root
        root = _read_relaxed(parent, i)
    return i


@cute.jit
def join_component(parent, a, b):
    linked = cutlass.Boolean(False)
    while not linked:
        a = group_root(parent, a)
        b = group_root(parent, b)
        linked = a == b
        if not linked:
            hi, lo = max(a, b), min(a, b)
            linked = cute.arch.atomic_cas(parent.iterator + hi, cmp=hi, val=lo) == hi
            # On contention both roots must be retraced. Assigning lo early
            # would drop the edge whenever b is already the smaller root.
            if linked:
                a = lo
    return a


@cute.jit
def number_relaxed_columns(q, w, mapping, x):
    """Assign column IDs in input order using one contiguous segment per warp."""
    t, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    warp, lane = t // 32, t % 32
    segment = block * 4 + warp
    segments = cute.arch.grid_dim()[0] * 4
    counts = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    n = q.points + 9
    words = (n + 31) // 32
    start, end = words * segment // segments, words * (segment + 1) // segments
    total = cutlass.Int32(0)
    for word in cutlass.range(start, end):
        j = word * 32 + lane
        keep = cutlass.Boolean(False)
        if j < n:
            keep = (mapping[j] & 2) != 0
        mask = cute.arch.vote_ballot_sync(keep)
        if j < n:
            value = _cap(q, j)
            x[j], q.precise[j] = cutlass.Float32(value), value
            rank = total + _before_lane(mask, lane)
            mapping[j] = rank if keep else -1
        total += cutlass.Int32(cute.arch.popc(mask))
    if lane == 0:
        counts[warp] = total
    cute.arch.sync_threads()
    if t == 0:
        size = cutlass.Int32(0)
        for i in cutlass.range_constexpr(4):
            count = counts[i]
            counts[i] = size
            size += count
        w.best[block] = cutlass.Float64(size)
    _grid_sync()
    prefix = counts[warp]
    for b in cutlass.range(block):
        prefix += cutlass.Int32(w.best[b])
    for word in cutlass.range(start, end):
        j = 32 * word + lane
        if j < n:
            if mapping[j] >= 0:
                index = mapping[j] + prefix
                mapping[j] = index
                if index < N:
                    w.variable[index] = j
    if block == cute.arch.grid_dim()[0] - 1 and t == 0:
        w.header[0] = prefix + cutlass.Int32(w.best[block])


@cute.jit
def _close_row(q, mapping, row):
    """Upper bound on approach when previously released columns can retreat."""
    pending = cutlass.Uint32(0)
    high = -q.bound[row]
    may_grow = cutlass.Boolean(False)
    if cutlass.const_expr(q.ids is not None):
        packed = cutlass.Uint32(q.ids[row])
        mask = packed & cutlass.Uint32(0x3fff)
        positive = packed >> cutlass.Uint32(16)
        bits = positive
        while bits != 0:
            k = _first_lane(bits)
            j = _column(q, row, k)
            if _cap(q, j) > 0. and _read_relaxed(mapping, j) == 0:
                pending |= cutlass.Uint32(1) << cutlass.Uint32(k)
            bits &= bits - cutlass.Uint32(1)
        if pending == 0:
            mask = cutlass.Uint32(0)
    else:
        mask = cutlass.Uint32(0x3fff)
    while mask != 0:
        k = _first_lane(mask)
        mask &= mask - cutlass.Uint32(1)
        a = q.soft[k * q.mixed_count[0] + row]
        if a != 0:
            j = _column(q, row, k)
            include = cutlass.Boolean(True)
            if a < 0:
                include = _read_relaxed(mapping, j) == 0
                may_grow |= include
            elif cutlass.const_expr(q.ids is None):
                if _cap(q, j) > 0.:
                    pending |= cutlass.Uint32(1) << cutlass.Uint32(k)
            if include:
                product = cute.math.mul(a, _cap(q, j), rounding=cute.math.RoundingMode.UP)
                high = cute.math.add(high, product, rounding=cute.math.RoundingMode.UP)
    changed = cutlass.Boolean(False)
    if high > 0:
        while pending != 0:
            k = _first_lane(pending)
            j = _column(q, row, k)
            if (_read_relaxed(mapping, j) & 2) == 0:
                old = cute.arch.atomic_or(mapping.iterator + j, cutlass.Int32(2))
                changed |= old == 0
            pending &= pending - cutlass.Uint32(1)
    return changed, high > 0 or not may_grow


@cute.jit
def close_impl(q, w, mapping):
    t, b = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    lane = t % 32
    settled = cutlass.Uint32(0)
    again = w.header[2] == 0
    bank = cutlass.Int32(0)
    while again:
        changed = cutlass.Boolean(False)
        strip = cutlass.Int32(0)
        for row in cutlass.range(b * Width + t, q.mixed_count[0], Groups * Width):
            bit = cutlass.Uint32(0)
            if strip < 32:
                bit = cutlass.Uint32(1) << cutlass.Uint32(strip)
            if (settled & bit) == 0:
                added, done = _close_row(q, mapping, row)
                changed |= added
                if done:
                    settled |= bit
            strip += 1
        vote = block_any(changed)
        if t == 0:
            w.candidate[bank + b] = cutlass.Int32(vote)
        _grid_sync()
        voted = cutlass.Boolean(False)
        if lane < Groups:
            voted = w.candidate[bank + lane] != 0
        again = cute.arch.vote_ballot_sync(voted) != 0
        if again and b == 0 and t == 0:
            w.header[4] = 1
        bank = Groups - bank


@cute.jit
def select_impl(q, w, mapping, masks):
    start = cute.arch.block_idx()[0] * Width + cute.arch.thread_idx()[0]
    m = q.mixed_count[0]
    if w.header[2] == 0 and w.header[0] != 0 and w.header[3] == 0:
        for row in cutlass.range(start, ((m + 31) // 32) * 32, cute.arch.grid_dim()[0] * Width):
            keep = cutlass.Boolean(False)
            if row < m:
                maximum, live = -q.bound[row], cutlass.Boolean(False)
                for k in cutlass.range_constexpr(TERMS):
                    v = q.soft[k * m + row]
                    if v != 0:
                        j = _column(q, row, k)
                        full = v * _cap(q, j)
                        if mapping[j] >= 0:
                            maximum += max(cutlass.Float64(0), full)
                            live = cutlass.Boolean(True)
                        else:
                            maximum += full
                keep = live and maximum > 0.
            bits = cute.arch.vote_ballot_sync(keep)
            if row % 32 == 0:
                masks[row // 32] = bits.bitcast(cutlass.Int32)


@cute.jit
def _warp_sum(value, lane):
    for k in cutlass.range_constexpr(5):
        step = 1 << k
        prior = cute.arch.shuffle_sync_up(value, step, mask_and_clamp=0)
        if lane >= step:
            value += prior
    return value


@cute.jit
def scan_masks(q, w, masks, c, independent: cutlass.Constexpr = False):
    """Exclusive block scan of one popcount per warp of original rows."""
    t = cute.arch.thread_idx()[0]
    lane, warp = t % 32, t // 32
    words = (q.mixed_count[0] + 31) // 32
    sums = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    total = cutlass.Int32(0)
    # The subset masks are complete before column numbering starts.
    scan = cutlass.Boolean(True)
    if cutlass.const_expr(not independent):
        scan = w.header[0] != 0 and w.header[3] == 0
    if scan:
        for base in cutlass.range(0, words, Width):
            i = base + t
            count = cutlass.Int32(0)
            if i < words:
                count = cutlass.Int32(cute.arch.popc(cutlass.Uint32(masks[i])))
            inclusive = _warp_sum(count, lane)
            if lane == 31:
                sums[warp] = inclusive
            cute.arch.sync_threads()
            offset = total + inclusive - count
            for h in cutlass.range_constexpr(4):
                if h < warp:
                    offset += sums[h]
                total += sums[h]
            if i < words:
                c.warp_offset[i] = offset
            cute.arch.sync_threads()
    if t == 0:
        c.kept[0] = total


class BasisCache(NamedTuple):
    epoch: cute.Tensor
    dimension: cute.Tensor
    head: cute.Tensor
    index: cute.Tensor
    row: cute.Tensor
    loss: cute.Tensor
    basic: cute.Tensor
    inverse: cute.Tensor
    round: cute.Tensor
    original_rows: cute.Tensor | None
    stats: cute.Tensor
    wide: cute.Tensor
    winv: cute.Tensor
    position: cute.Tensor


# Full batch solves use the partitioned solver, without any warm-start
# tensors. None in place of the entire tuple selects the direct solver.
COLD_BASIS = BasisCache(*([None] * len(BasisCache._fields)))


@cute.jit
def _original_row(cache, row):
    if cutlass.const_expr(cache.original_rows is None):
        return row
    else:
        return cache.original_rows[row]


class SubsetInverse(NamedTuple):
    dimension: cutlass.Int32
    shared_columns: cutlass.Int32
    slot: cute.Tensor
    original: cute.Tensor
    offset: cute.Tensor
    resident: cute.Tensor
    overflow: cute.Tensor
    has_offset: cutlass.Boolean


@cute.jit
def inverse_entry(inv, row, k, write=None):
    """Access a packed basis column in shared or overflow storage."""
    value = cutlass.Float64(0)
    if k < inv.shared_columns:
        index = k * inv.dimension + row
        if cutlass.const_expr(write is None):
            value = inv.resident[index]
        else:
            inv.resident[index] = write
    else:
        start = (k - inv.shared_columns) * inv.dimension
        if inv.has_offset:
            start = inv.offset[k]
        if cutlass.const_expr(write is None):
            value = inv.overflow[start + row]
        else:
            inv.overflow[start + row] = write
    return value


@cute.jit
def subset_read(inv, row, column):
    k = inv.slot[column]
    value = cutlass.Float64(row == column)
    if k >= 0:
        value = inverse_entry(inv, row, k)
    return value


@cute.jit
def _before_lane(mask, lane):
    lower = (cutlass.Uint32(1) << lane) - cutlass.Uint32(1)
    return cutlass.Int32(cute.arch.popc(mask & lower))


@cute.jit
def component_ids(r, n, groups, index, ng):
    t = cute.arch.thread_idx()[0]
    for j in cutlass.range(t, n, Width):
        groups[j] = cutlass.Uint16(r.group[j])
    cute.arch.sync_threads()
    if t < 32:
        total = cutlass.Int32(0)
        for base in cutlass.range(0, n, 32):
            j = base + t
            root = cutlass.Boolean(False)
            if j < n:
                root = cutlass.Int32(groups[j]) == j
            mask = cute.arch.vote_ballot_sync(root)
            if root:
                index[j] = cutlass.Uint16(total + _before_lane(mask, t))
            total += cutlass.Int32(cute.arch.popc(mask))
        if t == 0:
            ng[0] = total
    cute.arch.sync_threads()
    for j in cutlass.range(t, n, Width):
        groups[j] = index[cutlass.Int32(groups[j])]
    cute.arch.sync_threads()


@cute.jit
def component_ranks(r, n, groups, index, widths, ng, warps: cutlass.Constexpr):
    """Compute stable local indices with one counter per component and participating warp."""
    t = cute.arch.thread_idx()[0]
    warp, lane = t // 32, t % 32
    for k in cutlass.range(t, warps * ng, Width):
        widths[k] = cutlass.Uint16(0)
    cute.arch.sync_threads()
    tiles = (n + 31) // 32
    start = min(n, tiles * warp // warps * 32)
    end = min(tiles * 32, tiles * (warp + 1) // warps * 32)
    for base in cutlass.range(start, end, 32):
        j = base + lane
        g = ng
        if j < n:
            g = cutlass.Int32(groups[j])
        peers = cute.arch.match_sync(cutlass.Uint32(0xffffffff), g, kind="any")
        leader, prior = _first_lane(peers), cutlass.Int32(0)
        if g < ng and lane == leader:
            prior = cutlass.Int32(widths[warps * g + warp])
            widths[warps * g + warp] = cutlass.Uint16(prior + cutlass.Int32(cute.arch.popc(peers)))
        prior = cute.arch.shuffle_sync(prior, leader)
        if j < n:
            index[j] = cutlass.Uint16(prior + _before_lane(peers, lane))
        cute.arch.sync_warp()
    cute.arch.sync_threads()
    for g in cutlass.range(t, ng, Width):
        total = cutlass.Int32(0)
        for k in cutlass.range_constexpr(warps):
            pos = warps * g + k
            cnt = cutlass.Int32(widths[pos])
            widths[pos] = cutlass.Uint16(total)
            total += cnt
        r.widths[g] = total
    cute.arch.sync_threads()
    for j in cutlass.range(start + lane, min(n, end), 32):
        g = cutlass.Int32(groups[j])
        r.group[j] = g
        r.index[j] = cutlass.Int32(index[j]) + cutlass.Int32(widths[warps * g + warp])


@cute.jit
def _row_peers(r, i, end, ng):
    # Every lane participates, including the sentinel lanes of a partial tile.
    # A transient active mask can elect multiple writers for the same offset.
    group = ng
    if i < end:
        group = r.group[cutlass.Int32(r.cols[i])]
    return group, cute.arch.match_sync(cutlass.Uint32(0xffffffff), group, kind="any")


@cute.jit
def scatter_component_rows(r, n, m, ng, cache):
    """Preserve original row order across warp segments and number local columns."""
    t = cute.arch.block_idx()[0] * Width + cute.arch.thread_idx()[0]
    stride = Width * Groups
    segments = Groups * (Width // 32)
    segment, lane = t // 32, t % 32
    for j in cutlass.range(t, n, stride):
        r.columns[r.col_begin[r.group[j]] + r.index[j]] = j
    for i in cutlass.range(t, segments * ng, stride):
        r.offsets[i] = 0
    _grid_sync()
    start, end = m * segment // segments, m * (segment + 1) // segments
    for base in cutlass.range(start, end, 32):
        i = base + lane
        g, peers = _row_peers(r, i, end, ng)
        if g < ng and lane == _first_lane(peers):
            r.offsets[g * segments + segment] += cutlass.Int32(cute.arch.popc(peers))
        cute.arch.sync_warp()
    _grid_sync()
    for g in cutlass.range(segment, ng, segments):
        total = cutlass.Int32(0)
        for z in cutlass.range_constexpr(0, segments, 32):
            pos = g * segments + z + lane
            count = r.offsets[pos]
            inclusive = _warp_sum(count, lane)
            r.offsets[pos] = total + inclusive - count
            total += cute.arch.shuffle_sync(inclusive, 31)
        if lane == 0:
            r.counts[g] = total
    _grid_sync()
    if segment == 0:
        total = cutlass.Int32(0)
        for base in cutlass.range(0, ng, 32):
            g, count = base + lane, cutlass.Int32(0)
            if g < ng:
                count = r.counts[g]
            inclusive = _warp_sum(count, lane)
            if g < ng:
                r.row_begin[g] = total + inclusive - count
            total += cute.arch.shuffle_sync(inclusive, 31)
    _grid_sync()
    for first in cutlass.range(start, end, 32):
        i = first + lane
        g, peers = _row_peers(r, i, end, ng)
        leader, base = _first_lane(peers), cutlass.Int32(0)
        if g < ng and lane == leader:
            pos = g * segments + segment
            base = r.row_begin[g] + r.offsets[pos]
            r.offsets[pos] += cutlass.Int32(cute.arch.popc(peers))
        base = cute.arch.shuffle_sync(base, leader)
        if i < end:
            position = base + _before_lane(peers, lane)
            r.order[position] = i
            # Only a working set can be revisited in a later round.
            if cutlass.const_expr(cache is not None and cache.original_rows is not None):
                cache.position[_original_row(cache, r.raw[i])] = position
            for k in cutlass.range(r.count[i]):
                col = k * r.pitch + i
                r.cols[col] = cutlass.Uint16(r.index[cutlass.Int32(r.cols[col])])
        cute.arch.sync_warp()


# All tensors are flat views over the native backing allocation.  The caller
# builds these views with the native byte offsets and supplies inverse_words.
class SpatialGroups(NamedTuple):
    # groups, enabled, failed, steps, inverse_used
    header: cute.Tensor


class SpatialRows(NamedTuple):
    parent: cute.Tensor
    group: cute.Tensor
    index: cute.Tensor
    widths: cute.Tensor
    counts: cute.Tensor
    col_begin: cute.Tensor
    row_begin: cute.Tensor
    inverse_begin: cute.Tensor
    columns: cute.Tensor
    variable: cute.Tensor
    vector_work: cute.Tensor
    inverse: cute.Tensor
    values: cute.Tensor
    rhs: cute.Tensor
    scale: cute.Tensor
    cols: cute.Tensor
    count: cute.Tensor
    raw: cute.Tensor
    order: cute.Tensor
    offsets: cute.Tensor
    pitch: cutlass.Int32
    inverse_words: cutlass.Int64


def _table_words(n, pitch):
    return (pitch * (TERMS * (8 + 2) + 2 * 8 + 3 * 4)
            + n * (Groups * (Width // 32) * 4) + 7) // 8


def _header_words(n, wide):
    return (20 + n * (9 + wide) * 4 + 7) // 8


def workspace_words(columns, rows):
    """Bound both simplex banks plus a full row table for small problems.

    The component solver needs at most sum(d_i**2) <= columns**2
    inverse words. The unpartitioned solver uses two banks, with a
    pricing tail no larger than the row table. Keep the existing spill
    policy when the bound reaches the native arena limit.
    """
    if columns > N:
        return 2 * N * N
    table = _table_words(columns, (rows + 31) & -32)
    return min(2 * N * N, 2 * columns**2 + _header_words(columns, 0) + table)


@cute.jit
def spatial_table_words(n, m):
    pitch = (cutlass.Int64(m) + 31) & cutlass.Int64(-32)
    return _table_words(cutlass.Int64(n), pitch)


@cute.jit
def spatial_header_words(n):
    return _header_words(cutlass.Int64(n), cutlass.Int32(n > N))


@cute.jit
def spatial_rows_fit(n, m):
    wide_words = cutlass.Int64(5) * n if n > N else cutlass.Int64(0)
    return n <= 65535 and spatial_header_words(n) + wide_words + spatial_table_words(n, m) <= 2 * N * N


def _vectors(ptr, length, count):
    """Split contiguous storage into equal vectors during kernel tracing."""
    layout = cute.make_layout((length,))
    return tuple(cute.make_tensor(ptr + i * length, layout) for i in range(count))


@cute.jit
def spatial_rows_view(backing, n, m, spill, external=None):
    """The packed rows occupy the tail of the workspace unless spilled."""
    words = cutlass.Int64(cute.size(backing))
    header_words = spatial_header_words(n)
    wide_words = cutlass.Int64(5) * n if n > N else cutlass.Int64(0)
    pitch = (m + 31) & -32
    groups_ptr = cute.recast_ptr(backing.iterator, dtype=cutlass.Int32)
    groups = SpatialGroups(cute.make_tensor(groups_ptr, cute.make_layout((5,))))
    headers = _vectors(groups_ptr + 5, n, 10)
    vector_ptr = backing.iterator + header_words
    inverse_ptr = vector_ptr + wide_words
    inverse_words = words - header_words - wide_words
    required = spatial_table_words(n, m)
    values_ptr = backing.iterator + (words - required)
    if not spill:
        inverse_words -= required
    if cutlass.const_expr(external is not None):
        values_ptr = external.iterator
    vector_work = cute.make_tensor(vector_ptr, cute.make_layout((wide_words,)))
    inverse = cute.make_tensor(inverse_ptr, cute.make_layout((inverse_words,)))
    values = cute.make_tensor(values_ptr, cute.make_layout((TERMS * pitch,)))
    rhs, scale = _vectors(values_ptr + TERMS * pitch, pitch, 2)
    cols_ptr = cute.recast_ptr(values_ptr + (TERMS + 2) * pitch, dtype=cutlass.Uint16)
    cols = cute.make_tensor(cols_ptr, cute.make_layout((TERMS * pitch,)))
    count_ptr = cute.recast_ptr(cols_ptr + TERMS * pitch, dtype=cutlass.Int32)
    count, raw, order = _vectors(count_ptr, pitch, 3)
    offsets = cute.make_tensor(count_ptr + 3 * pitch, cute.make_layout((Groups * (Width // 32) * n,)))
    rows = SpatialRows(*headers, vector_work, inverse, values, rhs, scale, cols,
                       count, raw, order, offsets, pitch, inverse_words)
    return groups, rows


@cute.jit
def _number_groups(r, n, s, groups, index, widths):
    """Preserve column order. With at most 65535 columns, sum(width²) fits uint32."""
    tid = cute.arch.thread_idx()[0]
    component_ids(r, n, groups, index, s.header)
    ng = s.header[0]
    if ng * (Width // 32) <= cute.size(widths, mode=[0]):
        component_ranks(r, n, groups, index, widths, ng, Width // 32)
    else:
        component_ranks(r, n, groups, index, widths, ng, 1)
    lane = tid % 32
    if tid < 32:
        cols, inv = cutlass.Uint32(0), cutlass.Uint32(0)
        for base in cutlass.range(0, ng, 32):
            g = base + lane
            width = cutlass.Uint32(r.widths[g]) if g < ng else cutlass.Uint32(0)
            cs = _warp_sum(width, lane)
            invsum = _warp_sum(width * width, lane)
            if g < ng:
                r.col_begin[g] = cutlass.Int32(cols + cs - width)
                r.inverse_begin[g] = cutlass.Int32(min(inv + invsum - width * width, cutlass.Uint32(2 * N * N)))
            cols += cute.arch.shuffle_sync(cs, 31)
            inv += cute.arch.shuffle_sync(invsum, 31)
        if tid == 0:
            if ng > 1 or n > N:
                s.header[1] = 1 if cutlass.Int64(inv) <= r.inverse_words else (2 if n > N else 0)
    cute.arch.sync_threads()
    if s.header[1] == 2:
        for g in cutlass.range(tid, ng, Width):
            r.inverse_begin[g] = 0


@cute.jit
def partition_spatial(q, w, mapping, c, masks, s, r, external, cache, pricing,
                      Shared: cutlass.Constexpr):
    t, stride = grid_stride()
    n, m = w.header[0], c.kept[0]
    if t == 0:
        s.header[1] = 0
        s.header[2] = 0
        s.header[3] = 0
        s.header[4] = 0
    valid = n >= 2 and w.header[3] == 0 and m != 0 and (external or spatial_rows_fit(n, m))
    if valid:
        for j in cutlass.range(t, n, stride):
            r.parent[j] = j
        if n > N:
            for j in cutlass.range(t, q.points + 9, stride):
                if mapping[j] >= 0:
                    r.variable[mapping[j]] = j
        _grid_sync()
        for i in cutlass.range(t, m, stride):
            raw = raw_index(i, (q.mixed_count[0] + 31) // 32, c.warp_offset, masks)
            count = _pack_row(q, mapping, r, raw, i)
            # This thread owns the entire row until the union phase ends.
            a = cutlass.Int32(r.cols[i])
            for k in cutlass.range(1, count):
                a = join_component(r.parent, a, cutlass.Int32(r.cols[k * r.pitch + i]))
        _grid_sync()
        for j in cutlass.range(t, n, stride):
            r.group[j] = group_root(r.parent, j)
        _grid_sync()
        scratch = None
        if cutlass.const_expr(Shared):
            scratch = shared_arrays(SmemAllocator(), 3, cutlass.Uint16, cute.make_layout((4096,)))
        if cute.arch.block_idx()[0] == 0:
            if cutlass.const_expr(Shared):
                if n <= 4096:
                    _number_groups(r, n, s, *scratch)
            if not Shared or n > 4096:
                # Row scatter reinitializes offsets after the grid barrier.
                ptr = cute.recast_ptr(r.offsets.iterator, dtype=cutlass.Uint16)
                _number_groups(r, n, s, *_vectors(ptr, n, 3))
        _grid_sync()
        if s.header[1] != 0:
            scatter_component_rows(r, n, m, s.header[0], cache)
            cold = True
            if cutlass.const_expr(cache is not None and cache.original_rows is not None):
                cold = cache.round[0] <= 1
            prepare_prices(pricing, r, s.header[0], cold)

@cute.jit
def spatial_local_column(columns, size, compact):
    lo = 0
    hi = size
    while lo < hi:
        mid = (lo + hi) // 2
        if columns[mid] < compact:
            lo = mid + 1
        else:
            hi = mid
    return lo


class PricingWorkspace(NamedTuple):
    loss: cute.Tensor
    value: cute.Tensor
    row: cute.Tensor
    request: cute.Tensor
    completed: cute.Tensor


@cute.jit
def pricing_blocks(count, width, groups, group):
    blocks = cutlass.Int32(1)
    if width <= ResidentColumns and groups < Groups:
        available = (Groups - 1 - group) // groups + 1
        blocks = min(available, 1 + max(0, count - 1) // 2048)
    return blocks


@cute.jit
def _price_bounds(best, loss, cap, row, n, owner):
    if -loss > 1.e-10:
        best = choose(best, (-loss, row, owner), False)
    if loss - cap > 1.e-10:
        best = choose(best, (loss - cap, row + n, owner), False)
    return best


@cute.jit
def _load_price_row(rows, row, columns, values):
    count = rows.count[row]
    for h in cutlass.range_constexpr(cute.size(columns)):
        if h < count:
            k = h * rows.pitch + row
            columns[h], values[h] = cutlass.Int32(rows.cols[k]), rows.values[k]
    return count, rows.rhs[row], rows.scale[row]


@cute.jit
def scan_price_rows(rows, group, loss, rank, blocks):
    """The first scan at the upper corner has no basis losses."""
    t = cute.arch.thread_idx()[0]
    best = (cutlass.Float64(1.e-10), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
    for i in cutlass.range(rank * Width + t, rows.counts[group], blocks * Width):
        row = rows.order[rows.row_begin[group] + i]
        v = rows.rhs[row]
        if cutlass.const_expr(loss is not None):
            for k in cutlass.range(rows.count[row]):
                j = k * rows.pitch + row
                v -= rows.values[j] * loss[cutlass.Int32(rows.cols[j])]
        v *= rows.scale[row]
        if v > 1.e-10:
            best = choose(best, (v, rows.raw[row], row), False)
    return best


@cute.jit
def prepare_prices(work, rows, groups, cold):
    b, t = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    if groups < Groups:
        if t == 0:
            work.request[b] = 0
            work.completed[b] = 0
        if cold:
            _grid_sync()
            g, rank = b % groups, b // groups
            blocks = pricing_blocks(rows.counts[g], rows.widths[g], groups, g)
            if blocks > 1 and rank < blocks:
                best = scan_price_rows(rows, g, None, rank, blocks)
                work.value[b * Width + t] = best[0]
                work.row[b * Width + t] = best[2]


@cute.jit
def merge_price(work, rows, best, g, groups, blocks, first):
    t = cute.arch.thread_idx()[0]
    for rank in cutlass.range(first, blocks):
        pos = (g + rank * groups) * Width + t
        row = work.row[pos]
        if row >= 0:
            best = choose(best, (work.value[pos], rows.raw[row], row), False)
    cute.arch.sync_threads()
    return best


@cute.jit
def _price_flag(flags, index):
    return cute.arch.load(flags.iterator + index, cutlass.Int32, sem="acquire", scope="gpu")


@cute.jit
def _signal_price(flags, index, epoch):
    cute.arch.store(flags.iterator + index, cutlass.Int32(epoch), sem="release", scope="gpu")


@cute.jit
def serve_price_rows(work, rows, g, rank, blocks):
    """Helper CTAs consume a new loss vector once per epoch. A negative epoch exits."""
    mem = SmemAllocator()
    command = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    loss = mem.allocate_tensor(cutlass.Float64, cute.make_layout((ResidentColumns,)))
    epoch = cutlass.Int32(0)
    b, t = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    while epoch >= 0:
        if t == 0:
            value = _price_flag(work.request, g)
            while value == epoch:
                value = _price_flag(work.request, g)
            command[0] = value
        cute.arch.sync_threads()
        epoch = command[0]
        if epoch >= 0:
            if t < rows.widths[g]:
                loss[t] = work.loss[g * ResidentColumns + t]
            cute.arch.sync_threads()
            best = scan_price_rows(rows, g, loss, rank, blocks)
            work.value[b * Width + t] = best[0]
            work.row[b * Width + t] = best[2]
            cute.arch.sync_threads()
            if t == 0:
                _signal_price(work.completed, b, epoch)
            cute.arch.sync_threads()


@cute.jit
def cooperative_price(work, rows, g, groups, loss, blocks, epoch):
    t = cute.arch.thread_idx()[0]
    if t < rows.widths[g]:
        work.loss[g * ResidentColumns + t] = loss[t]
    cute.arch.sync_threads()
    if t == 0:
        _signal_price(work.request, g, epoch)
    best = scan_price_rows(rows, g, loss, 0, blocks)
    if t == 0:
        for rank in cutlass.range(1, blocks):
            index = g + rank * groups
            observed = _price_flag(work.completed, index)
            while observed != epoch:
                observed = _price_flag(work.completed, index)
    cute.arch.sync_threads()
    return merge_price(work, rows, best, g, groups, blocks, 1)


@cute.jit
def _row_at_caps(q, row, mapping):
    """Evaluate the upper-bound candidate and the active row norm."""
    rhs, norm = -q.bound[row], cutlass.Float64(0)
    for k in cutlass.range_constexpr(TERMS):
        a = q.soft[k * q.mixed_count[0] + row]
        if a != 0.:
            j = _column(q, row, k)
            rhs += a * _cap(q, j)
            if mapping[j] >= 0:
                norm = max(norm, abs(a))
    return rhs, norm


@cute.jit
def price_overflow(q, raw, mapping, loss):
    rhs, norm = _row_at_caps(q, raw, mapping)
    for k in cutlass.range_constexpr(TERMS):
        a = q.soft[k * q.mixed_count[0] + raw]
        if a != 0.:
            col = mapping[_column(q, raw, k)]
            if col >= 0:
                rhs -= a * loss[col]
    return rhs / norm if norm > 0. else cutlass.Float64(0)


@cute.jit
def spatial_first_pivot(q, w, mapping, x, masks):

    row = cute.arch.block_idx()[0] * Width + cute.arch.thread_idx()[0]
    lane = cute.arch.thread_idx()[0] % 32
    accepted = cutlass.Boolean(False)
    if q.mixed_count[0] <= Groups * Width and w.header[0] > 0 and w.header[3] == 0:
        live = cutlass.Boolean(False)
        if row < q.mixed_count[0]:
            live = (cutlass.Uint32(masks[row // 32]) & (cutlass.Uint32(1) << lane)) != 0
        rhs = cutlass.Float64(0)
        scale = cutlass.Float64(0)
        if live:
            rhs, scale = _row_at_caps(q, row, mapping)
        scale = 1. / scale if scale > 0 else cutlass.Float64(0)
        violation = rhs * scale
        best = (violation, row, row) if violation > 1.e-10 else (cutlass.Float64(-1), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
        mem = SmemAllocator()
        scratch = _nominees(mem)
        best = group_best(best, scratch, False)
        cute.arch.sync_threads()
        if cute.arch.thread_idx()[0] == 0:
            w.best[cute.arch.block_idx()[0]] = best[0]
            w.candidate[cute.arch.block_idx()[0]] = best[1]
        _grid_sync()
        if row == 0:
            first = (cutlass.Float64(-1), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
            for b in cutlass.range(0, Groups):
                first = choose(first, (w.best[b], w.candidate[b], cutlass.Int32(0)), False)
            column = cutlass.Int32(-1)
            loss = cutlass.Float64(0)
            if first[1] != INT_MAX:
                _, mag = _row_at_caps(q, first[1], mapping)
                inv = 1. / mag
                leave = (cutlass.Float64(1e300), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
                for k in cutlass.range(0, TERMS):
                    at = k * q.mixed_count[0] + first[1]
                    j = _column(q, first[1], k)
                    v = q.soft[at] * inv
                    if v > 1.e-10:
                        if mapping[j] >= 0:
                            leave = choose(leave, (_cost(q, j) / v, j, k), True)
                column = leave[1]
                if column != INT_MAX:
                    pivot = 1. / (q.soft[leave[2] * q.mixed_count[0] + first[1]] * inv)
                    loss = first[0] * pivot
                    if not cute.math.isfinite(loss) or loss < 0. or loss > _cap(q, column):
                        column = cutlass.Int32(INT_MAX)
            w.candidate[Groups] = column
            w.best[Groups] = loss
        _grid_sync()
        column = w.candidate[Groups]
        loss = w.best[Groups]
        if column != INT_MAX:
            if column >= 0 and live:
                a = cutlass.Float64(0)
                for k in cutlass.range(0, TERMS):
                    at = k * q.mixed_count[0] + row
                    if _column(q, row, k) == column:
                        a += q.soft[at]
                violation = (rhs - a * loss) * scale
            failed = block_any(not cute.math.isfinite(violation) or violation > 1.e-10)
            if cute.arch.thread_idx()[0] == 0:
                w.candidate[cute.arch.block_idx()[0]] = cutlass.Int32(failed)
            _grid_sync()
            accepted = cute.arch.vote_ballot_sync(lane < Groups and w.candidate[lane] != 0) == 0
            if accepted and row == 0:
                if column >= 0:
                    value = _cap(q, column) - loss
                    x[column] = cutlass.Float32(value)
                    q.precise[column] = value
                w.header[1] = cutlass.Int32(column >= 0)
                w.header[2] = 1
    return accepted


@cute.jit
def finish_status(w, c, backing):
    s = SpatialGroups(cute.make_tensor(cute.recast_ptr(backing.iterator, dtype=cutlass.Int32), cute.make_layout((5,))))
    if w.header[2] == 0:
        if s.header[1]:
            if not s.header[2]:
                w.header[1] = s.header[3]
                w.header[2] = 1
            elif w.header[0] > N:
                w.header[3] = s.header[2]
        elif w.header[0] > N:
            if not c.kept[0]:
                w.header[2] = 1
            else:
                w.header[3] = 1


@cute.kernel
def finish_components(w, c, backing):
    finish_status(w, c, backing)


@cute.kernel
def certify(q, w, x, status, tolerance):

    if w.header[2] != 2 and status[2] == 0 and w.header[3] == 0:
        start, stride = grid_stride()
        for i in cutlass.range(start, max(q.mixed_count[0], q.points + 9), stride):
            if i < q.mixed_count[0]:
                d = -q.bound[i]
                valid = cutlass.Boolean(True)
                for k in cutlass.range_constexpr(TERMS):
                    a = q.soft[k * q.mixed_count[0] + i]
                    if a != 0:
                        j = _column(q, i, k)
                        if j < q.points + 9:
                            d += a * cutlass.Float64(x[j])
                        else:
                            valid = cutlass.Boolean(False)
                if valid and (not cute.math.isfinite(d) or d > tolerance):
                    cute.arch.atomic_cas(w.header.iterator + 3, cmp=cutlass.Int32(0), val=cutlass.Int32(4))
            if i < q.points + 9:
                if not (x[i] >= 0 and x[i] <= _cap(q, i)):
                    cute.arch.atomic_cas(w.header.iterator + 3, cmp=cutlass.Int32(0), val=cutlass.Int32(5))


@cute.jit
def publish_result(q, w, x, soft, status, stats):
    i, stride = grid_stride()
    if not i and not status[2]:
        cute.arch.atomic_max(stats.iterator + 1, w.header[0])
        cute.arch.atomic_max(stats.iterator + 2, w.header[1])
        cute.arch.atomic_add(stats.iterator + 3, cutlass.Int32(1))
        if w.header[3]:
            stats[0] = w.header[3]
            stats[4] = w.header[0]
            stats[5] = w.header[1]
            cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(32))
    if w.header[3] == 0 and status[2] == 0:
        for j in cutlass.range(i, q.points, stride):
            soft[j] = x[j + 9]


@cute.kernel
def publish(q, w, x, soft, status, stats):
    publish_result(q, w, x, soft, status, stats)


@cute.jit
def pack_subset(q, w, mapping, c, masks, s, rows, table_fits):
    """Pack selected rows in native order; caller supplies allocated row tensors.

    s indexes groups, enabled, failed, steps, inverse_used. table_fits is
    computed from the same backing allocation and includes n*n inverse slots.
    """
    n = w.header[0]
    m = c.kept[0]
    tid, stride = grid_stride()
    ok = n == 0 or (n <= Width and table_fits)
    if n > 0 and ok:
        if tid == 0:
            s[0] = 1
            s[1] = 1
            s[2] = 0
            s[3] = 0
            rows.col_begin[0] = 0
            rows.row_begin[0] = 0
            rows.inverse_begin[0] = 0
            rows.widths[0] = n
            rows.counts[0] = m
        for j in cutlass.range(tid, n, stride):
            rows.columns[j] = j
        for raw in cutlass.range(tid, q.mixed_count[0], stride):
            bits = cutlass.Uint32(masks[raw // 32])
            bit = cutlass.Uint32(1) << (raw % 32)
            if (bits & bit) != 0:
                i = c.warp_offset[raw // 32] + cute.arch.popc(bits & (bit - 1))
                _pack_row(q, mapping, rows, raw, i)
                rows.order[i] = i
    return ok


# The maximum of a row subset bounds the full LP from above. Check all original
# rows on the published FP32 candidate and add missed rows for one more solve.
@cute.jit
def spatial_subset(q, w, mapping, x, c, masks, backing, tolerance, cache, pricing):
    t, stride = grid_stride()
    lane = t % 32
    row_count = q.mixed_count[0]
    if row_count <= 2 * Groups * Width:
        active = cutlass.Boolean(True)
        for pass_index in cutlass.range(2):
            if active:
                for raw in cutlass.range(t, ((row_count + 31) // 32) * 32, stride):
                    keep = False
                    if raw < row_count:
                        if pass_index == 0:
                            v, scale = -q.bound[raw], cutlass.Float64(0)
                            for h in cutlass.range_constexpr(TERMS):
                                a = q.soft[h * row_count + raw]
                                v += a
                                scale = max(scale, abs(a))
                            keep = v > 1.e-10 * scale
                        else:
                            keep = (cutlass.Uint32(masks[raw // 32]) & (cutlass.Uint32(1) << lane)) != 0
                        if keep:
                            for h in cutlass.range_constexpr(TERMS):
                                if q.soft[h * row_count + raw] > 0.:
                                    j = _column(q, raw, h)
                                    cute.arch.atomic_or(mapping.iterator + j, cutlass.Int32(2))
                    bits = cute.arch.vote_ballot_sync(keep)
                    if pass_index == 0 and lane == 0:
                        masks[raw // 32] = bits.bitcast(cutlass.Int32)
                _grid_sync()
                number_relaxed_columns(q, w, mapping, x)
                if cute.arch.block_idx()[0] == 0:
                    scan_masks(q, w, masks, c, True)
                _grid_sync()
                n, m = w.header[0], c.kept[0]
                groups, rows = spatial_rows_view(backing, n, m, cutlass.Boolean(False))
                s = groups.header
                table_fits = spatial_rows_fit(n, m) and cutlass.Int64(n) * n <= rows.inverse_words
                ok = pack_subset(q, w, mapping, c, masks, s, rows, table_fits)
                if ok:
                    _grid_sync()
                    if w.header[0] != 0:
                        component_simplex(q, w, mapping, x, c, groups, rows, cache, pricing, True, cutlass.Int64(0), cutlass.Boolean(False))
                    _grid_sync()
                    ok = w.header[0] == 0 or (s[2] == 0 and s[3] < 1024)
                if ok:
                    failed = False
                    for raw in cutlass.range(t, ((row_count + 31) // 32) * 32, stride):
                        violated = False
                        if raw < row_count:
                            omitted = (cutlass.Uint32(masks[raw // 32]) & (cutlass.Uint32(1) << lane)) == 0
                            published, upper = -q.bound[raw], -q.bound[raw]
                            change, scale = cutlass.Float64(0), cutlass.Float64(0)
                            for h in cutlass.range_constexpr(TERMS):
                                j = _column(q, raw, h)
                                a = q.soft[h * row_count + raw]
                                if a != 0.:
                                    published += a * x[j]
                                    if omitted:
                                        upper += a
                                        scale = max(scale, abs(a))
                                        if mapping[j] >= 0:
                                            change += a * rows.inverse[mapping[j]]
                            violated = not cute.math.isfinite(published) or published > tolerance or (omitted and upper - change > 1.e-10 * scale)
                        missing = cute.arch.vote_ballot_sync(violated)
                        if missing != 0:
                            failed = True
                            if lane == 0:
                                masks[raw // 32] |= missing.bitcast(cutlass.Int32)
                    bad = block_any(failed)
                    if cute.arch.thread_idx()[0] == 0:
                        w.candidate[cute.arch.block_idx()[0]] = cutlass.Int32(bad)
                    _grid_sync()
                    any_bad = cute.arch.vote_ballot_sync(lane < cute.arch.grid_dim()[0] and w.candidate[lane] != 0) != 0
                    if not any_bad:
                        if t == 0:
                            w.header[1] = s[3] if w.header[0] != 0 else 0
                            w.header[2] = 2
                        active = cutlass.Boolean(False)
                    elif pass_index == 0:
                        for j in cutlass.range(t, q.points + 9, stride):
                            mapping[j] = 0
                        _grid_sync()
                else:
                    active = cutlass.Boolean(False)
        if active or w.header[2] != 2:
            for j in cutlass.range(t, q.points + 9, stride):
                mapping[j] = 0


@cute.jit
def _window(data, start, length):
    return cute.make_tensor(data.iterator + start, cute.make_layout((length,)))


@cute.jit
def _as_ints(data, start, length):
    ptr = cute.recast_ptr(data.iterator + start, dtype=cutlass.Int32)
    return cute.make_tensor(ptr, cute.make_layout((length,)))


@cute.jit
def _basis_mask(q, mapping, row):
    mask = cutlass.Int32(0)
    for h in cutlass.range_constexpr(TERMS):
        if q.soft[h * q.mixed_count[0] + row] != 0:
            if mapping[_column(q, row, h)] >= 0:
                mask |= 1 << h
    return mask


@cute.jit
def clear_structural_zeros(q, rows, mapping, columns, basis, n, d, entering, direction, scratch):
    """Eliminate only entries forced to zero by singleton homogeneous equations."""
    t = cute.arch.thread_idx()[0]
    degree = cute.recast_ptr(scratch.iterator, dtype=cutlass.Int32)
    owner = degree + d
    found = cutlass.Boolean(True)
    while found:
        for j in cutlass.range(t, d, Width):
            cute.arch.store(degree + j, cutlass.Int32(0))
        cute.arch.sync_threads()
        if entering < 0:
            if t == 0:
                cute.arch.atomic_add(degree + (-1 - entering), cutlass.Int32(2))
        elif t < rows.count[entering]:
            j = cutlass.Int32(rows.cols[t * rows.pitch + entering])
            cute.arch.atomic_add(degree + j, cutlass.Int32(2))
        for a in cutlass.range(t, d, Width):
            raw = basis[a]
            if raw >= q.mixed_count[0]:
                j = spatial_local_column(columns, d, (raw - q.mixed_count[0]) % n)
                cute.arch.atomic_add(degree + j, cutlass.Int32(1))
                cute.arch.atomic_exch(owner + j, a)
            elif raw >= 0:
                mask = cutlass.Uint32(_basis_mask(q, mapping, raw))
                while mask != 0:
                    h = _first_lane(mask)
                    j = spatial_local_column(columns, d, mapping[_column(q, raw, h)])
                    cute.arch.atomic_add(degree + j, cutlass.Int32(1))
                    cute.arch.atomic_exch(owner + j, a)
                    mask &= mask - cutlass.Uint32(1)
        cute.arch.sync_threads()
        found = cutlass.Boolean(False)
        for j in cutlass.range(t, d, Width):
            if cute.arch.load(degree + j, cutlass.Int32) == 1:
                a = cute.arch.load(owner + j, cutlass.Int32)
                cute.arch.atomic_or(basis.iterator + a, cutlass.Int32(-2147483648))
                found = cutlass.Boolean(True)
        found = block_any(found)
    for a in cutlass.range(t, d, Width):
        if basis[a] < 0:
            basis[a] &= INT_MAX
            direction[a] = cutlass.Float64(0)


@cute.jit
def _component_table(q, w, c, backing, coefficient_words):
    """Spill the packed table only into the unused tail of the coefficient buffer."""
    n, m = w.header[0], c.kept[0]
    required = spatial_table_words(n, m)
    live = cutlass.Int64(TERMS) * q.mixed_count[0]
    wide = cutlass.Int64(5) * n if n > N else cutlass.Int64(0)
    spill = (not spatial_rows_fit(n, m) and n <= 65535
             and spatial_header_words(n) + wide <= 2 * N * N
             and coefficient_words >= live + required)
    ptr = backing.iterator + (cutlass.Int64(cute.size(backing)) - required)
    if spill:
        ptr = q.soft.iterator + (coefficient_words - required)
    external = cute.make_tensor(ptr, cute.make_layout((required,)))
    groups, rows = spatial_rows_view(backing, n, m, spill, external)
    return groups, rows, spill


@cute.jit
def _partition(q, w, mapping, x, c, masks, backing, coefficient_words, cache, pricing):
    if cute.arch.block_idx()[0] == 0:
        scan_masks(q, w, masks, c)
    _grid_sync()
    single = cutlass.Boolean(False)
    if cutlass.const_expr(cache is None):
        # One warp of columns and at most one row per thread. The entire
        # restricted LP fits the local basis. Avoid union/find and scatter.
        single = w.header[4] < 0 and w.header[0] > 0 and w.header[0] <= 32 and c.kept[0] <= Width
    solved = cutlass.Boolean(False)
    # For direct solves, skip the speculative one-pivot pass once the
    # free set exceeds one row's support. The component solve is exact.
    if not single and (cache is not None or w.header[0] <= TERMS):
        solved = spatial_first_pivot(q, w, mapping, x, masks)
    if not solved:
        groups, rows, spill = _component_table(q, w, c, backing, coefficient_words)
        if single:
            pack_subset(q, w, mapping, c, masks, groups.header, rows, cutlass.Boolean(True))
        else:
            partition_spatial(q, w, mapping, c, masks, groups, rows, spill, cache, pricing, cache is not None)
        if cutlass.const_expr(cache is None):
            _grid_sync()
            if groups.header[1] != 0:
                component_simplex(q, w, mapping, x, c, groups, rows, None, pricing,
                                  False, coefficient_words, spill)
            _grid_sync()
            if cute.arch.block_idx()[0] == 0 and cute.arch.thread_idx()[0] == 0:
                finish_status(w, c, backing)


@cute.kernel
def full_prepare(q: Input, w: Work, mapping: cute.Tensor, x: cute.Tensor, c: Compact,
                 masks: cute.Tensor, backing: cute.Tensor, coefficient_words: cutlass.Int64,
                 cache: BasisCache, pricing: PricingWorkspace):
    close_impl(q, w, mapping)
    _grid_sync()
    if w.header[2] == 0:
        number_relaxed_columns(q, w, mapping, x)
        _grid_sync()
        select_impl(q, w, mapping, masks)
        # The direct route partitions in the solve grid to keep its shared memory separate.
        if cutlass.const_expr(cache is not None):
            _grid_sync()
            _partition(q, w, mapping, x, c, masks, backing, coefficient_words, cache, pricing)


# The direct branch reuses the admission scratch and the original row masks.
# state = route, pass, missed rows, initial selected rows, initial free columns.
# A retry preserves original row IDs. It never publishes a partial solution.
DIRECT_FIRST = 0
DIRECT_SUBSET = 1
DIRECT_EXPAND = 2
DIRECT_FALLBACK = 3
DIRECT_FULL = 4


@cute.jit
def _mark_direct(q, mapping, masks, state, initial):
    """Seed the movable columns and mark violated rows in original order."""
    t, stride = grid_stride()
    m = q.mixed_count[0]
    lane = t % 32
    for i in cutlass.range(t, ((m + 31) // 32) * 32, stride):
        keep = cutlass.Boolean(False)
        if i < m:
            if not initial:
                keep = (masks[i // 32] & (cutlass.Uint32(1) << lane)) != 0
            if not keep:
                touched = cutlass.Boolean(False)
                excess, scale = -q.bound[i], cutlass.Float64(0)
                for k in cutlass.range_constexpr(TERMS):
                    a = q.soft[k * m + i]
                    if a != 0.:
                        j = _column(q, i, k)
                        # Bound the rise in this row if new columns retreat.
                        omit = cutlass.Boolean(False)
                        if not initial and a < 0.:
                            omit = (_read_relaxed(mapping, j) & 1) != 0
                            touched = touched or omit
                        if not omit:
                            excess = cute.math.fma(a, _cap(q, j), excess)
                        scale = max(scale, abs(a))
                keep = (initial or touched) and excess > 1.e-10 * scale
            if keep:
                for k in cutlass.range_constexpr(TERMS):
                    if q.soft[k * m + i] > 0.:
                        j = _column(q, i, k)
                        if _cap(q, j) > 0.:
                            old = cute.arch.atomic_or(mapping.iterator + j, cutlass.Int32(2))
                            if initial and old == 0:
                                cute.arch.atomic_add(state.iterator + 4, cutlass.Int32(1))
        bits = cute.arch.vote_ballot_sync(keep)
        if lane == 0:
            masks[i // 32] = bits
            if initial and bits != 0:
                cute.arch.atomic_add(state.iterator + 3, cutlass.Int32(cute.arch.popc(bits)))


@cute.kernel
def direct_prepare(q: Input, w: Work, mapping: cute.Tensor, x: cute.Tensor,
                   masks: cute.Tensor, state: cute.Tensor):
    t, stride = grid_stride()
    mode = state[1]
    if t < 5:
        w.header[t] = 0
    for j in cutlass.range(t, q.points + 9, stride):
        flag = cutlass.Int32(0)
        if mode == DIRECT_EXPAND:
            # Bit zero is immutable during expansion. Bit one is ORed
            # by any row that needs the column in the reduced LP.
            flag = cutlass.Int32(mapping[j] == INT_MAX)
        mapping[j] = flag
    _grid_sync()
    if mode != DIRECT_FALLBACK:
        _mark_direct(q, mapping, masks, state, mode == DIRECT_FIRST)
        _grid_sync()
        if mode == DIRECT_FIRST:
            # Amortize certification and retry with at least a fourfold
            # row reduction. Prefer the full resident basis unless a tiny
            # LP can fit the warp shortcut or the basis would overflow.
            cols, kept = state[4], state[3]
            small = cols <= 32 and q.mixed_count[0] <= 1024
            restrict = kept * 4 < q.mixed_count[0] and (small or cols > ResidentColumns)
            mode = cutlass.Int32(DIRECT_SUBSET if restrict else DIRECT_FULL)
            if t == 0:
                state[1] = mode
    complete = mode == DIRECT_FULL or mode == DIRECT_FALLBACK
    if complete:
        close_impl(q, w, mapping)
        _grid_sync()
    elif t == 0:
        w.header[4] = -1
    number_relaxed_columns(q, w, mapping, x)
    if complete:
        _grid_sync()
        select_impl(q, w, mapping, masks)


@cute.kernel
def direct_finish(q: Input, w: Work, mapping: cute.Tensor, x: cute.Tensor, masks: cute.Tensor,
                  soft: cute.Tensor, status: cute.Tensor, stats: cute.Tensor,
                  tolerance: cutlass.Float64, state: cute.Tensor, counts: cute.Tensor,
                  handle: cutlass.Uint64):
    """Check all original rows before publishing. Only unfinished attempts repeat."""
    t, stride = grid_stride()
    mode = state[1]
    trial = mode == DIRECT_SUBSET or mode == DIRECT_EXPAND
    lane = t % 32
    m = q.mixed_count[0]
    for i in cutlass.range(t, ((m + 31) // 32) * 32, stride):
        missing = cutlass.Boolean(False)
        if i < m:
            absent = trial and (masks[i // 32] & (cutlass.Uint32(1) << lane)) == 0
            d, exact = -q.bound[i], -q.bound[i]
            scale = cutlass.Float64(0)
            for k in cutlass.range_constexpr(TERMS):
                a = q.soft[k * m + i]
                if a != 0.:
                    j = _column(q, i, k)
                    if j < q.points + 9:
                        d += a * cutlass.Float64(x[j])
                        if absent:
                            exact += a * q.precise[j]
                            scale = max(scale, abs(a))
                    else:
                        cute.arch.atomic_cas(w.header.iterator + 3, cmp=cutlass.Int32(0), val=cutlass.Int32(4))
            invalid = not cute.math.isfinite(d) or d > tolerance
            missing = absent and (invalid or not cute.math.isfinite(exact) or exact > 1.e-10 * scale)
            if missing and mode == DIRECT_SUBSET:
                # Only positive terms can retreat to repair a missing row.
                # The solve no longer reads mapping. Mark their columns for
                # a one-hop expansion on the next pass.
                for h in cutlass.range_constexpr(TERMS):
                    if q.soft[h * m + i] > 0.:
                        cute.arch.atomic_exch(mapping.iterator + _column(q, i, h), cutlass.Int32(INT_MAX))
            if invalid and not absent:
                cute.arch.atomic_cas(w.header.iterator + 3, cmp=cutlass.Int32(0), val=cutlass.Int32(4))
        bits = cute.arch.vote_ballot_sync(missing)
        if lane == 0 and bits != 0:
            masks[i // 32] |= bits
            cute.arch.atomic_add(state.iterator + 2, cutlass.Int32(cute.arch.popc(bits)))
    for j in cutlass.range(t, q.points + 9, stride):
        if not (x[j] >= 0. and x[j] <= _cap(q, j)):
            cute.arch.atomic_cas(w.header.iterator + 3, cmp=cutlass.Int32(0), val=cutlass.Int32(5))
    _grid_sync()
    missed = state[2]
    bad = w.header[3] != 0
    again = trial and (bad or missed != 0) and status[2] == 0
    _grid_sync()
    if t == 0:
        counts[mode] += 1
        if again:
            # Never re-solve an unchanged or failed subset. After one
            # expansion the only remaining route is the original full LP.
            expand = mode == DIRECT_SUBSET and not bad and (missed + state[3]) * 2 < m
            state[1] = DIRECT_EXPAND if expand else DIRECT_FALLBACK
            state[2] = 0
        set_conditional(handle, cutlass.Uint32(again))
    if not again:
        publish_result(q, w, x, soft, status, stats)


@cute.kernel
def subset_front(q: Input, w: Work, mapping: cute.Tensor, x: cute.Tensor, c: Compact,
                 masks: cute.Tensor, backing: cute.Tensor,
                 soft: cute.Tensor, status: cute.Tensor, stats: cute.Tensor,
                 tolerance: cutlass.Float64, seed: cute.Tensor, cache: BasisCache,
                 pricing: PricingWorkspace, handle: cutlass.Uint64):
    t = cute.arch.block_idx()[0] * Width + cute.arch.thread_idx()[0]
    skip = cutlass.Boolean(False)
    if cutlass.const_expr(cache is not None and seed is not None):
        skip = seed[q.points + 9] > Width
    if t == 0:
        for i in cutlass.range_constexpr(4):
            w.header[i] = 0
        w.header[4] = cutlass.Int32(skip)
    for j in cutlass.range(t, q.points + 9, cute.arch.grid_dim()[0] * Width):
        value = cutlass.Int32(0)
        if cutlass.const_expr(seed is not None):
            if skip:
                value = seed[j]
        mapping[j] = value
    _grid_sync()
    if not skip:
        spatial_subset(q, w, mapping, x, c, masks, backing, tolerance, cache, pricing)
    _grid_sync()
    complete = w.header[2] == 2
    if complete:
        publish_result(q, w, x, soft, status, stats)
    if t == 0:
        set_conditional(handle, cutlass.Uint32(not complete))


@cute.jit
def _simplex_previous(backing, version, valid, n, p, a, old_rows, added=-1, leave=-1):
    """A newly added column starts as the unit vector of the leaving row."""
    value = cutlass.Float64(0.0)
    if p == added:
        value = cutlass.Float64(a == leave)
    elif a < old_rows and p < valid[a]:
        value = backing[(cutlass.Int32(version[a]) * n + a) * n + p]
    return value


@cute.jit
def _write_solution(q, x, j, loss, error):
    cap = _cap(q, j)
    value = cap - loss
    if not cute.math.isfinite(value) or value < -1.e-9 or value > cap + 1.e-9:
        cute.arch.atomic_cas(error, cmp=cutlass.Int32(0), val=cutlass.Int32(5))
    value = min(cap, max(cutlass.Float64(0.), value))
    x[j], q.precise[j] = cutlass.Float32(value), value


@cute.kernel
def simplex(q, w, c, x: cute.Tensor, mapping: cute.Tensor, masks: cute.Tensor,
            backing: cute.Tensor, direct: cutlass.Constexpr, compact: cutlass.Constexpr):
    # Each 160-byte packet holds scale, count, 14 coefficients and 14 local IDs.
    packets = w.packets.iterator
    packet_scale = cute.make_tensor(packets, cute.make_layout((2, Groups), stride=(Groups * 20, 20)))
    packet_count = cute.make_tensor(cute.recast_ptr(packets + 1, dtype=cutlass.Int32),
                                    cute.make_layout((2, Groups), stride=(Groups * 40, 40)))
    packet_value = cute.make_tensor(packets + 2, cute.make_layout((2, Groups, TERMS), stride=(Groups * 20, 20, 1)))
    packet_col = cute.make_tensor(cute.recast_ptr(packets + 16, dtype=cutlass.Uint16),
                                  cute.make_layout((2, Groups, TERMS), stride=(Groups * 80, 80, 1)))
    t = cute.arch.thread_idx()[0]
    lane, warp, block = t % 32, t // 32, cute.arch.block_idx()[0]
    n, m = w.header[0], c.kept[0]
    if n != 0 and w.header[3] == 0 and w.header[2] == 0:
        smem = SmemAllocator()
        limit = CompactColumns if compact else N
        cache_slots = 2 if compact else CacheSlots
        inverse = backing
        if cutlass.const_expr(compact):
            inverse = smem.allocate_tensor(cutlass.Float64, cute.make_layout((2 * CompactColumns ** 2,)))
        full_value = smem.allocate_tensor(cutlass.Float64, cute.make_layout((TERMS, RowCacheThreads), stride=(RowCacheThreads, 1)))
        full_col = smem.allocate_tensor(cutlass.Uint16, cute.make_layout((TERMS, RowCacheThreads), stride=(RowCacheThreads, 1)))
        loss, basic, direction, pivot = shared_arrays(smem, 4, cutlass.Float64, cute.make_layout((limit,)))
        rank, active, slot, touched = shared_arrays(smem, 4, cutlass.Int16, cute.make_layout((limit,)))
        basis = smem.allocate_tensor(cutlass.Int32, cute.make_layout((limit,)))
        valid = smem.allocate_tensor(cutlass.Int16, cute.make_layout((limit,)))
        version, changed = shared_arrays(smem, 2, cutlass.Uint8, cute.make_layout((limit,)))
        control = smem.allocate_tensor(cutlass.Int32, cute.make_layout((6,)))
        entry_col = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TERMS,)))
        entry_value = smem.allocate_tensor(cutlass.Float64, cute.make_layout((TERMS,)))
        entry_scale, gain = shared_arrays(smem, 2, cutlass.Float64, cute.make_layout((1,)))
        choices = _nominees(smem)
        if t == 0:
            for i in cutlass.range_constexpr(6):
                control[i] = 0
        for i in cutlass.range(t, n, Width):
            loss[i], rank[i], slot[i], changed[i] = 0.0, cutlass.Int16(-1), cutlass.Int16(-1), cutlass.Uint8(0)
        first, stride = block * Width + t, cute.arch.grid_dim()[0] * Width
        warps = (q.mixed_count[0] + 31) // 32
        available = cutlass.Int32(cute.size(backing)) - 2 * n * n
        cached_tail = min(available, max(0, m - cache_slots * stride))
        pitch = (min(m, cache_slots * stride) + 31) & ~31
        packed = TERMS * pitch * 10 <= (available - cached_tail) * 8
        tail = 2 * n * n
        values_base = tail + cached_tail
        values = _window(backing, values_base, TERMS * pitch)
        cols_ptr = cute.recast_ptr(values.iterator + TERMS * pitch, dtype=cutlass.Uint16)
        columns = cute.make_tensor(cols_ptr, cute.make_layout((TERMS * pitch,)))
        raw, count = local_arrays(2, (cache_slots,), cutlass.Int32)
        signature, = local_arrays(1, (cache_slots,), cutlass.Uint32)
        rhs, scale, score = local_arrays(3, (cache_slots,), cutlass.Float64)
        short_col = cute.make_rmem_tensor(cute.make_layout((cache_slots, 2)), cutlass.Int32)
        short_val = cute.make_rmem_tensor(cute.make_layout((cache_slots, 2)), cutlass.Float64)
        for k in cutlass.range_constexpr(cache_slots):
            i = first + k * stride
            raw[k], count[k], signature[k] = -1, 0, cutlass.Uint32(0)
            if i < m:
                raw[k] = raw_index(i, warps, c.warp_offset, masks)
                cache = (short_col, short_val, full_col, full_value, packed, k)
                count[k], rhs[k], scale[k], signature[k] = decode_to(
                    q, raw[k], mapping, columns, values, i, pitch, cache)
                score[k] = rhs[k] * scale[k]
        cute.arch.sync_threads()
        slots, active_count, iteration = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)
        repriced, repairs = cutlass.Boolean(False), cutlass.Int32(0)
        running = True
        while iteration < 1024 and running:
            best = (cutlass.Float64(1.e-10), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
            for k in cutlass.range_constexpr(cache_slots):
                if raw[k] >= 0:
                    dirty = iteration != 0 and (cutlass.Uint32(control[2]) & signature[k]) != 0
                    if dirty:
                        d = rhs[k]
                        if count[k] <= 2:
                            d -= short_val[k, 0] * loss[short_col[k, 0]]
                            if count[k] == 2:
                                d -= short_val[k, 1] * loss[short_col[k, 1]]
                        elif packed:
                            i = first + k * stride
                            for h in cutlass.range(count[k]):
                                d -= values[h * pitch + i] * loss[cutlass.Int32(columns[h * pitch + i])]
                        elif k == 0 and t < RowCacheThreads:
                            for h in cutlass.range(count[k]):
                                d -= full_value[h, t] * loss[cutlass.Int32(full_col[h, t])]
                        else:
                            for h in cutlass.range_constexpr(TERMS):
                                a = q.soft[h * q.mixed_count[0] + raw[k]]
                                if a != 0.0:
                                    j = _column(q, raw[k], h)
                                    if mapping[j] >= 0:
                                        d -= a * loss[mapping[j]]
                        score[k] = d * scale[k]
                    if score[k] > 1.e-10:
                        best = choose(best, (score[k], raw[k], k * Width + t), False)
            for i in cutlass.range(first + cache_slots * stride, m, stride):
                row = raw_index(i, warps, c.warp_offset, masks)
                offset = i - cache_slots * stride
                stored = offset < cached_tail
                dirty = iteration == 0 or not stored
                if not dirty:
                    for h in cutlass.range_constexpr(TERMS):
                        a = q.soft[h * q.mixed_count[0] + row]
                        if a != 0.0:
                            j = _column(q, row, h)
                            if mapping[j] >= 0:
                                if changed[mapping[j]] != 0:
                                    dirty = True
                v = cutlass.Float64(0.0)
                if dirty:
                    v = price_overflow(q, row, mapping, loss)
                    if stored:
                        backing[tail + offset] = v
                else:
                    v = backing[tail + offset]
                if v > 1.e-10:
                    best = choose(best, (v, row, cache_slots * Width + t), False)
            for p in cutlass.range(first, slots, stride):
                j = cutlass.Int32(touched[p])
                best = _price_bounds(best, loss[j], _cap(q, w.variable[j]), q.mixed_count[0] + j, n, cutlass.Int32(-1))
            best = group_best(best, choices, False)
            if cutlass.const_expr(compact):
                # Ordered rigid rows have one coefficient per endpoint.
                # The winning lane already holds both, in original order.
                if best[1] < q.mixed_count[0]:
                    for k in cutlass.range_constexpr(cache_slots):
                        if best[2] == k * Width + t:
                            control[3], entry_scale[0] = count[k], scale[k]
                            for h in cutlass.range_constexpr(2):
                                if h < count[k]:
                                    entry_col[h] = short_col[k, h]
                                    entry_value[h] = short_val[k, h]
                cute.arch.sync_threads()
            else:
                bank = iteration % 2
                if t == 0:
                    w.best[bank * Groups + block], w.candidate[bank * Groups + block] = best[0], best[1]
                if best[1] < q.mixed_count[0] and (best[2] % Width) // 32 == warp:
                    owner = best[2] % Width
                    if best[2] < RowCacheThreads:
                        nc = cute.arch.shuffle_sync(count[0], owner % 32)
                        sc = cute.arch.shuffle_sync(scale[0], owner % 32)
                        if lane == 0:
                            packet_count[bank, block], packet_scale[bank, block] = nc, sc
                        if lane < nc:
                            packet_col[bank, block, lane] = full_col[lane, owner]
                            packet_value[bank, block, lane] = full_value[lane, owner]
                    elif lane == 0:
                        nc, _, sc, _ = decode_to(q, best[1], mapping, packet_col[bank, block, None],
                                                  packet_value[bank, block, None], 0, 1)
                        packet_count[bank, block], packet_scale[bank, block] = nc, sc
                _grid_sync()
            if w.header[3] != 0:
                running = False
            else:
                if warp == 0:
                    candidate = best
                    if cutlass.const_expr(not compact):
                        candidate = (cutlass.Float64(1.e-10), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
                        if lane < cute.arch.grid_dim()[0]:
                            candidate = (w.best[bank * Groups + lane], w.candidate[bank * Groups + lane], lane)
                        candidate = ranked_warp(candidate, False)
                        if candidate[1] < q.mixed_count[0]:
                            if lane < packet_count[bank, candidate[2]]:
                                entry_col[lane] = cutlass.Int32(packet_col[bank, candidate[2], lane])
                                entry_value[lane] = packet_value[bank, candidate[2], lane]
                            if lane == 0:
                                control[3] = packet_count[bank, candidate[2]]
                                entry_scale[0] = packet_scale[bank, candidate[2]]
                    cute.arch.sync_warp()
                    if lane == 0:
                        control[4], gain[0] = candidate[1], candidate[0]
                        if candidate[1] != INT_MAX:
                            if candidate[1] >= q.mixed_count[0]:
                                j = candidate[1] - q.mixed_count[0]
                                control[3], entry_scale[0] = 1, 1.0
                                entry_col[0] = j % n
                                entry_value[0] = 1.0 if j < n else -1.0
                            for h in cutlass.range(control[3]):
                                j = entry_col[h]
                                if rank[j] < 0:
                                    a = control[0]
                                    control[0] = a + 1
                                    valid[a], version[a], active[a], rank[j] = cutlass.Int16(0), cutlass.Uint8(0), cutlass.Int16(j), cutlass.Int16(a)
                                    basic[a] = _cost(q, w.variable[j])
                                    basis[a] = q.mixed_count[0] + j
                cute.arch.sync_threads()
                if control[4] == INT_MAX:
                    running = False
                else:
                    old_rows, active_count = active_count, control[0]
                    smallest = (cutlass.Float64(1.e300), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
                    for a in cutlass.range(t, active_count, Width):
                        v = cutlass.Float64(0.0)
                        for h in cutlass.range(control[3]):
                            j = entry_col[h]
                            p = cutlass.Int32(slot[j])
                            coefficient = cutlass.Float64(active[a] == j)
                            if p >= 0:
                                coefficient = _simplex_previous(inverse, version, valid, n, p, a, old_rows)
                            v += coefficient * entry_value[h]
                        v *= entry_scale[0]
                        direction[a] = v
                        if v > 1.e-10:
                            ratio = max(cutlass.Float64(0.0), basic[a]) / v
                            if ratio <= 1.e300:
                                smallest = choose(smallest, (ratio, basis[a], a), True)
                    smallest = group_best(smallest, choices, True)
                    if t == 0:
                        control[5] = smallest[2]
                        if smallest[1] != INT_MAX:
                            j = cutlass.Int32(active[smallest[2]])
                            if slot[j] < 0:
                                slot[j] = cutlass.Int16(control[1])
                                touched[control[1]] = cutlass.Int16(j)
                                control[1] += 1
                    cute.arch.sync_threads()
                    if smallest[1] == INT_MAX:
                        # The direct solver reconstructs the basic solution once
                        # before reporting that no blocking row exists.
                        if direct and not repriced:
                            for a in cutlass.range(t, active_count, Width):
                                row_id = basis[a]
                                bound = cutlass.Float64(0)
                                if slot[cutlass.Int32(active[a])] >= 0:
                                    if row_id >= q.mixed_count[0]:
                                        if row_id < q.mixed_count[0] + n:
                                            bound = _cap(q, w.variable[row_id - q.mixed_count[0]])
                                    else:
                                        bound = q.bound[row_id]
                                        norm = cutlass.Float64(0)
                                        for h in cutlass.range_constexpr(TERMS):
                                            v = q.soft[h * q.mixed_count[0] + row_id]
                                            if v != 0.:
                                                j = _column(q, row_id, h)
                                                col = mapping[j]
                                                fixed = col < 0
                                                if col >= 0:
                                                    norm = max(norm, abs(v))
                                                    fixed = slot[col] < 0
                                                if fixed:
                                                    bound -= v * _cap(q, j)
                                        bound /= norm
                                direction[a] = bound
                            cute.arch.sync_threads()
                            for p in cutlass.range(t, slots, Width):
                                value = cutlass.Float64(0)
                                for a in cutlass.range(active_count):
                                    prev = _simplex_previous(inverse, version, valid, n, p, a, old_rows)
                                    value = cute.math.fma(prev, direction[a], value)
                                j = cutlass.Int32(touched[p])
                                loss[j] = _cap(q, w.variable[j]) - value
                                changed[j] = cutlass.Uint8(1)
                            cute.arch.sync_threads()
                            if t == 0:
                                control[2] = -1
                            cute.arch.sync_threads()
                            repriced = cutlass.Boolean(True)
                            repairs += 1
                            iteration += 1
                        else:
                            if block == 0 and t == 0:
                                w.header[3] = 2
                            running = False
                    else:
                        repriced = cutlass.Boolean(False)
                        l, before = control[5], slots
                        slots = control[1]
                        step = basic[l] / direction[l]
                        for p in cutlass.range(t, slots, Width):
                            v = _simplex_previous(inverse, version, valid, n, p, l, old_rows, before, l)
                            pivot[p] = v / direction[l]
                        cute.arch.sync_threads()
                        # One warp owns each inverse row. Readers use the old bank
                        # until the next pricing barrier publishes all updated rows.
                        for a in cutlass.range(block * (Width // 32) + warp, active_count, cute.arch.grid_dim()[0] * (Width // 32)):
                            if direction[a] != 0.0 or a == l:
                                for p in cutlass.range(lane, slots, 32):
                                    was = _simplex_previous(inverse, version, valid, n, p, a, old_rows, before, l)
                                    inverse[((1 - cutlass.Int32(version[a])) * n + a) * n + p] = pivot[p] if a == l else was - direction[a] * pivot[p]
                        if t == 0:
                            control[2] = 0
                        cute.arch.sync_threads()
                        for a in cutlass.range(t, active_count, Width):
                            if direction[a] != 0.0 or a == l:
                                version[a] ^= cutlass.Uint8(1)
                                valid[a] = cutlass.Int16(slots)
                            if a == l:
                                basis[a], basic[a] = control[4], step
                            else:
                                basic[a] -= step * direction[a]
                        for p in cutlass.range(t, slots, Width):
                            j = cutlass.Int32(touched[p])
                            old = loss[j]
                            v = old + gain[0] * pivot[p]
                            changed[j] = cutlass.Uint8(v != old)
                            if v != old:
                                cute.arch.atomic_or(control.iterator + 2, cutlass.Int32(cutlass.Uint32(1) << (j % 32)))
                            loss[j] = v
                        cute.arch.sync_threads()
                        iteration += 1
        if block == 0:
            if t == 0:
                w.header[1] = iteration - repairs
                w.header[2] = cutlass.Int32(iteration < 1024)
                if iteration == 1024:
                    w.header[3] = 3
            for i in cutlass.range(t, n, Width):
                _write_solution(q, x, w.variable[i], loss[i], w.header.iterator + 3)


@dsl_user_op
def _generic(pointer, *, loc=None, ip=None):
    """Keep CUDA's run-time selection between CTA storage and global spill space."""
    ptr = llvm.addrspacecast(llvm.PointerType.get(0), pointer.to_llvm_ptr(loc=loc, ip=ip), loc=loc, ip=ip)
    return cute.make_ptr(pointer.dtype, ptr, loc=loc, ip=ip)


@cute.jit
def _reserve_columns(header, inv, used, count, capacity):
    """Reserve a contiguous range for all new inverse columns in this exchange."""
    t, d = cute.arch.thread_idx()[0], inv.dimension
    if t == 0:
        start = cute.arch.atomic_add(header.iterator + 4, cutlass.Int32(count * d))
        for i in cutlass.range(count):
            inv.offset[used + i] = start + i * d
    cute.arch.sync_threads()
    fits = cutlass.Int64(inv.offset[used]) + count * d <= capacity
    if not fits and t == 0:
        cute.arch.atomic_cas(header.iterator + 2, cmp=cutlass.Int32(0), val=cutlass.Int32(1))
    return fits


@cute.jit
def _exchange_weight(sub, face, scale, j, i, coupled, pair, off01, off10):
    """Apply the pivot inverse with the same rounding for pricing and basis updates."""
    v = subset_read(sub, face[i], j)
    value = v * scale[i]
    if coupled >= 0 and i < 2:
        off = off01 if i == 0 else off10
        other = subset_read(sub, face[1 - i], j)
        if pair and i == 0:
            value = cute.math.fma(scale[i], v, off * other)
        else:
            value = cute.math.fma(off, other, value)
    return value


@cute.jit
def _save_row(q, cache, variable, n, v, row, basic, loss):
    # Negative tags encode the original variable and the side of its bound.
    k = row - q.mixed_count[0]
    cache.row[v] = _original_row(cache, row) if k < 0 else -1 - variable[k % n] - (q.points + 9 if k >= n else 0)
    cache.basic[v], cache.loss[v] = basic, loss


@cute.jit
def _restore_row(q, cache, rows, mapping, order, g, m, n, v, check_mask: cutlass.Constexpr):
    old, nv = cache.row[v], q.points + 9
    row = cutlass.Int32(-1)
    if old < 0:
        tag = -1 - old
        j = mapping[tag % nv]
        if j >= 0:
            row = q.mixed_count[0] + j + (n if tag >= nv else 0)
    else:
        lo = cache.position[old] - rows.row_begin[g]
        if lo >= 0 and lo < m:
            raw = rows.raw[order[lo]]
            valid = _original_row(cache, raw) == old
            if cutlass.const_expr(check_mask):
                valid = valid and _basis_mask(q, mapping, raw) == cache.wide[4 * nv + v]
            if valid:
                row = raw
    return row


@cute.jit
def component_simplex(q, w, mapping, x, c, s, rows, cache, pricing, SaveLoss: cutlass.Constexpr,
                      coefficient_words, spill):
    t, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    n = w.header[0]
    variable_ptr = _generic(w.variable.iterator)
    if n > N:
        variable_ptr = _generic(rows.variable.iterator)
    variable = cute.make_tensor(variable_ptr, cute.make_layout((n,)))
    limit = 64
    entries = 3072 if SaveLoss else limit * (limit + 1) + 5 * limit
    mem = SmemAllocator()
    storage = mem.allocate_tensor(cutlass.Float64, cute.make_layout((entries,)))
    nominees = _nominees(mem)
    support_capacity = 256
    support = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1 if SaveLoss else 256,)))
    support_count = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    chosen_values = mem.allocate_tensor(cutlass.Float64, cute.make_layout((TERMS,)))
    chosen_scale = mem.allocate_tensor(cutlass.Float64, cute.make_layout((1,)))
    chosen_cols = mem.allocate_tensor(cutlass.Int32, cute.make_layout((TERMS,)))
    chosen_count = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    roots, valid, mapped = shared_arrays(mem, 3, cutlass.Int32, cute.make_layout((1 if SaveLoss else 256,)))
    restored_count, begin_slot = shared_arrays(mem, 2, cutlass.Int32, cute.make_layout((1,)))
    blocks = cutlass.Int32(1)
    if cutlass.const_expr(not SaveLoss):
        if s.header[0] < Groups:
            group, rank = block % s.header[0], block // s.header[0]
            blocks = pricing_blocks(rows.counts[group], rows.widths[group], s.header[0], group)
            if rank > 0 and rank < blocks:
                serve_price_rows(pricing, rows, group, rank, blocks)
    for g in cutlass.range(block, s.header[0], Groups):
        d, m = rows.widths[g], rows.counts[g]
        start = rows.col_begin[g]
        col = _window(rows.columns, start, d)
        order = _window(rows.order, rows.row_begin[g], m)
        local = d <= limit
        width = d if SaveLoss else (limit if local else d)
        pitch = limit + 1 if local else d
        shared = _generic(storage.iterator)
        vector_base = shared
        if 36 * d > 8 * entries:
            vector_base = _generic(rows.vector_work.iterator + 5 * start)
        basic = cute.make_tensor(vector_base + width, cute.make_layout((width,)))
        pivot = cute.make_tensor(vector_base + 3 * width, cute.make_layout((width,)))
        basis = _as_ints(pivot, width, d)
        # Select the resident vectors independently of the basis spill.
        resident_dir = cache is not None and not SaveLoss and 36 * d > 8 * entries and d <= entries
        dir_address = shared.toint() if resident_dir else (vector_base + 2 * width).toint()
        loss_address = (shared + d).toint() if resident_dir and 2 * d <= entries else vector_base.toint()
        vector_layout = cute.make_layout((width,))
        dir = cute.make_tensor(cute.make_ptr(cutlass.Float64, dir_address), vector_layout)
        loss = cute.make_tensor(cute.make_ptr(cutlass.Float64, loss_address), vector_layout)
        inv_ptr = _generic(rows.inverse.iterator + rows.inverse_begin[g])
        if local:
            inv_ptr = shared + 5 * limit
        inv = cute.make_tensor(inv_ptr, cute.make_layout((d * pitch,)))
        implicit = SaveLoss or (not local and (cache is not None or s.header[1] == 2))
        has_offset = not SaveLoss and s.header[1] == 2
        inverse_capacity = rows.inverse_words
        overflow = inv_ptr
        if has_offset or SaveLoss:
            overflow = _generic(rows.inverse.iterator)
        if has_offset and implicit:
            live = cutlass.Int64(TERMS) * q.mixed_count[0]
            end = coefficient_words
            if spill:
                end -= spatial_table_words(n, c.kept[0])
            if end - live > inverse_capacity:
                overflow = _generic(q.soft.iterator + live)
                inverse_capacity = end - live
        slots = _generic(rows.parent.iterator + start)
        originals = _generic(rows.index.iterator + start)
        offsets = cute.recast_ptr(_generic(rows.vector_work.iterator + 5 * start + 4 * d), dtype=cutlass.Int32) + d
        wide = cutlass.Boolean(False)
        hot = shared
        capacity = cutlass.Int32(0)
        if cutlass.const_expr(SaveLoss):
            slots, originals = basis.iterator + d, basis.iterator + 2 * d
            capacity = (entries - 6 * d) // d
            hot = shared + 6 * d
        elif cutlass.const_expr(cache is not None):
            wide = not local and d <= 256
            if wide:
                slots = _generic(cute.recast_ptr(storage.iterator + 5 * d, dtype=cutlass.Int32))
                originals, offsets = slots + d, slots + 2 * d
                capacity = (entries - 512 - 7 * d - 96) // d
                hot = shared + 7 * d + 96
        layout = cute.make_layout((d,))
        sub = SubsetInverse(d, capacity, cute.make_tensor(slots, layout),
                            cute.make_tensor(originals, layout), cute.make_tensor(offsets, layout),
                            cute.make_tensor(hot, cute.make_layout((entries,))),
                            cute.make_tensor(overflow, cute.make_layout((inverse_capacity,))), has_offset)
        used = cutlass.Int32(0)
        for a in cutlass.range(t, d, Width):
            if implicit:
                sub.slot[a] = -1
            loss[a] = cutlass.Float64(0)
            basic[a] = _cost(q, variable[col[a]])
            basis[a] = q.mixed_count[0] + col[a]
        if not implicit:
            for i in cutlass.range(t, d * d, Width):
                inv[(i // d) * pitch + i % d] = cutlass.Float64(i // d == i % d)
        nv = q.points + 9
        if cutlass.const_expr(cache is not None and cache.original_rows is not None and not SaveLoss):
            if local and cache.round[0] > 1:
                bad = False
                saved_row = 0
                if t < d:
                    var = variable[col[t]]
                    bad = (cache.epoch[var] != cache.round[0] - 1 or
                           cache.dimension[var] != d or
                           cache.head[var] != variable[col[0]] or cache.index[var] != t)
                    if not bad:
                        saved_row = _restore_row(q, cache, rows, mapping, order, g, m, n, var, False)
                        bad = saved_row < 0
                if not block_any(bad):
                    if t < d:
                        var = variable[col[t]]
                        basis[t] = saved_row
                        basic[t] = cache.basic[var]
                        loss[t] = cache.loss[var]
                    for k in cutlass.range(t, d * d, Width):
                        inv[(k // d) * pitch + k % d] = cache.inverse[64 * variable[col[k // d]] + k % d]
                    if t == 0:
                        cute.arch.atomic_add(cache.stats.iterator, cutlass.Int32(1))
                elif t == 0:
                    cute.arch.atomic_add(cache.stats.iterator + 1, cutlass.Int32(1))
            # roots, valid, mapped, restored_count and begin_slot are CTA shared
            if wide and cache.round[0] > 1:
                cw = cache.wide
                for a in cutlass.range(t, d, Width):
                    v = variable[col[a]]
                    roots[a] = cw[nv + v] if cw[v] == cache.round[0] - 1 else -1
                    mapped[a] = -1
                    if roots[a] >= 0:
                        mapped[a] = _restore_row(q, cache, rows, mapping, order, g, m, n, v, True)
                cute.arch.sync_threads()
                scratch_int = cute.recast_ptr(storage.iterator, dtype=cutlass.Int32)
                present_ptr = scratch_int + 2 * entries - 8 * d
                present = cute.make_tensor(present_ptr, cute.make_layout((8 * d,)))
                leader = cute.make_tensor(present_ptr - d, cute.make_layout((d,)))
                buckets = cutlass.Int32(1 << (32 - cute.arch.clz(cutlass.Uint32(2 * d - 1))))
                tags, heads = _vectors(present_ptr, buckets, 2)
                for k in cutlass.range(t, buckets, Width):
                    tags[k] = -1
                    heads[k] = d
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    root = roots[a]
                    if root < 0:
                        leader[a] = -1
                    else:
                        h = cutlass.Uint32(root) * cutlass.Uint32(2654435761)
                        h ^= h >> 16
                        bucket = cutlass.Int32(h & cutlass.Uint32(buckets - 1))
                        searching = True
                        while searching:
                            prev = cute.arch.atomic_cas(tags.iterator + bucket, cmp=cutlass.Int32(-1), val=root)
                            if prev == -1 or prev == root:
                                searching = False
                            else:
                                bucket = (bucket + 1) & (buckets - 1)
                        cute.arch.atomic_min(heads.iterator + bucket, a)
                        leader[a] = bucket
                    dir[a] = cutlass.Float64(mapped[a] >= 0)
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    leader[a] = heads[leader[a]] if leader[a] >= 0 else a
                cute.arch.sync_threads()
                for k in cutlass.range(t, 8 * d, Width):
                    present[k] = 0
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    if dir[a] != 0.:
                        old = cw[3 * nv + variable[col[a]]]
                        bit = cutlass.Int32(cutlass.Uint32(1) << (old % 32))
                        cute.arch.atomic_or(present.iterator + 8 * leader[a] + old // 32, bit)
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    cnt = cutlass.Int32(0)
                    if dir[a] != 0.:
                        for z in cutlass.range_constexpr(8):
                            cnt += cutlass.Int32(cute.arch.popc(cutlass.Uint32(present[8 * leader[a] + z])))
                    valid[a] = cutlass.Int32(cnt > 0 and cnt == cw[2 * nv + variable[col[a]]])
                cute.arch.sync_threads()
                lane = t % 8
                changed = True
                while changed:
                    changed = False
                    for j in cutlass.range(t // 8, d, Width // 8):
                        keep = True
                        if valid[j] == 0 and dir[j] != 0. and cw[5 * nv + variable[col[j]]] != 0:
                            deps = cutlass.Uint32(cw[7 * nv + 8 * variable[col[j]] + lane])
                            keep = (deps & ~cutlass.Uint32(present[8 * leader[j] + lane])) == 0
                        mask = cutlass.Uint32(255) << (t % 32 - lane)
                        yes = cute.arch.vote_ballot_sync(keep, mask)
                        if lane == 0:
                            remove = dir[j] != 0. and ((yes >> (t % 32)) & 255) != 255
                            pivot[j] = cutlass.Float64(remove)
                            changed = changed or remove
                    cute.arch.sync_threads()
                    for j in cutlass.range(t, d, Width):
                        if pivot[j] != 0.:
                            old = cw[3 * nv + variable[col[j]]]
                            dir[j] = 0.
                            bits = ~(cutlass.Uint32(1) << (old % 32))
                            cute.arch.atomic_and(present.iterator + 8 * leader[j] + old // 32, cutlass.Int32(bits))
                    changed = block_any(changed)
                next_item, first, negative = _vectors(present_ptr, d, 3)
                for j in cutlass.range(t, d, Width):
                    first[j] = -1
                    negative[j] = 0
                cute.arch.sync_threads()
                if t < 32:
                    base = (d - 1) & -32
                    while base >= 0:
                        j = base + t
                        # Include inactive tail lanes in the warp match.
                        root = cutlass.Int32(0)
                        active = cutlass.Boolean(False)
                        if j < d:
                            root = leader[j]
                            active = dir[j] != 0. and cw[5 * nv + variable[col[j]]] != 0
                        match_key = root if active else -1
                        peers = cute.arch.match_sync(cutlass.Uint32(0xffffffff), match_key, kind="any")
                        later = peers & (cutlass.Uint32(0xfffffffe) << t)
                        tail = first[root] if active else -1
                        cute.arch.sync_warp()
                        if active:
                            next_item[j] = base + _first_lane(later) if later != 0 else tail
                            if t == _first_lane(peers):
                                first[root] = j
                        cute.arch.sync_warp()
                        base -= 32
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    va = variable[col[a]]
                    dual = cutlass.Float64(0.) if dir[a] != 0. and cw[5 * nv + va] != 0 else _cost(q, va)
                    if roots[a] >= 0 and valid[a] == 0:
                        j = first[leader[a]]
                        while j >= 0:
                            v = variable[col[j]]
                            dual = cute.math.fma(cache.winv[256 * v + cw[3 * nv + va]], _cost(q, v), dual)
                            j = next_item[j]
                        if not (dual >= -1.e-12):
                            cute.arch.atomic_exch(negative.iterator + leader[a], cutlass.Int32(1))
                    pivot[a] = dual
                cute.arch.sync_threads()
                for j in cutlass.range(t, d, Width):
                    if valid[j] == 0 and dir[j] != 0. and negative[leader[j]] == 0:
                        valid[j] = 2
                cute.arch.sync_threads()
                if t < 32:
                    total = cutlass.Int32(0)
                    for base in cutlass.range(0, d, 32):
                        j = base + t
                        keep = cutlass.Boolean(False)
                        if j < d:
                            keep = valid[j] != 0 and cw[5 * nv + variable[col[j]]] != 0
                        keep_mask = cute.arch.vote_ballot_sync(keep)
                        if keep:
                            pos = total + _before_lane(keep_mask, t)
                            sub.original[pos] = j
                        total += cutlass.Int32(cute.arch.popc(keep_mask))
                    if t == 0:
                        begin = cutlass.Int32(0)
                        if has_offset:
                            if total != 0:
                                begin = cute.arch.atomic_add(s.header.iterator + 4, total * d)
                        begin_slot[0] = begin
                        overflowed = False
                        if has_offset:
                            overflowed = cutlass.Int64(begin + total * d) > inverse_capacity
                        restored_count[0] = -1 if overflowed else total
                cute.arch.sync_threads()
                used = max(0, restored_count[0])
                if restored_count[0] < 0:
                    for j in cutlass.range(t, d, Width):
                        valid[j] = 0
                for k in cutlass.range(t, used, Width):
                    sub.slot[sub.original[k]] = k
                    if has_offset:
                        sub.offset[k] = begin_slot[0] + k * d
                cute.arch.sync_threads()
                chunks = (d + 31) // 32
                for tile in cutlass.range(t // 32, used * chunks, Width // 32):
                    k = tile // chunks
                    a = 32 * (tile % chunks) + t % 32
                    j = sub.original[k]
                    if a < d:
                        value = cutlass.Float64(0.)
                        if valid[a] != 0 and roots[a] == roots[j]:
                            value = cache.winv[256 * variable[col[j]] + cw[3 * nv + variable[col[a]]]]
                        inverse_entry(sub, a, k, value)
                for a in cutlass.range(t, d, Width):
                    if valid[a] != 0:
                        v = variable[col[a]]
                        basis[a] = mapped[a]
                        basic[a] = pivot[a] if valid[a] == 2 else cache.basic[v]
                        loss[a] = cache.loss[v]
        cute.arch.sync_threads()
        iter = cutlass.Int32(0)
        reconstruction_passes = cutlass.Int32(0)
        first_price = blocks > 1
        if cutlass.const_expr(cache is not None and cache.original_rows is not None):
            first_price = first_price and cache.round[0] <= 1
        pricing_epoch = cutlass.Int32(0)
        refill, eligible = cutlass.Boolean(True), cutlass.Boolean(True)
        cached, cached_id = cutlass.Int32(-1), cutlass.Int32(INT_MAX)
        cached_count = cutlass.Int32(0)
        # Keep short rows resident. Longer rows retain their packed tail in
        # native coefficient order, including every articulated contribution.
        # Direct LPs have no retained basis. Hold a short prefix of each
        # candidate and broadcast the chosen row once per pivot.
        short_rows = SaveLoss or cache is None
        cached_terms = 2 if short_rows else TERMS
        columns = cute.make_rmem_tensor(cute.make_layout((cached_terms,)), cutlass.Int32)
        values = cute.make_rmem_tensor(cute.make_layout((cached_terms,)), cutlass.Float64)
        unit_cap, cached_rhs, cached_scale = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
        if cutlass.const_expr(SaveLoss):
            if t < d:
                unit_cap = _cap(q, variable[t])
        one_row = short_rows and m <= Width
        if one_row and t < m:
            cached = t if SaveLoss else order[t]
            cached_id = rows.raw[cached]
            cached_count, cached_rhs, cached_scale = _load_price_row(rows, cached, columns, values)
        second = _window(storage, entries - 256, 256)
        pivot_limit = max(1024, 2 * d)
        running = cutlass.Boolean(True)
        while running and iter < pivot_limit:
            pick = (cutlass.Float64(1.e-10), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
            alt = third = pick
            if refill and not one_row:
                if first_price:
                    pick = merge_price(pricing, rows, pick, g, s.header[0], blocks, 0)
                    first_price = cutlass.Boolean(False)
                elif blocks > 1:
                    pricing_epoch += 1
                    pick = cooperative_price(pricing, rows, g, s.header[0], loss, blocks, pricing_epoch)
                else:
                    pick = scan_price_rows(rows, g, loss, 0, 1)
                cached, cached_id = pick[2], pick[1]
                if cached >= 0:
                    cached_count, cached_rhs, cached_scale = _load_price_row(rows, cached, columns, values)
            elif cached >= 0 and (eligible or refill):
                v = cached_rhs
                for h in cutlass.range_constexpr(cached_terms):
                    if h < cached_count:
                        v -= values[h] * loss[columns[h]]
                if cutlass.const_expr(short_rows):
                    for h in cutlass.range(cached_terms, cached_count):
                        at = h * rows.pitch + cached
                        v -= rows.values[at] * loss[cutlass.Int32(rows.cols[at])]
                v *= cached_scale
                if one_row and refill:
                    eligible = v > 1.e-10
                if v > 1.e-10:
                    pick = (v, cached_id, cached)
            for a in cutlass.range(t, d, Width):
                j = a if SaveLoss else col[a]
                cap = unit_cap if SaveLoss else _cap(q, variable[j])
                pick = _price_bounds(pick, loss[a], cap, q.mixed_count[0] + j, n, -1 - a)
            if wide:
                # Candidate records occupy two FP64 words: score and two int32s.
                rank_score = view(storage, (16,), offset=7 * d)
                rank_int = cute.make_tensor(cute.recast_ptr(rank_score.iterator, dtype=cutlass.Int32), cute.make_layout((32,)))
                one = ranked_warp(pick, False)
                remaining = pick
                if remaining[1] == one[1]:
                    remaining = (cutlass.Float64(0.), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
                two = ranked_warp(remaining, False)
                if t % 32 == 0:
                    index = 2 * (t // 32)
                    rank_score[2 * index] = one[0]
                    rank_int[4 * index + 2], rank_int[4 * index + 3] = one[1], one[2]
                    rank_score[2 * (index + 1)] = two[0]
                    rank_int[4 * (index + 1) + 2], rank_int[4 * (index + 1) + 3] = two[1], two[2]
                cute.arch.sync_threads()
                lane = t % 32
                index = lane % 8
                value, row_id, owner = rank_score[2 * index], rank_int[4 * index + 2], rank_int[4 * index + 3]
                place = cutlass.Int32(0)
                for i in cutlass.range_constexpr(8):
                    other_value, other_id = rank_score[2 * i], rank_int[4 * i + 2]
                    place += cutlass.Int32(other_id != INT_MAX and (other_value > value or (other_value == value and other_id < row_id)))
                for rank in cutlass.range_constexpr(3):
                    bits = cutlass.Uint32(cute.arch.vote_ballot_sync(lane < 8 and row_id != INT_MAX and place == rank))
                    src = _first_lane(bits) if bits != 0 else 0
                    candidate = (cute.arch.shuffle_sync(value, src), cute.arch.shuffle_sync(row_id, src), cute.arch.shuffle_sync(owner, src))
                    if bits == 0:
                        candidate = (cutlass.Float64(-1.), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
                    if rank == 0:
                        pick = candidate
                    elif rank == 1:
                        alt = candidate
                    else:
                        third = candidate
            else:
                pick = group_best(pick, nominees, False)
            if cutlass.const_expr(short_rows):
                if cached >= 0 and cached == pick[2]:
                    chosen_count[0], chosen_scale[0] = cached_count, cached_scale
                    for h in cutlass.range_constexpr(cached_terms):
                        if h < cached_count:
                            chosen_cols[h], chosen_values[h] = columns[h], values[h]
                    for h in cutlass.range(cached_terms, cached_count):
                        at = h * rows.pitch + cached
                        chosen_cols[h], chosen_values[h] = cutlass.Int32(rows.cols[at]), rows.values[at]
            cute.arch.sync_threads()
            if pick[1] == INT_MAX:
                running = not refill
                refill = cutlass.Boolean(True)
            else:
                exchanged = cutlass.Boolean(False)
                refill = cutlass.Boolean(False)
                iter += 1
                list_support = cache is not None and not SaveLoss and implicit and d > 1024
                leave = (cutlass.Float64(1.e300), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
                peak_word = cutlass.Int32(0)
                if wide and alt[1] != INT_MAX:
                    lane, warp = t % 32, t // 32
                    width = 3 if third[1] != INT_MAX and iter + 2 <= pivot_limit else 2
                    side = warp // 2 if width == 2 else min(warp, 2)
                    warp_in_side = warp % 2 if width == 2 else cutlass.Int32(warp == 3)
                    warps_per_side = 2 if width == 2 or side == 2 else 1
                    entering = pick if side == 0 else alt if side == 1 else third
                    r = entering[2]
                    length = 1 if r < 0 else rows.count[r]
                    factor = cutlass.Float64(1) if r < 0 else rows.scale[r]
                    col_base, weight = cutlass.Int32(0), cutlass.Float64(0.)
                    if lane < length:
                        k = lane * rows.pitch + r
                        j = -1 - r if r < 0 else cutlass.Int32(rows.cols[k])
                        slot = sub.slot[j]
                        if slot < 0:
                            col_base = -1 - j
                        elif slot < sub.shared_columns:
                            col_base = -257 - slot * d
                        elif has_offset:
                            col_base = sub.offset[slot]
                        else:
                            col_base = (slot - sub.shared_columns) * d
                        weight = (cutlass.Float64(-1) if entering[1] >= q.mixed_count[0] + n else cutlass.Float64(1)) if r < 0 else rows.values[k]
                    ratio = (cutlass.Float64(1.e300), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
                    tiles = (d + 31) // 32
                    third_dir = view(second, (256,), offset=-256)
                    for tile in cutlass.range(warp_in_side, tiles, warps_per_side):
                        a = tile * 32 + lane
                        v = cutlass.Float64(0.)
                        for h in cutlass.range(length):
                            k = cute.arch.shuffle_sync(col_base, h)
                            weight_h = cute.arch.shuffle_sync(weight, h)
                            if a < d:
                                e = sub.resident[-257 - k + a] if k <= -257 else cutlass.Float64(a == -1 - k) if k < 0 else sub.overflow[k + a]
                                v = cute.math.fma(e, weight_h, v)
                        if a < d:
                            v *= factor
                            if side == 0:
                                dir[a] = v
                            elif side == 1:
                                second[a] = v
                            else:
                                third_dir[a] = v
                            if v > 1.e-10:
                                ratio = choose(ratio, (max(0., basic[a]) / v, basis[a], a), True)
                        bits = cute.arch.vote_ballot_sync(v != 0.)
                        if lane == 0:
                            roots[side * 8 + tile] = bits.bitcast(cutlass.Int32)
                    ratio = ranked_warp(ratio, True)
                    if lane == 0:
                        nominees[0][warp], nominees[1][warp], nominees[2][warp] = ratio
                    cute.arch.sync_threads()
                    axis0, axis1, axis2, axis3 = zip_nominees(nominees)
                    axis2 = choose(axis2, axis3, True)
                    if width == 2:
                        axis0, axis1 = choose(axis0, axis1, True), axis2
                    h, j = lane % 8, lane // 8
                    intersect = h < tiles and j < width and j > 0 and (roots[8 * j + h] & roots[h]) != 0
                    hits = cute.arch.vote_ballot_sync(intersect)
                    overlap01 = (hits & 0xff00) != 0
                    conflicts = 1 if hits & 0xff0000 else 0
                    if cute.arch.vote_ballot_sync(width == 3 and lane < tiles and (roots[8 + lane] & roots[16 + lane]) != 0) != 0:
                        conflicts |= 2
                    leave = axis0
                    if axis0[1] != INT_MAX and axis1[1] != INT_MAX:
                        chosen, face, new_slot = local_arrays(3, (3,), cutlass.Int32)
                        pivot_scale, distance = local_arrays(2, (3,), cutlass.Float64)
                        coupled0, coupled1 = -1, -1
                        # Keep independent directions when at least two can advance.
                        accepted = cutlass.Int32(axis0[0] * pick[0] > 1.e-12)
                        accepted |= cutlass.Int32(axis1[0] * alt[0] > 1.e-12) << 1
                        third_ok = width == 3 and axis2[1] != INT_MAX and axis2[0] * third[0] > 1.e-12
                        independent = third_ok and (accepted & conflicts) == 0
                        if overlap01 or (accepted != 3 and (accepted == 0 or not independent)):
                            coupled0, coupled1, prefer_alt = select_exchange(
                                d, dir, second, basic, pick, alt, axis0, axis1, nominees)
                            accepted = 3 if coupled0 >= 0 else (2 if prefer_alt else 1)
                            independent = overlap01 and third_ok and (accepted & conflicts) == 0
                        rank = cutlass.Int32(1)
                        chosen[0] = 0 if accepted & 1 else 1
                        if accepted == 3:
                            chosen[1] = 1
                            rank = 2
                        if independent:
                            chosen[rank] = 2
                            rank += 1
                        if rank == 1 and chosen[0] == 1:
                            pick, leave = alt, axis1
                            for a in cutlass.range(t, d, Width):
                                dir[a] = second[a]
                        if rank >= 2:
                            pair = coupled0 >= 0 and rank == 2
                            off01, off10 = cutlass.Float64(0.), cutlass.Float64(0.)
                            if coupled0 >= 0:
                                axis0 = (axis0[0], axis0[1], coupled0)
                                axis1 = (axis1[0], axis1[1], coupled1)
                            nadd = cutlass.Int32(0)
                            for i in cutlass.range_constexpr(3):
                                if i < rank:
                                    j = chosen[i]
                                    axis = axis0 if j == 0 else axis1 if j == 1 else axis2
                                    face[i] = axis[2]
                                    if coupled0 < 0 or i >= 2:
                                        direction = dir[face[i]] if j == 0 else second[face[i]] if j == 1 else third_dir[face[i]]
                                        pivot_scale[i] = 1. / direction
                                        distance[i] = basic[face[i]] * pivot_scale[i]
                                    new_slot[i] = cutlass.Int32(-1)
                                    if sub.slot[face[i]] < 0:
                                        new_slot[i] = used + nadd
                                        nadd += 1
                            if coupled0 >= 0:
                                l, r = coupled0, coupled1
                                det = cute.math.fma(dir[l], second[r], -second[l] * dir[r])
                                if pair:
                                    reciprocal = 1. / det
                                    off01, off10 = -second[l] * reciprocal, -dir[r] * reciprocal
                                    pivot_scale[0], pivot_scale[1] = second[r] * reciprocal, dir[l] * reciprocal
                                else:
                                    off01, off10 = -second[l] / det, -dir[r] / det
                                    pivot_scale[0], pivot_scale[1] = second[r] / det, dir[l] / det
                                distance[0] = cute.math.fma(pivot_scale[0], basic[l], off01 * basic[r])
                                distance[1] = cute.math.fma(off10, basic[l], pivot_scale[1] * basic[r])
                            if has_offset and nadd > 0:
                                running = _reserve_columns(s.header, sub, used, nadd, inverse_capacity)
                            if running:
                                if t == 0:
                                    mapped[0], mapped[1] = 0, 0
                                cute.arch.sync_threads()
                                for j in cutlass.range(t, d, Width):
                                    slot, owner = sub.slot[j], -1
                                    value = basic[j]
                                    gain = loss[j] if pair else cutlass.Float64(0.)
                                    touched = cutlass.Boolean(False)
                                    for i in cutlass.range_constexpr(3):
                                        if i < rank:
                                            v, f = chosen[i], face[i]
                                            u = _exchange_weight(sub, face, pivot_scale, j, i, coupled0, pair, off01, off10)
                                            touched |= u != 0.
                                            entering = pick if v == 0 else alt if v == 1 else third
                                            gain = cute.math.fma(entering[0], u, gain)
                                            direction = dir[j] if v == 0 else second[j] if v == 1 else third_dir[j]
                                            if direction != 0.:
                                                owner = i
                                                pivot[j] = direction
                                                value = cute.math.fma(-pivot[j], distance[i], value)
                                            if j == f:
                                                basis[j] = entering[1]
                                    if pair:
                                        value = inverse_rank_two(basic[j], dir[j], second[j], distance[0], distance[1])
                                    for i in cutlass.range(rank):
                                        if j == face[i]:
                                            value = distance[i]
                                    if owner >= 0:
                                        pos = cute.arch.atomic_add(mapped.iterator, cutlass.Int32(1))
                                        roots[pos] = (owner << 8) | j
                                    if slot >= 0 and touched:
                                        pos = cute.arch.atomic_add(mapped.iterator + 1, cutlass.Int32(1))
                                        valid[pos] = slot
                                    loss[j] = gain if pair else loss[j] + gain
                                    basic[j] = value
                                cute.arch.sync_threads()
                                affected_cols, affected_rows = mapped[1], mapped[0]
                                for ix in cutlass.range(t // 32, affected_cols + nadd, Width // 32):
                                    add = ix >= affected_cols
                                    k = used + ix - affected_cols if add else valid[ix]
                                    j = -1 if add else sub.original[k]
                                    for i in cutlass.range_constexpr(3):
                                        if i < rank and new_slot[i] == k:
                                            j = face[i]
                                    lane = t % 32
                                    value = cutlass.Float64(0.)
                                    if lane < rank:
                                        value = _exchange_weight(sub, face, pivot_scale, j, lane, coupled0, pair, off01, off10)
                                    u0 = cute.arch.shuffle_sync(value, 0)
                                    u1 = cute.arch.shuffle_sync(value, 1)
                                    u2 = cute.arch.shuffle_sync(value, 2)
                                    if add:
                                        for a in cutlass.range(lane, d, 32):
                                            inverse_entry(sub, a, k, cutlass.Float64(a == j))
                                        cute.arch.sync_warp()
                                    for h in cutlass.range(lane, affected_rows, 32):
                                        entry = roots[h]
                                        a, i = entry & 255, entry >> 8
                                        u = u0 if i == 0 else u1 if i == 1 else u2
                                        old = inverse_entry(sub, a, k)
                                        if coupled0 >= 0 and i < 2:
                                            value = u0 if a == coupled0 else u1 if a == coupled1 else inverse_rank_two(old, dir[a], second[a], u0, u1)
                                            inverse_entry(sub, a, k, value)
                                        elif u != 0. or a == face[i]:
                                            value = u if a == face[i] else cute.math.fma(-pivot[a], u, old)
                                            inverse_entry(sub, a, k, value)
                                cute.arch.sync_threads()
                                for i in cutlass.range_constexpr(3):
                                    if i < rank and t == 0 and new_slot[i] >= 0:
                                        sub.slot[face[i]] = new_slot[i]
                                        sub.original[new_slot[i]] = face[i]
                                used += nadd
                                iter += rank - 1
                                reconstruction_passes = cutlass.Int32(0)
                                cute.arch.sync_threads()
                                exchanged = cutlass.Boolean(True)
                    cute.arch.sync_threads()
                else:
                    for a in cutlass.range(t, d, Width):
                        i = pick[2]
                        v = cutlass.Float64(0.)
                        if i < 0:
                            entry = subset_read(sub, a, -1 - i) if implicit else inv[a * pitch - 1 - i]
                            v = (cutlass.Float64(-1) if pick[1] >= q.mixed_count[0] + n else cutlass.Float64(1)) * entry
                        elif cutlass.const_expr(short_rows):
                            for h in cutlass.range(chosen_count[0]):
                                entry = subset_read(sub, a, chosen_cols[h]) if implicit else inv[a * pitch + chosen_cols[h]]
                                v += entry * chosen_values[h]
                            v *= chosen_scale[0]
                        else:
                            for h in cutlass.range(rows.count[i]):
                                k = h * rows.pitch + i
                                entry = subset_read(sub, a, cutlass.Int32(rows.cols[k])) if implicit else inv[a * pitch + cutlass.Int32(rows.cols[k])]
                                v += entry * rows.values[k]
                            v *= rows.scale[i]
                        dir[a] = v
                        if list_support:
                            peak_word = max(peak_word, cutlass.Int32(abs(v).bitcast(cutlass.Uint64) >> 32))
                        if v > 1.e-10:
                            leave = choose(leave, (max(0., basic[a]) / v, basis[a], a), True)
                    if list_support:
                        peak_word = cutlass.Int32(cute.arch.warp_redux_sync(cutlass.Uint32(peak_word), "umax"))
                        if t % 32 == 0:
                            support[t // 32] = peak_word
                    leave = group_best(leave, nominees, True)
                if running and not exchanged:
                    if list_support and leave[1] != INT_MAX:
                        for k in cutlass.range_constexpr(Width // 32):
                            peak_word = max(peak_word, support[k])
                        peak = (cutlass.Uint64(peak_word + 1) << cutlass.Uint64(32)).bitcast(cutlass.Float64)
                        if dir[leave[2]] <= 1.7763568394002505e-15 * peak:
                            clear_structural_zeros(q, rows, mapping, col, basis, n, d, pick[2], dir, pivot)
                            checked = (cutlass.Float64(1.e300), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
                            for a in cutlass.range(t, d, Width):
                                if dir[a] > 1.e-10:
                                    checked = choose(checked, (max(0., basic[a]) / dir[a], basis[a], a), True)
                            leave = group_best(checked, nominees, True)
                    if list_support and t == 0:
                        support_count[0] = cutlass.Int32(0)
                    cute.arch.sync_threads()
                    verification_scale = 1.4901161193847656e-8
                    verify_pick = list_support and reconstruction_passes < 2 and pick[0] <= verification_scale and pick[0] * leave[0] > verification_scale
                    if leave[1] == INT_MAX or verify_pick:
                        if reconstruction_passes < (2 if list_support else 1):
                            refine = reconstruction_passes != 0
                            for a in cutlass.range(t, d, Width):
                                id = basis[a]
                                b = cutlass.Float64(0)
                                if id >= q.mixed_count[0]:
                                    j = (id - q.mixed_count[0]) % n
                                    if refine:
                                        current_loss = loss[spatial_local_column(col, d, j)]
                                        b = current_loss if id < q.mixed_count[0] + n else _cap(q, variable[j]) - current_loss
                                    elif id < q.mixed_count[0] + n:
                                        b = _cap(q, variable[j])
                                else:
                                    b = q.bound[id]
                                    scale = cutlass.Float64(0)
                                    for h in cutlass.range_constexpr(TERMS):
                                        j = _column(q, id, h)
                                        v = q.soft[h * q.mixed_count[0] + id]
                                        if v != 0:
                                            if mapping[j] < 0:
                                                b = cute.math.fma(-v, _cap(q, j), b)
                                            else:
                                                scale = max(scale, abs(v))
                                                if refine:
                                                    b = cute.math.fma(-v, _cap(q, j) - loss[spatial_local_column(col, d, mapping[j])], b)
                                    b /= scale
                                dir[a] = b
                            cute.arch.sync_threads()
                            for j in cutlass.range(t, d, Width):
                                v = cutlass.Float64(0)
                                for a in cutlass.range(0, d):
                                    v = cute.math.fma(subset_read(sub, a, j) if implicit else inv[a * pitch + j], dir[a], v)
                                loss[j] = loss[j] - v if refine else _cap(q, variable[col[j]]) - v
                            cute.arch.sync_threads()
                            reconstruction_passes += 1
                            refill = cutlass.Boolean(True)
                            eligible = cutlass.Boolean(True)
                            iter -= 1
                        else:
                            if t == 0:
                                cute.arch.atomic_cas(s.header.iterator + 2, cmp=cutlass.Int32(0), val=cutlass.Int32(2))
                            running = cutlass.Boolean(False)
                    else:
                        reconstruction_passes = cutlass.Int32(0)
                        l = leave[2]
                        denom = dir[l]
                        step = leave[0] if SaveLoss and basic[l] > 0. else basic[l] / denom
                        if implicit:
                            fresh = sub.slot[l] < 0
                            if not SaveLoss and fresh and has_offset:
                                running = _reserve_columns(s.header, sub, used, cutlass.Int32(1), inverse_capacity)
                            if running:
                                if list_support:
                                    lane = t % 32
                                    for base in cutlass.range(t - lane, d, Width):
                                        j = base + lane
                                        live = cutlass.Boolean(False)
                                        if j < d:
                                            live = dir[j] != 0.
                                        mask = cute.arch.vote_ballot_sync(live)
                                        start = cutlass.Int32(0)
                                        if lane == 0 and mask != 0:
                                            start = cute.arch.atomic_add(support_count.iterator, cutlass.Int32(cute.arch.popc(mask)))
                                        start = cute.arch.shuffle_sync(start, 0) + _before_lane(mask, lane)
                                        if live and start < support_capacity:
                                            support[start] = j
                                for j in cutlass.range(t, d, Width):
                                    pivot[j] = subset_read(sub, l, j) / denom if sub.slot[j] >= 0 or j == l else cutlass.Float64(0)
                                cute.arch.sync_threads()
                                sparse_rows = list_support and support_count[0] <= support_capacity and support_count[0] * 4 < d
                                for k in cutlass.range(t // 32, used + cutlass.Int32(fresh), Width // 32):
                                    added = k == used
                                    j = l if added else sub.original[k]
                                    v = pivot[j]
                                    if not added and v == 0.:
                                        if t % 32 == 0:
                                            inverse_entry(sub, l, k, v)
                                    else:
                                        count = support_count[0] if sparse_rows and not added else d
                                        for z in cutlass.range(t % 32, count, 32):
                                            a = support[z] if sparse_rows and not added else z
                                            if added or a == l or dir[a] != 0.:
                                                old = cutlass.Float64(a == j) if added else inverse_entry(sub, a, k)
                                                inverse_entry(sub, a, k, v if a == l else old - dir[a] * v)
                                if fresh:
                                    if t == 0:
                                        sub.slot[l] = used
                                        sub.original[used] = l
                                    used += 1
                        else:
                            for j in cutlass.range(t, d, Width):
                                pivot[j] = inv[l * pitch + j] / denom
                            cute.arch.sync_threads()
                            lanes = 4 if local else 32
                            for a in cutlass.range(t // lanes, d, Width // lanes):
                                if dir[a] != 0. or a == l:
                                    for j in cutlass.range(t % lanes, d, lanes):
                                        inv[a * pitch + j] = pivot[j] if a == l else inv[a * pitch + j] - dir[a] * pivot[j]
                        if running:
                            for a in cutlass.range(t, d, Width):
                                basic[a] = step if a == l else basic[a] - step * dir[a]
                                if a == l:
                                    basis[a] = pick[1]
                                loss[a] += pick[0] * pivot[a]
                            cute.arch.sync_threads()
        if t == 0:
            if blocks > 1:
                _signal_price(pricing.request, g, -1)
            cute.arch.atomic_add(s.header.iterator + 3, iter)
            if iter == pivot_limit:
                cute.arch.atomic_cas(s.header.iterator + 2, cmp=cutlass.Int32(0), val=cutlass.Int32(3))
        # The full solve always starts cold and never feeds a retry.
        if cutlass.const_expr(cache is not None and cache.original_rows is not None):
            if wide:
                saved = cache
                wide_data = saved.wide
                for a in cutlass.range(t, d, Width):
                    roots[a] = a
                cute.arch.sync_threads()
                chunks = (d + 31) // 32
                lane = t % 32
                for tile in cutlass.range(t // 32, used * chunks, Width // 32):
                    k = tile // chunks
                    z = tile % chunks
                    a = 32 * z + lane
                    j = sub.original[k]
                    v = variable[col[j]]
                    value = inverse_entry(sub, a, k) if a < d else cutlass.Float64(0)
                    bits = cute.arch.vote_ballot_sync(value != 0.).bitcast(cutlass.Int32)
                    if lane == 0:
                        wide_data[7 * nv + 8 * v + z] = bits.bitcast(cutlass.Int32)
                    if a < d:
                        saved.winv[256 * v + a] = value
                    if value != 0. and a != j:
                        merge_labels(roots, a, j)
                for k in cutlass.range(t, used * (8 - chunks), Width):
                    colslot = k // (8 - chunks)
                    z = chunks + k % (8 - chunks)
                    wide_data[7 * nv + 8 * variable[col[sub.original[colslot]]] + z] = cutlass.Int32(0)
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    valid[a] = label_root(roots, a)
                    mapped[a] = cutlass.Int32(0)
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    cute.arch.atomic_add(mapped.iterator + valid[a], cutlass.Int32(1))
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    v = variable[col[a]]
                    cnt = mapped[valid[a]]
                    id = basis[a]
                    wide_data[v] = saved.round[0]
                    wide_data[nv + v] = variable[col[valid[a]]]
                    wide_data[2 * nv + v] = cnt
                    wide_data[3 * nv + v] = a
                    wide_data[4 * nv + v] = _basis_mask(q, mapping, id) if id < q.mixed_count[0] else 0
                    wide_data[5 * nv + v] = sub.slot[a] >= 0
                    _save_row(q, cache, variable, n, v, id, basic[a], loss[a])
            if not SaveLoss:
                if local:
                    for k in cutlass.range(t, d * d, Width):
                        cache.inverse[64 * variable[col[k // d]] + k % d] = inv[(k // d) * pitch + k % d]
                    if t < d:
                        var = variable[col[t]]
                        id = basis[t]
                        cache.epoch[var] = cache.round[0]
                        cache.dimension[var] = d
                        cache.head[var] = variable[col[0]]
                        cache.index[var] = t
                        _save_row(q, cache, variable, n, var, id, basic[t], loss[t])
                    if t == 0:
                        cute.arch.atomic_add(cache.stats.iterator + 2, cutlass.Int32(iter))
        for a in cutlass.range(t, d, Width):
            _write_solution(q, x, variable[col[a]], loss[a], s.header.iterator + 2)
            if SaveLoss:
                rows.inverse[a] = loss[a]
        cute.arch.sync_threads()


@cute.kernel
def solve_spatial_groups(q, w, mapping, x, c, masks, backing, coefficient_words, pricing):
    """Direct route keeps the partition and solve in one cooperative grid."""
    if w.header[2] == 0:
        _partition(q, w, mapping, x, c, masks, backing, coefficient_words, None, pricing)


@cute.kernel
def run_components(q: Input, w: Work, mapping: cute.Tensor, x: cute.Tensor,
                   c: Compact, backing: cute.Tensor, coefficient_words: cutlass.Int64,
                   cache: BasisCache, pricing: PricingWorkspace):
    groups, rows, spill = _component_table(q, w, c, backing, coefficient_words)
    if w.header[2] == 0 and groups.header[1] != 0:
        component_simplex(q, w, mapping, x, c, groups, rows, cache, pricing,
                          False, coefficient_words, spill)


@cute.jit
def dat_solve_prepared(q, w, mapping, x, c, masks, backing, coefficient_words,
                       cache, pricing, soft, status, stats, tolerance, stream):
    """Solve the prepared components, then certify the published displacement."""
    grid, block = [Groups, 1, 1], [Width, 1, 1]
    if cutlass.const_expr(cache is None):
        solve_spatial_groups(q, w, mapping, x, c, masks, backing, coefficient_words, pricing).launch(
            grid=grid, block=block, cooperative=True, stream=stream)
    else:
        run_components(q, w, mapping, x, c, backing, coefficient_words, cache, pricing).launch(
            grid=grid, block=block, cooperative=True, stream=stream)
        finish_components(w, c, backing).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.jit
def price_rigid(q, w, c, x, mapping, masks, backing, stream):
    simplex(q, w, c, x, mapping, masks, backing, False, True).launch(
        grid=[1, 1, 1], block=[Width, 1, 1], stream=stream)


@cute.jit
def price_grid(q, w, c, x, mapping, masks, backing, cache, blocks: cutlass.Int32, stream):
    simplex(q, w, c, x, mapping, masks, backing, cache is None, False).launch(
        grid=[blocks, 1, 1], block=[Width, 1, 1], cooperative=True, stream=stream)


@cute.jit
def certify_and_publish(q, w, x, soft, status, stats, tolerance, workers, stream):
    block = [Width, 1, 1]
    certify(q, w, x, status, tolerance).launch(grid=[min(32, workers), 1, 1], block=block, stream=stream)
    publish(q, w, x, soft, status, stats).launch(
        grid=[min(workers, cute.ceil_div(q.points + 9, Width)), 1, 1], block=block, stream=stream)
