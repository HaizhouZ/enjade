"""Deterministic pivot selection and bounded update of the distributed inverse."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Int32, Int64, Integer, Pointer
from cutlass.utils import SmemAllocator
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.device.common import block_any
from enjade.backend.device.spec import Addressable
from enjade.solver.hybrid_dat.selection.common import before_lane, first_lane
from enjade.solver.hybrid_dat.simplex.components import (
    SpatialGroups,
    SpatialRows,
    SubsetInverse,
)
from enjade.solver.hybrid_dat.simplex.spec import (
    INT_MAX,
    TERMS,
    Groups,
    N,
    ResidentColumns,
    SimplexSpec,
    Width,
)

Index = int | Integer
Scalar = float | Float
Candidate = tuple[Float, Index, Index]
Nominees = tuple[Addressable, Addressable, Addressable]


@common_kernel
@cute.jit
def choose(a: Candidate, b: Candidate, minimize: Constexpr[bool]) -> Candidate:
    """Break ties in the original constraint order."""
    prefer = b[0] < a[0] if minimize else b[0] > a[0]
    value, row, owner = a
    if prefer or (b[0] == a[0] and b[1] < a[1]):
        value, row, owner = b
    return value, row, owner


@common_kernel
@cute.jit
def winning_lanes(
    tied: Integer, bit: Integer, key: Integer, minimize: Constexpr[bool]
) -> Integer:
    active = (tied & bit) != 0
    if cutlass.const_expr(minimize):
        best = cute.arch.warp_redux_sync(
            key if active else cutlass.Uint32(0xFFFFFFFF), "umin"
        )
    else:
        best = cute.arch.warp_redux_sync(key if active else cutlass.Uint32(0), "umax")
    return cute.arch.vote_ballot_sync(active and key == best)


@common_kernel
@cute.jit
def ranked_warp(c: Candidate, minimize: Constexpr[bool]) -> Candidate:
    """Rank nonnegative FP64 scores by high word, low word and original row ID."""
    value, row, owner = c
    tied = cute.arch.vote_ballot_sync(row != INT_MAX)
    one = cutlass.Uint32(1)
    bit = one << cutlass.Uint32(cute.arch.thread_idx()[0] % 32)
    if tied != 0:
        if (tied & (tied - one)) != 0:
            bits = cutlass.Float64(value).bitcast(cutlass.Uint64)
            high = cutlass.Uint32(bits >> cutlass.Uint64(32)) & cutlass.Uint32(
                0x7FFFFFFF
            )
            tied = winning_lanes(tied, bit, high, minimize)
            if (tied & (tied - one)) != 0:
                low = cutlass.Uint32(bits & cutlass.Uint64(0xFFFFFFFF))
                tied = winning_lanes(tied, bit, low, minimize)
            if (tied & (tied - one)) != 0:
                tied = winning_lanes(tied, bit, cutlass.Uint32(row), True)
        lane = first_lane(tied)
        value = cute.arch.shuffle_sync(value, lane)
        row = cute.arch.shuffle_sync(row, lane)
        owner = cute.arch.shuffle_sync(owner, lane)
    else:
        value = cutlass.Float64(1.0e300 if minimize else -1.0)
        row, owner = cutlass.Int32(INT_MAX), cutlass.Int32(-1)
    return value, row, owner


@common_kernel
@cute.jit
def allocate_nominees(mem: SmemAllocator) -> Nominees:
    layout = cute.make_layout((Width // 32,))
    return (
        mem.allocate_tensor(cutlass.Float64, layout, 8),
        mem.allocate_tensor(cutlass.Int32, layout, 4),
        mem.allocate_tensor(cutlass.Int32, layout, 4),
    )


@common_kernel
@cute.jit
def zip_nominees(
    choices: Nominees,
) -> tuple[Candidate, Candidate, Candidate, Candidate]:
    """Read a candidate per warp from the three shared arrays."""
    scores, ids, owners = choices
    return (
        (scores[0], ids[0], owners[0]),
        (scores[1], ids[1], owners[1]),
        (scores[2], ids[2], owners[2]),
        (scores[3], ids[3], owners[3]),
    )


@common_kernel
@cute.jit
def group_best(c: Candidate, choices: Nominees, minimize: Constexpr[bool]) -> Candidate:
    t = cute.arch.thread_idx()[0]
    value, row, owner = ranked_warp(c, minimize)
    scores, ids, owners = choices
    if t % 32 == 0:
        warp = t // 32
        scores[warp], ids[warp], owners[warp] = value, row, owner
    cute.arch.sync_threads()
    candidates = zip_nominees(choices)
    best = candidates[0]
    best = choose(best, candidates[1], minimize)
    best = choose(best, candidates[2], minimize)
    best = choose(best, candidates[3], minimize)
    return best


@common_kernel
@cute.jit
def select_exchange(
    d: Index,
    direction: CuteTensorLike,
    second: CuteTensorLike,
    basic: CuteTensorLike,
    pick: Candidate,
    alt: Candidate,
    leave: Candidate,
    other: Candidate,
    nominees: Nominees,
) -> tuple[Index, Index, bool | Boolean]:
    """Try the two axis blockers first, then walk the boundary if necessary."""
    t = cute.arch.thread_idx()[0]
    vertex = (cutlass.Float64(-1), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
    x, y, face = leave[0], cutlass.Float64(0), leave[2]
    f0, f1 = leave[2], other[2]
    aa, ab, ba, bb = direction[f0], second[f0], direction[f1], second[f1]
    det = aa * bb - ab * ba
    certified = cutlass.Boolean(False)
    if (
        f0 != f1
        and det > 1.0e-10
        and bb * pick[0] >= ba * alt[0]
        and aa * alt[0] >= ab * pick[0]
    ):
        cx = (basic[f0] * bb - ab * basic[f1]) / det
        cy = (aa * basic[f1] - ba * basic[f0]) / det
        bad = cx <= 1.0e-12 or cy <= 1.0e-12
        for a in cutlass.range(t, d, Width):
            bad |= direction[a] * cx + second[a] * cy - basic[a] > 2.0e-13
        certified = not block_any(bad)
        if certified:
            if abs(ba) > abs(aa):
                f0, f1 = f1, f0
            vertex = (cx * pick[0] + cy * alt[0], f0 * d + f1, f0)

    hop = cutlass.Int32(0)
    walk = not certified
    while walk and hop <= d:
        dx = -second[face] / direction[face]
        walk = pick[0] * dx + alt[0] > 0.0
        if walk:
            hit = (cutlass.Float64(1.0e300), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
            for a in cutlass.range(t, d + 1, Width):
                if a != face:
                    u, v, rhs = (
                        cutlass.Float64(-1),
                        cutlass.Float64(0),
                        cutlass.Float64(0),
                    )
                    if a < d:
                        u, v, rhs = direction[a], second[a], basic[a]
                    den = u * dx + v
                    if den > 1.0e-12:
                        rem = rhs - u * x - v * y
                        hit = choose(
                            hit, (max(cutlass.Float64(0), rem) / den, a, a), True
                        )
            hit = group_best(hit, nominees, True)
            cute.arch.sync_threads()
            walk = hit[1] != INT_MAX and hit[2] != d
            if walk:
                x += dx * hit[0]
                y += hit[0]
                first, last = face, hit[2]
                if abs(direction[last]) > abs(direction[first]):
                    first, last = last, first
                if x > 1.0e-12 and y > 1.0e-12 and abs(direction[first]) > 1.0e-10:
                    abs_active = (
                        abs(
                            second[last]
                            - direction[last] * second[first] / direction[first]
                        )
                        > 1.0e-10
                    )
                    if abs_active:
                        vertex = choose(
                            vertex,
                            (x * pick[0] + y * alt[0], first * d + last, first),
                            False,
                        )
                face = hit[2]
                walk = direction[face] > 1.0e-10
        hop += 1
    gain1, gain2 = leave[0] * pick[0], other[0] * alt[0]
    first, last = cutlass.Int32(-1), cutlass.Int32(-1)
    if vertex[1] != INT_MAX and vertex[0] > max(gain1, gain2) + 1.0e-12:
        first, last = vertex[2], vertex[1] % d
    return first, last, gain2 > gain1


@common_kernel
@cute.jit
def inverse_rank_two(
    old: Scalar, d1: Scalar, d2: Scalar, p1: Scalar, p2: Scalar
) -> Float:
    return cute.math.fma(-d1, p1, cute.math.fma(-d2, p2, old))


@common_kernel
@cute.jit
def read_relaxed(array: Addressable, j: Index) -> Integer:
    return cute.arch.load(array.iterator + j, cutlass.Int32, sem="relaxed", scope="gpu")


@common_kernel
@cute.jit
def group_root(parent: Addressable, i: Integer) -> Integer:
    # Each successful link decreases the parent index.
    root = read_relaxed(parent, i)
    while root != i:
        i = root
        root = read_relaxed(parent, i)
    return i


@common_kernel
@cute.jit
def join_component(parent: Addressable, a: Integer, b: Integer) -> Integer:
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


@common_kernel
@cute.jit
def warp_sum(value: Integer, lane: Index) -> Integer:
    for k in cutlass.range_constexpr(5):
        step = 1 << k
        prior = cute.arch.shuffle_sync_up(value, step, mask_and_clamp=0)
        if lane >= step:
            value += prior
    return value


@common_kernel
@cute.jit
def inverse_entry(
    inv: SubsetInverse, row: Index, k: Index, write: Scalar | None = None
) -> Float:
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


@common_kernel
@cute.jit
def subset_read(inv: SubsetInverse, row: Index, column: Index) -> Float:
    k = inv.slot[column]
    value = cutlass.Float64(row == column)
    if k >= 0:
        value = inverse_entry(inv, row, k)
    return value


@common_kernel
@cute.jit
def spatial_local_column(columns: CuteTensorLike, size: Index, compact: Index) -> Index:
    lo = 0
    hi = size
    while lo < hi:
        mid = (lo + hi) // 2
        if columns[mid] < compact:
            lo = mid + 1
        else:
            hi = mid
    return lo


@common_kernel
@cute.jit
def pricing_blocks(count: Index, width: Index, groups: Index, group: Index) -> Index:
    blocks = cutlass.Int32(1)
    if width <= ResidentColumns and groups < Groups:
        available = (Groups - 1 - group) // groups + 1
        blocks = min(available, 1 + max(0, count - 1) // 2048)
    return blocks


@common_kernel
@cute.jit
def price_bounds(
    best: Candidate, loss: Float, cap: Float, row: Index, n: Index, owner: Index
) -> Candidate:
    if -loss > 1.0e-10:
        best = choose(best, (cutlass.Float64(-loss), row, owner), False)
    if loss - cap > 1.0e-10:
        best = choose(best, (cutlass.Float64(loss - cap), row + n, owner), False)
    return best


@common_kernel
@cute.jit
def simplex_previous(
    backing: CuteTensorLike,
    version: CuteTensorLike,
    valid: CuteTensorLike,
    n: Index,
    p: Index,
    a: Index,
    old_rows: Index,
    added: Index = -1,
    leave: Index = -1,
) -> Float:
    """A newly added column starts as the unit vector of the leaving row."""
    value = cutlass.Float64(0.0)
    if p == added:
        value = cutlass.Float64(a == leave)
    elif a < old_rows and p < valid[a]:
        value = backing[(cutlass.Int32(version[a]) * n + a) * n + p]
    return value


@common_kernel
@cute.jit
def reserve_columns(
    header: Addressable, inv: SubsetInverse, used: Index, count: Index, capacity: Index
) -> bool | Boolean:
    """Reserve a contiguous range for all new inverse columns in this exchange."""
    t, d = cute.arch.thread_idx()[0], inv.dimension
    if t == 0:
        start = cute.arch.atomic_add(header.iterator + 4, cutlass.Int32(count * d))
        for i in cutlass.range(count):
            inv.offset[used + i] = start + i * d
    cute.arch.sync_threads()
    fits = cutlass.Int64(inv.offset[used]) + count * d <= capacity
    if not fits and t == 0:
        cute.arch.atomic_cas(
            header.iterator + 2, cmp=cutlass.Int32(0), val=cutlass.Int32(1)
        )
    return fits


@common_kernel
@cute.jit
def exchange_weight(
    sub: SubsetInverse,
    face: CuteTensorLike,
    scale: CuteTensorLike,
    j: Index,
    i: Index,
    coupled: Index,
    pair: bool | Boolean,
    off01: Scalar,
    off10: Scalar,
) -> Float:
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


@common_kernel
@cute.jit
def component_ids(
    r: SpatialRows, n: Index, groups: Addressable, index: Addressable, ng: Addressable
) -> None:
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
                index[j] = cutlass.Uint16(total + before_lane(mask, t))
            total += cutlass.Int32(cute.arch.popc(mask))
        if t == 0:
            ng[0] = total
    cute.arch.sync_threads()
    for j in cutlass.range(t, n, Width):
        groups[j] = index[cutlass.Int32(groups[j])]
    cute.arch.sync_threads()


@common_kernel
@cute.jit
def component_ranks(
    r: SpatialRows,
    n: Index,
    groups: Addressable,
    index: Addressable,
    widths: Addressable,
    ng: Index,
    warps: Constexpr[int],
) -> None:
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
        peers = cute.arch.match_sync(cutlass.Uint32(0xFFFFFFFF), g, kind="any")
        leader, prior = first_lane(peers), cutlass.Int32(0)
        if g < ng and lane == leader:
            prior = cutlass.Int32(widths[warps * g + warp])
            widths[warps * g + warp] = cutlass.Uint16(
                prior + cutlass.Int32(cute.arch.popc(peers))
            )
        prior = cute.arch.shuffle_sync(prior, leader)
        if j < n:
            index[j] = cutlass.Uint16(prior + before_lane(peers, lane))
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


@common_kernel
@cute.jit
def row_peers(r: SpatialRows, i: Index, end: Index, ng: Index) -> tuple[Index, Integer]:
    # Every lane participates, including the sentinel lanes of a partial tile.
    # A transient active mask can elect multiple writers for the same offset.
    group = ng
    if i < end:
        group = r.group[cutlass.Int32(r.cols[i])]
    return group, cute.arch.match_sync(cutlass.Uint32(0xFFFFFFFF), group, kind="any")


@common_kernel
@cute.jit
def spatial_table_words(n: Index, m: Index) -> Integer:
    pitch = (cutlass.Int64(m) + 31) & cutlass.Int64(-32)
    return SimplexSpec.table_words(Int64(n), Int64(pitch))


@common_kernel
@cute.jit
def spatial_header_words(n: Index) -> Integer:
    return SimplexSpec.header_words(Int64(n), Int32(n > N))


@common_kernel
@cute.jit
def spatial_rows_fit(n: Index, m: Index) -> bool | Boolean:
    wide_words = cutlass.Int64(5) * n if n > N else cutlass.Int64(0)
    return (
        n <= 65535
        and spatial_header_words(n) + wide_words + spatial_table_words(n, m)
        <= 2 * N * N
    )


@common_kernel
@cute.jit
def vectors(
    ptr: Pointer, length: Index, count: Constexpr[int]
) -> tuple[Addressable, ...]:
    """Split contiguous storage into equal vectors during kernel tracing."""
    layout = cute.make_layout((length,))
    return tuple(cute.make_tensor(ptr + i * length, layout) for i in range(count))


@common_kernel
@cute.jit
def spatial_rows_view(
    backing: Addressable,
    n: Index,
    m: Index,
    spill: bool | Boolean,
    external: Addressable | None = None,
) -> tuple[SpatialGroups, SpatialRows]:
    """The packed rows occupy the tail of the workspace unless spilled."""
    words = cutlass.Int64(cute.size(backing))
    header_words = spatial_header_words(n)
    wide_words = cutlass.Int64(5) * n if n > N else cutlass.Int64(0)
    pitch = cutlass.Int32((m + 31) & -32)
    groups_ptr = cute.recast_ptr(backing.iterator, dtype=cutlass.Int32)
    groups = SpatialGroups(
        SimplexSpec(), cute.make_tensor(groups_ptr, cute.make_layout((5,)))
    )
    headers = vectors(groups_ptr + 5, n, 10)
    vector_ptr = backing.iterator + header_words
    inverse_ptr = vector_ptr + wide_words
    inverse_words = words - header_words - wide_words
    required = spatial_table_words(n, m)
    values_ptr = backing.iterator + (words - required)
    if not spill:
        inverse_words -= required
    if cutlass.const_expr(external is not None):
        assert external is not None
        values_ptr = external.iterator
    vector_work = cute.make_tensor(vector_ptr, cute.make_layout((wide_words,)))
    inverse = cute.make_tensor(inverse_ptr, cute.make_layout((inverse_words,)))
    values = cute.make_tensor(values_ptr, cute.make_layout((TERMS * pitch,)))
    rhs, scale = vectors(values_ptr + TERMS * pitch, pitch, 2)
    cols_ptr = cute.recast_ptr(values_ptr + (TERMS + 2) * pitch, dtype=cutlass.Uint16)
    cols = cute.make_tensor(cols_ptr, cute.make_layout((TERMS * pitch,)))
    count_ptr = cute.recast_ptr(cols_ptr + TERMS * pitch, dtype=cutlass.Int32)
    count, raw, order = vectors(count_ptr, pitch, 3)
    offsets = cute.make_tensor(
        count_ptr + 3 * pitch, cute.make_layout((Groups * (Width // 32) * n,))
    )
    rows = SpatialRows(
        SimplexSpec(),
        headers[0],
        headers[1],
        headers[2],
        headers[3],
        headers[4],
        headers[5],
        headers[6],
        headers[7],
        headers[8],
        headers[9],
        vector_work,
        inverse,
        values,
        rhs,
        scale,
        cols,
        count,
        raw,
        order,
        offsets,
        pitch,
        inverse_words,
    )
    return groups, rows


@common_kernel
@cute.jit
def number_groups(
    r: SpatialRows,
    n: Index,
    s: SpatialGroups,
    groups: Addressable,
    index: Addressable,
    widths: Addressable,
) -> None:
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
            cs = warp_sum(width, lane)
            invsum = warp_sum(width * width, lane)
            if g < ng:
                r.col_begin[g] = cutlass.Int32(cols + cs - width)
                r.inverse_begin[g] = cutlass.Int32(
                    min(inv + invsum - width * width, cutlass.Uint32(2 * N * N))
                )
            cols += cute.arch.shuffle_sync(cs, 31)
            inv += cute.arch.shuffle_sync(invsum, 31)
        if tid == 0:
            ng_active = ng > 1 or n > N
            if ng_active:
                s.header[1] = (
                    1 if cutlass.Int64(inv) <= r.inverse_words else (2 if n > N else 0)
                )
    cute.arch.sync_threads()
    if s.header[1] == 2:
        for g in cutlass.range(tid, ng, Width):
            r.inverse_begin[g] = 0


@common_kernel
@cute.jit
def load_price_row(
    rows: SpatialRows, row: Index, columns: CuteTensorLike, values: CuteTensorLike
) -> tuple[Integer, Float, Float]:
    count = rows.count[row]
    for h in cutlass.range_constexpr(cute.size(columns)):
        if h < count:
            k = h * rows.pitch + row
            columns[h], values[h] = cutlass.Int32(rows.cols[k]), rows.values[k]
    return count, rows.rhs[row], rows.scale[row]


@common_kernel
@cute.jit
def scan_price_rows(
    rows: SpatialRows,
    group: Index,
    loss: CuteTensorLike | None,
    rank: Index,
    blocks: Index,
) -> Candidate:
    """The first scan at the upper corner has no basis losses."""
    t = cute.arch.thread_idx()[0]
    best = (cutlass.Float64(1.0e-10), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
    for i in cutlass.range(rank * Width + t, rows.counts[group], blocks * Width):
        row = rows.order[rows.row_begin[group] + i]
        v = rows.rhs[row]
        if cutlass.const_expr(loss is not None):
            assert loss is not None
            for k in cutlass.range(rows.count[row]):
                j = k * rows.pitch + row
                v -= rows.values[j] * loss[cutlass.Int32(rows.cols[j])]
        v *= rows.scale[row]
        if v > 1.0e-10:
            best = choose(best, (v, rows.raw[row], row), False)
    return best


@common_kernel
@cute.jit
def price_flag(flags: Pointer, index: Index) -> Integer:
    return cute.arch.load(flags + index, cutlass.Int32, sem="acquire", scope="gpu")


@common_kernel
@cute.jit
def signal_price(flags: Pointer, index: Index, epoch: Index) -> None:
    cute.arch.store(flags + index, cutlass.Int32(epoch), sem="release", scope="gpu")


@common_kernel
@cute.jit
def window(data: Addressable, start: Index, length: Index) -> Addressable:
    return cute.make_tensor(data.iterator + start, cute.make_layout((length,)))


@common_kernel
@cute.jit
def as_ints(data: Addressable, start: Index, length: Index) -> Addressable:
    ptr = cute.recast_ptr(data.iterator + start, dtype=cutlass.Int32)
    return cute.make_tensor(ptr, cute.make_layout((length,)))
