"""Cooperative dual simplex for the packed spatial DAT inequalities."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float64, Int32, Int64, Integer, Pointer, Uint64
from cutlass.utils import SmemAllocator
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    LaunchConfig,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.common import block_any, grid_sync
from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays, view
from enjade.core.geometry.features.common import grid_stride
from enjade.solver.hybrid_dat.admission.common import column, publish_result
from enjade.solver.hybrid_dat.admission.components import Publication
from enjade.solver.hybrid_dat.admission.spec import AdmissionSpec
from enjade.solver.hybrid_dat.selection.common import (
    before_lane,
    first_lane,
    label_root,
    merge_labels,
)
from enjade.solver.hybrid_dat.simplex.common import (
    Candidate,
    Index,
    Scalar,
    allocate_nominees,
    as_ints,
    choose,
    exchange_weight,
    group_best,
    group_root,
    inverse_entry,
    inverse_rank_two,
    join_component,
    load_price_row,
    number_groups,
    price_bounds,
    price_flag,
    pricing_blocks,
    ranked_warp,
    reserve_columns,
    row_peers,
    scan_price_rows,
    select_exchange,
    signal_price,
    simplex_previous,
    spatial_header_words,
    spatial_local_column,
    spatial_rows_fit,
    spatial_rows_view,
    spatial_table_words,
    subset_read,
    vectors,
    warp_sum,
    window,
    zip_nominees,
)
from enjade.solver.hybrid_dat.simplex.components import (
    BasisCache,
    ColumnMap,
    Compact,
    Input,
    IterationState,
    PricingWorkspace,
    SpatialGroups,
    SpatialRows,
    SubsetInverse,
    TableArena,
    Work,
)
from enjade.solver.hybrid_dat.simplex.spec import (
    INT_MAX,
    TERMS,
    CompactColumns,
    Groups,
    N,
    ResidentColumns,
    SimplexSpec,
    Width,
)

CacheSlots = 5
RowCacheThreads = 64


RowCache = tuple[
    CuteTensorLike,
    CuteTensorLike,
    CuteTensorLike,
    CuteTensorLike,
    bool | Boolean,
    Index,
]
DIRECT_FIRST = 0
DIRECT_SUBSET = 1
DIRECT_EXPAND = 2
DIRECT_FALLBACK = 3
DIRECT_FULL = 4


@common_kernel
@cute.jit
def _cap(q: Input, j: Index) -> Float:
    value = cutlass.Float64(1)
    if j >= 9:
        value = cutlass.Float64(q.caps.load(j - 9))
    return value


@common_kernel
@cute.jit
def _cost(q: Input, j: Index) -> Float:
    """The objective weights follow the point bounds in the packed array."""
    return cutlass.Float64(q.caps.load(q.points + j))


@common_kernel
@cute.jit
def _column(q: Input, row: Index, k: Index) -> Integer:
    return 9 + column(q.owner_bases, row, k)


@common_kernel
@cute.jit
def raw_index(
    rank: Index, warps: Index, offset: GMemReadWrite[I32], masks: GMemReadWrite[U32]
) -> Integer:
    lo, hi = cutlass.Int32(0), warps
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if offset.load(mid) <= rank:
            lo = mid
        else:
            hi = mid
    bits = cutlass.Uint32(masks.load(lo))
    for _ in cutlass.range(rank - offset.load(lo)):
        bits &= bits - cutlass.Uint32(1)
    return 32 * lo + first_lane(bits)


@common_kernel
@cute.jit
def decode_to(
    q: Input,
    raw: Index,
    mapping: ColumnMap,
    columns: CuteTensorLike,
    values: CuteTensorLike,
    start: Index,
    pitch: Index,
    cache: RowCache | None = None,
) -> tuple[Integer, Scalar, Scalar, Integer]:
    """Contract fixed terms into the RHS and scatter only active coefficients."""
    rhs, scale, count = -q.bound.load(raw), cutlass.Float64(0), cutlass.Int32(0)
    signature = cutlass.Uint32(0)
    for k in cutlass.range_constexpr(TERMS):
        a = q.soft.load(k * q.mixed_count.load(0) + raw)
        if a != 0:
            j = _column(q, raw, k)
            if cutlass.const_expr(cache is None):
                rhs = cute.math.fma(a, _cap(q, j), rhs)
            else:
                rhs += a * _cap(q, j)
            col = mapping.columns.load(j)
            if col >= 0:
                store = True
                if cutlass.const_expr(cache is not None):
                    assert cache is not None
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
        scale = 1.0 / scale
    return count, rhs, scale, signature


@common_kernel
@cute.jit
def _pack_row(
    q: Input, mapping: ColumnMap, rows: SpatialRows, raw: Index, i: Index
) -> Integer:
    count, rhs, scale, _ = decode_to(
        q, raw, mapping, rows.cols, rows.values, i, rows.pitch
    )
    rows.raw[i], rows.count[i], rows.rhs[i], rows.scale[i] = raw, count, rhs, scale
    return count


@common_kernel
@cute.jit
def number_relaxed_columns(
    q: Input, w: Work, mapping: ColumnMap, x: GMemReadWrite[F32]
) -> None:
    """Assign column IDs in input order using one contiguous segment per warp."""
    t, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    warp, lane = t // 32, t % 32
    segment = block * 4 + warp
    segments = cute.arch.grid_dim()[0] * 4
    counts = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((4,)), 4)
    n = q.points + 9
    words = (n + 31) // 32
    start, end = words * segment // segments, words * (segment + 1) // segments
    total = cutlass.Int32(0)
    for word in cutlass.range(start, end):
        j = word * 32 + lane
        keep = cutlass.Boolean(False)
        if j < n:
            keep = (mapping.columns.load(j) & 2) != 0
        mask = cute.arch.vote_ballot_sync(keep)
        if j < n:
            value = _cap(q, j)
            x.store(cutlass.Float32(value), j)
            q.precise.store(value, j)
            rank = total + before_lane(cutlass.Uint32(mask), lane)
            mapping.columns.store(rank if keep else -1, j)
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
        w.best.store(cutlass.Float64(size), block)
    grid_sync()
    prefix = counts[warp]
    for b in cutlass.range(block):
        prefix += cutlass.Int32(w.best.load(b))
    for word in cutlass.range(start, end):
        j = 32 * word + lane
        if j < n:
            mapping_active = mapping.columns.load(j) >= 0
            if mapping_active:
                index = mapping.columns.load(j) + prefix
                mapping.columns.store(index, j)
                if index < N:
                    w.variable.store(j, index)
    if block == cute.arch.grid_dim()[0] - 1 and t == 0:
        w.header.store(prefix + cutlass.Int32(w.best.load(block)), 0)


@common_kernel
@cute.jit
def _close_row(
    q: Input, mapping: ColumnMap, row: Index
) -> tuple[bool | Boolean, bool | Boolean]:
    """Upper bound on approach when previously released columns can retreat."""
    pending = cutlass.Uint32(0)
    high = -q.bound.load(row)
    may_grow = cutlass.Boolean(False)
    if cutlass.const_expr(q.ids is not None):
        assert q.ids is not None
        packed = cutlass.Uint32(q.ids.load(row))
        mask = packed & cutlass.Uint32(0x3FFF)
        positive = packed >> cutlass.Uint32(16)
        bits = positive
        while bits != 0:
            k = first_lane(bits)
            j = _column(q, row, k)
            if (
                _cap(q, j) > 0.0
                and cute.arch.load(
                    mapping.address + j, cutlass.Int32, sem="relaxed", scope="gpu"
                )
                == 0
            ):
                pending |= cutlass.Uint32(1) << cutlass.Uint32(k)
            bits &= bits - cutlass.Uint32(1)
        if pending == 0:
            mask = cutlass.Uint32(0)
    else:
        mask = cutlass.Uint32(0x3FFF)
    while mask != 0:
        k = first_lane(mask)
        mask &= mask - cutlass.Uint32(1)
        a = q.soft.load(k * q.mixed_count.load(0) + row)
        if a != 0:
            j = _column(q, row, k)
            include = cutlass.Boolean(True)
            if a < 0:
                include = (
                    cute.arch.load(
                        mapping.address + j, cutlass.Int32, sem="relaxed", scope="gpu"
                    )
                    == 0
                )
                may_grow |= include
            elif cutlass.const_expr(q.ids is None):
                lane_active = _cap(q, j) > 0.0
                if lane_active:
                    pending |= cutlass.Uint32(1) << cutlass.Uint32(k)
            if include:
                product = cute.math.mul(
                    a, _cap(q, j), rounding=cute.math.RoundingMode.UP
                )
                high = cute.math.add(high, product, rounding=cute.math.RoundingMode.UP)
    changed = cutlass.Boolean(False)
    if high > 0:
        while pending != 0:
            k = first_lane(pending)
            j = _column(q, row, k)
            if (
                cute.arch.load(
                    mapping.address + j, cutlass.Int32, sem="relaxed", scope="gpu"
                )
                & 2
            ) == 0:
                old = cute.arch.atomic_or(mapping.address + j, cutlass.Int32(2))
                changed |= old == 0
            pending &= pending - cutlass.Uint32(1)
    return changed, high > 0 or not may_grow


@common_kernel
@cute.jit
def close_impl(q: Input, w: Work, mapping: ColumnMap) -> None:
    t, b = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    lane = t % 32
    settled = cutlass.Uint32(0)
    again = w.header.load(2) == 0
    bank = cutlass.Int32(0)
    while again:
        changed = cutlass.Boolean(False)
        strip = cutlass.Int32(0)
        for row in cutlass.range(b * Width + t, q.mixed_count.load(0), Groups * Width):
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
            w.candidate.store(cutlass.Int32(vote), bank + b)
        grid_sync()
        voted = cutlass.Boolean(False)
        if lane < Groups:
            voted = w.candidate.load(bank + lane) != 0
        again = cute.arch.vote_ballot_sync(voted) != 0
        if again and b == 0 and t == 0:
            w.header.store(1, 4)
        bank = Groups - bank


@common_kernel
@cute.jit
def select_impl(
    q: Input, w: Work, mapping: ColumnMap, masks: GMemReadWrite[U32]
) -> None:
    start = cute.arch.block_idx()[0] * Width + cute.arch.thread_idx()[0]
    m = q.mixed_count.load(0)
    if w.header.load(2) == 0 and w.header.load(0) != 0 and w.header.load(3) == 0:
        for row in cutlass.range(
            start, ((m + 31) // 32) * 32, cute.arch.grid_dim()[0] * Width
        ):
            keep = cutlass.Boolean(False)
            if row < m:
                maximum, live = -q.bound.load(row), cutlass.Boolean(False)
                for k in cutlass.range_constexpr(TERMS):
                    v = q.soft.load(k * m + row)
                    if v != 0:
                        j = _column(q, row, k)
                        full = v * _cap(q, j)
                        if mapping.columns.load(j) >= 0:
                            maximum += max(cutlass.Float64(0), full)
                            live = cutlass.Boolean(True)
                        else:
                            maximum += full
                keep = live and maximum > 0.0
            bits = cute.arch.vote_ballot_sync(keep)
            if row % 32 == 0:
                masks.store(bits.bitcast(cutlass.Int32), row // 32)


@common_kernel
@cute.jit
def scan_masks(
    q: Input,
    w: Work,
    masks: GMemReadWrite[U32],
    c: Compact,
    independent: Constexpr[bool] = False,
) -> None:
    """Exclusive block scan of one popcount per warp of original rows."""
    t = cute.arch.thread_idx()[0]
    lane, warp = t % 32, t // 32
    words = (q.mixed_count.load(0) + 31) // 32
    sums = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((4,)), 4)
    total = cutlass.Int32(0)
    # The subset masks are complete before column numbering starts.
    scan = cutlass.Boolean(True)
    if cutlass.const_expr(not independent):
        scan = w.header.load(0) != 0 and w.header.load(3) == 0
    if scan:
        for base in cutlass.range(0, words, Width):
            i = base + t
            count = cutlass.Int32(0)
            if i < words:
                count = cutlass.Int32(cute.arch.popc(cutlass.Uint32(masks.load(i))))
            inclusive = warp_sum(count, lane)
            if lane == 31:
                sums[warp] = inclusive
            cute.arch.sync_threads()
            offset = total + inclusive - count
            for h in cutlass.range_constexpr(4):
                if h < warp:
                    offset += sums[h]
                total += sums[h]
            if i < words:
                c.warp_offset.store(offset, i)
            cute.arch.sync_threads()
    if t == 0:
        c.kept.store(total, 0)


@common_kernel
@cute.jit
def _original_row(cache: BasisCache, row: Index) -> Index:
    return cache.original_rows.load(row)


@common_kernel
@cute.jit
def scatter_component_rows(
    r: SpatialRows, n: Index, m: Index, ng: Index, cache: BasisCache | None | bool
) -> None:
    """Preserve original row order across warp segments and number local columns."""
    t = cute.arch.block_idx()[0] * Width + cute.arch.thread_idx()[0]
    stride = Width * Groups
    segments = Groups * (Width // 32)
    segment, lane = t // 32, t % 32
    for j in cutlass.range(t, n, stride):
        r.columns[r.col_begin[r.group[j]] + r.index[j]] = j
    for i in cutlass.range(t, segments * ng, stride):
        r.offsets[i] = 0
    grid_sync()
    start, end = m * segment // segments, m * (segment + 1) // segments
    for base in cutlass.range(start, end, 32):
        i = base + lane
        g, peers = row_peers(r, i, end, ng)
        if g < ng and lane == first_lane(peers):
            r.offsets[g * segments + segment] += cutlass.Int32(cute.arch.popc(peers))
        cute.arch.sync_warp()
    grid_sync()
    for g in cutlass.range(segment, ng, segments):
        total = cutlass.Int32(0)
        for z in cutlass.range_constexpr(0, segments, 32):
            pos = g * segments + z + lane
            count = r.offsets[pos]
            inclusive = warp_sum(count, lane)
            r.offsets[pos] = total + inclusive - count
            total += cute.arch.shuffle_sync(inclusive, 31)
        if lane == 0:
            r.counts[g] = total
    grid_sync()
    if segment == 0:
        total = cutlass.Int32(0)
        for base in cutlass.range(0, ng, 32):
            g, count = base + lane, cutlass.Int32(0)
            if g < ng:
                count = r.counts[g]
            inclusive = warp_sum(count, lane)
            if g < ng:
                r.row_begin[g] = total + inclusive - count
            total += cute.arch.shuffle_sync(inclusive, 31)
    grid_sync()
    for first in cutlass.range(start, end, 32):
        i = first + lane
        g, peers = row_peers(r, i, end, ng)
        leader, base = first_lane(peers), cutlass.Int32(0)
        if g < ng and lane == leader:
            pos = g * segments + segment
            base = r.row_begin[g] + r.offsets[pos]
            r.offsets[pos] += cutlass.Int32(cute.arch.popc(peers))
        base = cute.arch.shuffle_sync(base, leader)
        if i < end:
            position = base + before_lane(peers, lane)
            r.order[position] = i
            # Only a working set can be revisited in a later round.
            if cutlass.const_expr(isinstance(cache, BasisCache)):
                assert isinstance(cache, BasisCache)
                cache.position.store(position, _original_row(cache, r.raw[i]))
            for k in cutlass.range(r.count[i]):
                col = k * r.pitch + i
                r.cols[col] = cutlass.Uint16(r.index[cutlass.Int32(r.cols[col])])
        cute.arch.sync_warp()


@common_kernel
@cute.jit
def partition_spatial(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    c: Compact,
    masks: GMemReadWrite[U32],
    s: SpatialGroups,
    r: SpatialRows,
    external: bool | Boolean,
    cache: BasisCache | None | bool,
    pricing: PricingWorkspace,
    Shared: Constexpr[bool],
) -> None:
    t, stride = grid_stride()
    n, m = w.header.load(0), c.kept.load(0)
    if t == 0:
        s.header[1] = 0
        s.header[2] = 0
        s.header[3] = 0
        s.header[4] = 0
    valid = (
        n >= 2
        and w.header.load(3) == 0
        and m != 0
        and (external or spatial_rows_fit(n, m))
    )
    if valid:
        for j in cutlass.range(t, n, stride):
            r.parent[j] = j
        if n > N:
            for j in cutlass.range(t, q.points + 9, stride):
                if mapping.columns.load(j) >= 0:
                    r.variable[mapping.columns.load(j)] = j
        grid_sync()
        for i in cutlass.range(t, m, stride):
            raw = raw_index(i, (q.mixed_count.load(0) + 31) // 32, c.warp_offset, masks)
            count = _pack_row(q, mapping, r, raw, i)
            # This thread owns the entire row until the union phase ends.
            a = cutlass.Int32(r.cols[i])
            for k in cutlass.range(1, count):
                a = join_component(r.parent, a, cutlass.Int32(r.cols[k * r.pitch + i]))
        grid_sync()
        for j in cutlass.range(t, n, stride):
            r.group[j] = group_root(r.parent, j)
        grid_sync()
        scratch = None
        if cutlass.const_expr(Shared):
            arena = SmemAllocator()
            scratch = (
                arena.allocate_tensor(cutlass.Uint16, cute.make_layout((4096,)), 2),
                arena.allocate_tensor(cutlass.Uint16, cute.make_layout((4096,)), 2),
                arena.allocate_tensor(cutlass.Uint16, cute.make_layout((4096,)), 2),
            )
        if cute.arch.block_idx()[0] == 0:
            if cutlass.const_expr(Shared):
                lane_active = n <= 4096
                if lane_active:
                    assert scratch is not None
                    number_groups(r, n, s, *scratch)
            if not Shared or n > 4096:
                # Row scatter reinitializes offsets after the grid barrier.
                ptr = cute.recast_ptr(r.offsets.iterator, dtype=cutlass.Uint16)
                number_groups(r, n, s, *vectors(ptr, n, 3))
        grid_sync()
        if s.header[1] != 0:
            scatter_component_rows(r, n, m, s.header[0], cache)
            cold = True
            if cutlass.const_expr(isinstance(cache, BasisCache)):
                assert isinstance(cache, BasisCache)
                cold = cache.round.load(0) <= 1
            prepare_prices(pricing, r, s.header[0], cold)


@common_kernel
@cute.jit
def prepare_prices(
    work: PricingWorkspace, rows: SpatialRows, groups: Index, cold: bool | Boolean
) -> None:
    b, t = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    if groups < Groups:
        if t == 0:
            work.request.store(0, b)
            work.completed.store(0, b)
        if cold:
            grid_sync()
            g, rank = b % groups, b // groups
            blocks = pricing_blocks(rows.counts[g], rows.widths[g], groups, g)
            if blocks > 1 and rank < blocks:
                best = scan_price_rows(rows, g, None, rank, blocks)
                work.value.store(best[0], b * Width + t)
                work.row.store(best[2], b * Width + t)


@common_kernel
@cute.jit
def merge_price(
    work: PricingWorkspace,
    rows: SpatialRows,
    best: Candidate,
    g: Index,
    groups: Index,
    blocks: Index,
    first: Index,
) -> Candidate:
    t = cute.arch.thread_idx()[0]
    for rank in cutlass.range(first, blocks):
        pos = (g + rank * groups) * Width + t
        row = work.row.load(pos)
        if row >= 0:
            best = choose(best, (work.value.load(pos), rows.raw[row], row), False)
    cute.arch.sync_threads()
    return best


@common_kernel
@cute.jit
def serve_price_rows(
    work: PricingWorkspace, rows: SpatialRows, g: Index, rank: Index, blocks: Index
) -> None:
    """Helper CTAs consume a new loss vector once per epoch. A negative epoch exits."""
    mem = SmemAllocator()
    command = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
    loss = mem.allocate_tensor(cutlass.Float64, cute.make_layout((ResidentColumns,)), 8)
    epoch = cutlass.Int32(0)
    b, t = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    while epoch >= 0:
        if t == 0:
            value = price_flag(work.requests, g)
            while value == epoch:
                value = price_flag(work.requests, g)
            command[0] = value
        cute.arch.sync_threads()
        epoch = command[0]
        if epoch >= 0:
            if t < rows.widths[g]:
                loss[t] = work.loss.load(g * ResidentColumns + t)
            cute.arch.sync_threads()
            best = scan_price_rows(rows, g, loss, rank, blocks)
            work.value.store(best[0], b * Width + t)
            work.row.store(best[2], b * Width + t)
            cute.arch.sync_threads()
            if t == 0:
                signal_price(work.completions, b, epoch)
            cute.arch.sync_threads()


@common_kernel
@cute.jit
def cooperative_price(
    work: PricingWorkspace,
    rows: SpatialRows,
    g: Index,
    groups: Index,
    loss: CuteTensorLike,
    blocks: Index,
    epoch: Index,
) -> Candidate:
    t = cute.arch.thread_idx()[0]
    if t < rows.widths[g]:
        work.loss.store(loss[t], g * ResidentColumns + t)
    cute.arch.sync_threads()
    if t == 0:
        signal_price(work.requests, g, epoch)
    best = scan_price_rows(rows, g, loss, 0, blocks)
    if t == 0:
        for rank in cutlass.range(1, blocks):
            index = g + rank * groups
            observed = price_flag(work.completions, index)
            while observed != epoch:
                observed = price_flag(work.completions, index)
    cute.arch.sync_threads()
    return merge_price(work, rows, best, g, groups, blocks, 1)


@common_kernel
@cute.jit
def _row_at_caps(q: Input, row: Index, mapping: ColumnMap) -> tuple[Scalar, Scalar]:
    """Evaluate the upper-bound candidate and the active row norm."""
    rhs, norm = -q.bound.load(row), cutlass.Float64(0)
    for k in cutlass.range_constexpr(TERMS):
        a = q.soft.load(k * q.mixed_count.load(0) + row)
        if a != 0.0:
            j = _column(q, row, k)
            rhs += a * _cap(q, j)
            if mapping.columns.load(j) >= 0:
                norm = max(norm, abs(a))
    return rhs, norm


@common_kernel
@cute.jit
def price_overflow(
    q: Input, raw: Index, mapping: ColumnMap, loss: CuteTensorLike
) -> Scalar:
    rhs, norm = _row_at_caps(q, raw, mapping)
    for k in cutlass.range_constexpr(TERMS):
        a = q.soft.load(k * q.mixed_count.load(0) + raw)
        if a != 0.0:
            col = mapping.columns.load(_column(q, raw, k))
            if col >= 0:
                rhs -= a * loss[col]
    return rhs / norm if norm > 0.0 else cutlass.Float64(0)


@common_kernel
@cute.jit
def spatial_first_pivot(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    masks: GMemReadWrite[U32],
) -> bool | Boolean:
    row = cute.arch.block_idx()[0] * Width + cute.arch.thread_idx()[0]
    lane = cute.arch.thread_idx()[0] % 32
    accepted = cutlass.Boolean(False)
    if (
        q.mixed_count.load(0) <= Groups * Width
        and w.header.load(0) > 0
        and w.header.load(3) == 0
    ):
        live = cutlass.Boolean(False)
        if row < q.mixed_count.load(0):
            live = (
                cutlass.Uint32(masks.load(row // 32)) & (cutlass.Uint32(1) << lane)
            ) != 0
        rhs = cutlass.Float64(0)
        scale = cutlass.Float64(0)
        if live:
            rhs, scale = _row_at_caps(q, row, mapping)
        scale = 1.0 / scale if scale > 0 else cutlass.Float64(0)
        violation = cutlass.Float64(rhs * scale)
        best = (
            (violation, row, row)
            if violation > 1.0e-10
            else (cutlass.Float64(-1), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
        )
        mem = SmemAllocator()
        scratch = allocate_nominees(mem)
        best = group_best(best, scratch, False)
        cute.arch.sync_threads()
        if cute.arch.thread_idx()[0] == 0:
            w.best.store(best[0], cute.arch.block_idx()[0])
            w.candidate.store(best[1], cute.arch.block_idx()[0])
        grid_sync()
        if row == 0:
            first = (cutlass.Float64(-1), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
            for b in cutlass.range(0, Groups):
                first = choose(
                    first,
                    (w.best.load(b), w.candidate.load(b), cutlass.Int32(0)),
                    False,
                )
            column = cutlass.Int32(-1)
            loss = cutlass.Float64(0)
            if first[1] != INT_MAX:
                _, mag = _row_at_caps(q, first[1], mapping)
                inv = 1.0 / mag
                leave = (
                    cutlass.Float64(1e300),
                    cutlass.Int32(INT_MAX),
                    cutlass.Int32(-1),
                )
                for k in cutlass.range(0, TERMS):
                    at = k * q.mixed_count.load(0) + first[1]
                    j = _column(q, first[1], k)
                    v = q.soft.load(at) * inv
                    if v > 1.0e-10:
                        mapping_active = mapping.columns.load(j) >= 0
                        if mapping_active:
                            leave = choose(leave, (_cost(q, j) / v, j, k), True)
                column = leave[1]
                if column != INT_MAX:
                    pivot = 1.0 / (
                        q.soft.load(leave[2] * q.mixed_count.load(0) + first[1]) * inv
                    )
                    loss = first[0] * pivot
                    if (
                        not cute.math.isfinite(loss)
                        or loss < 0.0
                        or loss > _cap(q, column)
                    ):
                        column = cutlass.Int32(INT_MAX)
            w.candidate.store(column, Groups)
            w.best.store(loss, Groups)
        grid_sync()
        column = w.candidate.load(Groups)
        loss = w.best.load(Groups)
        if column != INT_MAX:
            if column >= 0 and live:
                a = cutlass.Float64(0)
                for k in cutlass.range(0, TERMS):
                    at = k * q.mixed_count.load(0) + row
                    if _column(q, row, k) == column:
                        a += q.soft.load(at)
                violation = (rhs - a * loss) * scale
            failed = block_any(not cute.math.isfinite(violation) or violation > 1.0e-10)
            if cute.arch.thread_idx()[0] == 0:
                w.candidate.store(cutlass.Int32(failed), cute.arch.block_idx()[0])
            grid_sync()
            accepted = (
                cute.arch.vote_ballot_sync(
                    lane < Groups and w.candidate.load(lane) != 0
                )
                == 0
            )
            if accepted and row == 0:
                if column >= 0:
                    value = _cap(q, column) - loss
                    x.store(cutlass.Float32(value), column)
                    q.precise.store(value, column)
                w.header.store(cutlass.Int32(column >= 0), 1)
                w.header.store(1, 2)
    return accepted


@common_kernel
@cute.jit
def finish_status(w: Work, c: Compact, backing: TableArena) -> None:
    s = SpatialGroups(
        SimplexSpec(),
        cute.make_tensor(
            cute.recast_ptr(backing.base, dtype=cutlass.Int32),
            cute.make_layout((5,)),
        ),
    )
    if w.header.load(2) == 0:
        if s.header[1]:
            if not s.header[2]:
                w.header.store(s.header[3], 1)
                w.header.store(1, 2)
            elif w.header.load(0) > N:
                w.header.store(s.header[2], 3)
        elif w.header.load(0) > N:
            if not c.kept.load(0):
                w.header.store(1, 2)
            else:
                w.header.store(1, 3)


@common_kernel
@cute.jit
def finish_components(w: Work, c: Compact, backing: TableArena) -> None:
    finish_status(w, c, backing)


@common_kernel
@cute.jit
def pack_subset(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    c: Compact,
    masks: GMemReadWrite[U32],
    s: Addressable,
    rows: SpatialRows,
    table_fits: bool | Boolean,
) -> bool | Boolean:
    """Pack selected rows in native order; caller supplies allocated row tensors.

    s indexes groups, enabled, failed, steps, inverse_used. table_fits is
    computed from the same backing allocation and includes n*n inverse slots.
    """
    n = w.header.load(0)
    m = c.kept.load(0)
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
        for raw in cutlass.range(tid, q.mixed_count.load(0), stride):
            bits = cutlass.Uint32(masks.load(raw // 32))
            bit = cutlass.Uint32(1) << (raw % 32)
            if (bits & bit) != 0:
                i = c.warp_offset.load(raw // 32) + cute.arch.popc(bits & (bit - 1))
                _pack_row(q, mapping, rows, raw, i)
                rows.order[i] = i
    return ok


@common_kernel
@cute.jit
def spatial_subset(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    c: Compact,
    masks: GMemReadWrite[U32],
    backing: TableArena,
    tolerance: Float64,
    cache: BasisCache | None | bool,
    pricing: PricingWorkspace,
) -> None:
    t, stride = grid_stride()
    lane = t % 32
    row_count = q.mixed_count.load(0)
    if row_count <= 2 * Groups * Width:
        active = cutlass.Boolean(True)
        for pass_index in cutlass.range(2):
            if active:
                for raw in cutlass.range(t, ((row_count + 31) // 32) * 32, stride):
                    keep = False
                    if raw < row_count:
                        if pass_index == 0:
                            v, scale = -q.bound.load(raw), cutlass.Float64(0)
                            for h in cutlass.range_constexpr(TERMS):
                                a = q.soft.load(h * row_count + raw)
                                v += a
                                scale = max(scale, abs(a))
                            keep = v > 1.0e-10 * scale
                        else:
                            keep = (
                                cutlass.Uint32(masks.load(raw // 32))
                                & (cutlass.Uint32(1) << lane)
                            ) != 0
                        if keep:
                            for h in cutlass.range_constexpr(TERMS):
                                if q.soft.load(h * row_count + raw) > 0.0:
                                    j = _column(q, raw, h)
                                    cute.arch.atomic_or(
                                        mapping.address + j, cutlass.Int32(2)
                                    )
                    bits = cute.arch.vote_ballot_sync(keep)
                    if pass_index == 0 and lane == 0:
                        masks.store(bits.bitcast(cutlass.Int32), raw // 32)
                grid_sync()
                number_relaxed_columns(q, w, mapping, x)
                if cute.arch.block_idx()[0] == 0:
                    scan_masks(q, w, masks, c, True)
                grid_sync()
                n, m = w.header.load(0), c.kept.load(0)
                groups, rows = spatial_rows_view(
                    backing.tensor(), n, m, cutlass.Boolean(False)
                )
                s = groups.header
                table_fits = (
                    spatial_rows_fit(n, m)
                    and cutlass.Int64(n) * n <= rows.inverse_words
                )
                ok = pack_subset(q, w, mapping, c, masks, s, rows, table_fits)
                if ok:
                    grid_sync()
                    if w.header.load(0) != 0:
                        component_simplex(
                            q,
                            w,
                            mapping,
                            x,
                            c,
                            groups,
                            rows,
                            cache,
                            pricing,
                            True,
                            cutlass.Int64(0),
                            cutlass.Boolean(False),
                        )
                    grid_sync()
                    ok = w.header.load(0) == 0 or (s[2] == 0 and s[3] < 1024)
                if ok:
                    failed = False
                    for raw in cutlass.range(t, ((row_count + 31) // 32) * 32, stride):
                        violated = False
                        if raw < row_count:
                            omitted = (
                                cutlass.Uint32(masks.load(raw // 32))
                                & (cutlass.Uint32(1) << lane)
                            ) == 0
                            published, upper = -q.bound.load(raw), -q.bound.load(raw)
                            change, scale = cutlass.Float64(0), cutlass.Float64(0)
                            for h in cutlass.range_constexpr(TERMS):
                                j = _column(q, raw, h)
                                a = q.soft.load(h * row_count + raw)
                                if a != 0.0:
                                    published += a * x.load(j)
                                    if omitted:
                                        upper += a
                                        scale = max(scale, abs(a))
                                        if mapping.columns.load(j) >= 0:
                                            change += (
                                                a
                                                * rows.inverse[mapping.columns.load(j)]
                                            )
                            violated = (
                                not cute.math.isfinite(published)
                                or published > tolerance
                                or (omitted and upper - change > 1.0e-10 * scale)
                            )
                        missing = cute.arch.vote_ballot_sync(violated)
                        if missing != 0:
                            failed = True
                            if lane == 0:
                                masks.store(
                                    masks.load(raw // 32)
                                    | (missing.bitcast(cutlass.Int32)),
                                    raw // 32,
                                )
                    bad = block_any(failed)
                    if cute.arch.thread_idx()[0] == 0:
                        w.candidate.store(cutlass.Int32(bad), cute.arch.block_idx()[0])
                    grid_sync()
                    any_bad = (
                        cute.arch.vote_ballot_sync(
                            lane < cute.arch.grid_dim()[0]
                            and w.candidate.load(lane) != 0
                        )
                        != 0
                    )
                    if not any_bad:
                        if t == 0:
                            w.header.store(s[3] if w.header.load(0) != 0 else 0, 1)
                            w.header.store(2, 2)
                        active = cutlass.Boolean(False)
                    elif pass_index == 0:
                        for j in cutlass.range(t, q.points + 9, stride):
                            mapping.columns.store(0, j)
                        grid_sync()
                else:
                    active = cutlass.Boolean(False)
        if active or w.header.load(2) != 2:
            for j in cutlass.range(t, q.points + 9, stride):
                mapping.columns.store(0, j)


@common_kernel
@cute.jit
def _basis_mask(q: Input, mapping: ColumnMap, row: Index) -> Integer:
    mask = cutlass.Int32(0)
    for h in cutlass.range_constexpr(TERMS):
        if q.soft.load(h * q.mixed_count.load(0) + row) != 0:
            mapping_active = mapping.columns.load(_column(q, row, h)) >= 0
            if mapping_active:
                mask |= 1 << h
    return mask


@common_kernel
@cute.jit
def clear_structural_zeros(
    q: Input,
    rows: SpatialRows,
    mapping: ColumnMap,
    columns: CuteTensorLike,
    basis: Addressable,
    n: Index,
    d: Index,
    entering: Index,
    direction: CuteTensorLike,
    scratch: Addressable,
) -> None:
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
            if raw >= q.mixed_count.load(0):
                j = spatial_local_column(columns, d, (raw - q.mixed_count.load(0)) % n)
                cute.arch.atomic_add(degree + j, cutlass.Int32(1))
                cute.arch.atomic_exch(owner + j, a)
            elif raw >= 0:
                mask = cutlass.Uint32(_basis_mask(q, mapping, raw))
                while mask != 0:
                    h = first_lane(mask)
                    j = spatial_local_column(
                        columns, d, mapping.columns.load(_column(q, raw, h))
                    )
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


@common_kernel
@cute.jit
def _component_table(
    q: Input, w: Work, c: Compact, backing: TableArena, coefficient_words: Int64
) -> tuple[SpatialGroups, SpatialRows, bool | Boolean]:
    """Spill the packed table only into the unused tail of the coefficient buffer."""
    n, m = w.header.load(0), c.kept.load(0)
    required = spatial_table_words(n, m)
    live = cutlass.Int64(TERMS) * q.mixed_count.load(0)
    wide = cutlass.Int64(5) * n if n > N else cutlass.Int64(0)
    spill = (
        not spatial_rows_fit(n, m)
        and n <= 65535
        and spatial_header_words(n) + wide <= 2 * N * N
        and coefficient_words >= live + required
    )
    ptr = backing.base + (cutlass.Int64(backing.words) - required)
    if spill:
        ptr = q.coefficients + (coefficient_words - required)
    external = cute.make_tensor(ptr, cute.make_layout((required,)))
    groups, rows = spatial_rows_view(backing.tensor(), n, m, spill, external)
    return groups, rows, spill


@common_kernel
@cute.jit
def _partition(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    c: Compact,
    masks: GMemReadWrite[U32],
    backing: TableArena,
    coefficient_words: Int64,
    cache: BasisCache | None | bool,
    pricing: PricingWorkspace,
) -> None:
    if cute.arch.block_idx()[0] == 0:
        scan_masks(q, w, masks, c)
    grid_sync()
    single = cutlass.Boolean(False)
    if cutlass.const_expr(cache is None):
        # One warp of columns and at most one row per thread. The entire
        # restricted LP fits the local basis. Avoid union/find and scatter.
        single = (
            w.header.load(4) < 0
            and w.header.load(0) > 0
            and w.header.load(0) <= 32
            and c.kept.load(0) <= Width
        )
    solved = cutlass.Boolean(False)
    # For direct solves, skip the speculative one-pivot pass once the
    # free set exceeds one row's support. The component solve is exact.
    if not single and (cache is not None or w.header.load(0) <= TERMS):
        solved = spatial_first_pivot(q, w, mapping, x, masks)
    if not solved:
        groups, rows, spill = _component_table(q, w, c, backing, coefficient_words)
        if single:
            pack_subset(
                q, w, mapping, c, masks, groups.header, rows, cutlass.Boolean(True)
            )
        else:
            partition_spatial(
                q,
                w,
                mapping,
                c,
                masks,
                groups,
                rows,
                spill,
                cache,
                pricing,
                cache is not None,
            )
        if cutlass.const_expr(cache is None):
            grid_sync()
            if groups.header[1] != 0:
                component_simplex(
                    q,
                    w,
                    mapping,
                    x,
                    c,
                    groups,
                    rows,
                    None,
                    pricing,
                    False,
                    coefficient_words,
                    spill,
                )
            grid_sync()
            if cute.arch.block_idx()[0] == 0 and cute.arch.thread_idx()[0] == 0:
                finish_status(w, c, backing)


@common_kernel
@cute.jit
def full_prepare(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    c: Compact,
    masks: GMemReadWrite[U32],
    backing: TableArena,
    coefficient_words: Int64,
    cache: BasisCache | None | bool,
    pricing: PricingWorkspace,
) -> None:
    close_impl(q, w, mapping)
    grid_sync()
    if w.header.load(2) == 0:
        number_relaxed_columns(q, w, mapping, x)
        grid_sync()
        select_impl(q, w, mapping, masks)
        # The direct route partitions in the solve grid to keep its shared memory separate.
        if cutlass.const_expr(cache is not None):
            grid_sync()
            _partition(
                q, w, mapping, x, c, masks, backing, coefficient_words, cache, pricing
            )


@common_kernel
@cute.jit
def _mark_direct(
    q: Input,
    mapping: ColumnMap,
    masks: GMemReadWrite[U32],
    state: IterationState,
    initial: bool | Boolean,
) -> None:
    """Seed the movable columns and mark violated rows in original order."""
    t, stride = grid_stride()
    m = q.mixed_count.load(0)
    lane = t % 32
    for i in cutlass.range(t, ((m + 31) // 32) * 32, stride):
        keep = cutlass.Boolean(False)
        if i < m:
            if not initial:
                keep = (masks.load(i // 32) & (cutlass.Uint32(1) << lane)) != 0
            if not keep:
                touched = cutlass.Boolean(False)
                excess, scale = -q.bound.load(i), cutlass.Float64(0)
                for k in cutlass.range_constexpr(TERMS):
                    a = q.soft.load(k * m + i)
                    if a != 0.0:
                        j = _column(q, i, k)
                        # Bound the rise in this row if new columns retreat.
                        omit = cutlass.Boolean(False)
                        if not initial and a < 0.0:
                            omit = (
                                cute.arch.load(
                                    mapping.address + j,
                                    cutlass.Int32,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                                & 1
                            ) != 0
                            touched = touched or omit
                        if not omit:
                            excess = cute.math.fma(a, _cap(q, j), excess)
                        scale = max(scale, abs(a))
                keep = (initial or touched) and excess > 1.0e-10 * scale
            if keep:
                for k in cutlass.range_constexpr(TERMS):
                    if q.soft.load(k * m + i) > 0.0:
                        j = _column(q, i, k)
                        if _cap(q, j) > 0.0:
                            old = cute.arch.atomic_or(
                                mapping.address + j, cutlass.Int32(2)
                            )
                            if initial and old == 0:
                                cute.arch.atomic_add(
                                    state.address + 4, cutlass.Int32(1)
                                )
        bits = cute.arch.vote_ballot_sync(keep)
        if lane == 0:
            masks.store(bits, i // 32)
            if initial and bits != 0:
                cute.arch.atomic_add(
                    state.address + 3, cutlass.Int32(cute.arch.popc(bits))
                )


@common_kernel
@cute.jit
def direct_prepare(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    masks: GMemReadWrite[U32],
    state: IterationState,
) -> None:
    t, stride = grid_stride()
    mode = state.entries.load(1)
    if t < 5:
        w.header.store(0, t)
    for j in cutlass.range(t, q.points + 9, stride):
        flag = cutlass.Int32(0)
        if mode == DIRECT_EXPAND:
            # Bit zero is immutable during expansion. Bit one is ORed
            # by any row that needs the column in the reduced LP.
            flag = cutlass.Int32(mapping.columns.load(j) == INT_MAX)
        mapping.columns.store(flag, j)
    grid_sync()
    if mode != DIRECT_FALLBACK:
        _mark_direct(q, mapping, masks, state, mode == DIRECT_FIRST)
        grid_sync()
        if mode == DIRECT_FIRST:
            # Amortize certification and retry with at least a fourfold
            # row reduction. Prefer the full resident basis unless a tiny
            # LP can fit the warp shortcut or the basis would overflow.
            cols, kept = state.entries.load(4), state.entries.load(3)
            small = cols <= 32 and q.mixed_count.load(0) <= 1024
            restrict = kept * 4 < q.mixed_count.load(0) and (
                small or cols > ResidentColumns
            )
            mode = cutlass.Int32(DIRECT_SUBSET if restrict else DIRECT_FULL)
            if t == 0:
                state.entries.store(mode, 1)
    complete = mode == DIRECT_FULL or mode == DIRECT_FALLBACK
    if complete:
        close_impl(q, w, mapping)
        grid_sync()
    elif t == 0:
        w.header.store(-1, 4)
    number_relaxed_columns(q, w, mapping, x)
    if complete:
        grid_sync()
        select_impl(q, w, mapping, masks)


@common_kernel
@cute.jit
def direct_finish(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    masks: GMemReadWrite[U32],
    soft: GMemWrite[F32],
    status: GMemReadWrite[I32],
    stats: GMemWrite[I32],
    tolerance: Float64,
    state: IterationState,
    counts: GMemReadWrite[I32],
    handle: Uint64,
    publication: Publication,
) -> None:
    """Check all original rows before publishing. Only unfinished attempts repeat."""
    t, stride = grid_stride()
    mode = state.entries.load(1)
    trial = mode == DIRECT_SUBSET or mode == DIRECT_EXPAND
    lane = t % 32
    m = q.mixed_count.load(0)
    for i in cutlass.range(t, ((m + 31) // 32) * 32, stride):
        missing = cutlass.Boolean(False)
        if i < m:
            absent = trial and (masks.load(i // 32) & (cutlass.Uint32(1) << lane)) == 0
            d, exact = -q.bound.load(i), -q.bound.load(i)
            scale = cutlass.Float64(0)
            for k in cutlass.range_constexpr(TERMS):
                a = q.soft.load(k * m + i)
                if a != 0.0:
                    j = _column(q, i, k)
                    if j < q.points + 9:
                        d += a * cutlass.Float64(x.load(j))
                        if absent:
                            exact += a * q.precise.load(j)
                            scale = max(scale, abs(a))
                    else:
                        cute.arch.atomic_cas(
                            w.control + 3,
                            cmp=cutlass.Int32(0),
                            val=cutlass.Int32(4),
                        )
            invalid = not cute.math.isfinite(d) or d > tolerance
            missing = absent and (
                invalid or not cute.math.isfinite(exact) or exact > 1.0e-10 * scale
            )
            if missing and mode == DIRECT_SUBSET:
                # Only positive terms can retreat to repair a missing row.
                # The solve no longer reads mapping. Mark their columns for
                # a one-hop expansion on the next pass.
                for h in cutlass.range_constexpr(TERMS):
                    if q.soft.load(h * m + i) > 0.0:
                        cute.arch.atomic_exch(
                            mapping.address + _column(q, i, h), cutlass.Int32(INT_MAX)
                        )
            if invalid and not absent:
                cute.arch.atomic_cas(
                    w.control + 3, cmp=cutlass.Int32(0), val=cutlass.Int32(4)
                )
        bits = cute.arch.vote_ballot_sync(missing)
        if lane == 0 and bits != 0:
            masks.store(masks.load(i // 32) | (bits), i // 32)
            cute.arch.atomic_add(state.address + 2, cutlass.Int32(cute.arch.popc(bits)))
    for j in cutlass.range(t, q.points + 9, stride):
        if not (x.load(j) >= 0.0 and x.load(j) <= _cap(q, j)):
            cute.arch.atomic_cas(
                w.control + 3, cmp=cutlass.Int32(0), val=cutlass.Int32(5)
            )
    grid_sync()
    missed = state.entries.load(2)
    bad = w.header.load(3) != 0
    again = trial and (bad or missed != 0) and status.load(2) == 0
    grid_sync()
    if t == 0:
        counts.store(counts.load(mode) + (1), mode)
        if again:
            # Never re-solve an unchanged or failed subset. After one
            # expansion the only remaining route is the original full LP.
            expand = (
                mode == DIRECT_SUBSET
                and not bad
                and (missed + state.entries.load(3)) * 2 < m
            )
            state.entries.store(DIRECT_EXPAND if expand else DIRECT_FALLBACK, 1)
            state.entries.store(0, 2)
        set_conditional(handle, cutlass.Uint32(again))
    if not again:
        publish_result(
            q.points,
            w.header,
            x,
            soft,
            status,
            stats,
            publication,
        )


@common_kernel
@cute.jit
def subset_front(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    c: Compact,
    masks: GMemReadWrite[U32],
    backing: TableArena,
    soft: GMemWrite[F32],
    status: GMemReadWrite[I32],
    stats: GMemWrite[I32],
    tolerance: Float64,
    seed: GMemRead[I32] | None,
    cache: BasisCache | None | bool,
    pricing: PricingWorkspace,
    handle: Uint64,
    publication: Publication,
) -> None:
    t = cute.arch.block_idx()[0] * Width + cute.arch.thread_idx()[0]
    skip = cutlass.Boolean(False)
    if cutlass.const_expr(seed is not None):
        assert seed is not None
        skip = seed.load(q.points + 9) > Width
    if t == 0:
        for i in cutlass.range_constexpr(4):
            w.header.store(0, i)
        w.header.store(cutlass.Int32(skip), 4)
    for j in cutlass.range(t, q.points + 9, cute.arch.grid_dim()[0] * Width):
        value = cutlass.Int32(0)
        if cutlass.const_expr(seed is not None):
            skip_active = skip
            if skip_active:
                assert seed is not None
                value = seed.load(j)
        mapping.columns.store(value, j)
    grid_sync()
    if not skip:
        spatial_subset(q, w, mapping, x, c, masks, backing, tolerance, cache, pricing)
    grid_sync()
    complete = w.header.load(2) == 2
    if complete:
        publish_result(
            q.points,
            w.header,
            x,
            soft,
            status,
            stats,
            publication,
        )
    if t == 0:
        set_conditional(handle, cutlass.Uint32(not complete))


@common_kernel
@cute.jit
def _write_solution(
    q: Input, x: GMemReadWrite[F32], j: Index, loss: Scalar, error: Pointer
) -> None:
    cap = _cap(q, j)
    value = cap - loss
    if not cute.math.isfinite(value) or value < -1.0e-9 or value > cap + 1.0e-9:
        cute.arch.atomic_cas(error, cmp=cutlass.Int32(0), val=cutlass.Int32(5))
    value = min(cap, max(cutlass.Float64(0.0), value))
    x.store(cutlass.Float32(value), j)
    q.precise.store(value, j)


@common_kernel
@cute.jit
def simplex(
    q: Input,
    w: Work,
    c: Compact,
    x: GMemReadWrite[F32],
    mapping: ColumnMap,
    masks: GMemReadWrite[U32],
    backing: TableArena,
    compact: Constexpr[bool],
) -> None:
    # Each 160-byte packet holds scale, count, 14 coefficients and 14 local IDs.
    packets = w.packet_base
    packet_scale = cute.make_tensor(
        packets, cute.make_layout((2, Groups), stride=(Groups * 20, 20))
    )
    packet_count = cute.make_tensor(
        cute.recast_ptr(packets + 1, dtype=cutlass.Int32),
        cute.make_layout((2, Groups), stride=(Groups * 40, 40)),
    )
    packet_value = cute.make_tensor(
        packets + 2, cute.make_layout((2, Groups, TERMS), stride=(Groups * 20, 20, 1))
    )
    packet_col = cute.make_tensor(
        cute.recast_ptr(packets + 16, dtype=cutlass.Uint16),
        cute.make_layout((2, Groups, TERMS), stride=(Groups * 80, 80, 1)),
    )
    t = cute.arch.thread_idx()[0]
    lane, warp, block = t % 32, t // 32, cute.arch.block_idx()[0]
    n, m = w.header.load(0), c.kept.load(0)
    if n != 0 and w.header.load(3) == 0 and w.header.load(2) == 0:
        smem = SmemAllocator()
        limit = CompactColumns if compact else N
        cache_slots = 2 if compact else CacheSlots
        inverse = backing.tensor()
        if cutlass.const_expr(compact):
            inverse = smem.allocate_tensor(
                cutlass.Float64, cute.make_layout((2 * CompactColumns**2,)), 8
            )
        full_value = smem.allocate_tensor(
            cutlass.Float64,
            cute.make_layout((TERMS, RowCacheThreads), stride=(RowCacheThreads, 1)),
            8,
        )
        full_col = smem.allocate_tensor(
            cutlass.Uint16,
            cute.make_layout((TERMS, RowCacheThreads), stride=(RowCacheThreads, 1)),
            2,
        )
        loss, basic, direction, pivot = (
            smem.allocate_tensor(cutlass.Float64, cute.make_layout((limit,)), 8),
            smem.allocate_tensor(cutlass.Float64, cute.make_layout((limit,)), 8),
            smem.allocate_tensor(cutlass.Float64, cute.make_layout((limit,)), 8),
            smem.allocate_tensor(cutlass.Float64, cute.make_layout((limit,)), 8),
        )
        rank, active, slot, touched = (
            smem.allocate_tensor(cutlass.Int16, cute.make_layout((limit,)), 2),
            smem.allocate_tensor(cutlass.Int16, cute.make_layout((limit,)), 2),
            smem.allocate_tensor(cutlass.Int16, cute.make_layout((limit,)), 2),
            smem.allocate_tensor(cutlass.Int16, cute.make_layout((limit,)), 2),
        )
        basis = smem.allocate_tensor(cutlass.Int32, cute.make_layout((limit,)), 4)
        valid = smem.allocate_tensor(cutlass.Int16, cute.make_layout((limit,)), 2)
        version, changed = (
            smem.allocate_tensor(cutlass.Uint8, cute.make_layout((limit,)), 1),
            smem.allocate_tensor(cutlass.Uint8, cute.make_layout((limit,)), 1),
        )
        control = smem.allocate_tensor(cutlass.Int32, cute.make_layout((6,)), 4)
        entry_col = smem.allocate_tensor(cutlass.Int32, cute.make_layout((TERMS,)), 4)
        entry_value = smem.allocate_tensor(
            cutlass.Float64, cute.make_layout((TERMS,)), 8
        )
        entry_scale, gain = (
            smem.allocate_tensor(cutlass.Float64, cute.make_layout((1,)), 8),
            smem.allocate_tensor(cutlass.Float64, cute.make_layout((1,)), 8),
        )
        choices = allocate_nominees(smem)
        if t == 0:
            for i in cutlass.range_constexpr(6):
                control[i] = 0
        for i in cutlass.range(t, n, Width):
            loss[i], rank[i], slot[i], changed[i] = (
                0.0,
                cutlass.Int16(-1),
                cutlass.Int16(-1),
                cutlass.Uint8(0),
            )
        first, stride = block * Width + t, cute.arch.grid_dim()[0] * Width
        warps = (q.mixed_count.load(0) + 31) // 32
        available = cutlass.Int32(backing.words) - 2 * n * n
        cached_tail = min(available, max(0, m - cache_slots * stride))
        pitch = (min(m, cache_slots * stride) + 31) & ~31
        packed = TERMS * pitch * 10 <= (available - cached_tail) * 8
        tail = 2 * n * n
        values_base = tail + cached_tail
        values = window(backing.tensor(), values_base, TERMS * pitch)
        cols_ptr = cute.recast_ptr(
            values.iterator + TERMS * pitch, dtype=cutlass.Uint16
        )
        columns = cute.make_tensor(cols_ptr, cute.make_layout((TERMS * pitch,)))
        raw, count = local_arrays(2, (cache_slots,), cutlass.Int32)
        (signature,) = local_arrays(1, (cache_slots,), cutlass.Uint32)
        rhs, scale, score = local_arrays(3, (cache_slots,), cutlass.Float64)
        short_col = cute.make_rmem_tensor(
            cute.make_layout((cache_slots, 2)), cutlass.Int32
        )
        short_val = cute.make_rmem_tensor(
            cute.make_layout((cache_slots, 2)), cutlass.Float64
        )
        for k in cutlass.range_constexpr(cache_slots):
            i = first + k * stride
            raw[k], count[k], signature[k] = -1, 0, cutlass.Uint32(0)
            if i < m:
                raw[k] = raw_index(i, warps, c.warp_offset, masks)
                cache = (short_col, short_val, full_col, full_value, packed, k)
                count[k], rhs[k], scale[k], signature[k] = decode_to(
                    q, raw[k], mapping, columns, values, i, pitch, cache
                )
                score[k] = rhs[k] * scale[k]
        cute.arch.sync_threads()
        slots, active_count, iteration = (
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
        )
        repriced, repairs = cutlass.Boolean(False), cutlass.Int32(0)
        running = True
        while iteration < 1024 and running:
            best = (cutlass.Float64(1.0e-10), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
            for k in cutlass.range_constexpr(cache_slots):
                if raw[k] >= 0:
                    dirty = (
                        iteration != 0
                        and (cutlass.Uint32(control[2]) & signature[k]) != 0
                    )
                    if dirty:
                        d = rhs[k]
                        if count[k] <= 2:
                            d -= short_val[k, 0] * loss[short_col[k, 0]]
                            if count[k] == 2:
                                d -= short_val[k, 1] * loss[short_col[k, 1]]
                        elif packed:
                            i = first + k * stride
                            for h in cutlass.range(count[k]):
                                d -= (
                                    values[h * pitch + i]
                                    * loss[cutlass.Int32(columns[h * pitch + i])]
                                )
                        elif k == 0 and t < RowCacheThreads:
                            for h in cutlass.range(count[k]):
                                d -= (
                                    full_value[h, t]
                                    * loss[cutlass.Int32(full_col[h, t])]
                                )
                        else:
                            for h in cutlass.range_constexpr(TERMS):
                                a = q.soft.load(h * q.mixed_count.load(0) + raw[k])
                                if a != 0.0:
                                    j = _column(q, raw[k], h)
                                    if mapping.columns.load(j) >= 0:
                                        d -= a * loss[mapping.columns.load(j)]
                        score[k] = d * scale[k]
                    if score[k] > 1.0e-10:
                        best = choose(best, (score[k], raw[k], k * Width + t), False)
            for i in cutlass.range(first + cache_slots * stride, m, stride):
                row = raw_index(i, warps, c.warp_offset, masks)
                offset = i - cache_slots * stride
                stored = offset < cached_tail
                dirty = iteration == 0 or not stored
                if not dirty:
                    for h in cutlass.range_constexpr(TERMS):
                        a = q.soft.load(h * q.mixed_count.load(0) + row)
                        if a != 0.0:
                            j = _column(q, row, h)
                            if mapping.columns.load(j) >= 0:
                                changed_active = changed[mapping.columns.load(j)] != 0
                                if changed_active:
                                    dirty = True
                v = cutlass.Float64(0.0)
                if dirty:
                    v = cutlass.Float64(price_overflow(q, row, mapping, loss))
                    if stored:
                        backing.storage.store(v, tail + offset)
                else:
                    v = backing.storage.load(tail + offset)
                if v > 1.0e-10:
                    best = choose(best, (v, row, cache_slots * Width + t), False)
            for p in cutlass.range(first, slots, stride):
                j = cutlass.Int32(touched[p])
                best = price_bounds(
                    best,
                    loss[j],
                    _cap(q, w.variable.load(j)),
                    q.mixed_count.load(0) + j,
                    n,
                    cutlass.Int32(-1),
                )
            best = group_best(best, choices, False)
            bank = iteration % 2
            if cutlass.const_expr(compact):
                # Ordered rigid rows have one coefficient per endpoint.
                # The winning lane already holds both, in original order.
                if best[1] < q.mixed_count.load(0):
                    for k in cutlass.range_constexpr(cache_slots):
                        if best[2] == k * Width + t:
                            control[3], entry_scale[0] = count[k], scale[k]
                            for h in cutlass.range_constexpr(2):
                                if h < count[k]:
                                    entry_col[h] = short_col[k, h]
                                    entry_value[h] = short_val[k, h]
                cute.arch.sync_threads()
            else:
                if t == 0:
                    w.best.store(best[0], bank * Groups + block)
                    w.candidate.store(best[1], bank * Groups + block)
                if best[1] < q.mixed_count.load(0) and (best[2] % Width) // 32 == warp:
                    owner = best[2] % Width
                    if best[2] < RowCacheThreads:
                        nc = cute.arch.shuffle_sync(count[0], owner % 32)
                        sc = cute.arch.shuffle_sync(scale[0], owner % 32)
                        if lane == 0:
                            packet_count[bank, block], packet_scale[bank, block] = (
                                nc,
                                sc,
                            )
                        if lane < nc:
                            packet_col[bank, block, lane] = full_col[lane, owner]
                            packet_value[bank, block, lane] = full_value[lane, owner]
                    elif lane == 0:
                        nc, _, sc, _ = decode_to(
                            q,
                            best[1],
                            mapping,
                            packet_col[bank, block, None],
                            packet_value[bank, block, None],
                            0,
                            1,
                        )
                        packet_count[bank, block], packet_scale[bank, block] = nc, sc
                grid_sync()
            if w.header.load(3) != 0:
                running = False
            else:
                if warp == 0:
                    candidate = best
                    if cutlass.const_expr(not compact):
                        candidate = (
                            cutlass.Float64(1.0e-10),
                            cutlass.Int32(INT_MAX),
                            cutlass.Int32(-1),
                        )
                        if lane < cute.arch.grid_dim()[0]:
                            candidate = (
                                w.best.load(bank * Groups + lane),
                                w.candidate.load(bank * Groups + lane),
                                lane,
                            )
                        candidate = ranked_warp(candidate, False)
                        if candidate[1] < q.mixed_count.load(0):
                            if lane < packet_count[bank, candidate[2]]:
                                entry_col[lane] = cutlass.Int32(
                                    packet_col[bank, candidate[2], lane]
                                )
                                entry_value[lane] = packet_value[
                                    bank, candidate[2], lane
                                ]
                            if lane == 0:
                                control[3] = packet_count[bank, candidate[2]]
                                entry_scale[0] = packet_scale[bank, candidate[2]]
                    cute.arch.sync_warp()
                    if lane == 0:
                        control[4], gain[0] = candidate[1], candidate[0]
                        if candidate[1] != INT_MAX:
                            if candidate[1] >= q.mixed_count.load(0):
                                j = candidate[1] - q.mixed_count.load(0)
                                control[3], entry_scale[0] = 1, 1.0
                                entry_col[0] = j % n
                                entry_value[0] = 1.0 if j < n else -1.0
                            for h in cutlass.range(control[3]):
                                j = entry_col[h]
                                if rank[j] < 0:
                                    a = control[0]
                                    control[0] = a + 1
                                    valid[a], version[a], active[a], rank[j] = (
                                        cutlass.Int16(0),
                                        cutlass.Uint8(0),
                                        cutlass.Int16(j),
                                        cutlass.Int16(a),
                                    )
                                    basic[a] = _cost(q, w.variable.load(j))
                                    basis[a] = q.mixed_count.load(0) + j
                cute.arch.sync_threads()
                if control[4] == INT_MAX:
                    running = False
                else:
                    old_rows, active_count = active_count, control[0]
                    smallest = (
                        cutlass.Float64(1.0e300),
                        cutlass.Int32(INT_MAX),
                        cutlass.Int32(-1),
                    )
                    for a in cutlass.range(t, active_count, Width):
                        v = cutlass.Float64(0.0)
                        for h in cutlass.range(control[3]):
                            j = entry_col[h]
                            p = cutlass.Int32(slot[j])
                            coefficient = cutlass.Float64(active[a] == j)
                            if p >= 0:
                                coefficient = simplex_previous(
                                    inverse, version, valid, n, p, a, old_rows
                                )
                            v += coefficient * entry_value[h]
                        v *= entry_scale[0]
                        direction[a] = v
                        if v > 1.0e-10:
                            ratio = max(cutlass.Float64(0.0), basic[a]) / v
                            if ratio <= 1.0e300:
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
                        # Reconstruct and reprice once on every path. Accumulated
                        # loss can select a spurious entering row with no blocker.
                        if not repriced:
                            for a in cutlass.range(t, active_count, Width):
                                row_id = basis[a]
                                bound = cutlass.Float64(0)
                                if slot[cutlass.Int32(active[a])] >= 0:
                                    if row_id >= q.mixed_count.load(0):
                                        if row_id < q.mixed_count.load(0) + n:
                                            bound = _cap(
                                                q,
                                                w.variable.load(
                                                    row_id - q.mixed_count.load(0)
                                                ),
                                            )
                                    else:
                                        bound = q.bound.load(row_id)
                                        norm = cutlass.Float64(0)
                                        for h in cutlass.range_constexpr(TERMS):
                                            v = q.soft.load(
                                                h * q.mixed_count.load(0) + row_id
                                            )
                                            if v != 0.0:
                                                j = _column(q, row_id, h)
                                                col = mapping.columns.load(j)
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
                                    prev = simplex_previous(
                                        inverse, version, valid, n, p, a, old_rows
                                    )
                                    value = cute.math.fma(prev, direction[a], value)
                                j = cutlass.Int32(touched[p])
                                loss[j] = _cap(q, w.variable.load(j)) - value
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
                                w.header.store(2, 3)
                            running = False
                    else:
                        repriced = cutlass.Boolean(False)
                        l, before = control[5], slots
                        slots = control[1]
                        step = basic[l] / direction[l]
                        for p in cutlass.range(t, slots, Width):
                            v = simplex_previous(
                                inverse, version, valid, n, p, l, old_rows, before, l
                            )
                            pivot[p] = v / direction[l]
                        cute.arch.sync_threads()
                        # One warp owns each inverse row. Readers use the old bank
                        # until the next pricing barrier publishes all updated rows.
                        for a in cutlass.range(
                            block * (Width // 32) + warp,
                            active_count,
                            cute.arch.grid_dim()[0] * (Width // 32),
                        ):
                            if direction[a] != 0.0 or a == l:
                                for p in cutlass.range(lane, slots, 32):
                                    was = simplex_previous(
                                        inverse,
                                        version,
                                        valid,
                                        n,
                                        p,
                                        a,
                                        old_rows,
                                        before,
                                        l,
                                    )
                                    inverse[
                                        ((1 - cutlass.Int32(version[a])) * n + a) * n
                                        + p
                                    ] = (
                                        pivot[p]
                                        if a == l
                                        else was - direction[a] * pivot[p]
                                    )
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
                                cute.arch.atomic_or(
                                    control.iterator + 2,
                                    cutlass.Int32(cutlass.Uint32(1) << (j % 32)),
                                )
                            loss[j] = v
                        cute.arch.sync_threads()
                        iteration += 1
        if block == 0:
            if t == 0:
                w.header.store(iteration - repairs, 1)
                w.header.store(cutlass.Int32(iteration < 1024), 2)
                if iteration == 1024:
                    w.header.store(3, 3)
            for i in cutlass.range(t, n, Width):
                _write_solution(q, x, w.variable.load(i), loss[i], w.control + 3)


@common_kernel
@cute.jit
def _generic(pointer: Pointer) -> Pointer:
    """Keep CUDA's run-time selection between CTA storage and global spill space."""
    ptr = cutlass.Pointer(pointer, dtype=pointer.dtype).tospace(0)
    return cute.make_ptr(pointer.dtype, ptr)


@common_kernel
@cute.jit
def _save_row(
    q: Input,
    cache: BasisCache,
    variable: CuteTensorLike,
    n: Index,
    v: Index,
    row: Index,
    basic: Scalar,
    loss: Scalar,
) -> None:
    # Negative tags encode the original variable and the side of its bound.
    k = row - q.mixed_count.load(0)
    cache.row.store(
        _original_row(cache, row)
        if k < 0
        else -1 - variable[k % n] - (q.points + 9 if k >= n else 0),
        v,
    )
    cache.basic.store(basic, v)
    cache.loss.store(loss, v)


@common_kernel
@cute.jit
def _restore_row(
    q: Input,
    cache: BasisCache,
    rows: SpatialRows,
    mapping: ColumnMap,
    order: CuteTensorLike,
    g: Index,
    m: Index,
    n: Index,
    v: Index,
    check_mask: Constexpr[bool],
) -> Integer:
    old, nv = cache.row.load(v), q.points + 9
    row = cutlass.Int32(-1)
    if old < 0:
        tag = -1 - old
        j = mapping.columns.load(tag % nv)
        if j >= 0:
            row = q.mixed_count.load(0) + j + (n if tag >= nv else 0)
    else:
        lo = cache.position.load(old) - rows.row_begin[g]
        if lo >= 0 and lo < m:
            raw = rows.raw[order[lo]]
            valid = _original_row(cache, raw) == old
            if cutlass.const_expr(check_mask):
                valid = valid and _basis_mask(q, mapping, raw) == cache.wide.load(
                    4 * nv + v
                )
            if valid:
                row = raw
    return row


@common_kernel
@cute.jit
def component_simplex(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    c: Compact,
    s: SpatialGroups,
    rows: SpatialRows,
    cache: BasisCache | None | bool,
    pricing: PricingWorkspace,
    SaveLoss: Constexpr[bool],
    coefficient_words: Int64,
    spill: bool | Boolean,
) -> None:
    t, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    n = w.header.load(0)
    variable_ptr = _generic(w.variables)
    if n > N:
        variable_ptr = _generic(rows.variable.iterator)
    variable = cute.make_tensor(variable_ptr, cute.make_layout((n,)))
    limit = 64
    entries = 3072 if SaveLoss else limit * (limit + 1) + 5 * limit
    mem = SmemAllocator()
    storage = mem.allocate_tensor(cutlass.Float64, cute.make_layout((entries,)), 8)
    nominees = allocate_nominees(mem)
    support_capacity = 256
    support = mem.allocate_tensor(
        cutlass.Int32, cute.make_layout((1 if SaveLoss else 256,)), 4
    )
    support_count = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
    chosen_values = mem.allocate_tensor(cutlass.Float64, cute.make_layout((TERMS,)), 8)
    chosen_scale = mem.allocate_tensor(cutlass.Float64, cute.make_layout((1,)), 8)
    chosen_cols = mem.allocate_tensor(cutlass.Int32, cute.make_layout((TERMS,)), 4)
    chosen_count = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
    roots, valid, mapped = (
        mem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 if SaveLoss else 256,)), 4
        ),
        mem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 if SaveLoss else 256,)), 4
        ),
        mem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 if SaveLoss else 256,)), 4
        ),
    )
    restored_count, begin_slot = (
        mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4),
        mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4),
    )
    blocks = cutlass.Int32(1)
    if cutlass.const_expr(not SaveLoss):
        groups_active = s.header[0] < Groups
        if groups_active:
            group, rank = block % s.header[0], block // s.header[0]
            blocks = pricing_blocks(
                rows.counts[group], rows.widths[group], s.header[0], group
            )
            if rank > 0 and rank < blocks:
                serve_price_rows(pricing, rows, group, rank, blocks)
    for g in cutlass.range(block, s.header[0], Groups):
        d, m = rows.widths[g], rows.counts[g]
        start = rows.col_begin[g]
        col = window(rows.columns, start, d)
        order = window(rows.order, rows.row_begin[g], m)
        local = d <= limit
        width = d if SaveLoss else (limit if local else d)
        pitch = limit + 1 if local else d
        shared = _generic(storage.iterator)
        vector_base = shared
        if 36 * d > 8 * entries:
            vector_base = _generic(rows.vector_work.iterator + 5 * start)
        basic = cute.make_tensor(vector_base + width, cute.make_layout((width,)))
        pivot = cute.make_tensor(vector_base + 3 * width, cute.make_layout((width,)))
        basis = as_ints(pivot, width, d)
        # Select the resident vectors independently of the basis spill.
        resident_dir = (
            cache is not None and not SaveLoss and 36 * d > 8 * entries and d <= entries
        )
        dir_address = (
            cutlass.Pointer(shared).toint()
            if resident_dir
            else cutlass.Pointer(vector_base + 2 * width).toint()
        )
        loss_address = (
            cutlass.Pointer(shared + d).toint()
            if resident_dir and 2 * d <= entries
            else cutlass.Pointer(vector_base).toint()
        )
        vector_layout = cute.make_layout((width,))
        dir = cute.make_tensor(
            cute.make_ptr(cutlass.Float64, dir_address), vector_layout
        )
        loss = cute.make_tensor(
            cute.make_ptr(cutlass.Float64, loss_address), vector_layout
        )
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
            live = cutlass.Int64(TERMS) * q.mixed_count.load(0)
            end = coefficient_words
            if spill:
                end -= spatial_table_words(n, c.kept.load(0))
            if end - live > inverse_capacity:
                overflow = _generic(q.coefficients + live)
                inverse_capacity = end - live
        slots = _generic(rows.parent.iterator + start)
        originals = _generic(rows.index.iterator + start)
        offsets = (
            cute.recast_ptr(
                _generic(rows.vector_work.iterator + 5 * start + 4 * d),
                dtype=cutlass.Int32,
            )
            + d
        )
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
                slots = _generic(
                    cute.recast_ptr(storage.iterator + 5 * d, dtype=cutlass.Int32)
                )
                originals, offsets = slots + d, slots + 2 * d
                capacity = (entries - 512 - 7 * d - 96) // d
                hot = shared + 7 * d + 96
        layout = cute.make_layout((d,))
        sub = SubsetInverse(
            SimplexSpec(),
            d,
            capacity,
            cute.make_tensor(slots, layout),
            cute.make_tensor(originals, layout),
            cute.make_tensor(offsets, layout),
            cute.make_tensor(hot, cute.make_layout((entries,))),
            cute.make_tensor(overflow, cute.make_layout((inverse_capacity,))),
            cutlass.Boolean(has_offset),
        )
        used = cutlass.Int32(0)
        for a in cutlass.range(t, d, Width):
            if implicit:
                sub.slot[a] = -1
            loss[a] = cutlass.Float64(0)
            basic[a] = _cost(q, variable[col[a]])
            basis[a] = q.mixed_count.load(0) + col[a]
        if not implicit:
            for i in cutlass.range(t, d * d, Width):
                inv[(i // d) * pitch + i % d] = cutlass.Float64(i // d == i % d)
        nv = q.points + 9
        if cutlass.const_expr(isinstance(cache, BasisCache) and not SaveLoss):
            assert isinstance(cache, BasisCache)
            if local and cache.round.load(0) > 1:
                bad = False
                saved_row = 0
                if t < d:
                    var = variable[col[t]]
                    bad = (
                        cache.epoch.load(var) != cache.round.load(0) - 1
                        or cache.dimension.load(var) != d
                        or cache.head.load(var) != variable[col[0]]
                        or cache.index.load(var) != t
                    )
                    if not bad:
                        saved_row = _restore_row(
                            q, cache, rows, mapping, order, g, m, n, var, False
                        )
                        bad = saved_row < 0
                if not block_any(bad):
                    if t < d:
                        var = variable[col[t]]
                        basis[t] = saved_row
                        basic[t] = cache.basic.load(var)
                        loss[t] = cache.loss.load(var)
                    for k in cutlass.range(t, d * d, Width):
                        inv[(k // d) * pitch + k % d] = cache.inverse.load(
                            64 * variable[col[k // d]] + k % d
                        )
                    if t == 0:
                        cute.arch.atomic_add(cache.statistics, cutlass.Int32(1))
                elif t == 0:
                    cute.arch.atomic_add(cache.statistics + 1, cutlass.Int32(1))
            # roots, valid, mapped, restored_count and begin_slot are CTA shared
            if wide and cache.round.load(0) > 1:
                cw = cache.wide
                for a in cutlass.range(t, d, Width):
                    v = variable[col[a]]
                    roots[a] = (
                        cw.load(nv + v) if cw.load(v) == cache.round.load(0) - 1 else -1
                    )
                    mapped[a] = -1
                    if roots[a] >= 0:
                        mapped[a] = _restore_row(
                            q, cache, rows, mapping, order, g, m, n, v, True
                        )
                cute.arch.sync_threads()
                scratch_int = cute.recast_ptr(storage.iterator, dtype=cutlass.Int32)
                present_ptr = scratch_int + 2 * entries - 8 * d
                present = cute.make_tensor(present_ptr, cute.make_layout((8 * d,)))
                leader = cute.make_tensor(present_ptr - d, cute.make_layout((d,)))
                buckets = cutlass.Int32(
                    1 << (32 - cute.arch.clz(cutlass.Uint32(2 * d - 1)))
                )
                tags, heads = vectors(present_ptr, buckets, 2)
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
                            prev = cute.arch.atomic_cas(
                                tags.iterator + bucket, cmp=cutlass.Int32(-1), val=root
                            )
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
                    if dir[a] != 0.0:
                        old = cw.load(3 * nv + variable[col[a]])
                        bit = cutlass.Int32(cutlass.Uint32(1) << (old % 32))
                        cute.arch.atomic_or(
                            present.iterator + 8 * leader[a] + old // 32, bit
                        )
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    cnt = cutlass.Int32(0)
                    if dir[a] != 0.0:
                        for z in cutlass.range_constexpr(8):
                            cnt += cutlass.Int32(
                                cute.arch.popc(
                                    cutlass.Uint32(present[8 * leader[a] + z])
                                )
                            )
                    valid[a] = cutlass.Int32(
                        cnt > 0 and cnt == cw.load(2 * nv + variable[col[a]])
                    )
                cute.arch.sync_threads()
                lane = t % 8
                changed = True
                while changed:
                    changed = False
                    for j in cutlass.range(t // 8, d, Width // 8):
                        keep = True
                        if (
                            valid[j] == 0
                            and dir[j] != 0.0
                            and cw.load(5 * nv + variable[col[j]]) != 0
                        ):
                            deps = cutlass.Uint32(
                                cw.load(7 * nv + 8 * variable[col[j]] + lane)
                            )
                            keep = (
                                deps & ~cutlass.Uint32(present[8 * leader[j] + lane])
                            ) == 0
                        mask = cutlass.Uint32(255) << (t % 32 - lane)
                        yes = cute.arch.vote_ballot_sync(keep, mask)
                        if lane == 0:
                            remove = dir[j] != 0.0 and ((yes >> (t % 32)) & 255) != 255
                            pivot[j] = cutlass.Float64(remove)
                            changed = changed or remove
                    cute.arch.sync_threads()
                    for j in cutlass.range(t, d, Width):
                        if pivot[j] != 0.0:
                            old = cw.load(3 * nv + variable[col[j]])
                            dir[j] = 0.0
                            bits = ~(cutlass.Uint32(1) << (old % 32))
                            cute.arch.atomic_and(
                                present.iterator + 8 * leader[j] + old // 32,
                                cutlass.Int32(bits),
                            )
                    changed = block_any(changed)
                next_item, first, negative = vectors(present_ptr, d, 3)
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
                            active = (
                                dir[j] != 0.0
                                and cw.load(5 * nv + variable[col[j]]) != 0
                            )
                        match_key = root if active else -1
                        peers = cute.arch.match_sync(
                            cutlass.Uint32(0xFFFFFFFF), match_key, kind="any"
                        )
                        later = peers & (cutlass.Uint32(0xFFFFFFFE) << t)
                        tail = first[root] if active else -1
                        cute.arch.sync_warp()
                        if active:
                            next_item[j] = (
                                base + first_lane(later) if later != 0 else tail
                            )
                            if t == first_lane(peers):
                                first[root] = j
                        cute.arch.sync_warp()
                        base -= 32
                cute.arch.sync_threads()
                for a in cutlass.range(t, d, Width):
                    va = variable[col[a]]
                    dual = (
                        cutlass.Float64(0.0)
                        if dir[a] != 0.0 and cw.load(5 * nv + va) != 0
                        else _cost(q, va)
                    )
                    if roots[a] >= 0 and valid[a] == 0:
                        j = first[leader[a]]
                        while j >= 0:
                            v = variable[col[j]]
                            dual = cute.math.fma(
                                cache.winv.load(256 * v + cw.load(3 * nv + va)),
                                _cost(q, v),
                                dual,
                            )
                            j = next_item[j]
                        if not (dual >= -1.0e-12):
                            cute.arch.atomic_exch(
                                negative.iterator + leader[a], cutlass.Int32(1)
                            )
                    pivot[a] = dual
                cute.arch.sync_threads()
                for j in cutlass.range(t, d, Width):
                    if valid[j] == 0 and dir[j] != 0.0 and negative[leader[j]] == 0:
                        valid[j] = 2
                cute.arch.sync_threads()
                if t < 32:
                    total = cutlass.Int32(0)
                    for base in cutlass.range(0, d, 32):
                        j = base + t
                        keep = cutlass.Boolean(False)
                        if j < d:
                            keep = (
                                valid[j] != 0
                                and cw.load(5 * nv + variable[col[j]]) != 0
                            )
                        keep_mask = cute.arch.vote_ballot_sync(keep)
                        if keep:
                            pos = total + before_lane(keep_mask, t)
                            sub.original[pos] = j
                        total += cutlass.Int32(cute.arch.popc(keep_mask))
                    if t == 0:
                        begin = cutlass.Int32(0)
                        if has_offset:
                            total_active = total != 0
                            if total_active:
                                begin = cute.arch.atomic_add(
                                    s.header.iterator + 4, total * d
                                )
                        begin_slot[0] = begin
                        overflowed = False
                        if has_offset:
                            overflowed = (
                                cutlass.Int64(begin + total * d) > inverse_capacity
                            )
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
                        value = cutlass.Float64(0.0)
                        if valid[a] != 0 and roots[a] == roots[j]:
                            value = cache.winv.load(
                                256 * variable[col[j]]
                                + cw.load(3 * nv + variable[col[a]])
                            )
                        inverse_entry(sub, a, k, value)
                for a in cutlass.range(t, d, Width):
                    if valid[a] != 0:
                        v = variable[col[a]]
                        basis[a] = mapped[a]
                        basic[a] = pivot[a] if valid[a] == 2 else cache.basic.load(v)
                        loss[a] = cache.loss.load(v)
        cute.arch.sync_threads()
        iter = cutlass.Int32(0)
        reconstruction_passes = cutlass.Int32(0)
        first_price = blocks > 1
        if cutlass.const_expr(isinstance(cache, BasisCache)):
            assert isinstance(cache, BasisCache)
            first_price = first_price and cache.round.load(0) <= 1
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
        columns = cute.make_rmem_tensor(
            cute.make_layout((cached_terms,)), cutlass.Int32
        )
        values = cute.make_rmem_tensor(
            cute.make_layout((cached_terms,)), cutlass.Float64
        )
        unit_cap, cached_rhs, cached_scale = (
            cutlass.Float64(0),
            cutlass.Float64(0),
            cutlass.Float64(0),
        )
        if cutlass.const_expr(SaveLoss):
            lane_active = t < d
            if lane_active:
                unit_cap = _cap(q, variable[t])
        one_row = short_rows and m <= Width
        if one_row and t < m:
            cached = t if SaveLoss else order[t]
            cached_id = rows.raw[cached]
            cached_count, cached_rhs, cached_scale = load_price_row(
                rows, cached, columns, values
            )
        second = window(storage, entries - 256, 256)
        pivot_limit = max(1024, 2 * d)
        running = cutlass.Boolean(True)
        while running and iter < pivot_limit:
            pick = (cutlass.Float64(1.0e-10), cutlass.Int32(INT_MAX), cutlass.Int32(-1))
            alt = third = pick
            if refill and not one_row:
                if first_price:
                    pick = merge_price(pricing, rows, pick, g, s.header[0], blocks, 0)
                    first_price = cutlass.Boolean(False)
                elif blocks > 1:
                    pricing_epoch += 1
                    pick = cooperative_price(
                        pricing, rows, g, s.header[0], loss, blocks, pricing_epoch
                    )
                else:
                    pick = scan_price_rows(rows, g, loss, 0, 1)
                cached, cached_id = pick[2], pick[1]
                if cached >= 0:
                    cached_count, cached_rhs, cached_scale = load_price_row(
                        rows, cached, columns, values
                    )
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
                    eligible = v > 1.0e-10
                if v > 1.0e-10:
                    pick = (v, cached_id, cached)
            for a in cutlass.range(t, d, Width):
                j = a if SaveLoss else col[a]
                cap = unit_cap if SaveLoss else _cap(q, variable[j])
                pick = price_bounds(
                    pick, loss[a], cap, q.mixed_count.load(0) + j, n, -1 - a
                )
            if wide:
                # Candidate records occupy two FP64 words: score and two int32s.
                rank_score = view(storage, (16,), offset=7 * d)
                rank_int = cute.make_tensor(
                    cute.recast_ptr(rank_score.iterator, dtype=cutlass.Int32),
                    cute.make_layout((32,)),
                )
                one = ranked_warp(pick, False)
                remaining = pick
                if remaining[1] == one[1]:
                    remaining = (
                        cutlass.Float64(0.0),
                        cutlass.Int32(INT_MAX),
                        cutlass.Int32(-1),
                    )
                two = ranked_warp(remaining, False)
                if t % 32 == 0:
                    index = 2 * (t // 32)
                    rank_score[2 * index] = one[0]
                    rank_int[4 * index + 2], rank_int[4 * index + 3] = one[1], one[2]
                    rank_score[2 * (index + 1)] = two[0]
                    rank_int[4 * (index + 1) + 2], rank_int[4 * (index + 1) + 3] = (
                        two[1],
                        two[2],
                    )
                cute.arch.sync_threads()
                lane = t % 32
                index = lane % 8
                value, row_id, owner = (
                    rank_score[2 * index],
                    rank_int[4 * index + 2],
                    rank_int[4 * index + 3],
                )
                place = cutlass.Int32(0)
                for i in cutlass.range_constexpr(8):
                    other_value, other_id = rank_score[2 * i], rank_int[4 * i + 2]
                    place += cutlass.Int32(
                        other_id != INT_MAX
                        and (
                            other_value > value
                            or (other_value == value and other_id < row_id)
                        )
                    )
                for rank in cutlass.range_constexpr(3):
                    bits = cutlass.Uint32(
                        cute.arch.vote_ballot_sync(
                            lane < 8 and row_id != INT_MAX and place == rank
                        )
                    )
                    src = first_lane(bits) if bits != 0 else 0
                    candidate = (
                        cute.arch.shuffle_sync(value, src),
                        cute.arch.shuffle_sync(row_id, src),
                        cute.arch.shuffle_sync(owner, src),
                    )
                    if bits == 0:
                        candidate = (
                            cutlass.Float64(-1.0),
                            cutlass.Int32(INT_MAX),
                            cutlass.Int32(-1),
                        )
                    if rank == 0:
                        pick = candidate
                    elif rank == 1:
                        alt = candidate
                    else:
                        third = candidate
            else:
                pick = group_best(pick, nominees, False)
            if cutlass.const_expr(short_rows):
                cached_active = cached >= 0 and cached == pick[2]
                if cached_active:
                    chosen_count[0], chosen_scale[0] = cached_count, cached_scale
                    for h in cutlass.range_constexpr(cached_terms):
                        if h < cached_count:
                            chosen_cols[h], chosen_values[h] = columns[h], values[h]
                    for h in cutlass.range(cached_terms, cached_count):
                        at = h * rows.pitch + cached
                        chosen_cols[h], chosen_values[h] = (
                            cutlass.Int32(rows.cols[at]),
                            rows.values[at],
                        )
            cute.arch.sync_threads()
            if pick[1] == INT_MAX:
                running = not refill
                refill = cutlass.Boolean(True)
            else:
                exchanged = cutlass.Boolean(False)
                refill = cutlass.Boolean(False)
                iter += 1
                list_support = (
                    cache is not None and not SaveLoss and implicit and d > 1024
                )
                leave = (
                    cutlass.Float64(1.0e300),
                    cutlass.Int32(INT_MAX),
                    cutlass.Int32(-1),
                )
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
                    col_base, weight = cutlass.Int32(0), cutlass.Float64(0.0)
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
                        weight = (
                            (
                                cutlass.Float64(-1)
                                if entering[1] >= q.mixed_count.load(0) + n
                                else cutlass.Float64(1)
                            )
                            if r < 0
                            else rows.values[k]
                        )
                    ratio = (
                        cutlass.Float64(1.0e300),
                        cutlass.Int32(INT_MAX),
                        cutlass.Int32(-1),
                    )
                    tiles = (d + 31) // 32
                    third_dir = view(second, (256,), offset=-256)
                    for tile in cutlass.range(warp_in_side, tiles, warps_per_side):
                        a = tile * 32 + lane
                        v = cutlass.Float64(0.0)
                        for h in cutlass.range(length):
                            k = cute.arch.shuffle_sync(col_base, h)
                            weight_h = cute.arch.shuffle_sync(weight, h)
                            if a < d:
                                e = (
                                    sub.resident[-257 - k + a]
                                    if k <= -257
                                    else cutlass.Float64(a == -1 - k)
                                    if k < 0
                                    else sub.overflow[k + a]
                                )
                                v = cute.math.fma(e, weight_h, v)
                        if a < d:
                            v *= factor
                            if side == 0:
                                dir[a] = v
                            elif side == 1:
                                second[a] = v
                            else:
                                third_dir[a] = v
                            if v > 1.0e-10:
                                ratio = choose(
                                    ratio, (max(0.0, basic[a]) / v, basis[a], a), True
                                )
                        bits = cute.arch.vote_ballot_sync(v != 0.0)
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
                    intersect = (
                        h < tiles
                        and j < width
                        and j > 0
                        and (roots[8 * j + h] & roots[h]) != 0
                    )
                    hits = cute.arch.vote_ballot_sync(intersect)
                    overlap01 = (hits & 0xFF00) != 0
                    conflicts = 1 if hits & 0xFF0000 else 0
                    if (
                        cute.arch.vote_ballot_sync(
                            width == 3
                            and lane < tiles
                            and (roots[8 + lane] & roots[16 + lane]) != 0
                        )
                        != 0
                    ):
                        conflicts |= 2
                    leave = axis0
                    if axis0[1] != INT_MAX and axis1[1] != INT_MAX:
                        chosen, face, new_slot = local_arrays(3, (3,), cutlass.Int32)
                        pivot_scale, distance = local_arrays(2, (3,), cutlass.Float64)
                        coupled0, coupled1 = -1, -1
                        # Keep independent directions when at least two can advance.
                        accepted = cutlass.Int32(axis0[0] * pick[0] > 1.0e-12)
                        accepted |= cutlass.Int32(axis1[0] * alt[0] > 1.0e-12) << 1
                        third_ok = (
                            width == 3
                            and axis2[1] != INT_MAX
                            and axis2[0] * third[0] > 1.0e-12
                        )
                        independent = third_ok and (accepted & conflicts) == 0
                        if overlap01 or (
                            accepted != 3 and (accepted == 0 or not independent)
                        ):
                            coupled0, coupled1, prefer_alt = select_exchange(
                                d, dir, second, basic, pick, alt, axis0, axis1, nominees
                            )
                            accepted = 3 if coupled0 >= 0 else (2 if prefer_alt else 1)
                            independent = (
                                overlap01 and third_ok and (accepted & conflicts) == 0
                            )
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
                            off01, off10 = cutlass.Float64(0.0), cutlass.Float64(0.0)
                            if coupled0 >= 0:
                                axis0 = (axis0[0], axis0[1], coupled0)
                                axis1 = (axis1[0], axis1[1], coupled1)
                            nadd = cutlass.Int32(0)
                            for i in cutlass.range_constexpr(3):
                                if i < rank:
                                    j = chosen[i]
                                    axis = (
                                        axis0 if j == 0 else axis1 if j == 1 else axis2
                                    )
                                    face[i] = axis[2]
                                    if coupled0 < 0 or i >= 2:
                                        direction = (
                                            dir[face[i]]
                                            if j == 0
                                            else second[face[i]]
                                            if j == 1
                                            else third_dir[face[i]]
                                        )
                                        pivot_scale[i] = 1.0 / direction
                                        distance[i] = basic[face[i]] * pivot_scale[i]
                                    new_slot[i] = cutlass.Int32(-1)
                                    if sub.slot[face[i]] < 0:
                                        new_slot[i] = used + nadd
                                        nadd += 1
                            if coupled0 >= 0:
                                l, r = coupled0, coupled1
                                det = cute.math.fma(
                                    dir[l], second[r], -second[l] * dir[r]
                                )
                                if pair:
                                    reciprocal = 1.0 / det
                                    off01, off10 = (
                                        -second[l] * reciprocal,
                                        -dir[r] * reciprocal,
                                    )
                                    pivot_scale[0], pivot_scale[1] = (
                                        second[r] * reciprocal,
                                        dir[l] * reciprocal,
                                    )
                                else:
                                    off01, off10 = -second[l] / det, -dir[r] / det
                                    pivot_scale[0], pivot_scale[1] = (
                                        second[r] / det,
                                        dir[l] / det,
                                    )
                                distance[0] = cute.math.fma(
                                    pivot_scale[0], basic[l], off01 * basic[r]
                                )
                                distance[1] = cute.math.fma(
                                    off10, basic[l], pivot_scale[1] * basic[r]
                                )
                            if has_offset and nadd > 0:
                                running = reserve_columns(
                                    s.header, sub, used, nadd, inverse_capacity
                                )
                            if running:
                                if t == 0:
                                    mapped[0], mapped[1] = 0, 0
                                cute.arch.sync_threads()
                                for j in cutlass.range(t, d, Width):
                                    slot, owner = sub.slot[j], -1
                                    value = basic[j]
                                    gain = loss[j] if pair else cutlass.Float64(0.0)
                                    touched = cutlass.Boolean(False)
                                    for i in cutlass.range_constexpr(3):
                                        if i < rank:
                                            v, f = chosen[i], face[i]
                                            u = exchange_weight(
                                                sub,
                                                face,
                                                pivot_scale,
                                                j,
                                                i,
                                                coupled0,
                                                pair,
                                                off01,
                                                off10,
                                            )
                                            touched |= u != 0.0
                                            entering = (
                                                pick
                                                if v == 0
                                                else alt
                                                if v == 1
                                                else third
                                            )
                                            gain = cute.math.fma(entering[0], u, gain)
                                            direction = (
                                                dir[j]
                                                if v == 0
                                                else second[j]
                                                if v == 1
                                                else third_dir[j]
                                            )
                                            if direction != 0.0:
                                                owner = i
                                                pivot[j] = direction
                                                value = cute.math.fma(
                                                    -pivot[j], distance[i], value
                                                )
                                            if j == f:
                                                basis[j] = entering[1]
                                    if pair:
                                        value = inverse_rank_two(
                                            basic[j],
                                            dir[j],
                                            second[j],
                                            distance[0],
                                            distance[1],
                                        )
                                    for i in cutlass.range(rank):
                                        if j == face[i]:
                                            value = distance[i]
                                    if owner >= 0:
                                        pos = cute.arch.atomic_add(
                                            mapped.iterator, cutlass.Int32(1)
                                        )
                                        roots[pos] = (owner << 8) | j
                                    if slot >= 0 and touched:
                                        pos = cute.arch.atomic_add(
                                            mapped.iterator + 1, cutlass.Int32(1)
                                        )
                                        valid[pos] = slot
                                    loss[j] = gain if pair else loss[j] + gain
                                    basic[j] = value
                                cute.arch.sync_threads()
                                affected_cols, affected_rows = mapped[1], mapped[0]
                                for ix in cutlass.range(
                                    t // 32, affected_cols + nadd, Width // 32
                                ):
                                    add = ix >= affected_cols
                                    k = used + ix - affected_cols if add else valid[ix]
                                    j = -1 if add else sub.original[k]
                                    for i in cutlass.range_constexpr(3):
                                        if i < rank and new_slot[i] == k:
                                            j = face[i]
                                    lane = t % 32
                                    value = cutlass.Float64(0.0)
                                    if lane < rank:
                                        value = exchange_weight(
                                            sub,
                                            face,
                                            pivot_scale,
                                            j,
                                            lane,
                                            coupled0,
                                            pair,
                                            off01,
                                            off10,
                                        )
                                    u0 = cute.arch.shuffle_sync(value, 0)
                                    u1 = cute.arch.shuffle_sync(value, 1)
                                    u2 = cute.arch.shuffle_sync(value, 2)
                                    if add:
                                        for a in cutlass.range(lane, d, 32):
                                            inverse_entry(
                                                sub, a, k, cutlass.Float64(a == j)
                                            )
                                        cute.arch.sync_warp()
                                    for h in cutlass.range(lane, affected_rows, 32):
                                        entry = roots[h]
                                        a, i = entry & 255, entry >> 8
                                        u = u0 if i == 0 else u1 if i == 1 else u2
                                        old = inverse_entry(sub, a, k)
                                        if coupled0 >= 0 and i < 2:
                                            value = (
                                                u0
                                                if a == coupled0
                                                else u1
                                                if a == coupled1
                                                else inverse_rank_two(
                                                    old, dir[a], second[a], u0, u1
                                                )
                                            )
                                            inverse_entry(sub, a, k, value)
                                        elif u != 0.0 or a == face[i]:
                                            value = (
                                                u
                                                if a == face[i]
                                                else cute.math.fma(-pivot[a], u, old)
                                            )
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
                        v = cutlass.Float64(0.0)
                        if i < 0:
                            entry = (
                                subset_read(sub, a, -1 - i)
                                if implicit
                                else inv[a * pitch - 1 - i]
                            )
                            v = (
                                cutlass.Float64(-1)
                                if pick[1] >= q.mixed_count.load(0) + n
                                else cutlass.Float64(1)
                            ) * entry
                        elif cutlass.const_expr(short_rows):
                            for h in cutlass.range(chosen_count[0]):
                                entry = (
                                    subset_read(sub, a, chosen_cols[h])
                                    if implicit
                                    else inv[a * pitch + chosen_cols[h]]
                                )
                                v += entry * chosen_values[h]
                            v *= chosen_scale[0]
                        else:
                            for h in cutlass.range(rows.count[i]):
                                k = h * rows.pitch + i
                                entry = (
                                    subset_read(sub, a, cutlass.Int32(rows.cols[k]))
                                    if implicit
                                    else inv[a * pitch + cutlass.Int32(rows.cols[k])]
                                )
                                v += entry * rows.values[k]
                            v *= rows.scale[i]
                        dir[a] = v
                        if list_support:
                            peak_word = max(
                                peak_word,
                                cutlass.Int32(abs(v).bitcast(cutlass.Uint64) >> 32),
                            )
                        if v > 1.0e-10:
                            leave = choose(
                                leave, (max(0.0, basic[a]) / v, basis[a], a), True
                            )
                    if list_support:
                        peak_word = cutlass.Int32(
                            cute.arch.warp_redux_sync(cutlass.Uint32(peak_word), "umax")
                        )
                        if t % 32 == 0:
                            support[t // 32] = peak_word
                    leave = group_best(leave, nominees, True)
                if running and not exchanged:
                    if list_support and leave[1] != INT_MAX:
                        for k in cutlass.range_constexpr(Width // 32):
                            peak_word = max(peak_word, support[k])
                        peak = (
                            cutlass.Uint64(peak_word + 1) << cutlass.Uint64(32)
                        ).bitcast(cutlass.Float64)
                        if dir[leave[2]] <= 1.7763568394002505e-15 * peak:
                            clear_structural_zeros(
                                q, rows, mapping, col, basis, n, d, pick[2], dir, pivot
                            )
                            checked = (
                                cutlass.Float64(1.0e300),
                                cutlass.Int32(INT_MAX),
                                cutlass.Int32(-1),
                            )
                            for a in cutlass.range(t, d, Width):
                                if dir[a] > 1.0e-10:
                                    checked = choose(
                                        checked,
                                        (max(0.0, basic[a]) / dir[a], basis[a], a),
                                        True,
                                    )
                            leave = group_best(checked, nominees, True)
                    if list_support and t == 0:
                        support_count[0] = cutlass.Int32(0)
                    cute.arch.sync_threads()
                    verification_scale = 1.4901161193847656e-8
                    verify_pick = (
                        list_support
                        and reconstruction_passes < 2
                        and pick[0] <= verification_scale
                        and pick[0] * leave[0] > verification_scale
                    )
                    if leave[1] == INT_MAX or verify_pick:
                        if reconstruction_passes < (2 if list_support else 1):
                            refine = reconstruction_passes != 0
                            for a in cutlass.range(t, d, Width):
                                id = basis[a]
                                b = cutlass.Float64(0)
                                if id >= q.mixed_count.load(0):
                                    j = (id - q.mixed_count.load(0)) % n
                                    if refine:
                                        current_loss = loss[
                                            spatial_local_column(col, d, j)
                                        ]
                                        b = (
                                            current_loss
                                            if id < q.mixed_count.load(0) + n
                                            else _cap(q, variable[j]) - current_loss
                                        )
                                    elif id < q.mixed_count.load(0) + n:
                                        b = _cap(q, variable[j])
                                else:
                                    b = q.bound.load(id)
                                    scale = cutlass.Float64(0)
                                    for h in cutlass.range_constexpr(TERMS):
                                        j = _column(q, id, h)
                                        v = q.soft.load(h * q.mixed_count.load(0) + id)
                                        if v != 0:
                                            if mapping.columns.load(j) < 0:
                                                b = cute.math.fma(-v, _cap(q, j), b)
                                            else:
                                                scale = max(scale, abs(v))
                                                if refine:
                                                    b = cute.math.fma(
                                                        -v,
                                                        _cap(q, j)
                                                        - loss[
                                                            spatial_local_column(
                                                                col,
                                                                d,
                                                                mapping.columns.load(j),
                                                            )
                                                        ],
                                                        b,
                                                    )
                                    b /= scale
                                dir[a] = b
                            cute.arch.sync_threads()
                            for j in cutlass.range(t, d, Width):
                                v = cutlass.Float64(0)
                                for a in cutlass.range(0, d):
                                    v = cute.math.fma(
                                        subset_read(sub, a, j)
                                        if implicit
                                        else inv[a * pitch + j],
                                        dir[a],
                                        v,
                                    )
                                loss[j] = (
                                    loss[j] - v
                                    if refine
                                    else _cap(q, variable[col[j]]) - v
                                )
                            cute.arch.sync_threads()
                            reconstruction_passes += 1
                            refill = cutlass.Boolean(True)
                            eligible = cutlass.Boolean(True)
                            iter -= 1
                        else:
                            if t == 0:
                                cute.arch.atomic_cas(
                                    s.header.iterator + 2,
                                    cmp=cutlass.Int32(0),
                                    val=cutlass.Int32(2),
                                )
                            running = cutlass.Boolean(False)
                    else:
                        reconstruction_passes = cutlass.Int32(0)
                        l = leave[2]
                        denom = dir[l]
                        step = (
                            leave[0]
                            if SaveLoss and basic[l] > 0.0
                            else basic[l] / denom
                        )
                        if implicit:
                            fresh = sub.slot[l] < 0
                            if not SaveLoss and fresh and has_offset:
                                running = reserve_columns(
                                    s.header,
                                    sub,
                                    used,
                                    cutlass.Int32(1),
                                    inverse_capacity,
                                )
                            if running:
                                if list_support:
                                    lane = t % 32
                                    for base in cutlass.range(t - lane, d, Width):
                                        j = base + lane
                                        live = cutlass.Boolean(False)
                                        if j < d:
                                            live = dir[j] != 0.0
                                        mask = cute.arch.vote_ballot_sync(live)
                                        start = cutlass.Int32(0)
                                        if lane == 0 and mask != 0:
                                            start = cute.arch.atomic_add(
                                                support_count.iterator,
                                                cutlass.Int32(cute.arch.popc(mask)),
                                            )
                                        start = cute.arch.shuffle_sync(
                                            start, 0
                                        ) + before_lane(cutlass.Uint32(mask), lane)
                                        if live and start < support_capacity:
                                            support[start] = j
                                for j in cutlass.range(t, d, Width):
                                    pivot[j] = (
                                        subset_read(sub, l, j) / denom
                                        if sub.slot[j] >= 0 or j == l
                                        else cutlass.Float64(0)
                                    )
                                cute.arch.sync_threads()
                                sparse_rows = (
                                    list_support
                                    and support_count[0] <= support_capacity
                                    and support_count[0] * 4 < d
                                )
                                for k in cutlass.range(
                                    t // 32, used + cutlass.Int32(fresh), Width // 32
                                ):
                                    added = k == used
                                    j = l if added else sub.original[k]
                                    v = pivot[j]
                                    if not added and v == 0.0:
                                        if t % 32 == 0:
                                            inverse_entry(sub, l, k, v)
                                    else:
                                        count = (
                                            support_count[0]
                                            if sparse_rows and not added
                                            else d
                                        )
                                        for z in cutlass.range(t % 32, count, 32):
                                            a = (
                                                support[z]
                                                if sparse_rows and not added
                                                else z
                                            )
                                            if added or a == l or dir[a] != 0.0:
                                                old = (
                                                    cutlass.Float64(a == j)
                                                    if added
                                                    else inverse_entry(sub, a, k)
                                                )
                                                inverse_entry(
                                                    sub,
                                                    a,
                                                    k,
                                                    v if a == l else old - dir[a] * v,
                                                )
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
                                if dir[a] != 0.0 or a == l:
                                    for j in cutlass.range(t % lanes, d, lanes):
                                        inv[a * pitch + j] = (
                                            pivot[j]
                                            if a == l
                                            else inv[a * pitch + j] - dir[a] * pivot[j]
                                        )
                        if running:
                            for a in cutlass.range(t, d, Width):
                                basic[a] = step if a == l else basic[a] - step * dir[a]
                                if a == l:
                                    basis[a] = pick[1]
                                loss[a] += pick[0] * pivot[a]
                            cute.arch.sync_threads()
        if t == 0:
            if blocks > 1:
                signal_price(pricing.requests, g, -1)
            cute.arch.atomic_add(s.header.iterator + 3, iter)
            if iter == pivot_limit:
                cute.arch.atomic_cas(
                    s.header.iterator + 2, cmp=cutlass.Int32(0), val=cutlass.Int32(3)
                )
        # The full solve always starts cold and never feeds a retry.
        if cutlass.const_expr(isinstance(cache, BasisCache)):
            assert isinstance(cache, BasisCache)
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
                    bits = cute.arch.vote_ballot_sync(value != 0.0).bitcast(
                        cutlass.Int32
                    )
                    if lane == 0:
                        wide_data.store(bits.bitcast(cutlass.Int32), 7 * nv + 8 * v + z)
                    if a < d:
                        saved.winv.store(value, 256 * v + a)
                    if value != 0.0 and a != j:
                        merge_labels(roots, a, j)
                for k in cutlass.range(t, used * (8 - chunks), Width):
                    colslot = k // (8 - chunks)
                    z = chunks + k % (8 - chunks)
                    wide_data.store(
                        cutlass.Int32(0),
                        7 * nv + 8 * variable[col[sub.original[colslot]]] + z,
                    )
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
                    wide_data.store(saved.round.load(0), v)
                    wide_data.store(variable[col[valid[a]]], nv + v)
                    wide_data.store(cnt, 2 * nv + v)
                    wide_data.store(a, 3 * nv + v)
                    wide_data.store(
                        _basis_mask(q, mapping, id)
                        if id < q.mixed_count.load(0)
                        else 0,
                        4 * nv + v,
                    )
                    wide_data.store(sub.slot[a] >= 0, 5 * nv + v)
                    _save_row(q, cache, variable, n, v, id, basic[a], loss[a])
            if not SaveLoss:
                local_active = local
                if local_active:
                    for k in cutlass.range(t, d * d, Width):
                        cache.inverse.store(
                            inv[(k // d) * pitch + k % d],
                            64 * variable[col[k // d]] + k % d,
                        )
                    if t < d:
                        var = variable[col[t]]
                        id = basis[t]
                        cache.epoch.store(cache.round.load(0), var)
                        cache.dimension.store(d, var)
                        cache.head.store(variable[col[0]], var)
                        cache.index.store(t, var)
                        _save_row(q, cache, variable, n, var, id, basic[t], loss[t])
                    if t == 0:
                        cute.arch.atomic_add(cache.statistics + 2, cutlass.Int32(iter))
        for a in cutlass.range(t, d, Width):
            _write_solution(q, x, variable[col[a]], loss[a], s.header.iterator + 2)
            if SaveLoss:
                rows.inverse[a] = loss[a]
        cute.arch.sync_threads()


@common_kernel
@cute.jit
def solve_spatial_groups(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    c: Compact,
    masks: GMemReadWrite[U32],
    backing: TableArena,
    coefficient_words: Int64,
    pricing: PricingWorkspace,
) -> None:
    """Direct route keeps the partition and solve in one cooperative grid."""
    if w.header.load(2) == 0:
        _partition(
            q, w, mapping, x, c, masks, backing, coefficient_words, None, pricing
        )


@common_kernel
@cute.jit
def run_components(
    q: Input,
    w: Work,
    mapping: ColumnMap,
    x: GMemReadWrite[F32],
    c: Compact,
    backing: TableArena,
    coefficient_words: Int64,
    cache: BasisCache | None | bool,
    pricing: PricingWorkspace,
) -> None:
    groups, rows, spill = _component_table(q, w, c, backing, coefficient_words)
    if w.header.load(2) == 0 and groups.header[1] != 0:
        component_simplex(
            q,
            w,
            mapping,
            x,
            c,
            groups,
            rows,
            cache,
            pricing,
            False,
            coefficient_words,
            spill,
        )


@common_kernel
@cute.jit
def initialize_batch(
    work: GMemReadWrite[I32], map_: GMemReadWrite[I32], n: Index
) -> None:
    t, step = grid_stride()
    for j in cutlass.range(t, n, step):
        map_.store(0, j)
    if t == 0:
        for k in cutlass.range_constexpr(5):
            work.store(0, k)


@common_kernel
@cute.jit
def classify_batch(
    work: GMemReadWrite[I32],
    kept: GMemReadWrite[I32],
    backing: TableArena,
    maximum: Index,
    decision: GMemWrite[I32],
) -> None:
    """Classify a prepared batch using the SpatialGroups backing layout."""
    smem = SmemAllocator()
    all_ = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
    t = cute.arch.thread_idx()[0]
    # backing is an Int32 view: five header words, then the n-sized arrays.
    backing_header = as_ints(backing.tensor(), 0, 2 * backing.words)
    groups, enabled = backing_header[0], backing_header[1]
    n, stop, status = work.load(0), work.load(2), work.load(3)
    m = kept.load(0)
    peak = cutlass.Int32(0)
    wide_rows = False
    if stop == 0 and n != 0 and m != 0:
        if enabled != 0:
            for g in cutlass.range(t, groups, cute.arch.block_dim()[0]):
                width = backing_header[5 + 3 * n + g]
                count = backing_header[5 + 4 * n + g]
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
        decision.store(
            cutlass.Int32(
                1
                if status == 0 and (all_[0] <= maximum or reserved) and not row_overflow
                else 0
            ),
            0,
        )
        decision.store(all_[0], 1)
        decision.store(m, 2)


@aot_kernel("hybrid_initialize_batch")
class InitializeBatchKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="initialize_batch",
            tensors=(
                SymbolicTensorSpec(
                    "work", "int32", (SymDim("work_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "map_", "int32", (SymDim("map__size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        work: CuteTensorLike,
        map_: CuteTensorLike,
        n: Int32,
        stream: CuteStreamLike,
    ) -> None:
        work_view: GMemReadWrite[I32] = GMemReadWrite(work, alignment_bytes=4)
        map__view: GMemReadWrite[I32] = GMemReadWrite(map_, alignment_bytes=4)
        self.kernel(work_view, map__view, n).launch(
            grid=(1, 1, 1), block=(Width, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, work: GMemReadWrite[I32], map_: GMemReadWrite[I32], n: Index
    ) -> None:
        initialize_batch(work, map_, n)


@aot_kernel("hybrid_direct_prepare")
class DirectPrepareKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="direct_prepare",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "state", "int32", (SymDim("state_size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        masks: CuteTensorLike,
        state: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        state_view: GMemReadWrite[I32] = GMemReadWrite(state, alignment_bytes=4)
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        state_owner = IterationState(self.spec, state_view, state.iterator)
        self.kernel(q, w, mapping_owner, x_view, masks_view, state_owner).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        masks: GMemReadWrite[U32],
        state: IterationState,
    ) -> None:
        direct_prepare(q, w, mapping, x, masks, state)


@aot_kernel("hybrid_direct_finish")
class DirectFinishKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="direct_finish",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "soft", "float32", (SymDim("soft_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "stats", "int32", (SymDim("stats_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "state", "int32", (SymDim("state_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "counts", "int32", (SymDim("counts_size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        masks: CuteTensorLike,
        soft: CuteTensorLike,
        status: Addressable,
        stats: Addressable,
        tolerance: Float64,
        state: Addressable,
        counts: CuteTensorLike,
        handle: Uint64,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        soft_view: GMemWrite[F32] = GMemWrite(soft, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        stats_view: GMemWrite[I32] = GMemWrite(stats, alignment_bytes=4)
        state_view: GMemReadWrite[I32] = GMemReadWrite(state, alignment_bytes=4)
        counts_view: GMemReadWrite[I32] = GMemReadWrite(counts, alignment_bytes=4)
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        state_owner = IterationState(self.spec, state_view, state.iterator)
        self.kernel(
            q,
            w,
            mapping_owner,
            x_view,
            masks_view,
            soft_view,
            status_view,
            stats_view,
            tolerance,
            state_owner,
            counts_view,
            handle,
            Publication(AdmissionSpec(), status.iterator, stats.iterator),
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        masks: GMemReadWrite[U32],
        soft: GMemWrite[F32],
        status: GMemReadWrite[I32],
        stats: GMemWrite[I32],
        tolerance: Float64,
        state: IterationState,
        counts: GMemReadWrite[I32],
        handle: Uint64,
        publication: Publication,
    ) -> None:
        direct_finish(
            q,
            w,
            mapping,
            x,
            masks,
            soft,
            status,
            stats,
            tolerance,
            state,
            counts,
            handle,
            publication,
        )


@aot_kernel("hybrid_direct_solve")
class DirectSolveKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="direct_solve",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "pricing_loss",
                    "float64",
                    (SymDim("pricing_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_value",
                    "float64",
                    (SymDim("pricing_value_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_row",
                    "int32",
                    (SymDim("pricing_row_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_request",
                    "int32",
                    (SymDim("pricing_request_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_completed",
                    "int32",
                    (SymDim("pricing_completed_size"),),
                    4,
                    "readwrite",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        masks: CuteTensorLike,
        backing: Addressable,
        coefficient_words: Int64,
        pricing_loss: CuteTensorLike,
        pricing_value: CuteTensorLike,
        pricing_row: CuteTensorLike,
        pricing_request: Addressable,
        pricing_completed: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        pricing_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_loss, alignment_bytes=8
        )
        pricing_value_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_value, alignment_bytes=8
        )
        pricing_row_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_row, alignment_bytes=4
        )
        pricing_request_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_request, alignment_bytes=4
        )
        pricing_completed_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_completed, alignment_bytes=4
        )
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        pricing = PricingWorkspace(
            self.spec,
            pricing_loss_view,
            pricing_value_view,
            pricing_row_view,
            pricing_request_view,
            pricing_completed_view,
            pricing_request.iterator,
            pricing_completed.iterator,
        )
        self.kernel(
            q,
            w,
            mapping_owner,
            x_view,
            c,
            masks_view,
            backing_owner,
            coefficient_words,
            pricing,
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        c: Compact,
        masks: GMemReadWrite[U32],
        backing: TableArena,
        coefficient_words: Int64,
        pricing: PricingWorkspace,
    ) -> None:
        solve_spatial_groups(
            q, w, mapping, x, c, masks, backing, coefficient_words, pricing
        )


@aot_kernel("hybrid_measure_batch")
class MeasureBatchKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="measure_batch",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "pricing_loss",
                    "float64",
                    (SymDim("pricing_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_value",
                    "float64",
                    (SymDim("pricing_value_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_row",
                    "int32",
                    (SymDim("pricing_row_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_request",
                    "int32",
                    (SymDim("pricing_request_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_completed",
                    "int32",
                    (SymDim("pricing_completed_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "decision", "int32", (SymDim("decision_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(min(workers, 32), 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        masks: CuteTensorLike,
        backing: Addressable,
        coefficient_words: Int64,
        pricing_loss: CuteTensorLike,
        pricing_value: CuteTensorLike,
        pricing_row: CuteTensorLike,
        pricing_request: Addressable,
        pricing_completed: Addressable,
        maximum: Int32,
        decision: CuteTensorLike,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        pricing_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_loss, alignment_bytes=8
        )
        pricing_value_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_value, alignment_bytes=8
        )
        pricing_row_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_row, alignment_bytes=4
        )
        pricing_request_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_request, alignment_bytes=4
        )
        pricing_completed_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_completed, alignment_bytes=4
        )
        decision_view: GMemWrite[I32] = GMemWrite(decision, alignment_bytes=4)
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        pricing = PricingWorkspace(
            self.spec,
            pricing_loss_view,
            pricing_value_view,
            pricing_row_view,
            pricing_request_view,
            pricing_completed_view,
            pricing_request.iterator,
            pricing_completed.iterator,
        )
        self.reset(w.header, mapping_owner.columns, q.points + 9).launch(
            grid=(min(workers, 32), 1, 1), block=(128, 1, 1), stream=stream
        )
        self.kernel(
            q,
            w,
            mapping_owner,
            x_view,
            c,
            masks_view,
            backing_owner,
            coefficient_words,
            pricing,
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )
        self.classify(w.header, c.kept, backing_owner, maximum, decision_view).launch(
            grid=(1, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def reset(
        self, work: GMemReadWrite[I32], map_: GMemReadWrite[I32], n: Index
    ) -> None:
        initialize_batch(work, map_, n)

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        c: Compact,
        masks: GMemReadWrite[U32],
        backing: TableArena,
        coefficient_words: Int64,
        pricing: PricingWorkspace,
    ) -> None:
        full_prepare(
            q, w, mapping, x, c, masks, backing, coefficient_words, False, pricing
        )

    @cute.kernel
    def classify(
        self,
        work: GMemReadWrite[I32],
        kept: GMemReadWrite[I32],
        backing: TableArena,
        maximum: Index,
        decision: GMemWrite[I32],
    ) -> None:
        classify_batch(work, kept, backing, maximum, decision)


@aot_kernel("hybrid_price_rigid")
class PriceRigidKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="price_rigid",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        x: CuteTensorLike,
        mapping: Addressable,
        masks: CuteTensorLike,
        backing: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        self.kernel(q, w, c, x_view, mapping_owner, masks_view, backing_owner).launch(
            grid=(1, 1, 1), block=(Width, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        c: Compact,
        x: GMemReadWrite[F32],
        mapping: ColumnMap,
        masks: GMemReadWrite[U32],
        backing: TableArena,
    ) -> None:
        simplex(q, w, c, x, mapping, masks, backing, True)


@aot_kernel("hybrid_full_prepare")
class FullPrepareKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="full_prepare",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "pricing_loss",
                    "float64",
                    (SymDim("pricing_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_value",
                    "float64",
                    (SymDim("pricing_value_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_row",
                    "int32",
                    (SymDim("pricing_row_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_request",
                    "int32",
                    (SymDim("pricing_request_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_completed",
                    "int32",
                    (SymDim("pricing_completed_size"),),
                    4,
                    "readwrite",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        masks: CuteTensorLike,
        backing: Addressable,
        coefficient_words: Int64,
        pricing_loss: CuteTensorLike,
        pricing_value: CuteTensorLike,
        pricing_row: CuteTensorLike,
        pricing_request: Addressable,
        pricing_completed: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        pricing_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_loss, alignment_bytes=8
        )
        pricing_value_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_value, alignment_bytes=8
        )
        pricing_row_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_row, alignment_bytes=4
        )
        pricing_request_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_request, alignment_bytes=4
        )
        pricing_completed_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_completed, alignment_bytes=4
        )
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        pricing = PricingWorkspace(
            self.spec,
            pricing_loss_view,
            pricing_value_view,
            pricing_row_view,
            pricing_request_view,
            pricing_completed_view,
            pricing_request.iterator,
            pricing_completed.iterator,
        )
        self.kernel(
            q,
            w,
            mapping_owner,
            x_view,
            c,
            masks_view,
            backing_owner,
            coefficient_words,
            pricing,
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        c: Compact,
        masks: GMemReadWrite[U32],
        backing: TableArena,
        coefficient_words: Int64,
        pricing: PricingWorkspace,
    ) -> None:
        full_prepare(
            q, w, mapping, x, c, masks, backing, coefficient_words, False, pricing
        )


@aot_kernel("hybrid_full_front")
class FullFrontKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="full_front",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "soft", "float32", (SymDim("soft_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "stats", "int32", (SymDim("stats_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "pricing_loss",
                    "float64",
                    (SymDim("pricing_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_value",
                    "float64",
                    (SymDim("pricing_value_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_row",
                    "int32",
                    (SymDim("pricing_row_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_request",
                    "int32",
                    (SymDim("pricing_request_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_completed",
                    "int32",
                    (SymDim("pricing_completed_size"),),
                    4,
                    "readwrite",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        masks: CuteTensorLike,
        backing: Addressable,
        soft: CuteTensorLike,
        status: Addressable,
        stats: Addressable,
        tolerance: Float64,
        pricing_loss: CuteTensorLike,
        pricing_value: CuteTensorLike,
        pricing_row: CuteTensorLike,
        pricing_request: Addressable,
        pricing_completed: Addressable,
        handle: Uint64,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        soft_view: GMemWrite[F32] = GMemWrite(soft, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        stats_view: GMemWrite[I32] = GMemWrite(stats, alignment_bytes=4)
        pricing_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_loss, alignment_bytes=8
        )
        pricing_value_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_value, alignment_bytes=8
        )
        pricing_row_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_row, alignment_bytes=4
        )
        pricing_request_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_request, alignment_bytes=4
        )
        pricing_completed_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_completed, alignment_bytes=4
        )
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        pricing = PricingWorkspace(
            self.spec,
            pricing_loss_view,
            pricing_value_view,
            pricing_row_view,
            pricing_request_view,
            pricing_completed_view,
            pricing_request.iterator,
            pricing_completed.iterator,
        )
        self.kernel(
            q,
            w,
            mapping_owner,
            x_view,
            c,
            masks_view,
            backing_owner,
            soft_view,
            status_view,
            stats_view,
            tolerance,
            pricing,
            handle,
            Publication(AdmissionSpec(), status.iterator, stats.iterator),
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        c: Compact,
        masks: GMemReadWrite[U32],
        backing: TableArena,
        soft: GMemWrite[F32],
        status: GMemReadWrite[I32],
        stats: GMemWrite[I32],
        tolerance: Float64,
        pricing: PricingWorkspace,
        handle: Uint64,
        publication: Publication,
    ) -> None:
        subset_front(
            q,
            w,
            mapping,
            x,
            c,
            masks,
            backing,
            soft,
            status,
            stats,
            tolerance,
            None,
            False,
            pricing,
            handle,
            publication,
        )


@aot_kernel("hybrid_full_solve")
class FullSolveKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="full_solve",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "pricing_loss",
                    "float64",
                    (SymDim("pricing_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_value",
                    "float64",
                    (SymDim("pricing_value_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_row",
                    "int32",
                    (SymDim("pricing_row_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_request",
                    "int32",
                    (SymDim("pricing_request_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_completed",
                    "int32",
                    (SymDim("pricing_completed_size"),),
                    4,
                    "readwrite",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        backing: Addressable,
        coefficient_words: Int64,
        pricing_loss: CuteTensorLike,
        pricing_value: CuteTensorLike,
        pricing_row: CuteTensorLike,
        pricing_request: Addressable,
        pricing_completed: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        pricing_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_loss, alignment_bytes=8
        )
        pricing_value_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_value, alignment_bytes=8
        )
        pricing_row_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_row, alignment_bytes=4
        )
        pricing_request_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_request, alignment_bytes=4
        )
        pricing_completed_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_completed, alignment_bytes=4
        )
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        pricing = PricingWorkspace(
            self.spec,
            pricing_loss_view,
            pricing_value_view,
            pricing_row_view,
            pricing_request_view,
            pricing_completed_view,
            pricing_request.iterator,
            pricing_completed.iterator,
        )
        self.kernel(
            q, w, mapping_owner, x_view, c, backing_owner, coefficient_words, pricing
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )
        self.finish(w, c, backing_owner).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        c: Compact,
        backing: TableArena,
        coefficient_words: Int64,
        pricing: PricingWorkspace,
    ) -> None:
        run_components(q, w, mapping, x, c, backing, coefficient_words, False, pricing)

    @cute.kernel
    def finish(self, w: Work, c: Compact, backing: TableArena) -> None:
        finish_components(w, c, backing)


@aot_kernel("hybrid_full_price")
class FullPriceKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="full_price",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        x: CuteTensorLike,
        mapping: Addressable,
        masks: CuteTensorLike,
        backing: Addressable,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            None,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        self.kernel(q, w, c, x_view, mapping_owner, masks_view, backing_owner).launch(
            grid=(blocks, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        c: Compact,
        x: GMemReadWrite[F32],
        mapping: ColumnMap,
        masks: GMemReadWrite[U32],
        backing: TableArena,
    ) -> None:
        simplex(q, w, c, x, mapping, masks, backing, False)


@aot_kernel("hybrid_subset_prepare")
class SubsetPrepareKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="subset_prepare",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_ids", "uint32", (SymDim("q_ids_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_epoch",
                    "int32",
                    (SymDim("cache_epoch_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_dimension",
                    "int32",
                    (SymDim("cache_dimension_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_head", "int32", (SymDim("cache_head_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_index",
                    "int32",
                    (SymDim("cache_index_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_row", "int32", (SymDim("cache_row_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_loss",
                    "float64",
                    (SymDim("cache_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_basic",
                    "float64",
                    (SymDim("cache_basic_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_inverse",
                    "float64",
                    (SymDim("cache_inverse_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_round", "int32", (SymDim("cache_round_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "cache_original_rows",
                    "int32",
                    (SymDim("cache_original_rows_size"),),
                    4,
                    "read",
                ),
                SymbolicTensorSpec(
                    "cache_stats",
                    "int32",
                    (SymDim("cache_stats_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_wide", "int32", (SymDim("cache_wide_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_winv",
                    "float64",
                    (SymDim("cache_winv_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_position",
                    "int32",
                    (SymDim("cache_position_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_loss",
                    "float64",
                    (SymDim("pricing_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_value",
                    "float64",
                    (SymDim("pricing_value_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_row",
                    "int32",
                    (SymDim("pricing_row_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_request",
                    "int32",
                    (SymDim("pricing_request_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_completed",
                    "int32",
                    (SymDim("pricing_completed_size"),),
                    4,
                    "readwrite",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        q_ids: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        masks: CuteTensorLike,
        backing: Addressable,
        coefficient_words: Int64,
        cache_epoch: CuteTensorLike,
        cache_dimension: CuteTensorLike,
        cache_head: CuteTensorLike,
        cache_index: CuteTensorLike,
        cache_row: CuteTensorLike,
        cache_loss: CuteTensorLike,
        cache_basic: CuteTensorLike,
        cache_inverse: CuteTensorLike,
        cache_round: CuteTensorLike,
        cache_original_rows: CuteTensorLike,
        cache_stats: Addressable,
        cache_wide: CuteTensorLike,
        cache_winv: CuteTensorLike,
        cache_position: CuteTensorLike,
        pricing_loss: CuteTensorLike,
        pricing_value: CuteTensorLike,
        pricing_row: CuteTensorLike,
        pricing_request: Addressable,
        pricing_completed: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        q_ids_view: GMemRead[U32] = GMemRead(q_ids, alignment_bytes=4)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        cache_epoch_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_epoch, alignment_bytes=4
        )
        cache_dimension_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_dimension, alignment_bytes=4
        )
        cache_head_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_head, alignment_bytes=4
        )
        cache_index_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_index, alignment_bytes=4
        )
        cache_row_view: GMemReadWrite[I32] = GMemReadWrite(cache_row, alignment_bytes=4)
        cache_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_loss, alignment_bytes=8
        )
        cache_basic_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_basic, alignment_bytes=8
        )
        cache_inverse_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_inverse, alignment_bytes=8
        )
        cache_round_view: GMemRead[I32] = GMemRead(cache_round, alignment_bytes=4)
        cache_original_rows_view: GMemRead[I32] = GMemRead(
            cache_original_rows, alignment_bytes=4
        )
        cache_stats_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_stats, alignment_bytes=4
        )
        cache_wide_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_wide, alignment_bytes=4
        )
        cache_winv_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_winv, alignment_bytes=8
        )
        cache_position_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_position, alignment_bytes=4
        )
        pricing_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_loss, alignment_bytes=8
        )
        pricing_value_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_value, alignment_bytes=8
        )
        pricing_row_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_row, alignment_bytes=4
        )
        pricing_request_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_request, alignment_bytes=4
        )
        pricing_completed_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_completed, alignment_bytes=4
        )
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            q_ids_view,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        cache = BasisCache(
            self.spec,
            cache_epoch_view,
            cache_dimension_view,
            cache_head_view,
            cache_index_view,
            cache_row_view,
            cache_loss_view,
            cache_basic_view,
            cache_inverse_view,
            cache_round_view,
            cache_original_rows_view,
            cache_stats_view,
            cache_wide_view,
            cache_winv_view,
            cache_position_view,
            cache_stats.iterator,
        )
        pricing = PricingWorkspace(
            self.spec,
            pricing_loss_view,
            pricing_value_view,
            pricing_row_view,
            pricing_request_view,
            pricing_completed_view,
            pricing_request.iterator,
            pricing_completed.iterator,
        )
        self.kernel(
            q,
            w,
            mapping_owner,
            x_view,
            c,
            masks_view,
            backing_owner,
            coefficient_words,
            cache,
            pricing,
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        c: Compact,
        masks: GMemReadWrite[U32],
        backing: TableArena,
        coefficient_words: Int64,
        cache: BasisCache,
        pricing: PricingWorkspace,
    ) -> None:
        full_prepare(
            q, w, mapping, x, c, masks, backing, coefficient_words, cache, pricing
        )


@aot_kernel("hybrid_subset_front")
class SubsetFrontKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="subset_front",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_ids", "uint32", (SymDim("q_ids_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "soft", "float32", (SymDim("soft_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "stats", "int32", (SymDim("stats_size"),), 4, "write"
                ),
                SymbolicTensorSpec("seed", "int32", (SymDim("seed_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "cache_epoch",
                    "int32",
                    (SymDim("cache_epoch_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_dimension",
                    "int32",
                    (SymDim("cache_dimension_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_head", "int32", (SymDim("cache_head_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_index",
                    "int32",
                    (SymDim("cache_index_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_row", "int32", (SymDim("cache_row_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_loss",
                    "float64",
                    (SymDim("cache_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_basic",
                    "float64",
                    (SymDim("cache_basic_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_inverse",
                    "float64",
                    (SymDim("cache_inverse_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_round", "int32", (SymDim("cache_round_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "cache_original_rows",
                    "int32",
                    (SymDim("cache_original_rows_size"),),
                    4,
                    "read",
                ),
                SymbolicTensorSpec(
                    "cache_stats",
                    "int32",
                    (SymDim("cache_stats_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_wide", "int32", (SymDim("cache_wide_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_winv",
                    "float64",
                    (SymDim("cache_winv_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_position",
                    "int32",
                    (SymDim("cache_position_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_loss",
                    "float64",
                    (SymDim("pricing_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_value",
                    "float64",
                    (SymDim("pricing_value_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_row",
                    "int32",
                    (SymDim("pricing_row_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_request",
                    "int32",
                    (SymDim("pricing_request_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_completed",
                    "int32",
                    (SymDim("pricing_completed_size"),),
                    4,
                    "readwrite",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        q_ids: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        masks: CuteTensorLike,
        backing: Addressable,
        soft: CuteTensorLike,
        status: Addressable,
        stats: Addressable,
        tolerance: Float64,
        seed: CuteTensorLike,
        cache_epoch: CuteTensorLike,
        cache_dimension: CuteTensorLike,
        cache_head: CuteTensorLike,
        cache_index: CuteTensorLike,
        cache_row: CuteTensorLike,
        cache_loss: CuteTensorLike,
        cache_basic: CuteTensorLike,
        cache_inverse: CuteTensorLike,
        cache_round: CuteTensorLike,
        cache_original_rows: CuteTensorLike,
        cache_stats: Addressable,
        cache_wide: CuteTensorLike,
        cache_winv: CuteTensorLike,
        cache_position: CuteTensorLike,
        pricing_loss: CuteTensorLike,
        pricing_value: CuteTensorLike,
        pricing_row: CuteTensorLike,
        pricing_request: Addressable,
        pricing_completed: Addressable,
        handle: Uint64,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        q_ids_view: GMemRead[U32] = GMemRead(q_ids, alignment_bytes=4)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        soft_view: GMemWrite[F32] = GMemWrite(soft, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        stats_view: GMemWrite[I32] = GMemWrite(stats, alignment_bytes=4)
        seed_view: GMemRead[I32] = GMemRead(seed, alignment_bytes=4)
        cache_epoch_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_epoch, alignment_bytes=4
        )
        cache_dimension_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_dimension, alignment_bytes=4
        )
        cache_head_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_head, alignment_bytes=4
        )
        cache_index_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_index, alignment_bytes=4
        )
        cache_row_view: GMemReadWrite[I32] = GMemReadWrite(cache_row, alignment_bytes=4)
        cache_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_loss, alignment_bytes=8
        )
        cache_basic_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_basic, alignment_bytes=8
        )
        cache_inverse_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_inverse, alignment_bytes=8
        )
        cache_round_view: GMemRead[I32] = GMemRead(cache_round, alignment_bytes=4)
        cache_original_rows_view: GMemRead[I32] = GMemRead(
            cache_original_rows, alignment_bytes=4
        )
        cache_stats_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_stats, alignment_bytes=4
        )
        cache_wide_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_wide, alignment_bytes=4
        )
        cache_winv_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_winv, alignment_bytes=8
        )
        cache_position_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_position, alignment_bytes=4
        )
        pricing_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_loss, alignment_bytes=8
        )
        pricing_value_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_value, alignment_bytes=8
        )
        pricing_row_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_row, alignment_bytes=4
        )
        pricing_request_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_request, alignment_bytes=4
        )
        pricing_completed_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_completed, alignment_bytes=4
        )
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            q_ids_view,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        cache = BasisCache(
            self.spec,
            cache_epoch_view,
            cache_dimension_view,
            cache_head_view,
            cache_index_view,
            cache_row_view,
            cache_loss_view,
            cache_basic_view,
            cache_inverse_view,
            cache_round_view,
            cache_original_rows_view,
            cache_stats_view,
            cache_wide_view,
            cache_winv_view,
            cache_position_view,
            cache_stats.iterator,
        )
        pricing = PricingWorkspace(
            self.spec,
            pricing_loss_view,
            pricing_value_view,
            pricing_row_view,
            pricing_request_view,
            pricing_completed_view,
            pricing_request.iterator,
            pricing_completed.iterator,
        )
        self.kernel(
            q,
            w,
            mapping_owner,
            x_view,
            c,
            masks_view,
            backing_owner,
            soft_view,
            status_view,
            stats_view,
            tolerance,
            seed_view,
            cache,
            pricing,
            handle,
            Publication(AdmissionSpec(), status.iterator, stats.iterator),
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        c: Compact,
        masks: GMemReadWrite[U32],
        backing: TableArena,
        soft: GMemWrite[F32],
        status: GMemReadWrite[I32],
        stats: GMemWrite[I32],
        tolerance: Float64,
        seed: GMemRead[I32],
        cache: BasisCache,
        pricing: PricingWorkspace,
        handle: Uint64,
        publication: Publication,
    ) -> None:
        subset_front(
            q,
            w,
            mapping,
            x,
            c,
            masks,
            backing,
            soft,
            status,
            stats,
            tolerance,
            seed,
            cache,
            pricing,
            handle,
            publication,
        )


@aot_kernel("hybrid_subset_solve")
class SubsetSolveKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="subset_solve",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_ids", "uint32", (SymDim("q_ids_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_epoch",
                    "int32",
                    (SymDim("cache_epoch_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_dimension",
                    "int32",
                    (SymDim("cache_dimension_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_head", "int32", (SymDim("cache_head_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_index",
                    "int32",
                    (SymDim("cache_index_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_row", "int32", (SymDim("cache_row_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_loss",
                    "float64",
                    (SymDim("cache_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_basic",
                    "float64",
                    (SymDim("cache_basic_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_inverse",
                    "float64",
                    (SymDim("cache_inverse_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_round", "int32", (SymDim("cache_round_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "cache_original_rows",
                    "int32",
                    (SymDim("cache_original_rows_size"),),
                    4,
                    "read",
                ),
                SymbolicTensorSpec(
                    "cache_stats",
                    "int32",
                    (SymDim("cache_stats_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_wide", "int32", (SymDim("cache_wide_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cache_winv",
                    "float64",
                    (SymDim("cache_winv_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "cache_position",
                    "int32",
                    (SymDim("cache_position_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_loss",
                    "float64",
                    (SymDim("pricing_loss_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_value",
                    "float64",
                    (SymDim("pricing_value_size"),),
                    8,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_row",
                    "int32",
                    (SymDim("pricing_row_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_request",
                    "int32",
                    (SymDim("pricing_request_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "pricing_completed",
                    "int32",
                    (SymDim("pricing_completed_size"),),
                    4,
                    "readwrite",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(Groups, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        q_ids: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        mapping: Addressable,
        x: CuteTensorLike,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        backing: Addressable,
        coefficient_words: Int64,
        cache_epoch: CuteTensorLike,
        cache_dimension: CuteTensorLike,
        cache_head: CuteTensorLike,
        cache_index: CuteTensorLike,
        cache_row: CuteTensorLike,
        cache_loss: CuteTensorLike,
        cache_basic: CuteTensorLike,
        cache_inverse: CuteTensorLike,
        cache_round: CuteTensorLike,
        cache_original_rows: CuteTensorLike,
        cache_stats: Addressable,
        cache_wide: CuteTensorLike,
        cache_winv: CuteTensorLike,
        cache_position: CuteTensorLike,
        pricing_loss: CuteTensorLike,
        pricing_value: CuteTensorLike,
        pricing_row: CuteTensorLike,
        pricing_request: Addressable,
        pricing_completed: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        q_ids_view: GMemRead[U32] = GMemRead(q_ids, alignment_bytes=4)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        cache_epoch_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_epoch, alignment_bytes=4
        )
        cache_dimension_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_dimension, alignment_bytes=4
        )
        cache_head_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_head, alignment_bytes=4
        )
        cache_index_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_index, alignment_bytes=4
        )
        cache_row_view: GMemReadWrite[I32] = GMemReadWrite(cache_row, alignment_bytes=4)
        cache_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_loss, alignment_bytes=8
        )
        cache_basic_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_basic, alignment_bytes=8
        )
        cache_inverse_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_inverse, alignment_bytes=8
        )
        cache_round_view: GMemRead[I32] = GMemRead(cache_round, alignment_bytes=4)
        cache_original_rows_view: GMemRead[I32] = GMemRead(
            cache_original_rows, alignment_bytes=4
        )
        cache_stats_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_stats, alignment_bytes=4
        )
        cache_wide_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_wide, alignment_bytes=4
        )
        cache_winv_view: GMemReadWrite[F64] = GMemReadWrite(
            cache_winv, alignment_bytes=8
        )
        cache_position_view: GMemReadWrite[I32] = GMemReadWrite(
            cache_position, alignment_bytes=4
        )
        pricing_loss_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_loss, alignment_bytes=8
        )
        pricing_value_view: GMemReadWrite[F64] = GMemReadWrite(
            pricing_value, alignment_bytes=8
        )
        pricing_row_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_row, alignment_bytes=4
        )
        pricing_request_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_request, alignment_bytes=4
        )
        pricing_completed_view: GMemReadWrite[I32] = GMemReadWrite(
            pricing_completed, alignment_bytes=4
        )
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            q_ids_view,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        cache = BasisCache(
            self.spec,
            cache_epoch_view,
            cache_dimension_view,
            cache_head_view,
            cache_index_view,
            cache_row_view,
            cache_loss_view,
            cache_basic_view,
            cache_inverse_view,
            cache_round_view,
            cache_original_rows_view,
            cache_stats_view,
            cache_wide_view,
            cache_winv_view,
            cache_position_view,
            cache_stats.iterator,
        )
        pricing = PricingWorkspace(
            self.spec,
            pricing_loss_view,
            pricing_value_view,
            pricing_row_view,
            pricing_request_view,
            pricing_completed_view,
            pricing_request.iterator,
            pricing_completed.iterator,
        )
        self.kernel(
            q,
            w,
            mapping_owner,
            x_view,
            c,
            backing_owner,
            coefficient_words,
            cache,
            pricing,
        ).launch(
            grid=(Groups, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )
        self.finish(w, c, backing_owner).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        mapping: ColumnMap,
        x: GMemReadWrite[F32],
        c: Compact,
        backing: TableArena,
        coefficient_words: Int64,
        cache: BasisCache,
        pricing: PricingWorkspace,
    ) -> None:
        run_components(q, w, mapping, x, c, backing, coefficient_words, cache, pricing)

    @cute.kernel
    def finish(self, w: Work, c: Compact, backing: TableArena) -> None:
        finish_components(w, c, backing)


@aot_kernel("hybrid_subset_price")
class SubsetPriceKernel(CuteKernel[SimplexSpec]):
    @classmethod
    def default_spec(cls) -> SimplexSpec:
        return SimplexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="subset_price",
            tensors=(
                SymbolicTensorSpec(
                    "q_owner_bases", "int32", (SymDim("q_owner_bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_soft", "float64", (SymDim("q_soft_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_bound", "float64", (SymDim("q_bound_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "q_caps", "float32", (SymDim("q_caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_mixed_count", "int32", (SymDim("q_mixed_count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "q_precise", "float64", (SymDim("q_precise_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "q_ids", "uint32", (SymDim("q_ids_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "w_header", "int32", (SymDim("w_header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_variable", "int32", (SymDim("w_variable_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_candidate",
                    "int32",
                    (SymDim("w_candidate_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "w_best", "float64", (SymDim("w_best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "w_packets", "float64", (SymDim("w_packets_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "c_warp_offset",
                    "int32",
                    (SymDim("c_warp_offset_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "c_kept", "int32", (SymDim("c_kept_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "masks", "uint32", (SymDim("masks_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "backing", "float64", (SymDim("backing_size"),), 8, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(Width, 1, 1))

    @cute.jit
    def launch(
        self,
        q_owner_bases: CuteTensorLike,
        q_soft: Addressable,
        q_bound: CuteTensorLike,
        q_caps: CuteTensorLike,
        q_mixed_count: CuteTensorLike,
        q_points: Int32,
        q_precise: CuteTensorLike,
        q_ids: CuteTensorLike,
        w_header: Addressable,
        w_variable: Addressable,
        w_candidate: CuteTensorLike,
        w_best: CuteTensorLike,
        w_packets: Addressable,
        c_warp_offset: CuteTensorLike,
        c_kept: CuteTensorLike,
        x: CuteTensorLike,
        mapping: Addressable,
        masks: CuteTensorLike,
        backing: Addressable,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        q_owner_bases_view: GMemRead[I32] = GMemRead(q_owner_bases, alignment_bytes=4)
        q_soft_view: GMemReadWrite[F64] = GMemReadWrite(q_soft, alignment_bytes=8)
        q_bound_view: GMemRead[F64] = GMemRead(q_bound, alignment_bytes=8)
        q_caps_view: GMemRead[F32] = GMemRead(q_caps, alignment_bytes=4)
        q_mixed_count_view: GMemRead[I32] = GMemRead(q_mixed_count, alignment_bytes=4)
        q_precise_view: GMemReadWrite[F64] = GMemReadWrite(q_precise, alignment_bytes=8)
        q_ids_view: GMemRead[U32] = GMemRead(q_ids, alignment_bytes=4)
        w_header_view: GMemReadWrite[I32] = GMemReadWrite(w_header, alignment_bytes=4)
        w_variable_view: GMemReadWrite[I32] = GMemReadWrite(
            w_variable, alignment_bytes=4
        )
        w_candidate_view: GMemReadWrite[I32] = GMemReadWrite(
            w_candidate, alignment_bytes=4
        )
        w_best_view: GMemReadWrite[F64] = GMemReadWrite(w_best, alignment_bytes=8)
        w_packets_view: GMemReadWrite[F64] = GMemReadWrite(w_packets, alignment_bytes=8)
        c_warp_offset_view: GMemReadWrite[I32] = GMemReadWrite(
            c_warp_offset, alignment_bytes=4
        )
        c_kept_view: GMemReadWrite[I32] = GMemReadWrite(c_kept, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        backing_view: GMemReadWrite[F64] = GMemReadWrite(backing, alignment_bytes=8)
        q = Input(
            self.spec,
            q_owner_bases_view,
            q_soft_view,
            q_bound_view,
            q_caps_view,
            q_mixed_count_view,
            q_points,
            q_precise_view,
            q_ids_view,
            q_soft.iterator,
        )
        w = Work(
            self.spec,
            w_header_view,
            w_variable_view,
            w_candidate_view,
            w_best_view,
            w_packets_view,
            w_header.iterator,
            w_variable.iterator,
            w_packets.iterator,
        )
        c = Compact(self.spec, c_warp_offset_view, c_kept_view)
        mapping_owner = ColumnMap(self.spec, mapping_view, mapping.iterator)
        backing_owner = TableArena(
            self.spec, backing_view, backing.iterator, cute.size(backing)
        )
        self.kernel(q, w, c, x_view, mapping_owner, masks_view, backing_owner).launch(
            grid=(blocks, 1, 1), block=(Width, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: Input,
        w: Work,
        c: Compact,
        x: GMemReadWrite[F32],
        mapping: ColumnMap,
        masks: GMemReadWrite[U32],
        backing: TableArena,
    ) -> None:
        simplex(q, w, c, x, mapping, masks, backing, False)
