"""Private AOT stages for bounded admission and the live working set.

Rows are in native slot-major order: bases[row, side], matrix[slot, row].
`rows` contains original row IDs in ascending source order, and `keep` uses
0/1/2 for absent/retained/nominated. All scratch and output tensors are owned
by the caller. The stages here do not perform PDHG or simplex basis updates.

`measure_components` consumes the screening stage's outward-rounded violated
flags and cap array; state[0] is 0 working-set, 1 full, 2 certified, or
3 measure-groups; state[4] is the largest width. `classify_batch` takes
header=[groups,enabled,...], work=[n,steps,stop,status,...], and the native
pricing column and cached-row capacities. It emits decision=[route,width,rows].
check_upper_corner requires state initially zero: state[0] indicates a positive
upper-corner residual, state[1] is 4 for a nonfinite residual. A failed corner
continues through close_movable_columns; state[2] records closure changes. The
closure uses a single CTA and outward-rounded FP64 additions and products.
compact_columns and select_and_compact_rows require totals and offsets Int32
scratch arrays, each of length ceil(input capacity / 128), at least one.
plan_component_groups additionally requires Int32 segments shaped [column
capacity, segment count], at least one in each dimension; it is scratch and
is overwritten. The runtime uses the native 64 segments. Rows retain order
within each group.
select_and_compact_rows consumes its compact mapping and produces stable raw
row IDs and a device count; flags and rows need capacity >= 1, even for no rows.
gather_component_columns creates group-contiguous FP64 cap/cost and original
IDs plus original_local, which maps fixed columns to -1.
Preparation accepts device-live counts: compact_columns emits work[0], a
source-to-compact map, source IDs and FP64 cap/cost promoted from FP32.
decode_component_rows consumes retained raw IDs in source order and produces
component count/columns/values/rhs/scale/raw; join_component_rows constructs
its union forest. plan_component_groups emits device widths/counts, col_begin,
row_begin, inverse_begin and stable column/row orders. header is [group count,
mode, reserved, rows with no movable terms]; mode 1 reserves full inverses,
mode 2 shares the overflow arena. Caller must reject nonzero header[3]. These
stages provide spatial movable closure and grouped component preparation, but
the full bounded-admission graph is not yet scheduled. The separate
prepare_scalar_rows entry implements scalar mark/relevant without closure;
it is not yet connected to the scalar solver.
`live_price` consumes the existing PDHG pattern, scale, endpoint, dual and
predicted arrays; status becomes 1 on invalid/failed retained rows, while
missing counts omitted violated rows. Clear best and missing before pricing.
`live_gate` uses status, temporary status, count and missing to select fallback
after failure, capacity overflow, or 24 rounds.

The caller must compact keep to rows in source order before pairs/restrict,
then run pack after restriction. Gates write CUDA graph conditional handles.
"""
import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator
from vertex_lab.common.math import nextafter
from vertex_lab.aot.declarations import variants
from vertex_lab.aot.backend import set_conditional


@cute.kernel
def _pairs(rows: cute.Tensor, count: cute.Tensor, bases: cute.Tensor,
           pattern: cute.Tensor, pairs: cute.Tensor):
    k = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if k < count[0]:
        row = rows[k]
        for side in cutlass.range_constexpr(2):
            pairs[k, side] = bases[row, side] if (pattern[row] & (127 << (7 * side))) != 0 else cutlass.Int32(-1)


@variants(())
@cute.jit
def live_pairs(rows: cute.Tensor, count: cute.Tensor, bases: cute.Tensor,
               pattern: cute.Tensor, pairs: cute.Tensor, stream: cuda.CUstream):
    _pairs(rows, count, bases, pattern, pairs).launch(
        grid=[cute.ceil_div(cute.size(rows, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _restrict(rows: cute.Tensor, count: cute.Tensor, keep: cute.Tensor,
              pairs: cute.Tensor, parent: cute.Tensor, sizes: cute.Tensor,
              limit: cutlass.Int32):
    lane = cute.arch.thread_idx()[0]
    n, m = cute.size(parent, mode=[0]), count[0]
    smem = SmemAllocator()
    aa = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    bb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    tags = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    out = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    for j in cutlass.range(lane, n, 128):
        parent[j], sizes[j] = j, 1
    if lane == 0:
        out[0] = 0
    cute.arch.sync_threads()
    # The native small-n path forms the retained partition concurrently.
    if n <= 6144:
        for k in cutlass.range(lane, m, 128):
            if keep[rows[k]] == 1:
                a, b = pairs[k, 0], pairs[k, 1]
                joining = cutlass.Boolean(True)
                while joining and a >= 0 and b >= 0 and a != b:
                    hi, lo = max(a, b), min(a, b)
                    prev = cute.arch.atomic_min(parent.iterator + hi * cute.get(parent.stride, mode=[0]), lo)
                    joining = prev != hi
                    a, b = prev, lo
        cute.arch.sync_threads()
        for j in cutlass.range(lane, n, 128):
            root = j
            while parent[root] != root:
                root = parent[root]
            sizes[j] = root
        cute.arch.sync_threads()
        for j in cutlass.range(lane, n, 128):
            parent[j] = sizes[j]
            sizes[j] = 0
        cute.arch.sync_threads()
        for j in cutlass.range(lane, n, 128):
            cute.arch.atomic_add(sizes.iterator + parent[j] * cute.get(sizes.stride, mode=[0]), cutlass.Int32(1))
        cute.arch.sync_threads()
    first_phase = cutlass.Int32(2 if n <= 6144 else 1)
    for phase in cutlass.range(first_phase, 3):
        for first in cutlass.range(0, m, 128):
            k = first + lane
            row = cutlass.Int32(0)
            a, b, tag = cutlass.Int32(-1), cutlass.Int32(-1), cutlass.Int32(0)
            if k < m:
                row, a, b, tag = rows[k], pairs[k, 0], pairs[k, 1], cutlass.Int32(keep[rows[k]])
            # Snapshot roots before the ordered joins, exactly as the tiled CUDA path.
            if tag == phase and a >= 0 and b >= 0 and a != b:
                while parent[a] != a:
                    a = parent[a]
                while parent[b] != b:
                    b = parent[b]
                if a != b and phase == 2 and sizes[a] + sizes[b] > limit:
                    tag = -1
            aa[lane], bb[lane], tags[lane] = a, b, tag
            cute.arch.sync_threads()
            if lane == 0:
                for t in cutlass.range(128):
                    a, b = aa[t], bb[t]
                    if tags[t] == phase and a >= 0 and b >= 0 and a != b:
                        while parent[a] != a:
                            parent[a] = parent[parent[a]]
                            a = parent[a]
                        while parent[b] != b:
                            parent[b] = parent[parent[b]]
                            b = parent[b]
                        if a != b:
                            total = sizes[a] + sizes[b]
                            if phase == 2 and total > limit:
                                tags[t] = -1
                            else:
                                if sizes[a] < sizes[b]:
                                    tmp = a
                                    a, b = b, tmp
                                parent[b], sizes[a] = a, total
            cute.arch.sync_threads()
            if phase == 2:
                if k < m and tags[lane] < 0:
                    keep[row] = cutlass.Uint8(0)
                prefix = cutlass.Int32(0)
                for t in cutlass.range(lane):
                    prefix += cutlass.Int32(tags[t] > 0)
                if k < m and tags[lane] > 0:
                    rows[out[0] + prefix] = row
                cute.arch.sync_threads()
                if lane == 0:
                    total = cutlass.Int32(0)
                    for t in cutlass.range(128):
                        total += cutlass.Int32(tags[t] > 0)
                    out[0] += total
            cute.arch.sync_threads()
    if lane == 0:
        count[0] = out[0]


@variants(())
@cute.jit
def restrict_components(rows: cute.Tensor, count: cute.Tensor, keep: cute.Tensor,
                        pairs: cute.Tensor, parent: cute.Tensor, sizes: cute.Tensor,
                        limit: cutlass.Int32, stream: cuda.CUstream):
    _restrict(rows, count, keep, pairs, parent, sizes, limit).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _pack(rows: cute.Tensor, count: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
          rhs: cute.Tensor, pattern: cute.Tensor, endpoint: cute.Tensor, scale: cute.Tensor,
          caps: cute.Tensor, out_bases: cute.Tensor, out_matrix: cute.Tensor,
          out_rhs: cute.Tensor, subset_mask: cute.Tensor, seed: cute.Tensor,
          maximum: cutlass.Int32):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    m = count[0]
    if i < m and m <= maximum:
        row = rows[i]
        out_bases[i, 0], out_bases[i, 1] = bases[row, 0], bases[row, 1]
        out_rhs[i], subset_mask[i] = rhs[row], pattern[row]
        for h in cutlass.range_constexpr(14):
            out_matrix[h, i] = matrix[h, row]
        if endpoint[row] > 1.e-10 * scale[row]:
            unit = cutlass.Boolean(True)
            for h in cutlass.range_constexpr(14):
                if (pattern[row] & (1 << h)) != 0:
                    unit = unit and caps[bases[row, h // 7] + h % 7] == 1.0
            if unit:
                for h in cutlass.range_constexpr(14):
                    if (pattern[row] & (1 << (16 + h))) != 0:
                        col = bases[row, h // 7] + h % 7
                        old = cute.arch.atomic_or(seed.iterator + (9 + col) * cute.get(seed.stride, mode=[0]), cutlass.Int32(2))
                        if old == 0:
                            cute.arch.atomic_add(seed.iterator + (9 + cute.size(caps, mode=[0])) * cute.get(seed.stride, mode=[0]), cutlass.Int32(1))


@variants(())
@cute.jit
def live_pack(rows: cute.Tensor, count: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
              rhs: cute.Tensor, pattern: cute.Tensor, endpoint: cute.Tensor, scale: cute.Tensor,
              caps: cute.Tensor, out_bases: cute.Tensor, out_matrix: cute.Tensor,
              out_rhs: cute.Tensor, subset_mask: cute.Tensor, seed: cute.Tensor,
              maximum: cutlass.Int32, stream: cuda.CUstream):
    _pack(rows, count, bases, matrix, rhs, pattern, endpoint, scale, caps, out_bases,
          out_matrix, out_rhs, subset_mask, seed, maximum).launch(
              grid=[cute.ceil_div(cute.size(rows, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _gate(live: cute.Tensor, count: cute.Tensor, missing: cute.Tensor, step: cute.Tensor,
          status: cute.Tensor, temporary: cute.Tensor, stats: cute.Tensor,
          capacity: cutlass.Int32, maximum: cutlass.Int32, op: cutlass.Int32, handle: cutlass.Uint64):
    if cute.arch.thread_idx()[0] == 0:
        active = cutlass.Boolean(False)
        if op == 0:
            active = live[0] >= 4096 and live[0] <= capacity
            status[0], step[0] = cutlass.Int32(not active), 0
        elif op == 1:
            bad = temporary[0] != 0 or status[0] != 0 or count[0] > maximum or (missing[0] != 0 and (count[0] == 0 or step[0] >= 24))
            status[0] = cutlass.Int32(bad)
            active = missing[0] != 0 and not bad
            if active:
                step[0] += 1
        else:
            stats[0] += 1
            stats[1] += cutlass.Int32(status[0] != 0)
            stats[2] += step[0]
            active = status[0] != 0
        set_conditional(handle, cutlass.Uint32(active))


@variants(())
@cute.jit
def live_gate(live: cute.Tensor, count: cute.Tensor, missing: cute.Tensor, step: cute.Tensor,
              status: cute.Tensor, temporary: cute.Tensor, stats: cute.Tensor,
              capacity: cutlass.Int32, maximum: cutlass.Int32, op: cutlass.Int32,
              handle: cutlass.Uint64, stream: cuda.CUstream):
    _gate(live, count, missing, step, status, temporary, stats, capacity, maximum, op, handle).launch(
        grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.kernel
def _decode_component_rows(live: cute.Tensor, raw_ids: cute.Tensor, bases: cute.Tensor,
                           source_values: cute.Tensor, bound: cute.Tensor, cap: cute.Tensor,
                           column_map: cute.Tensor, count: cute.Tensor, columns: cute.Tensor,
                           values: cute.Tensor, rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live[0]:
        row = raw_ids[i]
        b, largest, terms = -bound[row], cutlass.Float64(0.0), cutlass.Int32(0)
        for h in cutlass.range_constexpr(14):
            a = source_values[h, row]
            if a != 0.0:
                j = bases[row, h // 7] + h % 7
                b += a * cutlass.Float64(cap[j])
                compact = column_map[j]
                if compact >= 0:
                    columns[terms, i], values[terms, i] = compact, a
                    terms += 1
                    largest = max(largest, abs(a))
        count[i], rhs[i], raw[i] = terms, b, row
        scale[i] = cutlass.Float64(1.0) / largest if largest != 0.0 else cutlass.Float64(0.0)


@variants(())
@cute.jit
def decode_component_rows(live: cute.Tensor, raw_ids: cute.Tensor, bases: cute.Tensor,
                          source_values: cute.Tensor, bound: cute.Tensor, cap: cute.Tensor,
                          column_map: cute.Tensor, count: cute.Tensor, columns: cute.Tensor,
                          values: cute.Tensor, rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                          stream: cuda.CUstream):
    _decode_component_rows(live, raw_ids, bases, source_values, bound, cap, column_map, count,
                           columns, values, rhs, scale, raw).launch(
        grid=[cute.ceil_div(cute.size(raw_ids, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _gather_component_columns(live_columns: cute.Tensor, column_order: cute.Tensor,
                              compact_ids: cute.Tensor, compact_cap: cute.Tensor,
                              compact_cost: cute.Tensor, mapping: cute.Tensor, local: cute.Tensor,
                              group_ids: cute.Tensor, group_cap: cute.Tensor, group_cost: cute.Tensor,
                              original_local: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(mapping, mode=[0]):
        compact = mapping[j]
        original_local[j] = local[compact] if compact >= 0 else cutlass.Int32(-1)
    if j < live_columns[0]:
        compact = column_order[j]
        group_ids[j] = compact_ids[compact]
        group_cap[j], group_cost[j] = compact_cap[compact], compact_cost[compact]


@variants(())
@cute.jit
def gather_component_columns(live_columns: cute.Tensor, column_order: cute.Tensor,
                             compact_ids: cute.Tensor, compact_cap: cute.Tensor,
                             compact_cost: cute.Tensor, mapping: cute.Tensor, local: cute.Tensor,
                             group_ids: cute.Tensor, group_cap: cute.Tensor, group_cost: cute.Tensor,
                             original_local: cute.Tensor, stream: cuda.CUstream):
    _gather_component_columns(live_columns, column_order, compact_ids, compact_cap, compact_cost,
                              mapping, local, group_ids, group_cap, group_cost, original_local).launch(
        grid=[cute.ceil_div(cute.size(mapping, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _corner_check(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                  bound: cute.Tensor, caps: cute.Tensor, state: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live[0]:
        residual = -bound[i]
        for h in cutlass.range_constexpr(14):
            a = matrix[h, i]
            if a != 0.0:
                j = bases[i, h // 7] + h % 7
                residual += a * cutlass.Float64(caps[j])
        if not cute.math.isfinite(residual):
            cute.arch.atomic_max(state.iterator + 1 * cute.get(state.stride, mode=[0]), cutlass.Int32(4))
        if residual > 0.0:
            cute.arch.atomic_or(state.iterator, cutlass.Int32(1))


@variants(())
@cute.jit
def check_upper_corner(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                       bound: cute.Tensor, caps: cute.Tensor, state: cute.Tensor, stream: cuda.CUstream):
    _corner_check(live, bases, matrix, bound, caps, state).launch(
        grid=[cute.ceil_div(cute.size(bound, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _close_columns(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                   bound: cute.Tensor, caps: cute.Tensor, movable: cute.Tensor,
                   state: cute.Tensor):
    lane = cute.arch.thread_idx()[0]
    changed = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    # One CTA provides a grid-wide barrier between closure passes, without host reads.
    for j in cutlass.range(lane, cute.size(movable, mode=[0]), 128):
        movable[j] = 0
    cute.arch.sync_threads()
    more = cutlass.Boolean(True)
    while more:
        if lane == 0:
            changed[0] = 0
        cute.arch.sync_threads()
        for i in cutlass.range(lane, live[0], 128):
            high = -bound[i]
            for h in cutlass.range_constexpr(14):
                a = matrix[h, i]
                if a != 0.0:
                    j = bases[i, h // 7] + h % 7
                    present = cute.arch.atomic_add(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(0))
                    if a > 0.0 or present == 0:
                        product = cute.math.mul(a, cutlass.Float64(caps[j]), rounding=cute.math.RoundingMode.UP)
                        high = cute.math.add(high, product, rounding=cute.math.RoundingMode.UP)
            if high > 0.0:
                for h in cutlass.range_constexpr(14):
                    a = matrix[h, i]
                    if a > 0.0:
                        j = bases[i, h // 7] + h % 7
                        if caps[j] > 0.0:
                            old = cute.arch.atomic_or(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(2))
                            if old == 0:
                                cute.arch.atomic_or(changed.iterator, cutlass.Int32(1))
        cute.arch.sync_threads()
        more = changed[0] != 0
        if lane == 0 and more:
            state[2] = 1
        cute.arch.sync_threads()


@variants(())
@cute.jit
def close_movable_columns(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                          bound: cute.Tensor, caps: cute.Tensor, movable: cute.Tensor,
                          state: cute.Tensor, stream: cuda.CUstream):
    _close_columns(live, bases, matrix, bound, caps, movable, state).launch(
        grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _select_live_rows(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                      bound: cute.Tensor, caps: cute.Tensor, mapping: cute.Tensor,
                      flags: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(flags, mode=[0]):
        keep = cutlass.Boolean(False)
        if i < live[0]:
            maximum, active = -bound[i], cutlass.Boolean(False)
            for h in cutlass.range_constexpr(14):
                a = matrix[h, i]
                if a != 0.0:
                    j = bases[i, h // 7] + h % 7
                    term = a * cutlass.Float64(caps[j])
                    if mapping[j] >= 0:
                        maximum += max(cutlass.Float64(0.0), term)
                        active = True
                    else:
                        maximum += term
            keep = active and maximum > 0.0
        flags[i] = cutlass.Int32(keep)


@cute.kernel
def _scan_blocks(flags: cute.Tensor, ranks: cute.Tensor, totals: cute.Tensor):
    lane = cute.arch.thread_idx()[0]
    block = cute.arch.block_idx()[0]
    i = block * 128 + lane
    shared = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    selected = cutlass.Boolean(False)
    if i < cute.size(flags, mode=[0]):
        selected = flags[i] != 0
    shared[lane] = cutlass.Int32(selected)
    cute.arch.sync_threads()
    for shift in cutlass.range_constexpr(7):
        offset = 1 << shift
        add = cutlass.Int32(0)
        if lane >= offset:
            add = shared[lane - offset]
        cute.arch.sync_threads()
        shared[lane] += add
        cute.arch.sync_threads()
    if i < cute.size(flags, mode=[0]):
        ranks[i] = shared[lane] - 1 if selected else cutlass.Int32(-1)
    if lane == 127:
        totals[block] = shared[lane]


@cute.kernel
def _scan_block_totals(totals: cute.Tensor, offsets: cute.Tensor, count: cute.Tensor,
                       blocks: cutlass.Int32):
    if cute.arch.thread_idx()[0] == 0:
        total = cutlass.Int32(0)
        for b in cutlass.range(blocks):
            offsets[b] = total
            total += totals[b]
        count[0] = total


@cute.kernel
def _scatter_rows(ranks: cute.Tensor, offsets: cute.Tensor, rows: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(ranks, mode=[0]) and ranks[i] >= 0:
        rows[offsets[i // 128] + ranks[i]] = i


@cute.kernel
def _clear_inactive_keep(live: cute.Tensor, keep: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(keep, mode=[0]) and i >= live[0]:
        keep[i] = cutlass.Uint8(0)


@variants(())
@cute.jit
def compact_working_rows(live: cute.Tensor, keep: cute.Tensor, ranks: cute.Tensor,
                         totals: cute.Tensor, offsets: cute.Tensor, rows: cute.Tensor,
                         count: cute.Tensor, stream: cuda.CUstream):
    """Stable source-order compaction of the live working-set keep flags.

    The caller guarantees 0 <= live[0] <= the common keep/ranks/rows capacity;
    totals and offsets each hold ceil(capacity/128) entries. Flags outside the
    live prefix are cleared before scanning, including after a count shrinks.
    """
    blocks = cute.ceil_div(cute.size(keep, mode=[0]), 128)
    _clear_inactive_keep(live, keep).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _scan_blocks(keep, ranks, totals).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _scan_block_totals(totals, offsets, count, blocks).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _scatter_rows(ranks, offsets, rows).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _subset_initial_rows(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                         rhs: cute.Tensor, keep: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(keep, mode=[0]):
        selected = cutlass.Boolean(False)
        if i < live[0]:
            upper, scale = -rhs[i], cutlass.Float64(0.0)
            for h in cutlass.range_constexpr(14):
                value = matrix[h, i]
                upper += value
                scale = max(scale, abs(value))
            selected = upper > cutlass.Float64(1.e-10)*scale
        keep[i] = cutlass.Int32(selected)


@cute.kernel
def _subset_clear_movable(movable: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(movable, mode=[0]):
        movable[j] = 0


@cute.kernel
def _subset_mark_movable(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                         keep: cute.Tensor, movable: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live[0] and keep[i] != 0:
        for h in cutlass.range_constexpr(14):
            if matrix[h, i] > 0.0:
                j = bases[i, h//7] + h%7
                cute.arch.atomic_or(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(2))


@variants(())
@cute.jit
def subset_initial_rows(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                        rhs: cute.Tensor, keep: cute.Tensor, stream: cuda.CUstream):
    """Select initial spatial subset rows, retaining original row indices."""
    _subset_initial_rows(live, bases, matrix, rhs, keep).launch(
        grid=[cute.ceil_div(cute.size(keep, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def subset_mark_movable(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                        keep: cute.Tensor, movable: cute.Tensor, stream: cuda.CUstream):
    """Rebuild positive-column marks for the current subset on either pass."""
    _subset_clear_movable(movable).launch(
        grid=[cute.ceil_div(cute.size(movable, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)
    _subset_mark_movable(live, bases, matrix, keep, movable).launch(
        grid=[cute.ceil_div(cute.size(keep, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _subset_clear_failed(failed: cute.Tensor):
    if cute.arch.thread_idx()[0] == 0:
        failed[0] = 0


@cute.kernel
def _subset_check_missing(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                          rhs: cute.Tensor, candidate: cute.Tensor, mapping: cute.Tensor,
                          raw_loss: cute.Tensor, keep: cute.Tensor, failed: cute.Tensor,
                          tolerance: cutlass.Float64):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live[0]:
        omitted = keep[i] == 0
        published, upper, change, scale = -rhs[i], -rhs[i], cutlass.Float64(0.0), cutlass.Float64(0.0)
        for h in cutlass.range_constexpr(14):
            value = matrix[h, i]
            if value != 0.0:
                j = bases[i, h//7] + h%7
                published += value * cutlass.Float64(candidate[j])
                if omitted:
                    upper += value
                    scale = max(scale, abs(value))
                    active = mapping[j]
                    if active >= 0:
                        change += value * raw_loss[active]
        before = upper-change
        invalid_omitted = omitted and (not cute.math.isfinite(upper) or not cute.math.isfinite(change)
                                       or not cute.math.isfinite(scale) or not cute.math.isfinite(before))
        violated = (not cute.math.isfinite(published) or published > tolerance or invalid_omitted or
                    (omitted and before > cutlass.Float64(1.e-10)*scale))
        if violated:
            keep[i] = 1
            cute.arch.atomic_or(failed.iterator, cutlass.Int32(1))


@variants(())
@cute.jit
def subset_check_missing(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                         rhs: cute.Tensor, candidate: cute.Tensor, mapping: cute.Tensor,
                         raw_loss: cute.Tensor, keep: cute.Tensor, failed: cute.Tensor,
                         tolerance: cutlass.Float64, stream: cuda.CUstream):
    """Merge every violated or omitted-improving source row into keep.

    mapping maps original columns to compact active columns or -1. raw_loss
    holds the unrounded, unclamped FP64 loss in that compact order. Caller owns
    valid row/column capacities and enforces the native two-pass limit.
    """
    _subset_clear_failed(failed).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _subset_check_missing(live, bases, matrix, rhs, candidate, mapping, raw_loss, keep, failed, tolerance).launch(
        grid=[cute.ceil_div(cute.size(keep, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _subset_identity(order: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(order, mode=[0]):
        order[i] = i


@variants(())
@cute.jit
def compact_subset_rows(keep: cute.Tensor, ranks: cute.Tensor, totals: cute.Tensor,
                        offsets: cute.Tensor, rows: cute.Tensor, order: cute.Tensor,
                        count: cute.Tensor, stream: cuda.CUstream):
    """Compact the current source-order subset mask and initialize row order."""
    blocks = cute.ceil_div(cute.size(keep, mode=[0]), 128)
    _scan_blocks(keep, ranks, totals).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _scan_block_totals(totals, offsets, count, blocks).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _scatter_rows(ranks, offsets, rows).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _subset_identity(order).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _subset_route(live: cute.Tensor, input_status: cute.Tensor, status: cute.Tensor,
                  failed: cute.Tensor, result: cute.Tensor, capacity: cutlass.Int32,
                  op: cutlass.Int32, handle: cutlass.Uint64):
    if cute.arch.thread_idx()[0] == 0:
        active = cutlass.Boolean(False)
        if op == 0:
            active = input_status[2] == 0 and live[0] >= 0 and live[0] <= capacity and live[0] <= 4096
            result[0], result[1] = 0, cutlass.Int32(active)
        elif op == 1:
            active = status[0] == 0
        elif op == 2:
            active = status[0] == 0 and failed[0] != 0
        else:
            complete = result[1] != 0 and status[0] == 0 and failed[0] == 0
            result[0] = cutlass.Int32(complete)
            active = complete if op == 4 else not complete
        set_conditional(handle, cutlass.Uint32(active))


@variants(())
@cute.jit
def subset_route(live: cute.Tensor, input_status: cute.Tensor, status: cute.Tensor,
                 failed: cute.Tensor, result: cute.Tensor, capacity: cutlass.Int32,
                 op: cutlass.Int32, handle: cutlass.Uint64, stream: cuda.CUstream):
    """Gate eligibility, verification, retry, fallback or successful publication."""
    _subset_route(live, input_status, status, failed, result, capacity, op, handle).launch(
        grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.kernel
def _subset_publish(live_columns: cute.Tensor, compact_ids: cute.Tensor, cap: cute.Tensor,
                    loss: cute.Tensor, candidate: cute.Tensor, precise: cute.Tensor,
                    status: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if status[0] == 0 and j < live_columns[0]:
        value = min(cap[j], max(cutlass.Float64(0.0), cap[j]-loss[j]))
        candidate[compact_ids[j]] = cutlass.Float32(value)
        precise[9+compact_ids[j]] = value


@variants(())
@cute.jit
def subset_publish(live_columns: cute.Tensor, compact_ids: cute.Tensor, cap: cute.Tensor,
                   loss: cute.Tensor, candidate: cute.Tensor, precise: cute.Tensor,
                   status: cute.Tensor, stream: cuda.CUstream):
    _subset_publish(live_columns, compact_ids, cap, loss, candidate, precise, status).launch(
        grid=[cute.ceil_div(cute.size(cap, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def select_and_compact_rows(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                            bound: cute.Tensor, caps: cute.Tensor, mapping: cute.Tensor,
                            flags: cute.Tensor, rows: cute.Tensor, count: cute.Tensor,
                            totals: cute.Tensor, offsets: cute.Tensor, stream: cuda.CUstream):
    blocks = cute.ceil_div(cute.size(flags, mode=[0]), 128)
    _select_live_rows(live, bases, matrix, bound, caps, mapping, flags).launch(
        grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _scan_blocks(flags, flags, totals).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _scan_block_totals(totals, offsets, count, blocks).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _scatter_rows(flags, offsets, rows).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _scatter_columns(movable: cute.Tensor, caps: cute.Tensor, objective: cute.Tensor,
                     mapping: cute.Tensor, ids: cute.Tensor, compact_cap: cute.Tensor,
                     compact_cost: cute.Tensor, offsets: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(movable, mode=[0]) and mapping[j] >= 0:
        rank = offsets[j // 128] + mapping[j]
        mapping[j] = rank
        ids[rank] = j
        compact_cap[rank] = cutlass.Float64(caps[j])
        compact_cost[rank] = cutlass.Float64(objective[j])


@variants(())
@cute.jit
def compact_columns(movable: cute.Tensor, caps: cute.Tensor, objective: cute.Tensor,
                    mapping: cute.Tensor, ids: cute.Tensor, compact_cap: cute.Tensor,
                    compact_cost: cute.Tensor, work: cute.Tensor, totals: cute.Tensor,
                    offsets: cute.Tensor, stream: cuda.CUstream):
    blocks = cute.ceil_div(cute.size(movable, mode=[0]), 128)
    _scan_blocks(movable, mapping, totals).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)
    _scan_block_totals(totals, offsets, work, blocks).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _scatter_columns(movable, caps, objective, mapping, ids, compact_cap, compact_cost, offsets).launch(
        grid=[blocks, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _init_group_parents(parent: cute.Tensor, live_columns: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < live_columns[0]:
        parent[j] = j


@cute.kernel
def _join_group_rows(parent: cute.Tensor, row_count: cute.Tensor, row_columns: cute.Tensor,
                     live_rows: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live_rows[0] and row_count[i] > 0:
        first = row_columns[0, i]
        for h in cutlass.range(1, row_count[i]):
            a, b = first, row_columns[h, i]
            joining = cutlass.Boolean(True)
            while joining and a != b:
                hi, lo = max(a, b), min(a, b)
                previous = cute.arch.atomic_min(parent.iterator + hi * cute.get(parent.stride, mode=[0]), lo)
                joining = previous != hi
                a, b = previous, lo


@variants(())
@cute.jit
def join_component_rows(parent: cute.Tensor, live_columns: cute.Tensor, row_count: cute.Tensor,
                        row_columns: cute.Tensor, live_rows: cute.Tensor, stream: cuda.CUstream):
    _init_group_parents(parent, live_columns).launch(
        grid=[cute.ceil_div(cute.size(parent, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)
    _join_group_rows(parent, row_count, row_columns, live_rows).launch(
        grid=[cute.ceil_div(cute.size(row_count, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _plan_groups(parent: cute.Tensor, live_columns: cute.Tensor, row_count: cute.Tensor,
                 row_columns: cute.Tensor, live_rows: cute.Tensor, groups: cute.Tensor,
                 local: cute.Tensor, widths: cute.Tensor, counts: cute.Tensor,
                 col_begin: cute.Tensor, row_begin: cute.Tensor, inverse_begin: cute.Tensor,
                 header: cute.Tensor, inverse_capacity: cutlass.Int64, native_width: cutlass.Int32):
    # One device thread assigns deterministic native root order and workspace offsets.
    if cute.arch.thread_idx()[0] == 0:
        n, m = live_columns[0], live_rows[0]
        ng = cutlass.Int32(0)
        for j in cutlass.range(n):
            root = j
            while parent[root] != root:
                root = parent[root]
            groups[j] = root
            widths[j], counts[j] = 0, 0
        for j in cutlass.range(n):
            if groups[j] == j:
                parent[j] = ng
                ng += 1
        for j in cutlass.range(n):
            g = parent[groups[j]]
            groups[j] = g
            local[j] = widths[g]
            widths[g] += 1
        for i in cutlass.range(m):
            if row_count[i] > 0:
                counts[groups[row_columns[0, i]]] += 1
        col, row, inverse = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int64(0)
        for g in cutlass.range(ng):
            col_begin[g], row_begin[g], inverse_begin[g] = col, row, inverse
            col += widths[g]
            row += counts[g]
            inverse += cutlass.Int64(widths[g]) * cutlass.Int64(widths[g])
        enabled = cutlass.Int32(0)
        if n >= 2 and m > 0 and (ng > 1 or n > native_width):
            if inverse <= inverse_capacity:
                enabled = 1
            elif n > native_width:
                enabled = 2
                for g in cutlass.range(ng):
                    inverse_begin[g] = 0
        header[0], header[1], header[2] = ng, enabled, 0
        header[3] = cutlass.Int32(m - row)


@cute.kernel
def _clear_segments(segments: cute.Tensor):
    i = cutlass.Int64(cute.arch.block_idx()[0]) * 128 + cutlass.Int64(cute.arch.thread_idx()[0])
    tiles = cutlass.Int64(cute.size(segments, mode=[1]))
    if i < cutlass.Int64(cute.size(segments, mode=[0])) * tiles:
        segments[i // tiles, i % tiles] = 0


@cute.kernel
def _count_segments(live_rows: cute.Tensor, row_count: cute.Tensor, row_columns: cute.Tensor,
                    groups: cute.Tensor, segments: cute.Tensor):
    lane = cute.arch.thread_idx()[0] % 32
    segment = cute.arch.block_idx()[0] * 4 + cute.arch.thread_idx()[0] // 32
    nsegments = cute.size(segments, mode=[1])
    if segment < nsegments:
        m = cutlass.Int64(live_rows[0])
        begin = m * cutlass.Int64(segment) // cutlass.Int64(nsegments)
        end = m * cutlass.Int64(segment + 1) // cutlass.Int64(nsegments)
        for base in cutlass.range(begin, end, 32):
            i = base + cutlass.Int64(lane)
            g = cutlass.Int32(-1)
            if i < end and row_count[i] > 0:
                g = groups[row_columns[0, i]]
            matches = cute.arch.match_sync(cutlass.Uint32(0xffffffff), g)
            first = 31 - cute.arch.clz(matches & (cutlass.Uint32(0) - matches))
            if g >= 0 and lane == first:
                cute.arch.atomic_add(segments.iterator + cute.crd2idx((g, segment), segments.layout),
                                     cutlass.Int32(cute.arch.popc(matches)))


@cute.kernel
def _offset_segments(header: cute.Tensor, segments: cute.Tensor):
    g = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if g < header[0]:
        total = cutlass.Int32(0)
        for tile in cutlass.range(cute.size(segments, mode=[1])):
            n = segments[g, tile]
            segments[g, tile] = total
            total += n


@cute.kernel
def _scatter_group_columns(live_columns: cute.Tensor, groups: cute.Tensor, local: cute.Tensor,
                           col_begin: cute.Tensor, column_order: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live_columns[0]:
        g = groups[i]
        column_order[col_begin[g] + local[i]] = i


@cute.kernel
def _scatter_group_rows(live_rows: cute.Tensor, row_count: cute.Tensor, row_columns: cute.Tensor,
                        groups: cute.Tensor, local: cute.Tensor, row_begin: cute.Tensor,
                        row_order: cute.Tensor, local_columns: cute.Tensor, segments: cute.Tensor):
    lane = cute.arch.thread_idx()[0] % 32
    segment = cute.arch.block_idx()[0] * 4 + cute.arch.thread_idx()[0] // 32
    nsegments = cute.size(segments, mode=[1])
    if segment < nsegments:
        m = cutlass.Int64(live_rows[0])
        begin = m * cutlass.Int64(segment) // cutlass.Int64(nsegments)
        end = m * cutlass.Int64(segment + 1) // cutlass.Int64(nsegments)
        for base in cutlass.range(begin, end, 32):
            i = base + cutlass.Int64(lane)
            g = cutlass.Int32(-1)
            if i < end and row_count[i] > 0:
                g = groups[row_columns[0, i]]
            matches = cute.arch.match_sync(cutlass.Uint32(0xffffffff), g)
            first = 31 - cute.arch.clz(matches & (cutlass.Uint32(0) - matches))
            dest = cutlass.Int32(0)
            if g >= 0 and lane == first:
                offset = segments[g, segment]
                segments[g, segment] = offset + cutlass.Int32(cute.arch.popc(matches))
                dest = row_begin[g] + offset
            dest = cute.arch.shuffle_sync(dest, first)
            if g >= 0:
                earlier = matches & ((cutlass.Uint32(1) << lane) - cutlass.Uint32(1))
                row_order[dest + cutlass.Int32(cute.arch.popc(earlier))] = cutlass.Int32(i)
                for h in cutlass.range(row_count[i]):
                    local_columns[h, i] = local[row_columns[h, i]]
            cute.arch.sync_warp()


@variants(())
@cute.jit
def plan_component_groups(parent: cute.Tensor, live_columns: cute.Tensor, row_count: cute.Tensor,
                          row_columns: cute.Tensor, live_rows: cute.Tensor, groups: cute.Tensor,
                          local: cute.Tensor, widths: cute.Tensor, counts: cute.Tensor,
                          col_begin: cute.Tensor, row_begin: cute.Tensor, inverse_begin: cute.Tensor,
                          header: cute.Tensor, column_order: cute.Tensor, row_order: cute.Tensor,
                          local_columns: cute.Tensor, segments: cute.Tensor,
                          inverse_capacity: cutlass.Int64, native_width: cutlass.Int32, stream: cuda.CUstream):
    _plan_groups(parent, live_columns, row_count, row_columns, live_rows, groups, local, widths, counts,
                 col_begin, row_begin, inverse_begin, header, inverse_capacity, native_width).launch(
                     grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    segment_elements = cutlass.Int64(cute.size(segments, mode=[0])) * cutlass.Int64(cute.size(segments, mode=[1]))
    _clear_segments(segments).launch(
        grid=[cutlass.Int32(cute.ceil_div(segment_elements, 128)), 1, 1],
        block=[128, 1, 1], stream=stream)
    _count_segments(live_rows, row_count, row_columns, groups, segments).launch(
        grid=[cute.ceil_div(cute.size(segments, mode=[1]), 4), 1, 1], block=[128, 1, 1], stream=stream)
    _offset_segments(header, segments).launch(
        grid=[cute.ceil_div(cute.size(segments, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)
    _scatter_group_columns(live_columns, groups, local, col_begin, column_order).launch(
        grid=[cute.ceil_div(cute.size(parent, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)
    _scatter_group_rows(live_rows, row_count, row_columns, groups, local, row_begin,
                        row_order, local_columns, segments).launch(
        grid=[cute.ceil_div(cute.size(segments, mode=[1]), 4), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _reset_components(parent: cute.Tensor, counts: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(parent, mode=[0]):
        parent[j], counts[j] = j, 0


@cute.kernel
def _positive_edges(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                    caps: cute.Tensor, violated: cute.Tensor, parent: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live[0] and violated[i] != 0:
        first = cutlass.Int32(-1)
        for h in cutlass.range_constexpr(14):
            j = bases[i, h // 7] + h % 7
            if matrix[h, i] > 0.0 and caps[j] > 0.0:
                if first < 0:
                    first = j
                else:
                    a, b = first, j
                    joining = cutlass.Boolean(True)
                    while joining and a != b:
                        hi, lo = max(a, b), min(a, b)
                        previous = cute.arch.atomic_min(parent.iterator + hi * cute.get(parent.stride, mode=[0]), lo)
                        joining = previous != hi
                        a, b = previous, lo


@cute.kernel
def _count_components(parent: cute.Tensor, counts: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(parent, mode=[0]):
        root = j
        while parent[root] != root:
            root = parent[root]
        cute.arch.atomic_add(counts.iterator + root * cute.get(counts.stride, mode=[0]), cutlass.Int32(1))


@cute.kernel
def _width(counts: cute.Tensor, state: cute.Tensor, limit: cutlass.Int32):
    lane = cute.arch.thread_idx()[0]
    shared = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    peak = cutlass.Int32(0)
    for j in cutlass.range(lane, cute.size(counts, mode=[0]), 128):
        peak = max(peak, counts[j])
    shared[lane] = peak
    cute.arch.sync_threads()
    if lane == 0 and state[0] != 2:
        for j in cutlass.range(1, 128):
            peak = max(peak, shared[j])
        state[4] = peak
        state[0] = 0 if peak > limit else 3


@variants(())
@cute.jit
def measure_components(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                       caps: cute.Tensor, violated: cute.Tensor, parent: cute.Tensor,
                       counts: cute.Tensor, state: cute.Tensor, limit: cutlass.Int32, stream: cuda.CUstream):
    n, m = cute.size(parent, mode=[0]), cute.size(violated, mode=[0])
    _reset_components(parent, counts).launch(grid=[cute.ceil_div(n, 128), 1, 1], block=[128, 1, 1], stream=stream)
    _positive_edges(live, bases, matrix, caps, violated, parent).launch(grid=[cute.ceil_div(m, 128), 1, 1], block=[128, 1, 1], stream=stream)
    _count_components(parent, counts).launch(grid=[cute.ceil_div(n, 128), 1, 1], block=[128, 1, 1], stream=stream)
    _width(counts, state, limit).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _classify(widths: cute.Tensor, row_counts: cute.Tensor, header: cute.Tensor,
              work: cute.Tensor, kept: cute.Tensor, decision: cute.Tensor,
              maximum: cutlass.Int32, pricing_columns: cutlass.Int32, row_capacity: cutlass.Int32):
    lane = cute.arch.thread_idx()[0]
    smem = SmemAllocator()
    peaks = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    wide = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    peak, any_wide = cutlass.Int32(0), cutlass.Int32(0)
    if work[2] == 0 and work[0] != 0 and kept[0] != 0:
        if header[1] != 0:
            for g in cutlass.range(lane, header[0], 128):
                peak = max(peak, widths[g])
                any_wide |= cutlass.Int32(widths[g] > maximum and row_counts[g] > row_capacity)
        else:
            peak = work[0]
    peaks[lane], wide[lane] = peak, any_wide
    cute.arch.sync_threads()
    if lane == 0:
        for j in cutlass.range(1, 128):
            peak = max(peak, peaks[j])
            any_wide |= wide[j]
        overflow = header[1] == 0 and peak > pricing_columns and kept[0] > row_capacity
        reserved = peak > maximum and header[1] == 1 and any_wide == 0
        decision[0] = 1 if work[3] == 0 and (peak <= maximum or reserved) and not overflow else 0
        decision[1], decision[2] = peak, kept[0]


@variants(())
@cute.jit
def classify_batch(widths: cute.Tensor, row_counts: cute.Tensor, header: cute.Tensor,
                   work: cute.Tensor, kept: cute.Tensor, decision: cute.Tensor,
                   maximum: cutlass.Int32, pricing_columns: cutlass.Int32,
                   row_capacity: cutlass.Int32, stream: cuda.CUstream):
    _classify(widths, row_counts, header, work, kept, decision, maximum, pricing_columns, row_capacity).launch(
        grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _classify_prepared(widths: cute.Tensor, row_counts: cute.Tensor, header: cute.Tensor,
                       live_columns: cute.Tensor, kept: cute.Tensor, corner_state: cute.Tensor,
                       status: cute.Tensor, decision: cute.Tensor, maximum: cutlass.Int32,
                       pricing_columns: cutlass.Int32, row_capacity: cutlass.Int32):
    lane = cute.arch.thread_idx()[0]
    smem = SmemAllocator()
    peaks = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    wide = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    peak, any_wide = cutlass.Int32(0), cutlass.Int32(0)
    if corner_state[0] != 0 and live_columns[0] != 0 and kept[0] != 0:
        if header[1] != 0:
            for g in cutlass.range(lane, header[0], 128):
                peak = max(peak, widths[g])
                any_wide |= cutlass.Int32(widths[g] > maximum and row_counts[g] > row_capacity)
        else:
            peak = live_columns[0]
    peaks[lane], wide[lane] = peak, any_wide
    cute.arch.sync_threads()
    if lane == 0:
        for j in cutlass.range(1, 128):
            peak = max(peak, peaks[j])
            any_wide |= wide[j]
        overflow = header[1] == 0 and peak > pricing_columns and kept[0] > row_capacity
        reserved = peak > maximum and header[1] == 1 and any_wide == 0
        valid = status[0] == 0 and corner_state[1] == 0 and header[3] == 0
        decision[0] = cutlass.Int32(valid and (peak <= maximum or reserved) and not overflow)
        decision[1], decision[2] = peak, kept[0]


@variants(())
@cute.jit
def classify_prepared(widths: cute.Tensor, row_counts: cute.Tensor, header: cute.Tensor,
                      live_columns: cute.Tensor, kept: cute.Tensor, corner_state: cute.Tensor,
                      status: cute.Tensor, decision: cute.Tensor, maximum: cutlass.Int32,
                      pricing_columns: cutlass.Int32, row_capacity: cutlass.Int32,
                      stream: cuda.CUstream):
    """Classify the exact tables generated by GroupedLaunch.prepare."""
    _classify_prepared(widths, row_counts, header, live_columns, kept, corner_state, status,
                       decision, maximum, pricing_columns, row_capacity).launch(
                           grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _price(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
           x: cute.Tensor, precise: cute.Tensor, caps: cute.Tensor, pattern: cute.Tensor,
           scale: cute.Tensor, endpoint: cute.Tensor, dual: cute.Tensor, predicted: cute.Tensor,
           step: cute.Tensor, keep: cute.Tensor, keys: cute.Tensor, best: cute.Tensor,
           missing: cute.Tensor, status: cute.Tensor, tolerance: cutlass.Float64):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live[0]:
        if not cute.math.isfinite(rhs[i]):
            cute.arch.atomic_max(status.iterator, cutlass.Int32(1))
        before, gap = -rhs[i], -rhs[i]
        roundoff = cutlass.Float64(0.0)
        packed, sc = pattern[i], scale[i]
        seed, retained = step[0] == 0, keep[i] != 0
        if seed:
            before, gap = endpoint[i], endpoint[i]
        else:
            for h in cutlass.range_constexpr(14):
                if (packed & (1 << h)) != 0:
                    j = bases[i, h // 7] + h % 7
                    v, value = matrix[h, i], x[j]
                    if not retained:
                        y = precise[9 + j]
                        if cutlass.Float32(y) != value:
                            y = cutlass.Float64(value)
                        before = cute.math.fma(v, y, before)
                    gap = cute.math.fma(v, cutlass.Float64(value), gap)
                    if retained and value > 0.0 and value < caps[j]:
                        roundoff += abs(v) * cutlass.Float64(nextafter(value, cutlass.Float32(float("inf"))) - value)
        invalid = (not cute.math.isfinite(before) or not cute.math.isfinite(gap) or
                   not cute.math.isfinite(sc) or not cute.math.isfinite(roundoff) or
                   (seed and not cute.math.isfinite(dual[i])))
        if invalid or (retained and gap > tolerance):
            cute.arch.atomic_max(status.iterator, cutlass.Int32(1))
        retain = retained and gap >= -max(1.e-10 * sc, 2.0 * roundoff)
        miss = not retained and (before > 1.e-10 * sc or gap > tolerance)
        complete = step[0] >= 12
        keep[i] = cutlass.Uint8(retained or miss if complete else retain)
        key = cutlass.Uint64(0)
        if not invalid and ((seed and dual[i] > 0.0) or miss) and sc > 0.0:
            if miss:
                cute.arch.atomic_add(missing.iterator, cutlass.Int32(1))
            if not complete:
                score = dual[i] if seed else cutlass.Float32(max(before, gap if gap > tolerance else cutlass.Float64(0.0)) / sc)
                if not cute.math.isfinite(score):
                    cute.arch.atomic_max(status.iterator, cutlass.Int32(1))
                else:
                    key = cutlass.Uint64((cutlass.Uint64(score.bitcast(cutlass.Uint32)) << cutlass.Uint64(32)) | cutlass.Uint64(cutlass.Uint32(~i)))
                if seed and dual[i] == 0.0:
                    key = cutlass.Uint64(0)
                if key != cutlass.Uint64(0):
                    for h in cutlass.range_constexpr(14):
                        if (packed & (1 << h)) != 0:
                            j = bases[i, h // 7] + h % 7
                            value = predicted[j] if seed else x[j]
                            if not cute.math.isfinite(value) or not cute.math.isfinite(caps[j]):
                                cute.arch.atomic_max(status.iterator, cutlass.Int32(1))
                            positive = (packed & (1 << (16 + h))) != 0
                            if (positive and value > 0.0) or (not positive and value < caps[j]):
                                cute.arch.atomic_max(best.iterator + j * cute.get(best.stride, mode=[0]), key)
        keys[i] = key


@variants(())
@cute.jit
def live_price(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
               x: cute.Tensor, precise: cute.Tensor, caps: cute.Tensor, pattern: cute.Tensor,
               scale: cute.Tensor, endpoint: cute.Tensor, dual: cute.Tensor, predicted: cute.Tensor,
               step: cute.Tensor, keep: cute.Tensor, keys: cute.Tensor, best: cute.Tensor,
               missing: cute.Tensor, status: cute.Tensor, tolerance: cutlass.Float64, stream: cuda.CUstream):
    _price(live, bases, matrix, rhs, x, precise, caps, pattern, scale, endpoint, dual, predicted,
           step, keep, keys, best, missing, status, tolerance).launch(
               grid=[cute.ceil_div(cute.size(rhs, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _nominate(live: cute.Tensor, bases: cute.Tensor, pattern: cute.Tensor,
              keys: cute.Tensor, best: cute.Tensor, keep: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < live[0] and keys[i] != 0:
        selected = cutlass.Boolean(False)
        for h in cutlass.range_constexpr(14):
            if (pattern[i] & (1 << h)) != 0:
                j = bases[i, h // 7] + h % 7
                selected = selected or best[j] == keys[i]
        if selected:
            keep[i] = cutlass.Uint8(2)


@variants(())
@cute.jit
def live_nominate(live: cute.Tensor, bases: cute.Tensor, pattern: cute.Tensor,
                  keys: cute.Tensor, best: cute.Tensor, keep: cute.Tensor, stream: cuda.CUstream):
    _nominate(live, bases, pattern, keys, best, keep).launch(
        grid=[cute.ceil_div(cute.size(keep, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _sparse_init(source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                 bound: cute.Tensor, live: cute.Tensor, caps: cute.Tensor, objective: cute.Tensor,
                 movable: cute.Tensor, mapping: cute.Tensor, ids: cute.Tensor, compact_cap: cute.Tensor,
                 compact_cost: cute.Tensor, flags: cute.Tensor, raw_ids: cute.Tensor,
                 out_count: cute.Tensor, out_columns: cute.Tensor, out_values: cute.Tensor,
                 out_rhs: cute.Tensor, out_scale: cute.Tensor, out_raw: cute.Tensor,
                 col_totals: cute.Tensor, col_offsets: cute.Tensor, row_totals: cute.Tensor,
                 row_offsets: cute.Tensor, state: cute.Tensor):
    if cute.arch.thread_idx()[0] == 0:
        n, m = cute.size(caps, mode=[0]), live[0]
        row_cap = cute.size(flags, mode=[0])
        col_blocks, row_blocks = cute.ceil_div(n, 128), cute.ceil_div(row_cap, 128)
        bad = cutlass.Int32(0)
        bad |= cutlass.Int32(m < 0)
        bad |= cutlass.Int32(m > row_cap)
        bad |= cutlass.Int32(m > cute.size(source_count, mode=[0]))
        bad |= cutlass.Int32(m > cute.size(bound, mode=[0]))
        bad |= cutlass.Int32(m > cute.size(source_columns, mode=[1]))
        bad |= cutlass.Int32(m > cute.size(source_values, mode=[1]))
        bad |= cutlass.Int32(cute.size(source_columns, mode=[0]) != cute.size(source_values, mode=[0]))
        bad |= cutlass.Int32(cute.size(objective, mode=[0]) < n)
        bad |= cutlass.Int32(cute.size(movable, mode=[0]) != n)
        bad |= cutlass.Int32(cute.size(mapping, mode=[0]) < n)
        bad |= cutlass.Int32(cute.size(ids, mode=[0]) < n)
        bad |= cutlass.Int32(cute.size(compact_cap, mode=[0]) < n)
        bad |= cutlass.Int32(cute.size(compact_cost, mode=[0]) < n)
        bad |= cutlass.Int32(cute.size(raw_ids, mode=[0]) < row_cap)
        bad |= cutlass.Int32(cute.size(out_count, mode=[0]) < row_cap)
        bad |= cutlass.Int32(cute.size(out_raw, mode=[0]) < row_cap)
        bad |= cutlass.Int32(cute.size(out_rhs, mode=[0]) < row_cap)
        bad |= cutlass.Int32(cute.size(out_scale, mode=[0]) < row_cap)
        bad |= cutlass.Int32(cute.size(out_columns, mode=[1]) < row_cap)
        bad |= cutlass.Int32(cute.size(out_values, mode=[1]) < row_cap)
        bad |= cutlass.Int32(cute.size(out_columns, mode=[0]) < cute.size(source_columns, mode=[0]))
        bad |= cutlass.Int32(cute.size(out_values, mode=[0]) < cute.size(source_values, mode=[0]))
        bad |= cutlass.Int32(cute.size(col_totals, mode=[0]) < col_blocks)
        bad |= cutlass.Int32(cute.size(col_offsets, mode=[0]) < col_blocks)
        bad |= cutlass.Int32(cute.size(row_totals, mode=[0]) < row_blocks)
        bad |= cutlass.Int32(cute.size(row_offsets, mode=[0]) < row_blocks)
        state[0], state[1], state[2] = 0, cutlass.Int32(bad), 0


@cute.kernel
def _sparse_corner(source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                   bound: cute.Tensor, live: cute.Tensor, caps: cute.Tensor, state: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if state[1] == 0 and i < live[0]:
        size = source_count[i]
        if size < 0 or size > cute.size(source_columns, mode=[0]):
            cute.arch.atomic_max(state.iterator + cute.get(state.stride, mode=[0]), cutlass.Int32(1))
        else:
            residual = -bound[i]
            invalid = cutlass.Boolean(False)
            for h in cutlass.range(size):
                a = source_values[h, i]
                if a != 0.0:
                    j = source_columns[h, i]
                    if j < 0 or j >= cute.size(caps, mode=[0]):
                        invalid = True
                    else:
                        residual += a * cutlass.Float64(caps[j])
            if invalid:
                cute.arch.atomic_max(state.iterator + cute.get(state.stride, mode=[0]), cutlass.Int32(1))
            elif not cute.math.isfinite(residual):
                cute.arch.atomic_max(state.iterator + cute.get(state.stride, mode=[0]), cutlass.Int32(4))
            elif residual > 0.0:
                cute.arch.atomic_or(state.iterator, cutlass.Int32(1))


@cute.kernel
def _sparse_closure(source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                    bound: cute.Tensor, live: cute.Tensor, caps: cute.Tensor,
                    movable: cute.Tensor, state: cute.Tensor):
    lane = cute.arch.thread_idx()[0]
    changed = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    for j in cutlass.range(lane, cute.size(movable, mode=[0]), 128):
        movable[j] = 0
    cute.arch.sync_threads()
    more = cutlass.Boolean(state[1] == 0 and state[0] != 0)
    while more:
        if lane == 0:
            changed[0] = 0
        cute.arch.sync_threads()
        for i in cutlass.range(lane, live[0], 128):
            high = -bound[i]
            for h in cutlass.range(source_count[i]):
                a = source_values[h, i]
                if a != 0.0:
                    j = source_columns[h, i]
                    present = cute.arch.atomic_add(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(0))
                    if a > 0.0 or present == 0:
                        product = cute.math.mul(a, cutlass.Float64(caps[j]), rounding=cute.math.RoundingMode.UP)
                        high = cute.math.add(high, product, rounding=cute.math.RoundingMode.UP)
            if high > 0.0:
                for h in cutlass.range(source_count[i]):
                    a = source_values[h, i]
                    if a > 0.0:
                        j = source_columns[h, i]
                        if caps[j] > 0.0:
                            old = cute.arch.atomic_or(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(2))
                            if old == 0:
                                cute.arch.atomic_or(changed.iterator, cutlass.Int32(1))
        cute.arch.sync_threads()
        more = changed[0] != 0
        if lane == 0 and more:
            state[2] = 1
        cute.arch.sync_threads()


@cute.kernel
def _sparse_select(source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                   bound: cute.Tensor, live: cute.Tensor, caps: cute.Tensor, mapping: cute.Tensor,
                   flags: cute.Tensor, state: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(flags, mode=[0]):
        keep = cutlass.Boolean(False)
        if state[1] == 0 and state[0] != 0 and i < live[0]:
            maximum, active = -bound[i], cutlass.Boolean(False)
            for h in cutlass.range(source_count[i]):
                a = source_values[h, i]
                if a != 0.0:
                    j = source_columns[h, i]
                    term = a * cutlass.Float64(caps[j])
                    if mapping[j] >= 0:
                        maximum += max(cutlass.Float64(0.0), term)
                        active = True
                    else:
                        maximum += term
            keep = active and maximum > 0.0
        flags[i] = cutlass.Int32(keep)


@cute.kernel
def _sparse_decode(source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                   bound: cute.Tensor, caps: cute.Tensor, mapping: cute.Tensor,
                   raw_ids: cute.Tensor, retained: cute.Tensor, out_count: cute.Tensor,
                   out_columns: cute.Tensor, out_values: cute.Tensor, out_rhs: cute.Tensor,
                   out_scale: cute.Tensor, out_raw: cute.Tensor, state: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if state[1] == 0 and i < retained[0]:
        row = raw_ids[i]
        rhs, largest, terms = -bound[row], cutlass.Float64(0.0), cutlass.Int32(0)
        for h in cutlass.range(source_count[row]):
            a = source_values[h, row]
            if a != 0.0:
                j = source_columns[h, row]
                rhs += a * cutlass.Float64(caps[j])
                col = mapping[j]
                if col >= 0:
                    out_columns[terms, i], out_values[terms, i] = col, a
                    terms += 1
                    largest = max(largest, abs(a))
        out_count[i], out_rhs[i], out_raw[i] = terms, rhs, row
        out_scale[i] = cutlass.Float64(1.0) / largest if largest != 0.0 else cutlass.Float64(0.0)


@cute.kernel
def _sparse_scan(flags: cute.Tensor, ranks: cute.Tensor, totals: cute.Tensor, state: cute.Tensor):
    lane, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    i = block * 128 + lane
    shared = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((128,)))
    selected = cutlass.Boolean(False)
    if state[1] == 0 and i < cute.size(flags, mode=[0]):
        selected = flags[i] != 0
    shared[lane] = cutlass.Int32(selected)
    cute.arch.sync_threads()
    for shift in cutlass.range_constexpr(7):
        offset = 1 << shift
        add = cutlass.Int32(0)
        if lane >= offset:
            add = shared[lane - offset]
        cute.arch.sync_threads()
        shared[lane] += add
        cute.arch.sync_threads()
    if i < cute.size(flags, mode=[0]):
        ranks[i] = shared[lane] - 1 if selected else cutlass.Int32(-1)
    if state[1] == 0:
        if lane == 127:
            totals[block] = shared[lane]


@cute.kernel
def _sparse_offsets(totals: cute.Tensor, offsets: cute.Tensor, count: cute.Tensor,
                    blocks: cutlass.Int32, state: cute.Tensor):
    if cute.arch.thread_idx()[0] == 0:
        total = cutlass.Int32(0)
        if state[1] == 0:
            for b in cutlass.range(blocks):
                offsets[b] = total
                total += totals[b]
        count[0] = total


@cute.kernel
def _sparse_scatter_columns(caps: cute.Tensor, objective: cute.Tensor, mapping: cute.Tensor,
                            ids: cute.Tensor, compact_cap: cute.Tensor, compact_cost: cute.Tensor,
                            offsets: cute.Tensor, state: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if state[1] == 0 and j < cute.size(caps, mode=[0]) and mapping[j] >= 0:
        rank = offsets[j // 128] + mapping[j]
        mapping[j], ids[rank] = rank, j
        compact_cap[rank], compact_cost[rank] = cutlass.Float64(caps[j]), cutlass.Float64(objective[j])


@cute.kernel
def _sparse_scatter_rows(ranks: cute.Tensor, offsets: cute.Tensor, rows: cute.Tensor, state: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if state[1] == 0 and i < cute.size(ranks, mode=[0]) and ranks[i] >= 0:
        rows[offsets[i // 128] + ranks[i]] = i


@cute.kernel
def _scalar_mark_init(movable: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(movable, mode=[0]):
        movable[j] = 0


@cute.kernel
def _scalar_mark_positive(source_count: cute.Tensor, source_columns: cute.Tensor,
                          source_values: cute.Tensor, live: cute.Tensor,
                          movable: cute.Tensor, state: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if state[1] == 0 and i < live[0]:
        for h in cutlass.range(source_count[i]):
            if source_values[h, i] > 0.0:
                j = source_columns[h, i]
                cute.arch.atomic_or(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(1))


@cute.kernel
def _scalar_mark_relevant(source_count: cute.Tensor, source_columns: cute.Tensor,
                          source_values: cute.Tensor, bound: cute.Tensor, live: cute.Tensor,
                          caps: cute.Tensor, movable: cute.Tensor, state: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if state[1] == 0 and state[0] != 0 and i < live[0]:
        high = -bound[i]
        for h in cutlass.range(source_count[i]):
            a = source_values[h, i]
            if a != 0.0:
                j = source_columns[h, i]
                flag = cute.arch.atomic_add(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(0))
                term = a * caps[j]
                high += max(cutlass.Float64(0.0), term) if (flag & 1) != 0 else term
        if high > 0.0:
            for h in cutlass.range(source_count[i]):
                a = source_values[h, i]
                if a > 0.0:
                    j = source_columns[h, i]
                    if caps[j] > 0.0:
                        cute.arch.atomic_or(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(2))


@cute.kernel
def _scalar_mark_finish(movable: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(movable, mode=[0]):
        movable[j] = cutlass.Int32((movable[j] & 2) != 0)


@variants(())
@cute.jit
def prepare_scalar_rows(source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                        bound: cute.Tensor, live: cute.Tensor, caps: cute.Tensor, objective: cute.Tensor,
                        movable: cute.Tensor, mapping: cute.Tensor, ids: cute.Tensor,
                        compact_cap: cute.Tensor, compact_cost: cute.Tensor, live_columns: cute.Tensor,
                        flags: cute.Tensor, raw_ids: cute.Tensor, retained: cute.Tensor,
                        out_count: cute.Tensor, out_columns: cute.Tensor, out_values: cute.Tensor,
                        out_rhs: cute.Tensor, out_scale: cute.Tensor, out_raw: cute.Tensor,
                        col_totals: cute.Tensor, col_offsets: cute.Tensor, row_totals: cute.Tensor,
                        row_offsets: cute.Tensor, state: cute.Tensor, stream: cuda.CUstream):
    """Prepare scalar rows using native mark/relevant, without spatial closure.

    The ABI matches prepare_sparse_rows. The input must already have the
    native FP32 row values promoted exactly to FP64. This standalone stage is
    not yet scheduled until the scalar global simplex path is also migrated.
    """
    cb = cute.ceil_div(cute.size(caps, mode=[0]), 128)
    rb = cute.ceil_div(cute.size(flags, mode=[0]), 128)
    _sparse_init(source_count, source_columns, source_values, bound, live, caps, objective,
                 movable, mapping, ids, compact_cap, compact_cost, flags, raw_ids, out_count,
                 out_columns, out_values, out_rhs, out_scale, out_raw, col_totals, col_offsets,
                 row_totals, row_offsets, state).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _sparse_corner(source_count, source_columns, source_values, bound, live, caps, state).launch(
        grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _scalar_mark_init(movable).launch(grid=[max(1, cb), 1, 1], block=[128, 1, 1], stream=stream)
    _scalar_mark_positive(source_count, source_columns, source_values, live, movable, state).launch(
        grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _scalar_mark_relevant(source_count, source_columns, source_values, bound, live, caps, movable, state).launch(
        grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _scalar_mark_finish(movable).launch(grid=[max(1, cb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_scan(movable, mapping, col_totals, state).launch(grid=[max(1, cb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_offsets(col_totals, col_offsets, live_columns, cb, state).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _sparse_scatter_columns(caps, objective, mapping, ids, compact_cap, compact_cost, col_offsets, state).launch(
        grid=[max(1, cb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_select(source_count, source_columns, source_values, bound, live, caps, mapping, flags, state).launch(
        grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_scan(flags, flags, row_totals, state).launch(grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_offsets(row_totals, row_offsets, retained, rb, state).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _sparse_scatter_rows(flags, row_offsets, raw_ids, state).launch(grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_decode(source_count, source_columns, source_values, bound, caps, mapping, raw_ids, retained,
                   out_count, out_columns, out_values, out_rhs, out_scale, out_raw, state).launch(
                       grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def prepare_sparse_rows(source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                        bound: cute.Tensor, live: cute.Tensor, caps: cute.Tensor, objective: cute.Tensor,
                        movable: cute.Tensor, mapping: cute.Tensor, ids: cute.Tensor,
                        compact_cap: cute.Tensor, compact_cost: cute.Tensor, live_columns: cute.Tensor,
                        flags: cute.Tensor, raw_ids: cute.Tensor, retained: cute.Tensor,
                        out_count: cute.Tensor, out_columns: cute.Tensor, out_values: cute.Tensor,
                        out_rhs: cute.Tensor, out_scale: cute.Tensor, out_raw: cute.Tensor,
                        col_totals: cute.Tensor, col_offsets: cute.Tensor, row_totals: cute.Tensor,
                        row_offsets: cute.Tensor, state: cute.Tensor, stream: cuda.CUstream):
    """Prepare general sparse rows; all live counts and status remain on device.

    FP64 source_values/bound are term-major [slots,row capacity]; columns are
    Int32, zero terms are ignored in place, and source_count=0 preserves empty
    VT rows as absent constraints. caps/objective are FP64, promoted exactly
    from the source FP32 values, and remain FP64 when compacted.
    Output raw IDs and terms retain source order. Scratch arrays have at least
    ceil(column capacity/128) or ceil(row capacity/128) Int32 entries.
    state=[upper-corner positive, error, closure changed]: error 1 denotes
    insufficient capacity/invalid column and 4 nonfinite corner. Counts are
    zeroed on failure; caller must gate solve/publication on state[1]. Array
    capacities, including scalar state/count tensors, must be at least one.
    """
    cb = cute.ceil_div(cute.size(caps, mode=[0]), 128)
    rb = cute.ceil_div(cute.size(flags, mode=[0]), 128)
    _sparse_init(source_count, source_columns, source_values, bound, live, caps, objective,
                 movable, mapping, ids, compact_cap, compact_cost, flags, raw_ids, out_count,
                 out_columns, out_values, out_rhs, out_scale, out_raw, col_totals, col_offsets,
                 row_totals, row_offsets, state).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _sparse_corner(source_count, source_columns, source_values, bound, live, caps, state).launch(
        grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_closure(source_count, source_columns, source_values, bound, live, caps, movable, state).launch(
        grid=[1, 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_scan(movable, mapping, col_totals, state).launch(grid=[max(1, cb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_offsets(col_totals, col_offsets, live_columns, cb, state).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _sparse_scatter_columns(caps, objective, mapping, ids, compact_cap, compact_cost, col_offsets, state).launch(
        grid=[max(1, cb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_select(source_count, source_columns, source_values, bound, live, caps, mapping, flags, state).launch(
        grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_scan(flags, flags, row_totals, state).launch(grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_offsets(row_totals, row_offsets, retained, rb, state).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _sparse_scatter_rows(flags, row_offsets, raw_ids, state).launch(grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)
    _sparse_decode(source_count, source_columns, source_values, bound, caps, mapping, raw_ids, retained,
                   out_count, out_columns, out_values, out_rhs, out_scale, out_raw, state).launch(
                       grid=[max(1, rb), 1, 1], block=[128, 1, 1], stream=stream)


def aot_exports():
    yield compact_subset_rows, (), "solver_hybrid_dat_compact_subset_rows"
    yield subset_route, (), "solver_hybrid_dat_subset_route"
    yield subset_publish, (), "solver_hybrid_dat_subset_publish"
    yield subset_initial_rows, (), "solver_hybrid_dat_subset_initial_rows"
    yield subset_mark_movable, (), "solver_hybrid_dat_subset_mark_movable"
    yield subset_check_missing, (), "solver_hybrid_dat_subset_check_missing"
    yield compact_working_rows, (), "solver_hybrid_dat_compact_working_rows"
    yield prepare_scalar_rows, (), "solver_hybrid_dat_prepare_scalar_rows"
    yield prepare_sparse_rows, (), "solver_hybrid_dat_prepare_sparse_rows"
    yield select_and_compact_rows, (), "solver_hybrid_dat_select_and_compact_rows"
    yield gather_component_columns, (), "solver_hybrid_dat_gather_component_columns"
    yield check_upper_corner, (), "solver_hybrid_dat_check_upper_corner"
    yield close_movable_columns, (), "solver_hybrid_dat_close_movable_columns"
    yield join_component_rows, (), "solver_hybrid_dat_join_component_rows"
    yield compact_columns, (), "solver_hybrid_dat_compact_columns"
    yield plan_component_groups, (), "solver_hybrid_dat_plan_component_groups"
    yield decode_component_rows, (), "solver_hybrid_dat_decode_component_rows"
    yield measure_components, (), "solver_hybrid_dat_measure_components"
    yield classify_batch, (), "solver_hybrid_dat_classify_batch"
    yield classify_prepared, (), "solver_hybrid_dat_classify_prepared"
    yield live_price, (), "solver_hybrid_dat_live_price"
    yield live_nominate, (), "solver_hybrid_dat_live_nominate"
    yield live_pairs, (), "solver_hybrid_dat_live_pairs"
    yield restrict_components, (), "solver_hybrid_dat_restrict_components"
    yield live_pack, (), "solver_hybrid_dat_live_pack"
    yield live_gate, (), "solver_hybrid_dat_live_gate"


def aot_arguments(function, choices):
    def t(dtype, rank=1):
        return cute.runtime.make_fake_tensor(dtype, tuple(cute.sym_int32() for _ in range(rank)),
            tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,))
    i, f, d = cutlass.Int32, cutlass.Float32, cutlass.Float64
    stream = make_fake_stream()
    if function is compact_subset_rows:
        return t(i), t(i), t(i), t(i), t(i), t(i), t(i), stream
    if function is subset_route:
        return t(i), t(i), t(i), t(i), t(i), i(0), i(0), cutlass.Uint64(0), stream
    if function is subset_publish:
        return t(i), t(i), t(d), t(d), t(f), t(d), t(i), stream
    if function is subset_initial_rows:
        return t(i), t(i,2), t(d,2), t(d), t(i), stream
    if function is subset_mark_movable:
        return t(i), t(i,2), t(d,2), t(i), t(i), stream
    if function is subset_check_missing:
        return t(i), t(i,2), t(d,2), t(d), t(f), t(i), t(d), t(i), t(i), d(0), stream
    if function is compact_working_rows:
        return t(i), t(cutlass.Uint8), t(i), t(i), t(i), t(i), t(i), stream
    if function is prepare_sparse_rows or function is prepare_scalar_rows:
        return (t(i), t(i, 2), t(d, 2), t(d), t(i), t(d), t(d),
                t(i), t(i), t(i), t(d), t(d), t(i), t(i), t(i), t(i),
                t(i), t(i, 2), t(d, 2), t(d), t(d), t(i),
                t(i), t(i), t(i), t(i), t(i), stream)
    if function is select_and_compact_rows:
        return t(i), t(i, 2), t(d, 2), t(d), t(f), t(i), t(i), t(i), t(i), t(i), t(i), stream
    if function is gather_component_columns:
        return t(i), t(i), t(i), t(d), t(d), t(i), t(i), t(i), t(d), t(d), t(i), stream
    if function is check_upper_corner:
        return t(i), t(i, 2), t(d, 2), t(d), t(f), t(i), stream
    if function is close_movable_columns:
        return t(i), t(i, 2), t(d, 2), t(d), t(f), t(i), t(i), stream
    if function is join_component_rows:
        return t(i), t(i), t(i), t(i, 2), t(i), stream
    if function is compact_columns:
        return t(i), t(f), t(f), t(i), t(i), t(d), t(d), t(i), t(i), t(i), stream
    if function is plan_component_groups:
        return (*[t(i) for _ in range(3)], t(i, 2), *[t(i) for _ in range(7)], t(cutlass.Int64),
                *[t(i) for _ in range(3)], t(i, 2), t(i, 2), cutlass.Int64(0), i(0), stream)
    if function is decode_component_rows:
        return (t(i), t(i), t(i, 2), t(d, 2), t(d), t(f), t(i), t(i), t(i, 2),
                t(d, 2), t(d), t(d), t(i), stream)
    if function is measure_components:
        return t(i), t(i, 2), t(d, 2), t(f), t(i), t(i), t(i), t(i), i(0), stream
    if function is classify_batch:
        return t(i), t(i), t(i), t(i), t(i), t(i), i(0), i(0), i(0), stream
    if function is classify_prepared:
        return t(i), t(i), t(i), t(i), t(i), t(i), t(i), t(i), i(0), i(0), i(0), stream
    if function is live_price:
        return (t(i), t(i, 2), t(d, 2), t(d), t(f), t(d), t(f), t(i), t(d), t(d),
                t(f), t(f), t(i), t(cutlass.Uint8), t(cutlass.Uint64), t(cutlass.Uint64),
                t(i), t(i), d(0), stream)
    if function is live_nominate:
        return t(i), t(i, 2), t(i), t(cutlass.Uint64), t(cutlass.Uint64), t(cutlass.Uint8), stream
    if function is live_pairs:
        return t(i), t(i), t(i, 2), t(i), t(i, 2), stream
    if function is restrict_components:
        return t(i), t(i), t(cutlass.Uint8), t(i, 2), t(i), t(i), i(0), stream
    if function is live_pack:
        return (t(i), t(i), t(i, 2), t(d, 2), t(d), t(i), t(d), t(d), t(f),
                t(i, 2), t(d, 2), t(d), t(i), t(i), i(0), stream)
    return (t(i), t(i), t(i), t(i), t(i), t(i), t(i), i(0), i(0), i(0), cutlass.Uint64(0), stream)
