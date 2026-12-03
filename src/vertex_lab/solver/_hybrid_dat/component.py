"""AOT migration of the one-block spatial component dual-simplex loop.

The input is the already compacted, normalized component row table. This is an
unvalidated migration entry point: its results must not be published by the
simulation until the original-row and FP32 feasibility checks are connected.
"""
import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator
from vertex_lab.aot.declarations import variants
from vertex_lab.aot.backend import atomic_cas
from vertex_lab.common.views import view

# Match the original lane-wise candidate cache even though this first port
# executes the component's control flow on one thread.
WIDTH = 128
RESIDENT = 16


@cute.jit
def _inverse(resident: cute.Tensor, spill: cute.Tensor, slot: cute.Tensor,
             row: cutlass.Int32, column: cutlass.Int32, resident_columns: cutlass.Int32):
    k = slot[column]
    value = cutlass.Float64(row == column)
    if k >= 0:
        if k < resident_columns:
            value = resident[k, row]
        else:
            value = spill[k - resident_columns, row]
    return value


@cute.jit
def _parallel_inverse(resident: cute.Tensor, spill: cute.Tensor, slot: cute.Tensor,
                      offsets: cute.Tensor, arena: cute.Tensor, row: cutlass.Int32,
                      column: cutlass.Int32, dense: cutlass.Boolean, shared_mode: cutlass.Boolean):
    value = cutlass.Float64(row == column)
    if dense:
        value = resident[row, column]
    else:
        k = slot[column]
        if k >= 0:
            value = arena[offsets[k] + row] if shared_mode else spill[k, row]
    return value


@cute.jit
def _warp_choice(value, ident, owner, minimum: cutlass.Constexpr):
    # Shuffle both words of FP64 to preserve the full score and tie ordering.
    for level in cutlass.range_constexpr(5):
        offset = 16 >> level
        bits = value.bitcast(cutlass.Uint64)
        low = cute.arch.shuffle_sync_down(cutlass.Uint32(bits & cutlass.Uint64(0xffffffff)), offset)
        high = cute.arch.shuffle_sync_down(cutlass.Uint32(bits >> cutlass.Uint64(32)), offset)
        other = ((cutlass.Uint64(high) << cutlass.Uint64(32)) | cutlass.Uint64(low)).bitcast(cutlass.Float64)
        other_id = cute.arch.shuffle_sync_down(ident, offset)
        other_owner = cute.arch.shuffle_sync_down(owner, offset)
        better = other < value if cutlass.const_expr(minimum) else other > value
        if better or (other == value and other_id < ident):
            value, ident, owner = other, other_id, other_owner
    return value, ident, owner


@cute.jit
def _clear_structural_zeros(count: cute.Tensor, columns: cute.Tensor,
                            source_count: cute.Tensor, source_columns: cute.Tensor,
                            source_values: cute.Tensor, local_of_column: cute.Tensor,
                            column_ids: cute.Tensor, basis: cute.Tensor,
                            direction: cute.Tensor, degree: cute.Tensor,
                            owner: cute.Tensor, marked: cute.Tensor,
                            total_rows: cutlass.Int32, total_columns: cutlass.Int32,
                            entering: cutlass.Int32):
    d = cute.size(column_ids, mode=[0])
    for a in cutlass.range(d):
        marked[a] = 0
    found = cutlass.Boolean(True)
    while found:
        found = False
        for j in cutlass.range(d):
            degree[j] = 0
        if entering < 0:
            degree[-1 - entering] += 2
        else:
            for h in cutlass.range(count[entering]):
                degree[columns[h, entering]] += 2
        for a in cutlass.range(d):
            if marked[a] == 0:
                ident = basis[a]
                if ident >= total_rows:
                    j = (ident - total_rows) % total_columns
                    for local in cutlass.range(d):
                        if column_ids[local] == j:
                            degree[local] += 1
                            owner[local] = a
                else:
                    for h in cutlass.range(source_count[ident]):
                        if source_values[h, ident] != 0.0:
                            j = source_columns[h, ident]
                            local = local_of_column[j]
                            if local >= 0:
                                degree[local] += 1
                                owner[local] = a
        for j in cutlass.range(d):
            if degree[j] == 1:
                marked[owner[j]] = 1
                found = True
    for a in cutlass.range(d):
        if marked[a] != 0:
            direction[a] = 0.0


@cute.kernel
def _component(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
               rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
               source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
               source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
               degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor, column_ids: cute.Tensor, order: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor, loss: cute.Tensor,
               basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
               slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor,
               spill: cute.Tensor, status: cute.Tensor, total_rows: cutlass.Int32,
               total_columns: cutlass.Int32, box_tol: cutlass.Float64, publish_tol: cutlass.Float64):
    # One thread retains the original logical lane cache and comparison order.
    # The basis inverse remains resident for the first columns and spills the
    # remaining materialized columns into the caller-owned arena.
    smem = SmemAllocator()
    resident = smem.allocate_tensor(cutlass.Float64, cute.make_layout((RESIDENT, 256), stride=(256, 1)))
    cached = smem.allocate_tensor(cutlass.Int32, cute.make_layout((WIDTH,)))
    eligible = smem.allocate_tensor(cutlass.Int32, cute.make_layout((WIDTH,)))
    if cute.arch.thread_idx()[0] == 0:
        d, m = cute.size(cap, mode=[0]), cute.size(raw, mode=[0])
        status[0], status[1] = 0, 0
        resident_columns = cutlass.Int32(RESIDENT if d <= 256 else 0)
        if cute.size(spill, mode=[0]) < max(0, d - resident_columns) or cute.size(spill, mode=[1]) < d:
            status[0] = 1
        else:
            for j in cutlass.range(d):
                slot[j], loss[j], basic[j], basis[j] = -1, 0.0, cost[j], total_rows + column_ids[j]
            for lane in cutlass.range(WIDTH):
                cached[lane], eligible[lane] = -1, 1
            used, iteration, reconstruction = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)
            refill = cutlass.Boolean(True)
            done = cutlass.Boolean(False)
            limit = max(1024, 2 * d)
            while iteration < limit and not done and status[0] == 0:
                best, best_id, best_owner = cutlass.Float64(1.e-10), cutlass.Int32(2147483647), cutlass.Int32(-2147483647)
                for lane in cutlass.range(WIDTH):
                    score, row = cutlass.Float64(1.e-10), cutlass.Int32(-1)
                    if refill:
                        for i in cutlass.range(lane, m, WIDTH):
                            candidate = order[i]
                            v = rhs[candidate]
                            for h in cutlass.range(count[candidate]):
                                v -= values[h, candidate] * loss[columns[h, candidate]]
                            v *= scale[candidate]
                            if v > score or (v == score and v > 1.e-10 and (row < 0 or raw[candidate] < raw[row])):
                                score, row = v, candidate
                        cached[lane] = row
                        eligible[lane] = cutlass.Int32(row >= 0)
                    elif cached[lane] >= 0 and eligible[lane] != 0:
                        row = cached[lane]
                        score = rhs[row]
                        for h in cutlass.range(count[row]):
                            score -= values[h, row] * loss[columns[h, row]]
                        score *= scale[row]
                    if row >= 0 and score > 1.e-10:
                        if score > best or (score == best and raw[row] < best_id):
                            best, best_id, best_owner = score, raw[row], row
                    for a in cutlass.range(lane, d, WIDTH):
                        lo, hi = -loss[a], loss[a] - cap[a]
                        if lo > box_tol and (lo > best or (lo == best and total_rows + column_ids[a] < best_id)):
                            best, best_id, best_owner = lo, total_rows + column_ids[a], -1 - a
                        if hi > box_tol and (hi > best or (hi == best and total_rows + total_columns + column_ids[a] < best_id)):
                            best, best_id, best_owner = hi, total_rows + total_columns + column_ids[a], -1 - a
                if best_id == 2147483647:
                    if refill:
                        done = True
                    else:
                        refill = True
                else:
                    refill = False
                    iteration += 1
                    leave, leave_id, leaving = cutlass.Float64(1.e300), cutlass.Int32(2147483647), cutlass.Int32(-1)
                    peak_word = cutlass.Uint64(0)
                    for a in cutlass.range(d):
                        v = cutlass.Float64(0.0)
                        if best_owner < 0:
                            v = _inverse(resident, spill, slot, a, -1 - best_owner, resident_columns)
                            if best_id >= total_rows + total_columns:
                                v = -v
                        else:
                            for h in cutlass.range(count[best_owner]):
                                v += _inverse(resident, spill, slot, a, columns[h, best_owner], resident_columns) * values[h, best_owner]
                            v *= scale[best_owner]
                        direction[a] = v
                        peak_word = max(peak_word, abs(v).bitcast(cutlass.Uint64) >> cutlass.Uint64(32))
                        if v > 1.e-10:
                            ratio = max(cutlass.Float64(0.0), basic[a]) / v
                            if ratio < leave or (ratio == leave and basis[a] < leave_id):
                                leave, leave_id, leaving = ratio, basis[a], a
                    # The sparse large-component path verifies tiny pivots by
                    # propagating proven structural zeros through the basis.
                    list_support = d > 1024
                    peak_upper = ((peak_word + cutlass.Uint64(1)) << cutlass.Uint64(32)).bitcast(cutlass.Float64)
                    if list_support and leaving >= 0 and direction[leaving] <= cutlass.Float64(1.7763568394002505e-15) * peak_upper:
                        _clear_structural_zeros(count, columns, source_count, source_columns,
                                                source_values, local_of_column, column_ids, basis,
                                                direction, degree, owner, marked, total_rows,
                                                total_columns, best_owner)
                        leave, leave_id, leaving = cutlass.Float64(1.e300), cutlass.Int32(2147483647), cutlass.Int32(-1)
                        for a in cutlass.range(d):
                            if direction[a] > 1.e-10:
                                ratio = max(cutlass.Float64(0.0), basic[a]) / direction[a]
                                if ratio < leave or (ratio == leave and basis[a] < leave_id):
                                    leave, leave_id, leaving = ratio, basis[a], a
                    verification_scale = cutlass.Float64(1.4901161193847656e-8)
                    verify = list_support and reconstruction < 2 and best <= verification_scale and best * leave > verification_scale
                    if leaving < 0 or verify:
                        if reconstruction < (2 if list_support else 1):
                            refine = reconstruction != 0
                            # Recompute each basis RHS from the original row in
                            # its original term order, including fixed columns.
                            for a in cutlass.range(d):
                                ident, b = basis[a], cutlass.Float64(0.0)
                                if ident >= total_rows:
                                    j = (ident - total_rows) % total_columns
                                    for local in cutlass.range(d):
                                        if column_ids[local] == j:
                                            if refine:
                                                b = loss[local] if ident < total_rows + total_columns else cap[local] - loss[local]
                                            elif ident < total_rows + total_columns:
                                                b = cap[local]
                                else:
                                    b = source_bound[ident]
                                    row_scale = cutlass.Float64(0.0)
                                    for h in cutlass.range(source_count[ident]):
                                        j = source_columns[h, ident]
                                        value = source_values[h, ident]
                                        if value != 0.0:
                                            local = local_of_column[j]
                                            if local < 0:
                                                b = cute.math.fma(-value, source_cap[j], b)
                                            else:
                                                row_scale = max(row_scale, abs(value))
                                                if refine:
                                                    b = cute.math.fma(-value, source_cap[j] - loss[local], b)
                                    b /= row_scale
                                direction[a] = b
                            for j in cutlass.range(d):
                                v = cutlass.Float64(0.0)
                                for a in cutlass.range(d):
                                    v = cute.math.fma(_inverse(resident, spill, slot, a, j, resident_columns), direction[a], v)
                                loss[j] = loss[j] - v if refine else cap[j] - v
                            reconstruction += 1
                            refill = True
                            iteration -= 1
                        else:
                            status[0] = 2
                    else:
                        reconstruction = 0
                        denom = direction[leaving]
                        step = basic[leaving] / denom
                        fresh = slot[leaving] < 0
                        for j in cutlass.range(d):
                            pivot[j] = _inverse(resident, spill, slot, leaving, j, resident_columns) / denom if slot[j] >= 0 or j == leaving else cutlass.Float64(0.0)
                        for k in cutlass.range(used + cutlass.Int32(fresh)):
                            added = k == used
                            j = leaving if added else original[k]
                            for a in cutlass.range(d):
                                if added or direction[a] != 0.0 or a == leaving:
                                    prior = cutlass.Float64(a == j) if added else _inverse(resident, spill, slot, a, j, resident_columns)
                                    value = pivot[j] if a == leaving else prior - direction[a] * pivot[j]
                                    if k < resident_columns:
                                        resident[k, a] = value
                                    else:
                                        spill[k - resident_columns, a] = value
                        if fresh:
                            slot[leaving], original[used] = used, leaving
                            used += 1
                        for a in cutlass.range(d):
                            basic[a] = step if a == leaving else basic[a] - step * direction[a]
                            if a == leaving:
                                basis[a] = best_id
                            loss[a] += best * pivot[a]
            status[1] = iteration
            if iteration == limit:
                status[0] = 3
            for j in cutlass.range(d):
                v = cap[j] - loss[j]
                if status[0] == 0 and (not cute.math.isfinite(v) or v < -publish_tol or v > cap[j] + publish_tol):
                    status[0] = 5


@variants(())
@cute.jit
def component(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
              rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
              source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
              source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
              degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor, column_ids: cute.Tensor, order: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor, loss: cute.Tensor,
              basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
              slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor,
              spill: cute.Tensor, status: cute.Tensor, total_rows: cutlass.Int32,
              total_columns: cutlass.Int32, box_tol: cutlass.Float64, publish_tol: cutlass.Float64, stream: cuda.CUstream):
    _component(count, columns, values, rhs, scale, raw, source_count, source_columns, source_values,
               source_bound, source_cap, local_of_column, degree, owner, marked, column_ids, order, cap, cost, loss, basic,
               direction, pivot, slot, original, basis, spill, status,
               total_rows, total_columns, box_tol, publish_tol).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)



@cute.jit
def _component_parallel_body(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                        rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                        source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                        source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
                        degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor,
                        column_ids: cute.Tensor, order: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
                        loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
                        slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor, spill: cute.Tensor,
                        offsets: cute.Tensor, arena: cute.Tensor, arena_used: cute.Tensor,
                        status: cute.Tensor, total_rows: cutlass.Int32, total_columns: cutlass.Int32,
                        arena_capacity: cutlass.Int32, shared_mode: cutlass.Boolean,
                        box_tol: cutlass.Float64, publish_tol: cutlass.Float64,
                        price_loss: cute.Tensor, price_scores: cute.Tensor, price_owners: cute.Tensor,
                        requests: cute.Tensor, completed: cute.Tensor, group: cutlass.Int32,
                        groups: cutlass.Int32, blocks: cutlass.Int32, cooperative: cutlass.Constexpr):
    tid = cute.arch.thread_idx()[0]
    d, m = cute.size(cap, mode=[0]), cute.size(order, mode=[0])
    dense = d <= 64
    smem = SmemAllocator()
    resident = smem.allocate_tensor(cutlass.Float64, cute.make_layout((64, 65), stride=(65, 1)))
    scores = smem.allocate_tensor(cutlass.Float64, cute.make_layout((WIDTH,)))
    ids = smem.allocate_tensor(cutlass.Int32, cute.make_layout((WIDTH,)))
    owners = smem.allocate_tensor(cutlass.Int32, cute.make_layout((WIDTH,)))
    state = smem.allocate_tensor(cutlass.Int32, cute.make_layout((10,)))
    scalar = smem.allocate_tensor(cutlass.Float64, cute.make_layout((4,)))
    if tid == 0:
        status[0], status[1] = 0, 0
        # done, pivots, reconstruction, refill, used, entering owner/id, leaving, fresh
        for k in cutlass.range_constexpr(10):
            state[k] = 0
        state[3] = 1
        state[4] = d if dense else 0
        if not dense and not shared_mode and (cute.size(spill, mode=[0]) < d or cute.size(spill, mode=[1]) < d):
            status[0], state[0] = 1, 1
    cute.arch.sync_threads()
    for j in cutlass.range(tid, d, WIDTH):
        slot[j], loss[j], basic[j], basis[j] = (j if dense else -1), 0.0, cost[j], total_rows + column_ids[j]
        if not cute.math.isfinite(cap[j]) or cap[j] < 0.0 or not cute.math.isfinite(cost[j]):
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
        if dense:
            original[j] = j
            for a in cutlass.range(d):
                resident[a, j] = cutlass.Float64(a == j)
    cached = cutlass.Int32(-1)
    cached_id, cached_count = cutlass.Int32(2147483647), cutlass.Int32(0)
    cached_rhs, cached_scale = cutlass.Float64(0.0), cutlass.Float64(0.0)
    cached_values = cute.make_rmem_tensor(cute.make_layout((14,)), cutlass.Float64)
    cached_columns = cute.make_rmem_tensor(cute.make_layout((14,)), cutlass.Int32)
    cute.arch.sync_threads()
    if tid == 0 and status[0] != 0:
        state[0] = 1
    cute.arch.sync_threads()
    limit = max(1024, 2 * d)
    while state[0] == 0 and state[1] < limit:
        best, best_id, best_owner = cutlass.Float64(1.e-10), cutlass.Int32(2147483647), cutlass.Int32(-2147483647)
        row, row_score = cached, cutlass.Float64(1.e-10)
        if state[3] != 0:
            row = -1
            if cutlass.const_expr(cooperative):
                if blocks > 1:
                    if state[9] > 0:
                        if tid < d:
                            price_loss[group, tid] = loss[tid]
                        cute.arch.sync_threads()
                        if tid == 0:
                            cute.arch.atomic_exch(requests.iterator + group * cute.get(requests.stride, mode=[0]), state[9], sem="release", scope="gpu")
                    if state[9] == 0:
                        row_score, row = price_scores[group, tid], price_owners[group, tid]
                    else:
                        for i in cutlass.range(tid, m, blocks * WIDTH):
                            candidate = order[i]
                            v = rhs[candidate]
                            for h in cutlass.range(count[candidate]):
                                v -= values[h, candidate] * loss[columns[h, candidate]]
                            v *= scale[candidate]
                            if not cute.math.isfinite(v):
                                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                            if v > row_score or (v == row_score and v > 1.e-10 and (row < 0 or raw[candidate] < raw[row])):
                                row_score, row = v, candidate
                        if tid == 0:
                            for rank in cutlass.range(1, blocks):
                                b = group + rank * groups
                                flag = cute.arch.atomic_add(completed.iterator + b * cute.get(completed.stride, mode=[0]), cutlass.Int32(0), sem="acquire", scope="gpu")
                                while flag != state[9]:
                                    flag = cute.arch.atomic_add(completed.iterator + b * cute.get(completed.stride, mode=[0]), cutlass.Int32(0), sem="acquire", scope="gpu")
                        cute.arch.sync_threads()
                    for rank in cutlass.range(1, blocks):
                        b = group + rank * groups
                        candidate, v = price_owners[b, tid], price_scores[b, tid]
                        if not cute.math.isfinite(v):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                        if candidate >= 0 and (v > row_score or (v == row_score and (row < 0 or raw[candidate] < raw[row]))):
                            row_score, row = v, candidate
                    if tid == 0:
                        state[9] += 1
                    cute.arch.sync_threads()
                else:
                    for i in cutlass.range(tid, m, WIDTH):
                        candidate = order[i]
                        v = rhs[candidate]
                        for h in cutlass.range(count[candidate]):
                            v -= values[h, candidate] * loss[columns[h, candidate]]
                        v *= scale[candidate]
                        if not cute.math.isfinite(v):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                        if v > row_score or (v == row_score and v > 1.e-10 and (row < 0 or raw[candidate] < raw[row])):
                            row_score, row = v, candidate
            else:
                for i in cutlass.range(tid, m, WIDTH):
                    candidate = order[i]
                    v = rhs[candidate]
                    for h in cutlass.range(count[candidate]):
                        v -= values[h, candidate] * loss[columns[h, candidate]]
                    v *= scale[candidate]
                    if not cute.math.isfinite(v):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                    if v > row_score or (v == row_score and v > 1.e-10 and (row < 0 or raw[candidate] < raw[row])):
                        row_score, row = v, candidate
            cached = row
            if cached >= 0:
                cached_id, cached_count = raw[cached], count[cached]
                cached_rhs, cached_scale = rhs[cached], scale[cached]
                if cached_count <= 14:
                    for h in cutlass.range_constexpr(14):
                        if h < cached_count:
                            cached_values[h], cached_columns[h] = values[h, cached], columns[h, cached]
        elif row >= 0:
            row_score = cached_rhs
            if cached_count <= 14:
                for h in cutlass.range_constexpr(14):
                    if h < cached_count:
                        row_score -= cached_values[h] * loss[cached_columns[h]]
            else:
                for h in cutlass.range(cached_count):
                    row_score -= values[h, row] * loss[columns[h, row]]
            row_score *= cached_scale
        if not cute.math.isfinite(row_score):
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
        if row >= 0 and row_score > 1.e-10:
            best, best_id, best_owner = row_score, cached_id, row
        for a in cutlass.range(tid, d, WIDTH):
            lo, hi = -loss[a], loss[a] - cap[a]
            if lo > box_tol and (lo > best or (lo == best and total_rows + column_ids[a] < best_id)):
                best, best_id, best_owner = lo, total_rows + column_ids[a], -1 - a
            if hi > box_tol and (hi > best or (hi == best and total_rows + total_columns + column_ids[a] < best_id)):
                best, best_id, best_owner = hi, total_rows + total_columns + column_ids[a], -1 - a
        best, best_id, best_owner = _warp_choice(best, best_id, best_owner, False)
        if tid % 32 == 0:
            scores[tid // 32], ids[tid // 32], owners[tid // 32] = best, best_id, best_owner
        cute.arch.sync_threads()
        if tid == 0:
            best, best_id, best_owner = scores[0], ids[0], owners[0]
            for k in cutlass.range(1, WIDTH // 32):
                if scores[k] > best or (scores[k] == best and ids[k] < best_id):
                    best, best_id, best_owner = scores[k], ids[k], owners[k]
            state[5], state[6], scalar[0] = best_owner, best_id, best
            if status[0] != 0:
                state[0] = 1
            elif best_id == 2147483647:
                if state[3] != 0:
                    state[0] = 1
                else:
                    state[3] = 1
            else:
                state[3] = 0
                state[1] += 1
        cute.arch.sync_threads()
        if state[0] == 0 and state[6] != 2147483647:
            leave, leave_id, leaving = cutlass.Float64(1.e300), cutlass.Int32(2147483647), cutlass.Int32(-1)
            peak = cutlass.Uint64(0)
            for a in cutlass.range(tid, d, WIDTH):
                v = cutlass.Float64(0.0)
                if state[5] < 0:
                    v = _parallel_inverse(resident, spill, slot, offsets, arena, a, -1 - state[5], dense, shared_mode)
                    if state[6] >= total_rows + total_columns:
                        v = -v
                else:
                    for h in cutlass.range(count[state[5]]):
                        v += _parallel_inverse(resident, spill, slot, offsets, arena, a, columns[h, state[5]], dense, shared_mode) * values[h, state[5]]
                    v *= scale[state[5]]
                direction[a] = v
                if not cute.math.isfinite(v):
                    atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                peak = max(peak, abs(v).bitcast(cutlass.Uint64) >> cutlass.Uint64(32))
                if v > 1.e-10:
                    ratio = max(cutlass.Float64(0.0), basic[a]) / v
                    if not cute.math.isfinite(ratio):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                    if ratio < leave or (ratio == leave and basis[a] < leave_id):
                        leave, leave_id, leaving = ratio, basis[a], a
            leave, leave_id, leaving = _warp_choice(leave, leave_id, leaving, True)
            if tid % 32 == 0:
                scores[tid // 32], ids[tid // 32], owners[tid // 32] = leave, leave_id, leaving
            # Reuse degree as temporary per-lane high words. It is subsequently
            # overwritten by structural-zero analysis only after this reduction.
            if tid < d:
                degree[tid] = cutlass.Int32(peak)
            cute.arch.sync_threads()
            if tid == 0:
                leave, leave_id, leaving = scores[0], ids[0], owners[0]
                peak_word = cutlass.Uint64(0)
                for k in cutlass.range(WIDTH):
                    if k < WIDTH // 32 and (scores[k] < leave or (scores[k] == leave and ids[k] < leave_id)):
                        leave, leave_id, leaving = scores[k], ids[k], owners[k]
                    if k < d:
                        peak_word = max(peak_word, cutlass.Uint64(degree[k]))
                peak_upper = ((peak_word + cutlass.Uint64(1)) << cutlass.Uint64(32)).bitcast(cutlass.Float64)
                if d > 1024 and leaving >= 0 and direction[leaving] <= cutlass.Float64(1.7763568394002505e-15) * peak_upper:
                    _clear_structural_zeros(count, columns, source_count, source_columns, source_values,
                                            local_of_column, column_ids, basis, direction, degree, owner,
                                            marked, total_rows, total_columns, state[5])
                    leave, leave_id, leaving = cutlass.Float64(1.e300), cutlass.Int32(2147483647), cutlass.Int32(-1)
                    for a in cutlass.range(d):
                        if direction[a] > 1.e-10:
                            ratio = max(cutlass.Float64(0.0), basic[a]) / direction[a]
                            if ratio < leave or (ratio == leave and basis[a] < leave_id):
                                leave, leave_id, leaving = ratio, basis[a], a
                state[7], scalar[1] = leaving, leave
                verify = d > 1024 and state[2] < 2 and scalar[0] <= cutlass.Float64(1.4901161193847656e-8) and scalar[0] * leave > cutlass.Float64(1.4901161193847656e-8)
                if leaving < 0 or verify:
                    if state[2] < (2 if d > 1024 else 1):
                        state[7] = -2
                    else:
                        status[0], state[0] = 2, 1
                else:
                    state[2] = 0
                    scalar[2] = direction[leaving]
                    scalar[3] = basic[leaving] / scalar[2]
                    if not cute.math.isfinite(scalar[3]):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                    state[8] = cutlass.Int32(slot[leaving] < 0)
                    if shared_mode and not dense and state[8] != 0:
                        begin = cute.arch.atomic_add(arena_used.iterator, d)
                        offsets[state[4]] = begin
                        if begin < 0 or begin > arena_capacity - d:
                            status[0], state[0] = 1, 1
            cute.arch.sync_threads()
            if state[7] == -2 and state[0] == 0:
                refine = state[2] != 0
                for a in cutlass.range(tid, d, WIDTH):
                    ident, b = basis[a], cutlass.Float64(0.0)
                    if ident >= total_rows:
                        j = (ident - total_rows) % total_columns
                        for local in cutlass.range(d):
                            if column_ids[local] == j:
                                if refine:
                                    b = loss[local] if ident < total_rows + total_columns else cap[local] - loss[local]
                                elif ident < total_rows + total_columns:
                                    b = cap[local]
                    else:
                        b = source_bound[ident]
                        row_scale = cutlass.Float64(0.0)
                        for h in cutlass.range(source_count[ident]):
                            j = source_columns[h, ident]
                            value = source_values[h, ident]
                            if value != 0.0:
                                local = local_of_column[j]
                                if local < 0:
                                    b = cute.math.fma(-value, source_cap[j], b)
                                else:
                                    row_scale = max(row_scale, abs(value))
                                    if refine:
                                        b = cute.math.fma(-value, source_cap[j] - loss[local], b)
                        b /= row_scale
                    direction[a] = b
                    if not cute.math.isfinite(b):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                cute.arch.sync_threads()
                for j in cutlass.range(tid, d, WIDTH):
                    v = cutlass.Float64(0.0)
                    for a in cutlass.range(d):
                        v = cute.math.fma(_parallel_inverse(resident, spill, slot, offsets, arena, a, j, dense, shared_mode), direction[a], v)
                    loss[j] = loss[j] - v if refine else cap[j] - v
                    if not cute.math.isfinite(loss[j]):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                cute.arch.sync_threads()
                if tid == 0:
                    state[2] += 1
                    state[3] = 1
                    state[1] -= 1
            elif state[7] >= 0 and state[0] == 0:
                leaving = state[7]
                for j in cutlass.range(tid, d, WIDTH):
                    pivot[j] = _parallel_inverse(resident, spill, slot, offsets, arena, leaving, j, dense, shared_mode) / scalar[2] if slot[j] >= 0 or j == leaving else cutlass.Float64(0.0)
                    if not cute.math.isfinite(pivot[j]):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                cute.arch.sync_threads()
                for k in cutlass.range(tid // 32, state[4] + state[8], WIDTH // 32):
                    added = k == state[4]
                    j = leaving if added else original[k]
                    if not dense and not added and pivot[j] == 0.0:
                        # Preserve untouched materialized columns exactly; only
                        # their leaving-row entry is replaced by the pivot value.
                        if tid % 32 == 0:
                            if shared_mode:
                                arena[offsets[k] + leaving] = pivot[j]
                            else:
                                spill[k, leaving] = pivot[j]
                    else:
                        for a in cutlass.range(tid % 32, d, 32):
                            if added or direction[a] != 0.0 or a == leaving:
                                prior = cutlass.Float64(a == j) if added else _parallel_inverse(resident, spill, slot, offsets, arena, a, j, dense, shared_mode)
                                value = pivot[j] if a == leaving else prior - direction[a] * pivot[j]
                                if not cute.math.isfinite(value):
                                    atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                                if dense:
                                    resident[a, j] = value
                                elif shared_mode:
                                    arena[offsets[k] + a] = value
                                else:
                                    spill[k, a] = value
                cute.arch.sync_threads()
                if tid == 0 and state[8] != 0:
                    slot[leaving], original[state[4]] = state[4], leaving
                    state[4] += 1
                for a in cutlass.range(tid, d, WIDTH):
                    basic[a] = scalar[3] if a == leaving else basic[a] - scalar[3] * direction[a]
                    if a == leaving:
                        basis[a] = state[6]
                    loss[a] += scalar[0] * pivot[a]
                    if not cute.math.isfinite(basic[a]) or not cute.math.isfinite(loss[a]):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
            cute.arch.sync_threads()
        if tid == 0 and status[0] != 0:
            state[0] = 1
        cute.arch.sync_threads()
    if tid == 0:
        status[1] = state[1]
        if state[1] == limit and status[0] == 0:
            status[0] = 3
    cute.arch.sync_threads()
    for j in cutlass.range(tid, d, WIDTH):
        v = cap[j] - loss[j]
        if not cute.math.isfinite(v) or v < -publish_tol or v > cap[j] + publish_tol:
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(5))
    cute.arch.sync_threads()


@cute.kernel
def _component_parallel(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                        rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                        source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                        source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
                        degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor,
                        column_ids: cute.Tensor, order: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
                        loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
                        slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor, spill: cute.Tensor,
                        offsets: cute.Tensor, arena: cute.Tensor, arena_used: cute.Tensor,
                        status: cute.Tensor, total_rows: cutlass.Int32, total_columns: cutlass.Int32,
                        arena_capacity: cutlass.Int32, box_tol: cutlass.Float64, publish_tol: cutlass.Float64):
    _component_parallel_body(count, columns, values, rhs, scale, raw, source_count,
        source_columns, source_values, source_bound, source_cap, local_of_column,
        degree, owner, marked, column_ids, order, cap, cost, loss, basic, direction,
        pivot, slot, original, basis, spill, offsets, arena, arena_used, status, total_rows, total_columns,
        arena_capacity, cutlass.Boolean(False), box_tol, publish_tol,
        loss, loss, slot, slot, slot, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(1), False)


@variants(())
@cute.jit
def component_parallel(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                       rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                       source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                       source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
                       degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor,
                       column_ids: cute.Tensor, order: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
                       loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
                       slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor, spill: cute.Tensor,
                       offsets: cute.Tensor, arena: cute.Tensor, arena_used: cute.Tensor,
                       status: cute.Tensor, total_rows: cutlass.Int32, total_columns: cutlass.Int32,
                       arena_capacity: cutlass.Int32, box_tol: cutlass.Float64, publish_tol: cutlass.Float64, stream: cuda.CUstream):
    _component_parallel(count, columns, values, rhs, scale, raw, source_count, source_columns, source_values,
                        source_bound, source_cap, local_of_column, degree, owner, marked, column_ids, order,
                        cap, cost, loss, basic, direction, pivot, slot, original, basis, spill, offsets, arena, arena_used, status,
                        total_rows, total_columns, arena_capacity, box_tol, publish_tol).launch(
                            grid=[1, 1, 1], block=[WIDTH, 1, 1], stream=stream)


@cute.kernel
def _grouped_components(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                        rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                        source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                        source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
                        group_columns: cute.Tensor, row_order: cute.Tensor, group_cap: cute.Tensor,
                        group_cost: cute.Tensor, widths: cute.Tensor, counts: cute.Tensor,
                        col_begin: cute.Tensor, row_begin: cute.Tensor, inverse_begin: cute.Tensor,
                        header: cute.Tensor, corner_state: cute.Tensor, live_rows: cute.Tensor, live_columns: cute.Tensor,
                        degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor,
                        loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
                        slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor,
                        inverse: cute.Tensor, inverse_offsets: cute.Tensor, inverse_used: cute.Tensor,
                        group_status: cute.Tensor, status: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64):
    g = cute.arch.block_idx()[0]
    if g == 0 and cute.arch.thread_idx()[0] == 0:
        if corner_state[1] != 0:
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(corner_state[1]))
        elif corner_state[0] != 0 and (live_columns[0] > 46340 or
                                      (header[1] != 0 and header[1] != 1 and header[1] != 2) or header[3] != 0):
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(1))
    if corner_state[0] != 0 and corner_state[1] == 0 and live_columns[0] <= 46340 and g < header[0] and header[1] != 0 and header[3] == 0:
        d, m = widths[g], counts[g]
        start, first = col_begin[g], row_begin[g]
        inverse_start = inverse_begin[g]
        # Mode 1 reserves disjoint d*d regions. Mode 2 uses the shared
        # sparse arena; the d*d view below is never dereferenced in that mode.
        order_view = view(row_order, (m,), offset=first)
        column_view = view(group_columns, (d,), offset=start)
        cap_view = view(group_cap, (d,), offset=start)
        cost_view = view(group_cost, (d,), offset=start)
        work_degree = view(degree, (d,), offset=start)
        work_owner = view(owner, (d,), offset=start)
        work_marked = view(marked, (d,), offset=start)
        work_loss = view(loss, (d,), offset=start)
        work_basic = view(basic, (d,), offset=start)
        work_direction = view(direction, (d,), offset=start)
        work_pivot = view(pivot, (d,), offset=start)
        work_slot = view(slot, (d,), offset=start)
        work_original = view(original, (d,), offset=start)
        work_basis = view(basis, (d,), offset=start)
        work_inverse = view(inverse, (d, d), offset=inverse_start)
        work_offsets = view(inverse_offsets, (d,), offset=start)
        local_status = view(group_status, (2,), offset=2 * g)
        _component_parallel_body(count, columns, values, rhs, scale, raw,
            source_count, source_columns, source_values, source_bound, source_cap,
            local_of_column, work_degree, work_owner, work_marked, column_view,
            order_view, cap_view, cost_view, work_loss, work_basic, work_direction,
            work_pivot, work_slot, work_original, work_basis, work_inverse,
            work_offsets, inverse, inverse_used, local_status, live_rows[0], live_columns[0],
            cute.size(inverse, mode=[0]), header[1] == 2, box_tol, publish_tol,
            loss, loss, slot, slot, slot, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(1), False)
        if cute.arch.thread_idx()[0] == 0 and local_status[0] != 0:
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(local_status[0]))


@variants(())
@cute.jit
def grouped_components(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                       rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                       source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                       source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
                       group_columns: cute.Tensor, row_order: cute.Tensor, group_cap: cute.Tensor,
                       group_cost: cute.Tensor, widths: cute.Tensor, counts: cute.Tensor,
                       col_begin: cute.Tensor, row_begin: cute.Tensor, inverse_begin: cute.Tensor,
                       header: cute.Tensor, corner_state: cute.Tensor, live_rows: cute.Tensor, live_columns: cute.Tensor,
                       degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor,
                       loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
                       slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor,
                       inverse: cute.Tensor, inverse_offsets: cute.Tensor, inverse_used: cute.Tensor,
                       group_status: cute.Tensor, status: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64, stream: cuda.CUstream):
    _grouped_components(count, columns, values, rhs, scale, raw,
        source_count, source_columns, source_values, source_bound, source_cap, local_of_column,
        group_columns, row_order, group_cap, group_cost, widths, counts, col_begin, row_begin,
        inverse_begin, header, corner_state, live_rows, live_columns, degree, owner, marked, loss, basic,
        direction, pivot, slot, original, basis, inverse, inverse_offsets, inverse_used, group_status, status, box_tol,
        publish_tol).launch(grid=[cute.size(widths, mode=[0]), 1, 1], block=[WIDTH, 1, 1], stream=stream)


@variants(())
@cute.jit
def grouped_components_cooperative(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                       rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                       source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                       source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
                       group_columns: cute.Tensor, row_order: cute.Tensor, group_cap: cute.Tensor,
                       group_cost: cute.Tensor, widths: cute.Tensor, counts: cute.Tensor,
                       col_begin: cute.Tensor, row_begin: cute.Tensor, inverse_begin: cute.Tensor,
                       header: cute.Tensor, corner_state: cute.Tensor, live_rows: cute.Tensor, live_columns: cute.Tensor,
                       degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor,
                       loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
                       slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor,
                       inverse: cute.Tensor, inverse_offsets: cute.Tensor, inverse_used: cute.Tensor,
                       group_status: cute.Tensor, status: cute.Tensor, price_loss: cute.Tensor, price_scores: cute.Tensor,
                       price_owners: cute.Tensor, requests: cute.Tensor, completed: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64, stream: cuda.CUstream):
    _price_flags_init(requests, completed).launch(grid=[1, 1, 1], block=[WIDTH, 1, 1], stream=stream)
    _price_shards(count, columns, values, rhs, scale, raw, row_order, widths, counts,
                  row_begin, header, corner_state, live_columns, price_loss, price_scores, price_owners, cutlass.Int32(1)).launch(
                      grid=[16, 1, 1], block=[WIDTH, 1, 1], stream=stream)
    _grouped_components_cooperative(count, columns, values, rhs, scale, raw,
        source_count, source_columns, source_values, source_bound, source_cap, local_of_column,
        group_columns, row_order, group_cap, group_cost, widths, counts, col_begin, row_begin,
        inverse_begin, header, corner_state, live_rows, live_columns, degree, owner, marked, loss, basic,
        direction, pivot, slot, original, basis, inverse, inverse_offsets, inverse_used, group_status, status, price_loss, price_scores, price_owners, requests, completed, box_tol,
        publish_tol).launch(grid=[16, 1, 1], block=[WIDTH, 1, 1], cooperative=True, stream=stream)


@cute.kernel
def _grouped_components_cooperative(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                        rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                        source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                        source_bound: cute.Tensor, source_cap: cute.Tensor, local_of_column: cute.Tensor,
                        group_columns: cute.Tensor, row_order: cute.Tensor, group_cap: cute.Tensor,
                        group_cost: cute.Tensor, widths: cute.Tensor, counts: cute.Tensor,
                        col_begin: cute.Tensor, row_begin: cute.Tensor, inverse_begin: cute.Tensor,
                        header: cute.Tensor, corner_state: cute.Tensor, live_rows: cute.Tensor, live_columns: cute.Tensor,
                        degree: cute.Tensor, owner: cute.Tensor, marked: cute.Tensor,
                        loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
                        slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor,
                        inverse: cute.Tensor, inverse_offsets: cute.Tensor, inverse_used: cute.Tensor,
                        group_status: cute.Tensor, status: cute.Tensor, price_loss: cute.Tensor, price_scores: cute.Tensor,
                        price_owners: cute.Tensor, requests: cute.Tensor, completed: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64):
    block = cute.arch.block_idx()[0]
    groups = header[0]
    g = block
    rank, blocks = cutlass.Int32(0), cutlass.Int32(1)
    active = corner_state[0] != 0 and corner_state[1] == 0 and live_columns[0] <= 46340 and (header[1] == 1 or header[1] == 2) and header[3] == 0
    if active and groups > 0 and groups < 16:
        g, rank = block % groups, block // groups
        if widths[g] <= 64 and counts[g] > 0:
            blocks = min((15 - g) // groups + 1, 1 + (counts[g] - 1) // 2048)
    if active and groups > 0 and groups < 16 and rank > 0 and rank < blocks:
        _price_service(count, columns, values, rhs, scale, raw, row_order, price_loss,
                       price_scores, price_owners, requests, completed, g, rank, blocks,
                       counts[g], widths[g], row_begin[g])
    if block == 0 and cute.arch.thread_idx()[0] == 0:
        if corner_state[1] != 0:
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(corner_state[1]))
        elif corner_state[0] != 0 and (live_columns[0] > 46340 or
                                      (header[1] != 0 and header[1] != 1 and header[1] != 2) or header[3] != 0):
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(1))
    while active and rank == 0 and g < groups:
        d, m = widths[g], counts[g]
        start, first = col_begin[g], row_begin[g]
        inverse_start = inverse_begin[g]
        # Mode 1 reserves disjoint d*d regions. Mode 2 uses the shared
        # sparse arena; the d*d view below is never dereferenced in that mode.
        order_view = view(row_order, (m,), offset=first)
        column_view = view(group_columns, (d,), offset=start)
        cap_view = view(group_cap, (d,), offset=start)
        cost_view = view(group_cost, (d,), offset=start)
        work_degree = view(degree, (d,), offset=start)
        work_owner = view(owner, (d,), offset=start)
        work_marked = view(marked, (d,), offset=start)
        work_loss = view(loss, (d,), offset=start)
        work_basic = view(basic, (d,), offset=start)
        work_direction = view(direction, (d,), offset=start)
        work_pivot = view(pivot, (d,), offset=start)
        work_slot = view(slot, (d,), offset=start)
        work_original = view(original, (d,), offset=start)
        work_basis = view(basis, (d,), offset=start)
        work_inverse = view(inverse, (d, d), offset=inverse_start)
        work_offsets = view(inverse_offsets, (d,), offset=start)
        local_status = view(group_status, (2,), offset=2 * g)
        _component_parallel_body(count, columns, values, rhs, scale, raw,
            source_count, source_columns, source_values, source_bound, source_cap,
            local_of_column, work_degree, work_owner, work_marked, column_view,
            order_view, cap_view, cost_view, work_loss, work_basic, work_direction,
            work_pivot, work_slot, work_original, work_basis, work_inverse,
            work_offsets, inverse, inverse_used, local_status, live_rows[0], live_columns[0],
            cute.size(inverse, mode=[0]), header[1] == 2, box_tol, publish_tol,
            price_loss, price_scores, price_owners, requests, completed, g, groups, blocks, True)
        if cute.arch.thread_idx()[0] == 0 and local_status[0] != 0:
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(local_status[0]))


        if blocks > 1 and cute.arch.thread_idx()[0] == 0:
            cute.arch.atomic_exch(requests.iterator + g * cute.get(requests.stride, mode=[0]), cutlass.Int32(-1), sem="release", scope="gpu")
        g += 16


@cute.jit
def _price_service(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                   rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor, order: cute.Tensor,
                   price_loss: cute.Tensor, price_scores: cute.Tensor, price_owners: cute.Tensor,
                   requests: cute.Tensor, completed: cute.Tensor, group: cutlass.Int32,
                   rank: cutlass.Int32, blocks: cutlass.Int32, rows: cutlass.Int32,
                   width: cutlass.Int32, first: cutlass.Int32):
    tid, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    smem = SmemAllocator()
    command = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    local_loss = smem.allocate_tensor(cutlass.Float64, cute.make_layout((64,)))
    epoch = cutlass.Int32(0)
    done = cutlass.Boolean(False)
    while not done:
        if tid == 0:
            value = cute.arch.atomic_add(requests.iterator + group * cute.get(requests.stride, mode=[0]), cutlass.Int32(0), sem="acquire", scope="gpu")
            while value == epoch:
                value = cute.arch.atomic_add(requests.iterator + group * cute.get(requests.stride, mode=[0]), cutlass.Int32(0), sem="acquire", scope="gpu")
            command[0] = value
        cute.arch.sync_threads()
        epoch = command[0]
        if epoch < 0:
            done = True
        else:
            if tid < width:
                local_loss[tid] = price_loss[group, tid]
            cute.arch.sync_threads()
            best, best_id, best_row = cutlass.Float64(1.e-10), cutlass.Int32(2147483647), cutlass.Int32(-1)
            invalid = cutlass.Boolean(False)
            for i in cutlass.range(rank * WIDTH + tid, rows, blocks * WIDTH):
                row = order[first + i]
                v = rhs[row]
                for h in cutlass.range(count[row]):
                    v -= values[h, row] * local_loss[columns[h, row]]
                v *= scale[row]
                invalid = invalid or not cute.math.isfinite(v)
                if v > 1.e-10 and (v > best or (v == best and raw[row] < best_id)):
                    best, best_id, best_row = v, raw[row], row
            if invalid:
                best, best_row = cutlass.Float64(float('inf')), -1
            price_scores[block, tid], price_owners[block, tid] = best, best_row
            cute.arch.sync_threads()
            if tid == 0:
                cute.arch.atomic_exch(completed.iterator + block * cute.get(completed.stride, mode=[0]), epoch, sem="release", scope="gpu")
            cute.arch.sync_threads()


@cute.kernel
def _price_flags_init(requests: cute.Tensor, completed: cute.Tensor):
    tid = cute.arch.thread_idx()[0]
    if tid < 16:
        requests[tid], completed[tid] = 0, 0


@cute.kernel
def _price_shards(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                  rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                  order: cute.Tensor, widths: cute.Tensor, counts: cute.Tensor,
                  row_begin: cute.Tensor, header: cute.Tensor, corner_state: cute.Tensor,
                  live_columns: cute.Tensor, loss: cute.Tensor,
                  scores: cute.Tensor, owners: cute.Tensor, cold: cutlass.Int32):
    """Unscheduled building block for the native cooperative price service."""
    block, lane = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    groups = header[0]
    if corner_state[0] != 0 and corner_state[1] == 0 and live_columns[0] <= 46340 and (header[1] == 1 or header[1] == 2) and header[3] == 0 and groups > 0 and groups < 16:
        group, rank = block % groups, block // groups
        width, rows = widths[group], counts[group]
        available = (15 - group) // groups + 1
        blocks = cutlass.Int32(1)
        if width <= 64 and rows > 0:
            blocks = min(available, 1 + (rows - 1) // 2048)
        if width <= 64 and rank < blocks:
            best, best_raw, best_row = cutlass.Float64(1.e-10), cutlass.Int32(2147483647), cutlass.Int32(-1)
            invalid = cutlass.Boolean(False)
            for i in cutlass.range(rank * WIDTH + lane, rows, blocks * WIDTH):
                row = order[row_begin[group] + i]
                value = rhs[row]
                if cold == 0:
                    for k in cutlass.range(count[row]):
                        value -= values[k, row] * loss[group, columns[k, row]]
                value *= scale[row]
                invalid = invalid or not cute.math.isfinite(value)
                if value > 1.e-10 and (value > best or (value == best and raw[row] < best_raw)):
                    best, best_raw, best_row = value, raw[row], row
            if invalid:
                best, best_row = cutlass.Float64(float('inf')), -1
            scores[block, lane], owners[block, lane] = best, best_row


@variants(())
@cute.jit
def price_shards(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                 rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                 order: cute.Tensor, widths: cute.Tensor, counts: cute.Tensor,
                 row_begin: cute.Tensor, header: cute.Tensor, corner_state: cute.Tensor,
                 live_columns: cute.Tensor, loss: cute.Tensor,
                 scores: cute.Tensor, owners: cute.Tensor, cold: cutlass.Int32,
                 stream: cuda.CUstream):
    _price_shards(count, columns, values, rhs, scale, raw, order, widths, counts,
                  row_begin, header, corner_state, live_columns, loss, scores, owners, cold).launch(
        grid=[16, 1, 1], block=[WIDTH, 1, 1], stream=stream)


@cute.kernel
def _expand_source(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                   caps: cute.Tensor, counts: cute.Tensor, columns: cute.Tensor,
                   source_cap: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(caps, mode=[0]):
        source_cap[i] = cutlass.Float64(caps[i])
    if i < live[0]:
        counts[i] = 14
        for h in cutlass.range_constexpr(14):
            j = cutlass.Int32(0)
            if matrix[h, i] != 0.0:
                j = bases[i, h // 7] + h % 7
            columns[h, i] = j


@variants(())
@cute.jit
def expand_source(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
                  caps: cute.Tensor, counts: cute.Tensor, columns: cute.Tensor,
                  source_cap: cute.Tensor, stream: cuda.CUstream):
    size = max(cute.size(caps, mode=[0]), cute.size(counts, mode=[0]))
    _expand_source(live, bases, matrix, caps, counts, columns, source_cap).launch(
        grid=[cute.ceil_div(size, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _certify(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
             bound: cute.Tensor, candidate: cute.Tensor, cap: cute.Tensor,
             status: cute.Tensor, tolerance: cutlass.Float64):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(bound, mode=[0]):
        residual = -bound[i]
        for h in cutlass.range(count[i]):
            if values[h, i] != 0.0:
                residual += values[h, i] * cutlass.Float64(candidate[columns[h, i]])
        if not cute.math.isfinite(residual) or residual > tolerance:
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
    if i < cute.size(cap, mode=[0]):
        x = cutlass.Float64(candidate[i])
        if not (x >= 0.0 and x <= cap[i]):
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(5))


@variants(())
@cute.jit
def certify(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
            bound: cute.Tensor, candidate: cute.Tensor, cap: cute.Tensor,
            status: cute.Tensor, tolerance: cutlass.Float64, stream: cuda.CUstream):
    size = max(cute.size(bound, mode=[0]), cute.size(cap, mode=[0]))
    _certify(count, columns, values, bound, candidate, cap, status, tolerance).launch(
        grid=[cute.ceil_div(size, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _publish_component(cap: cute.Tensor, loss: cute.Tensor, variables: cute.Tensor,
                       candidate: cute.Tensor, status: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(cap, mode=[0]) and status[0] == 0:
        candidate[variables[j]] = cutlass.Float32(min(cap[j], max(cutlass.Float64(0.0), cap[j] - loss[j])))


@variants(())
@cute.jit
def publish_component(cap: cute.Tensor, loss: cute.Tensor, variables: cute.Tensor,
                      candidate: cute.Tensor, status: cute.Tensor, stream: cuda.CUstream):
    _publish_component(cap, loss, variables, candidate, status).launch(
        grid=[cute.ceil_div(cute.size(cap, mode=[0]), 128), 1, 1],
        block=[128, 1, 1], stream=stream)


@cute.kernel
def _publish_grouped(live_columns: cute.Tensor, corner_state: cute.Tensor, header: cute.Tensor, cap: cute.Tensor, loss: cute.Tensor,
                     variables: cute.Tensor, compact_ids: cute.Tensor, candidate: cute.Tensor, precise: cute.Tensor,
                     raw_loss: cute.Tensor, status: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < live_columns[0] and status[0] == 0 and corner_state[0] != 0 and header[1] != 0:
        value = min(cap[j], max(cutlass.Float64(0.0), cap[j] - loss[j]))
        candidate[variables[j]] = cutlass.Float32(value)
        precise[9+variables[j]] = value
        raw_loss[compact_ids[j]] = loss[j]


@variants(())
@cute.jit
def publish_grouped(live_columns: cute.Tensor, corner_state: cute.Tensor, header: cute.Tensor, cap: cute.Tensor, loss: cute.Tensor,
                    variables: cute.Tensor, compact_ids: cute.Tensor, candidate: cute.Tensor, precise: cute.Tensor,
                    raw_loss: cute.Tensor, status: cute.Tensor, stream: cuda.CUstream):
    _publish_grouped(live_columns, corner_state, header, cap, loss, variables, compact_ids, candidate, precise, raw_loss, status).launch(
        grid=[cute.ceil_div(cute.size(cap, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _initialize_precise(cap: cute.Tensor, precise: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < 9:
        precise[j] = cutlass.Float64(1.0)
    if j < cute.size(cap, mode=[0]):
        precise[9+j] = cutlass.Float64(cap[j])


@variants(())
@cute.jit
def initialize_precise(cap: cute.Tensor, precise: cute.Tensor, stream: cuda.CUstream):
    _initialize_precise(cap, precise).launch(
        grid=[cute.ceil_div(max(9, cute.size(cap, mode=[0])), 128), 1, 1],
        block=[128, 1, 1], stream=stream)


@cute.kernel
def _certify_live(live: cute.Tensor, count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                  bound: cute.Tensor, candidate: cute.Tensor, cap: cute.Tensor,
                  status: cute.Tensor, tolerance: cutlass.Float64):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if status[0] == 0 and i < live[0]:
        residual = -bound[i]
        for h in cutlass.range(count[i]):
            if values[h, i] != 0.0:
                residual += values[h, i] * cutlass.Float64(candidate[columns[h, i]])
        if not cute.math.isfinite(residual) or residual > tolerance:
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
    if status[0] == 0 and i < cute.size(cap, mode=[0]):
        x = cutlass.Float64(candidate[i])
        if not (x >= 0.0 and x <= cap[i]):
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(5))


@variants(())
@cute.jit
def certify_live(live: cute.Tensor, count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                 bound: cute.Tensor, candidate: cute.Tensor, cap: cute.Tensor,
                 status: cute.Tensor, tolerance: cutlass.Float64, stream: cuda.CUstream):
    size = max(cute.size(bound, mode=[0]), cute.size(cap, mode=[0]))
    _certify_live(live, count, columns, values, bound, candidate, cap, status, tolerance).launch(
        grid=[cute.ceil_div(size, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _merge_status(solver_status: cute.Tensor, integration_status: cute.Tensor):
    if cute.arch.thread_idx()[0] == 0 and solver_status[0] != 0:
        cute.arch.atomic_or(integration_status.iterator + 2, cutlass.Int32(32))


@variants(())
@cute.jit
def merge_status(solver_status: cute.Tensor, integration_status: cute.Tensor, stream: cuda.CUstream):
    _merge_status(solver_status, integration_status).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.kernel
def _initialize_scalar_candidate(caps: cute.Tensor, candidate: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(caps, mode=[0]):
        candidate[j] = cutlass.Float32(caps[j])


@variants(())
@cute.jit
def initialize_scalar_candidate(caps: cute.Tensor, candidate: cute.Tensor, stream: cuda.CUstream):
    _initialize_scalar_candidate(caps, candidate).launch(
        grid=[cute.ceil_div(cute.size(caps, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _publish_scalar(candidate: cute.Tensor, joint: cute.Tensor, cloth: cute.Tensor,
                    solver_status: cute.Tensor, integration_status: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    n = cute.size(joint, mode=[0]) + cute.size(cloth, mode=[0])
    if j < n and solver_status[0] == 0 and integration_status[2] == 0:
        if j < cute.size(joint, mode=[0]):
            joint[j] = candidate[j]
        else:
            cloth[j-cute.size(joint, mode=[0])] = candidate[j]


@variants(())
@cute.jit
def publish_scalar(candidate: cute.Tensor, joint: cute.Tensor, cloth: cute.Tensor,
                   solver_status: cute.Tensor, integration_status: cute.Tensor, stream: cuda.CUstream):
    size = cute.size(joint, mode=[0]) + cute.size(cloth, mode=[0])
    _publish_scalar(candidate, joint, cloth, solver_status, integration_status).launch(
        grid=[cute.ceil_div(size, 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _screen_corner(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                   bound: cute.Tensor, keep: cute.Tensor, movable: cute.Tensor):
    row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if row < cute.size(bound, mode=[0]):
        excess = -bound[row]
        scale = cutlass.Float64(0.0)
        for h in cutlass.range(count[row]):
            a = values[h, row]
            excess += a
            scale = max(scale, abs(a))
        selected = excess > cutlass.Float64(1.e-10) * scale
        keep[row] = cutlass.Int32(selected)
        if selected:
            for h in cutlass.range(count[row]):
                if values[h, row] > 0.0:
                    j = columns[h, row]
                    cute.arch.atomic_or(movable.iterator + j * cute.get(movable.stride, mode=[0]), cutlass.Int32(2))


@variants(())
@cute.jit
def screen_corner(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                  bound: cute.Tensor, keep: cute.Tensor, movable: cute.Tensor,
                  stream: cuda.CUstream):
    _screen_corner(count, columns, values, bound, keep, movable).launch(
        grid=[cute.ceil_div(cute.size(bound, mode=[0]), 128), 1, 1],
        block=[128, 1, 1], stream=stream)

def aot_exports():
    yield grouped_components_cooperative, (), "solver_hybrid_dat_grouped_components_cooperative"
    yield price_shards, (), "solver_hybrid_dat_price_shards"
    yield component, (), "solver_hybrid_dat_component"
    yield component_parallel, (), "solver_hybrid_dat_component_parallel"
    yield grouped_components, (), "solver_hybrid_dat_grouped_components"
    yield expand_source, (), "solver_hybrid_dat_expand_source"
    yield certify, (), "solver_hybrid_dat_certify"
    yield publish_component, (), "solver_hybrid_dat_publish_component"
    yield publish_grouped, (), "solver_hybrid_dat_publish_grouped"
    yield initialize_precise, (), "solver_hybrid_dat_initialize_precise"
    yield certify_live, (), "solver_hybrid_dat_certify_live"
    yield merge_status, (), "solver_hybrid_dat_merge_status"
    yield initialize_scalar_candidate, (), "solver_hybrid_dat_initialize_scalar_candidate"
    yield publish_scalar, (), "solver_hybrid_dat_publish_scalar"
    yield screen_corner, (), "solver_hybrid_dat_screen_corner"


def aot_arguments(function, choices):
    def tensor(dtype, rank):
        return cute.runtime.make_fake_tensor(dtype, tuple(cute.sym_int32() for _ in range(rank)),
            tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,))
    i, f = cutlass.Int32, cutlass.Float64
    if function is price_shards:
        return (tensor(i,1), tensor(i,2), tensor(f,2), tensor(f,1), tensor(f,1),
                tensor(i,1), tensor(i,1), tensor(i,1), tensor(i,1), tensor(i,1),
                tensor(i,1), tensor(i,1), tensor(i,1), tensor(f,2), tensor(f,2), tensor(i,2), i(0), make_fake_stream())
    if function is initialize_scalar_candidate:
        return tensor(f,1), tensor(cutlass.Float32,1), make_fake_stream()
    if function is publish_scalar:
        return (tensor(cutlass.Float32,1), tensor(cutlass.Float32,1), tensor(cutlass.Float32,1),
                tensor(i,1), tensor(i,1), make_fake_stream())
    if function is merge_status:
        return tensor(i,1), tensor(i,1), make_fake_stream()
    if function is publish_grouped:
        return (tensor(i,1), tensor(i,1), tensor(i,1), tensor(f,1), tensor(f,1), tensor(i,1),
                tensor(i,1), tensor(cutlass.Float32,1), tensor(f,1), tensor(f,1), tensor(i,1), make_fake_stream())
    if function is initialize_precise:
        return tensor(cutlass.Float32,1), tensor(f,1), make_fake_stream()
    if function is certify_live:
        return (tensor(i,1), tensor(i,1), tensor(i,2), tensor(f,2), tensor(f,1),
                tensor(cutlass.Float32,1), tensor(f,1), tensor(i,1), f(0), make_fake_stream())
    if function is expand_source:
        return (tensor(i,1), tensor(i,2), tensor(f,2), tensor(cutlass.Float32,1),
                tensor(i,1), tensor(i,2), tensor(f,1), make_fake_stream())
    if function is grouped_components or function is grouped_components_cooperative:
        args = (tensor(i,1), tensor(i,2), tensor(f,2), tensor(f,1), tensor(f,1), tensor(i,1),
                tensor(i,1), tensor(i,2), tensor(f,2), tensor(f,1), tensor(f,1), tensor(i,1),
                tensor(i,1), tensor(i,1), tensor(f,1), tensor(f,1), tensor(i,1), tensor(i,1),
                tensor(i,1), tensor(i,1), tensor(cutlass.Int64,1), tensor(i,1), tensor(i,1), tensor(i,1), tensor(i,1),
                tensor(i,1), tensor(i,1), tensor(i,1), tensor(f,1), tensor(f,1), tensor(f,1), tensor(f,1),
                tensor(i,1), tensor(i,1), tensor(i,1), tensor(f,1), tensor(i,1), tensor(i,1),
                tensor(i,1), tensor(i,1))
        if function is grouped_components_cooperative:
            args += (tensor(f,2), tensor(f,2), tensor(i,2), tensor(i,1), tensor(i,1))
        return (*args, f(0), f(0), make_fake_stream())
    if function is publish_component:
        return (tensor(f, 1), tensor(f, 1), tensor(i, 1), tensor(cutlass.Float32, 1),
                tensor(i, 1), make_fake_stream())
    if function is screen_corner:
        return (tensor(i, 1), tensor(i, 2), tensor(f, 2), tensor(f, 1),
                tensor(i, 1), tensor(i, 1), make_fake_stream())
    if function is certify:
        return (tensor(i, 1), tensor(i, 2), tensor(f, 2), tensor(f, 1),
                tensor(cutlass.Float32, 1), tensor(f, 1), tensor(i, 1), f(0), make_fake_stream())
    base = (tensor(i, 1), tensor(i, 2), tensor(f, 2), tensor(f, 1), tensor(f, 1),
            tensor(i, 1), tensor(i, 1), tensor(i, 2), tensor(f, 2), tensor(f, 1),
            tensor(f, 1), tensor(i, 1), tensor(i, 1), tensor(i, 1), tensor(i, 1),
            tensor(i, 1), tensor(i, 1), tensor(f, 1), tensor(f, 1), tensor(f, 1),
            tensor(f, 1), tensor(f, 1), tensor(f, 1), tensor(i, 1), tensor(i, 1),
            tensor(i, 1), tensor(f, 2))
    if function is component_parallel:
        return (*base, tensor(i,1), tensor(f,1), tensor(i,1), tensor(i,1),
                i(0), i(0), i(0), f(0), f(0), make_fake_stream())
    return (*base, tensor(i,1), i(0), i(0), f(0), f(0), make_fake_stream())
