"""Cooperative FP64 spatial simplex for a single unpartitioned component.

Inputs are stable, compacted term-major rows and device-owned counts. This
entry is wired into the experimental path and has not been numerically
validated. The original full-row certificate remains a separate required step.
"""
import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator
from vertex_lab.aot.declarations import variants
from vertex_lab.aot.backend import atomic_cas
from vertex_lab.common.views import view
from vertex_lab.solver.pcg import _grid_sync
from .component import _warp_choice
from .exchange import exchange_distributed, exchange_scalar

GROUPS, WIDTH, LIMIT = 16, 128, 768
RESIDENT = 64


@cute.kernel
def _scalar_route(state: cute.Tensor, live_columns: cute.Tensor,
                  header: cute.Tensor, status: cute.Tensor):
    if cute.arch.thread_idx()[0] == 0:
        for k in cutlass.range_constexpr(4):
            header[k] = 0
        if state[1] != 0:
            atomic_cas(status.iterator, cutlass.Int32(0), state[1])
        elif live_columns[0] > LIMIT:
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(1))


@variants(())
@cute.jit
def scalar_route(state: cute.Tensor, live_columns: cute.Tensor,
                 header: cute.Tensor, status: cute.Tensor, stream: cuda.CUstream):
    _scalar_route(state, live_columns, header, status).launch(
        grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.jit
def _previous(resident: cute.Tensor, backing: cute.Tensor, valid: cute.Tensor,
              version: cute.Tensor, p: cutlass.Int32, a: cutlass.Int32,
              old_rows: cutlass.Int32, scalar_mode: cutlass.Constexpr):
    result = cutlass.Float64(0.0)
    if a < old_rows and p < valid[a]:
        if a < RESIDENT and p < RESIDENT:
            result = resident[a, p]
        elif cutlass.const_expr(scalar_mode):
            result = backing[version[a], p, a]
        else:
            result = backing[version[a], a, p]
    return result


@cute.kernel
def _validate_global(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                     rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                     cap: cute.Tensor, cost: cute.Tensor, live_rows: cute.Tensor,
                     live_columns: cute.Tensor, retained: cute.Tensor, header: cute.Tensor,
                     corner: cute.Tensor, status: cute.Tensor):
    i = cute.arch.block_idx()[0] * WIDTH + cute.arch.thread_idx()[0]
    n, m = live_columns[0], retained[0]
    if corner[0] != 0 and corner[1] == 0 and header[1] == 0 and status[0] == 0:
        row_capacity = min(cute.size(count, mode=[0]), min(cute.size(rhs, mode=[0]),
            min(cute.size(scale, mode=[0]), min(cute.size(raw, mode=[0]),
                min(cute.size(columns, mode=[1]), cute.size(values, mode=[1]))))))
        column_capacity = min(cute.size(cap, mode=[0]), cute.size(cost, mode=[0]))
        if i == 0 and (n < 0 or n > LIMIT or n > column_capacity or m < 0 or m > row_capacity or live_rows[0] < 0):
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
        if i < n and i < column_capacity:
            if not cute.math.isfinite(cap[i]) or cap[i] < 0.0 or not cute.math.isfinite(cost[i]):
                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
        if i < m and i < row_capacity:
            terms = count[i]
            valid = (terms >= 0 and terms <= cute.size(columns, mode=[0]) and
                     terms <= cute.size(values, mode=[0]) and raw[i] >= 0 and raw[i] < live_rows[0] and
                     cute.math.isfinite(rhs[i]) and cute.math.isfinite(scale[i]) and
                     scale[i] >= 0.0 and cute.math.isfinite(rhs[i] * scale[i]))
            if valid:
                for h in cutlass.range(terms):
                    valid = valid and columns[h, i] >= 0 and columns[h, i] < n and cute.math.isfinite(values[h, i])
            if not valid:
                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))


@cute.kernel
def _global(scalar_mode: cutlass.Constexpr, count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
            rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
            source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
            source_bound: cute.Tensor, source_cap: cute.Tensor, mapping: cute.Tensor,
            compact_ids: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
            live_rows: cute.Tensor, live_columns: cute.Tensor, retained: cute.Tensor,
            header: cute.Tensor, corner: cute.Tensor, candidate: cute.Tensor, precise: cute.Tensor, raw_loss: cute.Tensor,
            backing: cute.Tensor, best_values: cute.Tensor, best_ids: cute.Tensor, best_rows: cute.Tensor,
            tail_scores: cute.Tensor, status: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64):
    block, tid = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    n, m = live_columns[0], retained[0]
    smem = SmemAllocator()
    start_active = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    resident = smem.allocate_tensor(cutlass.Float64,
        cute.make_layout((RESIDENT, RESIDENT+1), stride=(RESIDENT+1, 1)))
    nominees = smem.allocate_tensor(cutlass.Float64, cute.make_layout((4,)))
    nominee_ids = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    nominee_owners = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    meta = smem.allocate_tensor(cutlass.Int32, cute.make_layout((11,)))
    params = smem.allocate_tensor(cutlass.Float64, cute.make_layout((2,)))
    dirty_columns = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((1,)))
    rank = smem.allocate_tensor(cutlass.Int16, cute.make_layout((LIMIT,)))
    active = smem.allocate_tensor(cutlass.Int16, cute.make_layout((LIMIT,)))
    slot = smem.allocate_tensor(cutlass.Int16, cute.make_layout((LIMIT,)))
    touched = smem.allocate_tensor(cutlass.Int16, cute.make_layout((LIMIT,)))
    valid = smem.allocate_tensor(cutlass.Int32, cute.make_layout((LIMIT,)))
    version = smem.allocate_tensor(cutlass.Int32, cute.make_layout((LIMIT,)))
    basis = smem.allocate_tensor(cutlass.Int32, cute.make_layout((LIMIT,)))
    changed = smem.allocate_tensor(cutlass.Int32, cute.make_layout((LIMIT,)))
    loss = smem.allocate_tensor(cutlass.Float64, cute.make_layout((LIMIT,)))
    basic = smem.allocate_tensor(cutlass.Float64, cute.make_layout((LIMIT,)))
    direction = smem.allocate_tensor(cutlass.Float64, cute.make_layout((LIMIT,)))
    pivot = smem.allocate_tensor(cutlass.Float64, cute.make_layout((LIMIT,)))
    if tid == 0:
        start_active[0] = cutlass.Int32(corner[0] != 0 and corner[1] == 0 and header[1] == 0 and status[0] == 0)
    cute.arch.sync_threads()
    # Freeze participation across the entire grid before any block may set
    # status. Otherwise a late CTA can skip barriers after an early failure.
    _grid_sync()
    if start_active[0] != 0:
        if n > LIMIT or header[3] != 0:
            if block == 0 and tid == 0:
                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(1))
        elif n > 0 and m > 0:
            cache = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Float64)
            signature = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Uint32)
            row_rhs = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Float64)
            row_scale = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Float64)
            row_value0 = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Float64)
            row_value1 = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Float64)
            row_col0 = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Int32)
            row_col1 = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Int32)
            row_count = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Int32)
            row_raw = cute.make_rmem_tensor(cute.make_layout((5,)), cutlass.Int32)
            # Match the source's CTA-resident state; only spilled inverse
            # entries and cross-CTA nominees live in global workspace.
            inverse = view(backing, (2, n, n))
            if tid == 0:
                for k in cutlass.range_constexpr(11):
                    meta[k] = 0
                dirty_columns[0] = cutlass.Uint32(0)
            for j in cutlass.range(tid, n, WIDTH):
                rank[j], slot[j], loss[j], changed[j] = cutlass.Int16(-1), cutlass.Int16(-1), cutlass.Float64(0.0), 0
            for k in cutlass.range_constexpr(5):
                r = block*WIDTH+tid+k*GROUPS*WIDTH
                cache[k], signature[k] = cutlass.Float64(0.0), cutlass.Uint32(0)
                row_rhs[k], row_scale[k] = cutlass.Float64(0.0), cutlass.Float64(0.0)
                row_value0[k], row_value1[k] = cutlass.Float64(0.0), cutlass.Float64(0.0)
                row_col0[k], row_col1[k], row_count[k], row_raw[k] = 0, 0, 0, -1
                if r < m:
                    row_rhs[k], row_scale[k], row_count[k], row_raw[k] = rhs[r], scale[r], count[r], raw[r]
                    if row_count[k] > 0:
                        row_value0[k], row_col0[k] = values[0,r], columns[0,r]
                    if row_count[k] > 1:
                        row_value1[k], row_col1[k] = values[1,r], columns[1,r]
                    cache[k] = row_rhs[k]*row_scale[k]
                    mask = cutlass.Uint32(0)
                    for h in cutlass.range(count[r]):
                        mask |= cutlass.Uint32(1) << (columns[h,r] % 32)
                    signature[k] = mask
            cute.arch.sync_threads()
            while meta[2] < 1024 and meta[9] == 0:
                score, ident, owner = cutlass.Float64(1.e-10), cutlass.Int32(2147483647), cutlass.Int32(-1)
                for k in cutlass.range_constexpr(5):
                    r = block*WIDTH+tid+k*GROUPS*WIDTH
                    if r < m:
                        if meta[2] != 0 and (dirty_columns[0] & signature[k]) != 0:
                            v = row_rhs[k]
                            if row_count[k] <= 2:
                                if row_count[k] > 0:
                                    v -= row_value0[k]*loss[row_col0[k]]
                                if row_count[k] > 1:
                                    v -= row_value1[k]*loss[row_col1[k]]
                            else:
                                for h in cutlass.range(row_count[k]):
                                    v -= values[h, r]*loss[columns[h, r]]
                            cache[k] = v*row_scale[k]
                        v = cache[k]
                        if not cute.math.isfinite(v):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                        if v > 1.e-10 and (v > score or (v == score and row_raw[k] < ident)):
                            score, ident, owner = v, row_raw[k], r
                cached_tail = min(2*(LIMIT*LIMIT-n*n), max(0, m-5*GROUPS*WIDTH))
                for r in cutlass.range(block*WIDTH+tid+5*GROUPS*WIDTH, m, GROUPS*WIDTH):
                    stored = r-5*GROUPS*WIDTH < cached_tail
                    dirty = meta[2] == 0 or not stored
                    if not dirty:
                        for h in cutlass.range(count[r]):
                            dirty = dirty or changed[columns[h,r]] != 0
                    v = cutlass.Float64(0.0)
                    if dirty:
                        v = rhs[r]
                        for h in cutlass.range(count[r]):
                            v -= values[h,r]*loss[columns[h,r]]
                        v *= scale[r]
                        if stored:
                            tail_scores[r] = v
                    else:
                        v = tail_scores[r]
                    if not cute.math.isfinite(v):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                    if v > 1.e-10 and (v > score or (v == score and raw[r] < ident)):
                        score, ident, owner = v, raw[r], r
                for p in cutlass.range(block*WIDTH+tid, meta[1], GROUPS*WIDTH):
                    j = cutlass.Int32(touched[p])
                    lo, hi = -loss[j], loss[j] - cap[j]
                    if lo > box_tol and (lo > score or (lo == score and live_rows[0]+j < ident)):
                        score, ident, owner = lo, live_rows[0]+j, -1-j
                    if hi > box_tol and (hi > score or (hi == score and live_rows[0]+n+j < ident)):
                        score, ident, owner = hi, live_rows[0]+n+j, -1-j
                score, ident, owner = _warp_choice(score, ident, owner, False)
                if tid % 32 == 0:
                    nominees[tid//32], nominee_ids[tid//32], nominee_owners[tid//32] = score, ident, owner
                cute.arch.sync_threads()
                if tid == 0:
                    score, ident, owner = nominees[0], nominee_ids[0], nominee_owners[0]
                    for k in cutlass.range(1, 4):
                        if nominees[k] > score or (nominees[k] == score and nominee_ids[k] < ident):
                            score, ident, owner = nominees[k], nominee_ids[k], nominee_owners[k]
                    best_values[block], best_ids[block], best_rows[block] = score, ident, owner
                _grid_sync()
                if tid == 0:
                    score, ident, owner = best_values[0], best_ids[0], best_rows[0]
                    for k in cutlass.range(1, GROUPS):
                        if best_values[k] > score or (best_values[k] == score and best_ids[k] < ident):
                            score, ident, owner = best_values[k], best_ids[k], best_rows[k]
                    meta[5], meta[6], params[0] = owner, ident, score
                    meta[4] = meta[0]
                    if status[0] != 0:
                        meta[9] = 1
                    elif ident == 2147483647:
                        meta[9] = 1
                    elif owner < 0:
                        j = -1-owner
                        if rank[j] < 0:
                            a = meta[0]
                            meta[0] += 1
                            rank[j], active[a], valid[a], version[a] = cutlass.Int16(a), cutlass.Int16(j), 0, 0
                            basic[a], basis[a] = cost[j], live_rows[0]+j
                    else:
                        for h in cutlass.range(count[owner]):
                            j = columns[h, owner]
                            if rank[j] < 0:
                                a = meta[0]
                                meta[0] += 1
                                rank[j], active[a], valid[a], version[a] = cutlass.Int16(a), cutlass.Int16(j), 0, 0
                                basic[a], basis[a] = cost[j], live_rows[0]+j
                cute.arch.sync_threads()
                if meta[9] == 0:
                    best, best_id, leaving = cutlass.Float64(1.e300), cutlass.Int32(2147483647), cutlass.Int32(-1)
                    for a in cutlass.range(tid, meta[0], WIDTH):
                        v = cutlass.Float64(0.0)
                        if meta[5] < 0:
                            j = -1-meta[5]
                            p = cutlass.Int32(slot[j])
                            v = cutlass.Float64(active[a] == j) if p < 0 else _previous(resident, inverse, valid, version, p, a, meta[4], scalar_mode)
                            if meta[6] >= live_rows[0]+n:
                                v = -v
                        else:
                            row = meta[5]
                            for h in cutlass.range(count[row]):
                                j = columns[h, row]
                                p = cutlass.Int32(slot[j])
                                x = cutlass.Float64(active[a] == j) if p < 0 else _previous(resident, inverse, valid, version, p, a, meta[4], scalar_mode)
                                v += x*values[h, row]
                            v *= scale[row]
                        direction[a] = v
                        if not cute.math.isfinite(v):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                        if v > 1.e-10:
                            ratio = max(cutlass.Float64(0.0), basic[a])/v
                            if not cute.math.isfinite(ratio):
                                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                            if ratio < best or (ratio == best and basis[a] < best_id):
                                best, best_id, leaving = ratio, basis[a], a
                    best, best_id, leaving = _warp_choice(best, best_id, leaving, True)
                    if tid % 32 == 0:
                        nominees[tid//32], nominee_ids[tid//32], nominee_owners[tid//32] = best, best_id, leaving
                    cute.arch.sync_threads()
                    if tid == 0:
                        best, best_id, leaving = nominees[0], nominee_ids[0], nominee_owners[0]
                        for k in cutlass.range(1, 4):
                            if nominees[k] < best or (nominees[k] == best and nominee_ids[k] < best_id):
                                best, best_id, leaving = nominees[k], nominee_ids[k], nominee_owners[k]
                        meta[7] = leaving
                        if leaving >= 0:
                            meta[10] = meta[1]
                            j = cutlass.Int32(active[leaving])
                            if slot[j] < 0:
                                slot[j] = cutlass.Int16(meta[1])
                                touched[meta[1]] = cutlass.Int16(j)
                                meta[1] += 1
                        elif cutlass.const_expr(scalar_mode) or meta[3] != 0:
                            meta[9] = 1
                            if block == 0:
                                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                    cute.arch.sync_threads()
                    if meta[7] < 0 and meta[9] == 0:
                        # Reconstruct original basis RHS, subtracting columns
                        # whose identity inverse has never been materialized.
                        for a in cutlass.range(tid, meta[0], WIDTH):
                            ident, bound = basis[a], cutlass.Float64(0.0)
                            if slot[cutlass.Int32(active[a])] >= 0:
                                if ident >= live_rows[0]:
                                    j = (ident-live_rows[0]) % n
                                    if ident < live_rows[0]+n:
                                        bound = cap[j]
                                else:
                                    bound = source_bound[ident]
                                    norm = cutlass.Float64(0.0)
                                    for h in cutlass.range(source_count[ident]):
                                        v = source_values[h, ident]
                                        if v != 0.0:
                                            original = source_columns[h, ident]
                                            j = mapping[original]
                                            if j >= 0:
                                                norm = max(norm, abs(v))
                                            if j < 0 or slot[j] < 0:
                                                bound -= v*source_cap[original]
                                    bound /= norm
                            direction[a] = bound
                            if not cute.math.isfinite(bound):
                                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                        cute.arch.sync_threads()
                        for p in cutlass.range(tid, meta[1], WIDTH):
                            value = cutlass.Float64(0.0)
                            for a in cutlass.range(meta[0]):
                                value = cute.math.fma(_previous(resident, inverse, valid, version, p, a, meta[4], scalar_mode), direction[a], value)
                            j = cutlass.Int32(touched[p])
                            loss[j] = cap[j]-value
                            if not cute.math.isfinite(loss[j]):
                                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                            changed[j] = 1
                        cute.arch.sync_threads()
                        if tid == 0:
                            dirty_columns[0] = cutlass.Uint32(0xffffffff)
                            meta[3], meta[8] = 1, meta[8]+1
                    elif meta[7] >= 0:
                        l = meta[7]
                        before = meta[10]
                        for p in cutlass.range(tid, meta[1], WIDTH):
                            pivot[p] = (cutlass.Float64(1.0) if p == before else _previous(resident, inverse, valid, version, p, l, meta[4], scalar_mode)) / direction[l]
                            if not cute.math.isfinite(pivot[p]):
                                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                        cute.arch.sync_threads()
                        if cutlass.const_expr(scalar_mode):
                            exchange_scalar(resident, inverse, version, valid, direction, pivot, status,
                                            meta[0], meta[1], before, l, block)
                        else:
                            exchange_distributed(resident, inverse, version, valid, direction, pivot, status,
                                                 meta[0], meta[1], before, l, block, GROUPS)
                        step = basic[l]/direction[l]
                        if not cute.math.isfinite(step):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                        if tid == 0:
                            dirty_columns[0] = cutlass.Uint32(0)
                        cute.arch.sync_threads()
                        for a in cutlass.range(tid, meta[0], WIDTH):
                            basic[a] = step if a == l else basic[a]-step*direction[a]
                            if not cute.math.isfinite(basic[a]):
                                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                            if a == l:
                                basis[a] = meta[6]
                        for p in cutlass.range(tid, meta[1], WIDTH):
                            j = cutlass.Int32(touched[p])
                            old = loss[j]
                            value = old+params[0]*pivot[p]
                            if not cute.math.isfinite(value):
                                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(4))
                            loss[j] = value
                            changed[j] = cutlass.Int32(value != old)
                            if value != old:
                                cute.arch.atomic_or(dirty_columns.iterator, cutlass.Uint32(1) << (j % 32))
                        cute.arch.sync_threads()
                        if tid == 0:
                            meta[3] = 0
                _grid_sync()
                if tid == 0:
                    if status[0] != 0:
                        meta[9] = 1
                    elif meta[9] == 0:
                        meta[2] += 1
                cute.arch.sync_threads()
                # No block may start the next pricing pass (and publish a new
                # error) until every block has latched this pass's decision.
                _grid_sync()
            if block == 0 and tid == 0:
                status[1] = meta[2]-meta[8]
                if meta[2] == 1024 and meta[9] == 0:
                    atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(3))
            _grid_sync()
            if block == 0:
                for j in cutlass.range(tid, n, WIDTH):
                    v = cap[j]-loss[j]
                    if not cute.math.isfinite(v) or v < -publish_tol or v > cap[j]+publish_tol:
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(5))
                cute.arch.sync_threads()
                if status[0] == 0:
                    for j in cutlass.range(tid, n, WIDTH):
                        value = min(cap[j], max(cutlass.Float64(0.0), cap[j]-loss[j]))
                        candidate[compact_ids[j]] = cutlass.Float32(value)
                        precise[9+compact_ids[j]] = value
                        raw_loss[j] = loss[j]
            _grid_sync()


@variants(())
@cute.jit
def global_simplex(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                   rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                   source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                   source_bound: cute.Tensor, source_cap: cute.Tensor, mapping: cute.Tensor,
                   compact_ids: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
                   live_rows: cute.Tensor, live_columns: cute.Tensor, retained: cute.Tensor,
                   header: cute.Tensor, corner: cute.Tensor, candidate: cute.Tensor, precise: cute.Tensor, raw_loss: cute.Tensor,
                   backing: cute.Tensor, best_values: cute.Tensor, best_ids: cute.Tensor, best_rows: cute.Tensor,
                   tail_scores: cute.Tensor, status: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64,
                   stream: cuda.CUstream):
    _validate_global(count, columns, values, rhs, scale, raw, cap, cost, live_rows,
                     live_columns, retained, header, corner, status).launch(
        grid=[cute.ceil_div(max(1, max(cute.size(count, mode=[0]), cute.size(cap, mode=[0]))), WIDTH), 1, 1],
        block=[WIDTH, 1, 1], stream=stream)
    _global(False, count, columns, values, rhs, scale, raw, source_count, source_columns, source_values,
            source_bound, source_cap, mapping, compact_ids, cap, cost, live_rows, live_columns,
            retained, header, corner, candidate, precise, raw_loss, backing, best_values,
            best_ids, best_rows, tail_scores, status, box_tol, publish_tol).launch(
                grid=[GROUPS, 1, 1], block=[WIDTH, 1, 1], cooperative=True, stream=stream)


@variants(())
@cute.jit
def scalar_global_simplex(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                   rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor,
                   source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                   source_bound: cute.Tensor, source_cap: cute.Tensor, mapping: cute.Tensor,
                   compact_ids: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
                   live_rows: cute.Tensor, live_columns: cute.Tensor, retained: cute.Tensor,
                   header: cute.Tensor, corner: cute.Tensor, candidate: cute.Tensor, precise: cute.Tensor, raw_loss: cute.Tensor,
                   backing: cute.Tensor, best_values: cute.Tensor, best_ids: cute.Tensor, best_rows: cute.Tensor,
                   tail_scores: cute.Tensor, status: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64,
                   stream: cuda.CUstream):
    _validate_global(count, columns, values, rhs, scale, raw, cap, cost, live_rows,
                     live_columns, retained, header, corner, status).launch(
        grid=[cute.ceil_div(max(1, max(cute.size(count, mode=[0]), cute.size(cap, mode=[0]))), WIDTH), 1, 1],
        block=[WIDTH, 1, 1], stream=stream)
    _global(True, count, columns, values, rhs, scale, raw, source_count, source_columns, source_values,
            source_bound, source_cap, mapping, compact_ids, cap, cost, live_rows, live_columns,
            retained, header, corner, candidate, precise, raw_loss, backing, best_values,
            best_ids, best_rows, tail_scores, status, box_tol, publish_tol).launch(
                grid=[GROUPS, 1, 1], block=[WIDTH, 1, 1], cooperative=True, stream=stream)


def aot_exports():
    yield global_simplex, (), "solver_hybrid_dat_global_simplex"
    yield scalar_global_simplex, (), "solver_hybrid_dat_scalar_global_simplex"
    yield scalar_route, (), "solver_hybrid_dat_scalar_route"


def aot_arguments(function, choices):
    def t(dtype, rank=1):
        return cute.runtime.make_fake_tensor(dtype, tuple(cute.sym_int32() for _ in range(rank)),
            tuple(cute.sym_int64() for _ in range(rank-1)) + (1,))
    i, f = cutlass.Int32, cutlass.Float64
    if function is scalar_route:
        return t(i), t(i), t(i), t(i), make_fake_stream()
    return (t(i), t(i,2), t(f,2), t(f), t(f), t(i), t(i), t(i,2), t(f,2), t(f), t(f), t(i),
            t(i), t(f), t(f), t(i), t(i), t(i), t(i), t(i), t(cutlass.Float32), t(f), t(f),
            t(f), t(f), t(i), t(i), t(f), t(i), f(0), f(0), make_fake_stream())
