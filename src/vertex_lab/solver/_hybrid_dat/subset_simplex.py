"""Unvalidated one-CTA SaveLoss spatial subset dual simplex.

Inputs are compact columns and source-ordered, normalized rows. The caller owns
source rows, workspace, output publication and full-row certification. This
entry does not schedule the two-pass subset front end.
"""
import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator

from vertex_lab.aot.backend import atomic_cas
from vertex_lab.aot.declarations import variants
from .component import _warp_choice

WIDTH = 128
STORAGE = 3072


@cute.jit
def _read_inverse(storage: cute.Tensor, spill: cute.Tensor, slot: cute.Tensor,
                  d: cutlass.Int32, shared_columns: cutlass.Int32,
                  row: cutlass.Int32, column: cutlass.Int32):
    k = slot[column]
    value = cutlass.Float64(row == column)
    if k >= 0:
        if k < shared_columns:
            value = storage[6*d+k*d+row]
        else:
            value = spill[(k-shared_columns)*d+row]
    return value


@cute.jit
def _write_inverse(storage: cute.Tensor, spill: cute.Tensor, d: cutlass.Int32,
                   shared_columns: cutlass.Int32, row: cutlass.Int32,
                   k: cutlass.Int32, value: cutlass.Float64):
    if k < shared_columns:
        storage[6*d+k*d+row] = value
    else:
        spill[(k-shared_columns)*d+row] = value


@cute.kernel
def _solve(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
           rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor, order: cute.Tensor,
           source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
           source_bound: cute.Tensor, source_cap: cute.Tensor, mapping: cute.Tensor,
           compact_ids: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
           live_rows: cute.Tensor, live_columns: cute.Tensor, retained: cute.Tensor,
           loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
           slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor, spill: cute.Tensor,
           status: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64):
    tid = cute.arch.thread_idx()[0]
    d, m, total_rows = live_columns[0], retained[0], live_rows[0]
    smem = SmemAllocator()
    storage = smem.allocate_tensor(cutlass.Float64, cute.make_layout((STORAGE,)))
    scores = smem.allocate_tensor(cutlass.Float64, cute.make_layout((4,)))
    ids = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    owners = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    state = smem.allocate_tensor(cutlass.Int32, cute.make_layout((9,)))
    scalar = smem.allocate_tensor(cutlass.Float64, cute.make_layout((4,)))
    chosen_values = smem.allocate_tensor(cutlass.Float64, cute.make_layout((14,)))
    chosen_columns = smem.allocate_tensor(cutlass.Int32, cute.make_layout((14,)))
    chosen_count = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    chosen_scale = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1,)))
    if tid == 0:
        status[0], status[1] = 0, 0
        for k in cutlass.range_constexpr(9):
            state[k] = 0
        # done, iterations, reconstruction, refill, used, row, id, leave, fresh
        state[3] = 1
        if d < 0 or d > WIDTH or d > cute.size(cap, mode=[0]) or m < 0 or m > cute.size(order, mode=[0]):
            status[0], state[0] = 1, 1
        elif d > 0 and cute.size(spill, mode=[0]) < d*d:
            status[0], state[0] = 1, 1
    cute.arch.sync_threads()
    if state[0] == 0 and tid < d:
        slot[tid], loss[tid], basic[tid], basis[tid] = -1, cutlass.Float64(0.0), cost[tid], total_rows+tid
        if not cute.math.isfinite(cost[tid]) or not cute.math.isfinite(cap[tid]):
            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
    cute.arch.sync_threads()
    if tid == 0 and status[0] != 0:
        state[0] = 1
    cute.arch.sync_threads()
    if state[0] == 0 and d > 0:
        shared_columns = (STORAGE-6*d)//d
        one_row = m <= WIDTH
        cached = cutlass.Int32(-1)
        cached_id = cutlass.Int32(2147483647)
        cached_count = cutlass.Int32(0)
        cached_rhs, cached_scale = cutlass.Float64(0.0), cutlass.Float64(0.0)
        cached_values = cute.make_rmem_tensor(cute.make_layout((14,)), cutlass.Float64)
        cached_columns = cute.make_rmem_tensor(cute.make_layout((14,)), cutlass.Int32)
        if one_row and tid < m:
            cached = order[tid]
            cached_id, cached_count = raw[cached], count[cached]
            cached_rhs, cached_scale = rhs[cached], scale[cached]
            for h in cutlass.range_constexpr(14):
                if h < cached_count:
                    cached_values[h], cached_columns[h] = values[h,cached], columns[h,cached]
        eligible = cutlass.Boolean(True)
        limit = max(1024, 2*d)
        while state[0] == 0 and state[1] < limit:
            best, best_id, owner = cutlass.Float64(1.e-10), cutlass.Int32(2147483647), cutlass.Int32(-2147483647)
            if state[3] != 0 and not one_row:
                cached = -1
                for i in cutlass.range(tid, m, WIDTH):
                    row = order[i]
                    value = rhs[row]
                    for h in cutlass.range(count[row]):
                        value -= values[h,row]*loss[columns[h,row]]
                    value *= scale[row]
                    if not cute.math.isfinite(value):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                    if value > best or (value == best and value > 1.e-10 and raw[row] < best_id):
                        best, best_id, cached = value, raw[row], row
                owner = cached
                if cached >= 0:
                    cached_id, cached_count = raw[cached], count[cached]
                    cached_rhs, cached_scale = rhs[cached], scale[cached]
                    for h in cutlass.range_constexpr(14):
                        if h < cached_count:
                            cached_values[h], cached_columns[h] = values[h,cached], columns[h,cached]
            elif cached >= 0 and (eligible or state[3] != 0):
                value = cached_rhs
                for h in cutlass.range_constexpr(14):
                    if h < cached_count:
                        value -= cached_values[h]*loss[cached_columns[h]]
                value *= cached_scale
                if not cute.math.isfinite(value):
                    atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                if one_row and state[3] != 0:
                    eligible = value > 1.e-10
                if value > 1.e-10:
                    best, best_id, owner = value, cached_id, cached
            if tid < d:
                lo, hi = -loss[tid], loss[tid]-cap[tid]
                if not cute.math.isfinite(lo) or not cute.math.isfinite(hi):
                    atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                if lo > box_tol and (lo > best or (lo == best and total_rows+tid < best_id)):
                    best, best_id, owner = lo, total_rows+tid, -1-tid
                if hi > box_tol and (hi > best or (hi == best and total_rows+d+tid < best_id)):
                    best, best_id, owner = hi, total_rows+d+tid, -1-tid
            best, best_id, owner = _warp_choice(best, best_id, owner, False)
            if tid % 32 == 0:
                scores[tid//32], ids[tid//32], owners[tid//32] = best, best_id, owner
            cute.arch.sync_threads()
            if tid == 0:
                best, best_id, owner = scores[0], ids[0], owners[0]
                for k in cutlass.range(1, 4):
                    if scores[k] > best or (scores[k] == best and ids[k] < best_id):
                        best, best_id, owner = scores[k], ids[k], owners[k]
                state[5], state[6], scalar[0] = owner, best_id, best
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
                if state[5] >= 0 and cached == state[5]:
                    chosen_count[0], chosen_scale[0] = cached_count, cached_scale
                    for h in cutlass.range_constexpr(14):
                        if h < cached_count:
                            chosen_values[h], chosen_columns[h] = cached_values[h], cached_columns[h]
                cute.arch.sync_threads()
                ratio, leave_id, leaving = cutlass.Float64(1.e300), cutlass.Int32(2147483647), cutlass.Int32(-1)
                if tid < d:
                    value = cutlass.Float64(0.0)
                    if state[5] < 0:
                        value = _read_inverse(storage, spill, slot, d, shared_columns, tid, -1-state[5])
                        if state[6] >= total_rows+d:
                            value = -value
                    else:
                        for h in cutlass.range(chosen_count[0]):
                            value += _read_inverse(storage, spill, slot, d, shared_columns, tid, chosen_columns[h])*chosen_values[h]
                        value *= chosen_scale[0]
                    direction[tid] = value
                    if not cute.math.isfinite(value) or not cute.math.isfinite(basic[tid]):
                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                    if value > 1.e-10:
                        r = max(cutlass.Float64(0.0), basic[tid])/value
                        if not cute.math.isfinite(r):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                        if r < ratio or (r == ratio and basis[tid] < leave_id):
                            ratio, leave_id, leaving = r, basis[tid], tid
                ratio, leave_id, leaving = _warp_choice(ratio, leave_id, leaving, True)
                if tid % 32 == 0:
                    scores[tid//32], ids[tid//32], owners[tid//32] = ratio, leave_id, leaving
                cute.arch.sync_threads()
                if tid == 0:
                    ratio, leave_id, leaving = scores[0], ids[0], owners[0]
                    for k in cutlass.range(1, 4):
                        if scores[k] < ratio or (scores[k] == ratio and ids[k] < leave_id):
                            ratio, leave_id, leaving = scores[k], ids[k], owners[k]
                    state[7] = leaving
                    if status[0] != 0:
                        state[0] = 1
                    elif leaving < 0:
                        if state[2] == 0:
                            state[7] = -2
                        else:
                            status[0], state[0] = 2, 1
                    else:
                        state[2] = 0
                        scalar[1] = direction[leaving]
                        scalar[2] = ratio if basic[leaving] > 0.0 else basic[leaving]/scalar[1]
                        state[8] = cutlass.Int32(slot[leaving] < 0)
                        if not cute.math.isfinite(scalar[2]):
                            status[0], state[0] = 2, 1
                cute.arch.sync_threads()
                if state[7] == -2 and state[0] == 0:
                    if tid < d:
                        ident, b = basis[tid], cutlass.Float64(0.0)
                        if ident >= total_rows:
                            j = (ident-total_rows)%d
                            if ident < total_rows+d:
                                b = cap[j]
                        else:
                            b = source_bound[ident]
                            row_scale = cutlass.Float64(0.0)
                            for h in cutlass.range(source_count[ident]):
                                j, v = source_columns[h,ident], source_values[h,ident]
                                if v != 0.0:
                                    local = mapping[j]
                                    if local < 0:
                                        b = cute.math.fma(-v, source_cap[j], b)
                                    else:
                                        row_scale = max(row_scale, abs(v))
                            b /= row_scale
                        direction[tid] = b
                        if not cute.math.isfinite(b):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                    cute.arch.sync_threads()
                    if tid < d:
                        v = cutlass.Float64(0.0)
                        for a in cutlass.range(d):
                            v = cute.math.fma(_read_inverse(storage, spill, slot, d, shared_columns, a, tid), direction[a], v)
                        loss[tid] = cap[tid]-v
                        if not cute.math.isfinite(loss[tid]):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                    cute.arch.sync_threads()
                    if tid == 0:
                        state[2] = 1
                        state[3] = 1
                        state[1] -= 1
                    eligible = True
                elif state[7] >= 0 and state[0] == 0:
                    leaving = state[7]
                    if tid < d:
                        pivot[tid] = (_read_inverse(storage, spill, slot, d, shared_columns, leaving, tid)/scalar[1]
                                      if slot[tid] >= 0 or tid == leaving else cutlass.Float64(0.0))
                        if not cute.math.isfinite(pivot[tid]):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                    cute.arch.sync_threads()
                    for k in cutlass.range(tid//32, state[4]+state[8], 4):
                        added = k == state[4]
                        j = leaving if added else original[k]
                        value = pivot[j]
                        if not added and value == 0.0:
                            if tid % 32 == 0:
                                _write_inverse(storage, spill, d, shared_columns, leaving, k, value)
                        else:
                            for a in cutlass.range(tid%32, d, 32):
                                if added or direction[a] != 0.0 or a == leaving:
                                    prior = cutlass.Float64(a == j) if added else _read_inverse(storage, spill, slot, d, shared_columns, a, j)
                                    updated = value if a == leaving else prior-direction[a]*value
                                    if not cute.math.isfinite(updated):
                                        atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                                    _write_inverse(storage, spill, d, shared_columns, a, k, updated)
                    cute.arch.sync_threads()
                    if tid == 0 and state[8] != 0:
                        slot[leaving], original[state[4]] = state[4], leaving
                        state[4] += 1
                    if tid < d:
                        basic[tid] = scalar[2] if tid == leaving else basic[tid]-scalar[2]*direction[tid]
                        if tid == leaving:
                            basis[tid] = state[6]
                        loss[tid] += scalar[0]*pivot[tid]
                        if not cute.math.isfinite(basic[tid]) or not cute.math.isfinite(loss[tid]):
                            atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(2))
                cute.arch.sync_threads()
                if tid == 0 and status[0] != 0:
                    state[0] = 1
                cute.arch.sync_threads()
        if tid == 0:
            status[1] = state[1]
            if state[1] == limit and status[0] == 0:
                status[0] = 3
        cute.arch.sync_threads()
        if tid < d:
            value = cap[tid]-loss[tid]
            if not cute.math.isfinite(value) or value < -publish_tol or value > cap[tid]+publish_tol:
                atomic_cas(status.iterator, cutlass.Int32(0), cutlass.Int32(5))
        cute.arch.sync_threads()


@variants(())
@cute.jit
def subset_simplex(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor,
                   rhs: cute.Tensor, scale: cute.Tensor, raw: cute.Tensor, order: cute.Tensor,
                   source_count: cute.Tensor, source_columns: cute.Tensor, source_values: cute.Tensor,
                   source_bound: cute.Tensor, source_cap: cute.Tensor, mapping: cute.Tensor,
                   compact_ids: cute.Tensor, cap: cute.Tensor, cost: cute.Tensor,
                   live_rows: cute.Tensor, live_columns: cute.Tensor, retained: cute.Tensor,
                   loss: cute.Tensor, basic: cute.Tensor, direction: cute.Tensor, pivot: cute.Tensor,
                   slot: cute.Tensor, original: cute.Tensor, basis: cute.Tensor, spill: cute.Tensor,
                   status: cute.Tensor, box_tol: cutlass.Float64, publish_tol: cutlass.Float64,
                   stream: cuda.CUstream):
    _solve(count, columns, values, rhs, scale, raw, order, source_count, source_columns,
           source_values, source_bound, source_cap, mapping, compact_ids, cap, cost,
           live_rows, live_columns, retained, loss, basic, direction, pivot, slot,
           original, basis, spill, status, box_tol, publish_tol).launch(
               grid=[1, 1, 1], block=[WIDTH, 1, 1], stream=stream)


def aot_exports():
    yield subset_simplex, (), "solver_hybrid_dat_subset_simplex"


def aot_arguments(function, choices):
    def t(dtype, rank=1):
        return cute.runtime.make_fake_tensor(dtype, tuple(cute.sym_int32() for _ in range(rank)),
            tuple(cute.sym_int64() for _ in range(rank-1))+(1,))
    i, f = cutlass.Int32, cutlass.Float64
    return (t(i), t(i,2), t(f,2), t(f), t(f), t(i), t(i), t(i), t(i,2), t(f,2),
            t(f), t(f), t(i), t(i), t(f), t(f), t(i), t(i), t(i), t(f), t(f),
            t(f), t(f), t(i), t(i), t(i), t(f), t(i), f(0), f(0), make_fake_stream())
