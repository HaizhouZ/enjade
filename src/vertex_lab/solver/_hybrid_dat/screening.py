"""Packed spatial screening and PDHG prediction, ported from the CUDA kernels.

Rows use bases[capacity,2], coefficients[14,capacity], bounds[capacity], and a
device scalar live[0]. Tensor descriptors supply the allocated strides; only
the first live[0] rows are read. cap and cost are separate views of the native packed input. Buffers
are caller-owned and launches are ordered on the supplied stream.

Exports: upper_corner (one CTA; result[0] success, result[1] passes,
result[2] eliminated); propagate (next initially copied from cap, leaders
initially UINT64_MAX); compose_selected and check_all_rows (state[0] is
provisional until the latter completes); predict_start, predict_setup,
predict_dual, predict_primal. Prediction starts before setup, then alternates dual/primal.
mark_violated emits Int32 flags for batch measure_components; entry_route
converts upper_corner results into admission state and a graph gate;
publish_certified publishes the composed corner after all-row checking.
Prediction pattern is Int32, matching batch_admission without a copy.
The upper_corner certificate publishes output only on success. The one-CTA
upper_corner keeps the next pointer-doubling state in thread-local storage.
This module does not select,
partition, or pack working-set rows and does not dispatch solver branches.
"""
import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator
from vertex_lab.aot.declarations import variants
from vertex_lab.aot.backend import set_conditional


@cute.jit
def _col(bases: cute.Tensor, i: cutlass.Int32, k: cutlass.Int32):
    return bases[i, k // 7] + k % 7


@cute.jit
def _up32(x: cutlass.Float64):
    # IEEE conversion is nearest-even; adjust by one float only when needed.
    y = cutlass.Float32(x)
    if cutlass.Float64(y) < x:
        bits = y.bitcast(cutlass.Uint32)
        if y < 0.0:
            bits -= cutlass.Uint32(1)
        else:
            bits += cutlass.Uint32(1)
        y = bits.bitcast(cutlass.Float32)
    return y


@cute.kernel
def _propagate(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
               cap: cute.Tensor, next_cap: cute.Tensor, leaders: cute.Tensor,
               use_leaders: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    m = live[0]
    for i in cutlass.range(tid, m, 128 * 128):
        budget = rhs[i]
        positive, negative = cutlass.Int32(0), cutlass.Int32(0)
        slot = cutlass.Int32(-1)
        for k in cutlass.range(14):
            z = matrix[k, i]
            if z > 0.0:
                positive += 1
                slot = k
            if z < 0.0:
                negative += 1
                j = _col(bases, i, k)
                term = cute.math.mul(-z, cutlass.Float64(cap[j]), rounding=cute.math.RoundingMode.UP)
                budget = cute.math.add(budget, term, rounding=cute.math.RoundingMode.UP)
        if use_leaders != 0 and positive == 1 and negative <= 1 and rhs[i] >= 0.0 and cute.math.isfinite(budget):
            j = _col(bases, i, slot)
            implied = _up32(cute.math.div(budget, matrix[slot, i], rounding=cute.math.RoundingMode.UP))
            key = (cutlass.Uint64(implied.bitcast(cutlass.Uint32)) << cutlass.Uint64(32)) | cutlass.Uint64(i)
            cute.arch.atomic_min(leaders.iterator + j * cute.get(leaders.stride, mode=[0]), key)
        if budget >= 0.0:
            for k in cutlass.range(14):
                z = matrix[k, i]
                if z > 0.0:
                    j = _col(bases, i, k)
                    if cute.math.mul(z, cutlass.Float64(cap[j]), rounding=cute.math.RoundingMode.DOWN) > budget:
                        value = _up32(cute.math.div(budget, z, rounding=cute.math.RoundingMode.UP))
                        if value >= 0.0 and value < cap[j]:
                            # Nonnegative float bit patterns have integer order.
                            ptr = cute.recast_ptr(next_cap.iterator, dtype=cutlass.Uint32)
                            cute.arch.atomic_min(ptr + j * cute.get(next_cap.stride, mode=[0]), max(cutlass.Float32(0), value).bitcast(cutlass.Uint32))


@variants(())
@cute.jit
def propagate(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
              cap: cute.Tensor, next_cap: cute.Tensor, leaders: cute.Tensor,
              use_leaders: cutlass.Int32, stream: cuda.CUstream):
    _propagate(live, bases, matrix, rhs, cap, next_cap, leaders, use_leaders).launch(
        grid=[128, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _reset_leaders(leaders: cute.Tensor):
    j = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if j < cute.size(leaders, mode=[0]):
        leaders[j] = cutlass.Uint64(0xffffffffffffffff)


@variants(())
@cute.jit
def reset_leaders(leaders: cute.Tensor, stream: cuda.CUstream):
    _reset_leaders(leaders).launch(
        grid=[cute.ceil_div(cute.size(leaders, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _large_screen_gate(live: cute.Tensor, input_status: cute.Tensor,
                       capacity: cutlass.Int32, handle: cutlass.Uint64):
    if cute.arch.thread_idx()[0] == 0:
        m = live[0]
        active = input_status[2] == 0 and m >= 4096 and m <= capacity
        set_conditional(handle, cutlass.Uint32(active))


@variants(())
@cute.jit
def large_screen_gate(live: cute.Tensor, input_status: cute.Tensor,
                      capacity: cutlass.Int32, handle: cutlass.Uint64, stream: cuda.CUstream):
    _large_screen_gate(live, input_status, capacity, handle).launch(
        grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


@cute.kernel
def _start(cap: cute.Tensor, x: cute.Tensor, lookahead: cute.Tensor, degree: cute.Tensor, grad: cute.Tensor):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for j in cutlass.range(tid, cute.size(cap, mode=[0]), 32 * 128):
        x[j] = cap[j]
        lookahead[j] = cap[j]
        degree[j] = 0.0
        grad[j] = 0.0


@cute.kernel
def _setup(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
           cap: cute.Tensor, degree: cute.Tensor, pattern: cute.Tensor, scale_out: cute.Tensor,
           endpoint_out: cute.Tensor, inverse_scale: cute.Tensor, sigma: cute.Tensor, dual: cute.Tensor):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in cutlass.range(tid, live[0], 192 * 128):
        scale, endpoint = cutlass.Float64(0), -rhs[i]
        mask, pos = cutlass.Uint32(0), cutlass.Uint32(0)
        for k in cutlass.range(14):
            v = matrix[k, i]
            scale = max(scale, abs(v))
            if v != 0.0:
                mask |= cutlass.Uint32(1) << cutlass.Uint32(k)
                if v > 0.0:
                    pos |= cutlass.Uint32(1) << cutlass.Uint32(k)
                endpoint = cute.math.fma(v, cutlass.Float64(cap[_col(bases, i, k)]), endpoint)
        inv = cutlass.Float32(0)
        if scale > 1.e-30:
            inv = cutlass.Float32(cutlass.Float64(1) / scale)
        l1 = cutlass.Float32(0)
        for k in cutlass.range(14):
            mag = abs(cutlass.Float32(matrix[k, i])) * inv
            if mag > 0.0:
                l1 += mag
                j = _col(bases, i, k)
                cute.arch.atomic_add(degree.iterator + j * cute.get(degree.stride, mode=[0]), mag)
        pattern[i] = cutlass.Int32(mask | (pos << cutlass.Uint32(16)))
        scale_out[i] = scale
        endpoint_out[i] = endpoint
        inverse_scale[i] = inv
        sigma[i] = cutlass.Float32(.99) / l1 if l1 > 0.0 else cutlass.Float32(0)
        dual[i] = 0.0


@cute.kernel
def _dual(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
          inverse_scale: cute.Tensor, sigma: cute.Tensor, dual: cute.Tensor,
          lookahead: cute.Tensor, grad: cute.Tensor):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in cutlass.range(tid, live[0], 192 * 128):
        inv = inverse_scale[i]
        residual = -cutlass.Float32(rhs[i]) * inv
        for k in cutlass.range(14):
            a = cutlass.Float32(matrix[k, i]) * inv
            if a != 0.0:
                residual = cute.math.fma(a, lookahead[_col(bases, i, k)], residual)
        y = max(cutlass.Float32(0), dual[i] + sigma[i] * residual)
        dual[i] = y
        if y > 0.0:
            for k in cutlass.range(14):
                a = cutlass.Float32(matrix[k, i]) * inv
                if a != 0.0:
                    j = _col(bases, i, k)
                    cute.arch.atomic_add(grad.iterator + j * cute.get(grad.stride, mode=[0]), y * a)


@cute.kernel
def _primal(cap: cute.Tensor, cost: cute.Tensor, degree: cute.Tensor, grad: cute.Tensor,
            x: cute.Tensor, lookahead: cute.Tensor):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for j in cutlass.range(tid, cute.size(cap, mode=[0]), 32 * 128):
        old = x[j]
        value = min(cap[j], max(cutlass.Float32(0), old + cutlass.Float32(.99) * (cost[j] - grad[j]) / max(degree[j], cutlass.Float32(1.e-10))))
        x[j] = value
        lookahead[j] = cutlass.Float32(2) * value - old
        grad[j] = 0.0


@variants(())
@cute.jit
def predict_start(cap: cute.Tensor, x: cute.Tensor, lookahead: cute.Tensor, degree: cute.Tensor,
                  grad: cute.Tensor, stream: cuda.CUstream):
    _start(cap, x, lookahead, degree, grad).launch(grid=[32, 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def predict_setup(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                  cap: cute.Tensor, degree: cute.Tensor, pattern: cute.Tensor, scale: cute.Tensor,
                  endpoint: cute.Tensor, inverse_scale: cute.Tensor, sigma: cute.Tensor, dual: cute.Tensor,
                  stream: cuda.CUstream):
    _setup(live, bases, matrix, rhs, cap, degree, pattern, scale, endpoint, inverse_scale, sigma, dual).launch(
        grid=[192, 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def predict_dual(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                 inverse_scale: cute.Tensor, sigma: cute.Tensor, dual: cute.Tensor,
                 lookahead: cute.Tensor, grad: cute.Tensor, stream: cuda.CUstream):
    _dual(live, bases, matrix, rhs, inverse_scale, sigma, dual, lookahead, grad).launch(
        grid=[192, 1, 1], block=[128, 1, 1], stream=stream)


@variants(())
@cute.jit
def predict_primal(cap: cute.Tensor, cost: cute.Tensor, degree: cute.Tensor, grad: cute.Tensor,
                   x: cute.Tensor, lookahead: cute.Tensor, stream: cuda.CUstream):
    _primal(cap, cost, degree, grad, x, lookahead).launch(grid=[32, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _upper_corner(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                  cap: cute.Tensor, cost: cute.Tensor, output: cute.Tensor, result: cute.Tensor,
                  input_status: cute.Tensor, capacity: cutlass.Int32, tolerance: cutlass.Float64):
    tid = cute.arch.thread_idx()[0]
    n, m = cute.size(cap, mode=[0]), live[0]
    smem = SmemAllocator()
    leader = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)))
    parent = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)))
    upper = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    gain = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    bias = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    flags = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    predecessor = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    next_parent = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    next_upper = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float64)
    next_gain = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float64)
    next_bias = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float64)
    if tid == 0:
        result[0] = 0
        result[1] = 0
        result[2] = 0
        flags[0] = 0
        flags[1] = 0
        flags[2] = 0
        flags[3] = 0
    cute.arch.sync_threads()
    if input_status[2] == 0 and m > 0 and m <= 1024 and m <= capacity and n >= 1 and n <= 4096:
        for j in cutlass.range(tid, n, 256):
            leader[j] = 2147483647
            if not (cap[j] >= 0.0 and cute.math.isfinite(cap[j]) and cost[j] >= 0.0 and cute.math.isfinite(cost[j])):
                cute.arch.atomic_or(flags.iterator, cutlass.Int32(1))
        cute.arch.sync_threads()
        for i in cutlass.range(tid, m, 256):
            j, p, positive, negative = cutlass.Int32(-1), cutlass.Int32(-1), cutlass.Int32(0), cutlass.Int32(0)
            a, b = cutlass.Float64(0), cutlass.Float64(0)
            bound = rhs[i]
            excess = -bound
            bad = not cute.math.isfinite(bound)
            for h in cutlass.range(14):
                v = matrix[h, i]
                if v != 0.0:
                    c = _col(bases, i, h)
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
            if not (excess <= tolerance):
                cute.arch.atomic_or(flags.iterator + 1, cutlass.Int32(1))
            upper[i] = 0.0
            gain[i] = 0.0
            bias[i] = 0.0
            parent[i] = -1
            predecessor[i//256] = -1
            if positive == 1 and negative <= 1 and j >= 0 and j < n and p < n and p != j:
                cute.arch.atomic_min(leader.iterator + j, i)
                d = cute.math.div(bound, a, rounding=cute.math.RoundingMode.UP)
                g = cute.math.div(b, a, rounding=cute.math.RoundingMode.UP)
                parent_cap = cutlass.Float64(0)
                if p >= 0:
                    parent_cap = cutlass.Float64(cap[p])
                hi = min(cutlass.Float64(cap[j]), cute.math.fma(g, parent_cap, d, rounding=cute.math.RoundingMode.UP))
                bias[i] = d
                gain[i] = g
                upper[i] = hi
                predecessor[i//256] = p
                bad = bad or not cute.math.isfinite(g) or not cute.math.isfinite(d)
                if hi < cap[j]:
                    cute.arch.atomic_or(flags.iterator + 2, cutlass.Int32(1))
            if bad:
                cute.arch.atomic_or(flags.iterator, cutlass.Int32(1))
        cute.arch.sync_threads()
        if flags[0] == 0 and flags[1] == 0:
            for j in cutlass.range(tid, n, 256):
                output[j] = cap[j]
            if tid == 0:
                result[0] = 1
        elif flags[0] == 0 and flags[2] != 0:
            if tid == 0:
                result[2] = 1
            for i in cutlass.range(tid, m, 256):
                p = predecessor[i//256]
                if p >= 0 and leader[p] != 2147483647:
                    parent[i] = leader[p]
            cute.arch.sync_threads()
            span = cutlass.Int32(1)
            active = cutlass.Boolean(True)
            while span < m and active:
                if tid == 0:
                    flags[3] = 0
                cute.arch.sync_threads()
                for k in cutlass.range_constexpr(4):
                    i = tid + 256*k
                    next_parent[k] = -2
                    if i < m:
                        p = parent[i]
                        next_parent[k] = p
                        next_upper[k] = upper[i]
                        next_gain[k] = gain[i]
                        next_bias[k] = bias[i]
                        if p >= 0:
                            cute.arch.atomic_or(flags.iterator + 3, cutlass.Int32(1))
                            hi = min(upper[i], cute.math.fma(gain[i], upper[p], bias[i], rounding=cute.math.RoundingMode.UP))
                            d = cute.math.fma(gain[i], bias[p], bias[i], rounding=cute.math.RoundingMode.UP)
                            g = cute.math.mul(gain[i], gain[p], rounding=cute.math.RoundingMode.UP)
                            next_upper[k] = hi
                            next_gain[k] = g
                            next_bias[k] = d
                            next_parent[k] = parent[p]
                            if not cute.math.isfinite(hi) or not cute.math.isfinite(g) or not cute.math.isfinite(d) or hi < 0.0:
                                cute.arch.atomic_or(flags.iterator, cutlass.Int32(1))
                cute.arch.sync_threads()
                active = flags[3] != 0
                if active:
                    for k in cutlass.range_constexpr(4):
                        i = tid + 256*k
                        if next_parent[k] != -2:
                            upper[i] = next_upper[k]
                            gain[i] = next_gain[k]
                            bias[i] = next_bias[k]
                            parent[i] = next_parent[k]
                    cute.arch.sync_threads()
                    if tid == 0:
                        result[1] += 1
                    span *= 2
            for i in cutlass.range(tid, m, 256):
                excess = -rhs[i]
                bad = cutlass.Boolean(False)
                for h in cutlass.range(14):
                    v = matrix[h, i]
                    if v != 0.0:
                        j = _col(bases, i, h)
                        l = leader[j]
                        x = cap[j]
                        if l != 2147483647:
                            x = _up32(upper[l])
                        bad = bad or not (x >= 0.0 and x <= cap[j])
                        term = cute.math.mul(v, cutlass.Float64(x), rounding=cute.math.RoundingMode.UP)
                        excess = cute.math.add(excess, term, rounding=cute.math.RoundingMode.UP)
                if bad or not (excess <= tolerance):
                    cute.arch.atomic_or(flags.iterator, cutlass.Int32(1))
            cute.arch.sync_threads()
            if flags[0] == 0:
                for j in cutlass.range(tid, n, 256):
                    l = leader[j]
                    value = cap[j]
                    if l != 2147483647:
                        value = _up32(upper[l])
                    output[j] = value
                if tid == 0:
                    result[0] = 1


@variants(())
@cute.jit
def upper_corner(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                 cap: cute.Tensor, cost: cute.Tensor, output: cute.Tensor, result: cute.Tensor,
                 input_status: cute.Tensor, capacity: cutlass.Int32, tolerance: cutlass.Float64, stream: cuda.CUstream):
    _upper_corner(live, bases, matrix, rhs, cap, cost, output, result, input_status, capacity, tolerance).launch(
        grid=[1, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _upper_fallback_gate(result: cute.Tensor, corner: cute.Tensor, output: cute.Tensor,
                         handle: cutlass.Uint64):
    tid = cute.arch.thread_idx()[0]
    if result[0] != 0:
        for j in cutlass.range(tid, cute.size(output, mode=[0]), 256):
            output[j] = corner[j]
    if tid == 0:
        set_conditional(handle, cutlass.Uint32(result[0] == 0))


@variants(())
@cute.jit
def upper_fallback_gate(result: cute.Tensor, corner: cute.Tensor, output: cute.Tensor,
                        handle: cutlass.Uint64, stream: cuda.CUstream):
    _upper_fallback_gate(result, corner, output, handle).launch(
        grid=[1, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _large_certificate_gate(state: cute.Tensor, corner: cute.Tensor, output: cute.Tensor,
                            handle: cutlass.Uint64):
    tid = cute.arch.thread_idx()[0]
    certified = state[0] == 2
    if certified:
        for j in cutlass.range(tid, cute.size(output, mode=[0]), 256):
            output[j] = corner[j]
    if tid == 0:
        set_conditional(handle, cutlass.Uint32(not certified))


@variants(())
@cute.jit
def large_certificate_gate(state: cute.Tensor, corner: cute.Tensor, output: cute.Tensor,
                           handle: cutlass.Uint64, stream: cuda.CUstream):
    _large_certificate_gate(state, corner, output, handle).launch(
        grid=[1, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _admission_gate(live: cute.Tensor, input_status: cute.Tensor, state: cute.Tensor,
                    decision: cute.Tensor, capacity: cutlass.Int32, op: cutlass.Int32,
                    handle: cutlass.Uint64):
    if cute.arch.thread_idx()[0] == 0:
        m = live[0]
        eligible = input_status[2] == 0 and m >= 4096 and m <= capacity
        active = cutlass.Boolean(False)
        if op == 0:
            active = not eligible
        elif op == 1:
            active = eligible and state[0] == 3
        elif op == 2:
            active = eligible and state[0] == 3 and decision[0] == 1
        else:
            active = eligible and (state[0] != 3 or decision[0] != 1)
        set_conditional(handle, cutlass.Uint32(active))


@variants(())
@cute.jit
def admission_gate(live: cute.Tensor, input_status: cute.Tensor, state: cute.Tensor,
                   decision: cute.Tensor, capacity: cutlass.Int32, op: cutlass.Int32,
                   handle: cutlass.Uint64, stream: cuda.CUstream):
    _admission_gate(live, input_status, state, decision, capacity, op, handle).launch(
        grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


def aot_exports():
    for f in (upper_corner, upper_fallback_gate, large_certificate_gate, admission_gate, large_screen_gate, propagate, reset_leaders, predict_start, predict_setup, predict_dual, predict_primal, compose_selected, check_all_rows,
              mark_violated, entry_route, publish_certified, scalar_corner_gate):
        yield f, (), 'solver_hybrid_dat_' + f.__name__


def aot_arguments(function, choices):
    def t(dtype, rank=1):
        return cute.runtime.make_fake_tensor(dtype, tuple(cute.sym_int32() for _ in range(rank)),
            tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,))
    i, u, f, d = cutlass.Int32, cutlass.Uint32, cutlass.Float32, cutlass.Float64
    live, bases, matrix, rhs = t(i), t(i, 2), t(d, 2), t(d)
    stream = make_fake_stream()
    if function is upper_corner:
        return live, bases, matrix, rhs, t(f), t(f), t(f), t(i), t(i), i(0), d(0), stream
    if function is upper_fallback_gate:
        return t(i), t(f), t(f), cutlass.Uint64(0), stream
    if function is large_certificate_gate:
        return t(i), t(f), t(f), cutlass.Uint64(0), stream
    if function is admission_gate:
        return t(i), t(i), t(i), t(i), i(0), i(0), cutlass.Uint64(0), stream
    if function is large_screen_gate:
        return t(i), t(i), i(0), cutlass.Uint64(0), stream
    if function is reset_leaders:
        return t(cutlass.Uint64), stream
    if function is propagate:
        return live, bases, matrix, rhs, t(f), t(f), t(cutlass.Uint64), i(0), stream
    if function is predict_start:
        return t(f), t(f), t(f), t(f), t(f), stream
    if function is predict_setup:
        return live, bases, matrix, rhs, t(f), t(f), t(i), t(d), t(d), t(f), t(f), t(f), stream
    if function is predict_dual:
        return live, bases, matrix, rhs, t(f), t(f), t(f), t(f), t(f), stream
    if function is predict_primal:
        return t(f), t(f), t(f), t(f), t(f), t(f), stream
    if function is compose_selected:
        return live, bases, matrix, rhs, t(f), t(f), t(cutlass.Uint64), t(f), t(i), stream
    if function is check_all_rows:
        return live, bases, matrix, rhs, t(f), t(i), d(0), stream
    if function is mark_violated:
        return live, bases, matrix, rhs, t(f), t(i), stream
    if function is entry_route:
        return live, t(i), t(i), t(f), t(f), t(f), t(d), t(i), t(i), i(0), i(0), i(0), i(0), i(0), cutlass.Uint64(0), stream
    if function is publish_certified:
        return t(f), t(f), t(f), t(d), t(i), i(0), stream
    if function is scalar_corner_gate:
        return (t(i), t(i), t(i), t(i, 2), t(d, 2), t(d), t(d), t(d), t(f), t(f),
                t(i), t(i), i(0), i(0), d(0), cutlass.Uint64(0), stream)
    raise ValueError('Unknown screening export')


@cute.kernel
def _compose_selected(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                      cap: cute.Tensor, cost: cute.Tensor, leaders: cute.Tensor,
                      corner: cute.Tensor, state: cute.Tensor):
    j = cute.arch.thread_idx()[0]
    n = cute.size(cap, mode=[0])
    smem = SmemAllocator()
    parent = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)))
    gain = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    bias = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    upper = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    flag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2,)))
    if j == 0:
        flag[0] = 0
        flag[1] = 0
    p = cutlass.Int32(-1)
    g, d, hi = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(cap[j])
    bad = not (hi >= 0.0 and cute.math.isfinite(hi) and cost[j] >= 0.0 and cute.math.isfinite(cost[j]))
    if leaders[j] != cutlass.Uint64(0xffffffffffffffff):
        i = cutlass.Int32(leaders[j] & cutlass.Uint64(0xffffffff))
        a, b = cutlass.Float64(0), cutlass.Float64(0)
        for h in cutlass.range(14):
            v = matrix[h, i]
            if v > 0.0:
                a = v
            if v < 0.0:
                b, p = -v, _col(bases, i, h)
        g = cute.math.div(b, a, rounding=cute.math.RoundingMode.UP)
        d = cute.math.div(rhs[i], a, rounding=cute.math.RoundingMode.UP)
        previous = cutlass.Float64(0)
        if p >= 0:
            previous = cutlass.Float64(cap[p])
        hi = min(hi, cute.math.fma(g, previous, d, rounding=cute.math.RoundingMode.UP))
    parent[j] = p
    gain[j] = g
    bias[j] = d
    upper[j] = hi
    cute.arch.sync_threads()
    span, passes = cutlass.Int32(1), cutlass.Int32(0)
    active = cutlass.Boolean(True)
    while span < n and active:
        if j == 0:
            flag[1] = 0
        cute.arch.sync_threads()
        if p >= 0:
            cute.arch.atomic_or(flag.iterator + 1, cutlass.Int32(1))
        cute.arch.sync_threads()
        active = flag[1] != 0
        if active:
            if p >= 0:
                hi = min(hi, cute.math.fma(g, upper[p], d, rounding=cute.math.RoundingMode.UP))
                d = cute.math.fma(g, bias[p], d, rounding=cute.math.RoundingMode.UP)
                g = cute.math.mul(g, gain[p], rounding=cute.math.RoundingMode.UP)
                p = parent[p]
            cute.arch.sync_threads()
            upper[j] = hi
            parent[j] = p
            gain[j] = g
            bias[j] = d
            passes += 1
            span *= 2
            cute.arch.sync_threads()
    value = _up32(hi)
    corner[j] = value
    bad = bad or not (value >= 0.0 and value <= cap[j] and cute.math.isfinite(d) and cute.math.isfinite(g))
    if bad:
        cute.arch.atomic_or(flag.iterator, cutlass.Int32(1))
    cute.arch.sync_threads()
    if j == 0:
        state[0] = 0 if flag[0] != 0 else 2
        state[3] = passes


@variants(())
@cute.jit
def compose_selected(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                     cap: cute.Tensor, cost: cute.Tensor, leaders: cute.Tensor,
                     corner: cute.Tensor, state: cute.Tensor, stream: cuda.CUstream):
    """Compose selected bounds for 1 <= n <= 1024; state 2 is provisional."""
    _compose_selected(live, bases, matrix, rhs, cap, cost, leaders, corner, state).launch(
        grid=[1, 1, 1], block=[cute.size(cap, mode=[0]), 1, 1], stream=stream)


@cute.kernel
def _check_all_rows(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                    corner: cute.Tensor, state: cute.Tensor, tolerance: cutlass.Float64):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in cutlass.range(tid, live[0], 128 * 128):
        excess = -rhs[i]
        for k in cutlass.range(14):
            a = matrix[k, i]
            if a != 0.0:
                term = cute.math.mul(a, cutlass.Float64(corner[_col(bases, i, k)]), rounding=cute.math.RoundingMode.UP)
                excess = cute.math.add(excess, term, rounding=cute.math.RoundingMode.UP)
        if not (excess <= tolerance):
            cute.arch.atomic_min(state.iterator, cutlass.Int32(0))


@variants(())
@cute.jit
def check_all_rows(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                   corner: cute.Tensor, state: cute.Tensor, tolerance: cutlass.Float64, stream: cuda.CUstream):
    """Invalidate provisional state 2 when any original packed row fails."""
    _check_all_rows(live, bases, matrix, rhs, corner, state, tolerance).launch(
        grid=[128, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _mark_violated(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                   working: cute.Tensor, violated: cute.Tensor):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in cutlass.range(tid, live[0], 128 * 128):
        lower = -rhs[i]
        for h in cutlass.range(14):
            a = matrix[h, i]
            if a != 0.0:
                value = cute.math.mul(a, cutlass.Float64(working[_col(bases, i, h)]),
                                      rounding=cute.math.RoundingMode.DOWN)
                lower = cute.math.add(lower, value, rounding=cute.math.RoundingMode.DOWN)
        # Native positive_edges skips the row when lower <= 0. NaN therefore
        # takes the edge path too; its positive bits are checked separately.
        violated[i] = cutlass.Int32(not (lower <= 0.0))


@variants(())
@cute.jit
def mark_violated(live: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                  working: cute.Tensor, violated: cute.Tensor, stream: cuda.CUstream):
    """Emit Int32 row flags for batch_admission.measure_components.

    ``working`` is the propagated bound, and ``violated`` has at least live[0]
    entries. The arithmetic and NaN comparison match native positive_edges.
    """
    _mark_violated(live, bases, matrix, rhs, working, violated).launch(
        grid=[128, 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _entry_route(live: cute.Tensor, input_status: cute.Tensor, active_count: cute.Tensor,
                 candidate: cute.Tensor, output: cute.Tensor, joint: cute.Tensor, precise: cute.Tensor,
                 result: cute.Tensor, state: cute.Tensor, capacity: cutlass.Int32,
                 owner_bases: cutlass.Int32, stride: cutlass.Int32, has_native: cutlass.Int32,
                 has_precise: cutlass.Int32, handle: cutlass.Uint64):
    tid = cute.arch.thread_idx()[0]
    n, rows = cute.size(output, mode=[0]), live[0]
    packed = input_status[2] == 0 and owner_bases != 0 and active_count[0] == 0 and stride == 14 and rows >= 0 and rows <= capacity
    eligible = packed and n <= 4096 and rows > 0 and rows <= 1024
    certified = cutlass.Boolean(False)
    passes = cutlass.Int32(0)
    if eligible:
        certified = result[0] != 0
        passes = result[1]
    native = has_native != 0 and rows < 4096 and not (rows > 0 and rows <= 1024 and n <= 4096)
    if certified:
        for j in cutlass.range(tid, n, 256):
            output[j] = candidate[j]
            if has_precise != 0:
                precise[9 + j] = cutlass.Float64(candidate[j])
        if tid < 9:
            joint[tid] = 1.0
            if has_precise != 0:
                precise[tid] = 1.0
    if tid == 0:
        route = cutlass.Int32(0)
        if certified:
            route = 2
        elif native:
            route = 4
        elif packed and rows >= 4096:
            route = 5
        state[0] = route
        state[1] = 0
        state[2] = 0
        state[3] = passes
        state[4] = 0
        set_conditional(handle, cutlass.Uint32(not certified and not native))


@variants(())
@cute.jit
def entry_route(live: cute.Tensor, input_status: cute.Tensor, active_count: cute.Tensor,
                candidate: cute.Tensor, output: cute.Tensor, joint: cute.Tensor, precise: cute.Tensor,
                result: cute.Tensor, state: cute.Tensor, capacity: cutlass.Int32,
                owner_bases: cutlass.Int32, stride: cutlass.Int32, has_native: cutlass.Int32,
                has_precise: cutlass.Int32, handle: cutlass.Uint64, stream: cuda.CUstream):
    """Translate upper_corner result into native admission state and graph gate.

    Run upper_corner into a private candidate only on eligible packed input;
    its result is ignored otherwise. precise may be a dummy tensor when
    has_precise=0. Output and joint are published only for certification.
    """
    _entry_route(live, input_status, active_count, candidate, output, joint, precise, result, state,
                 capacity, owner_bases, stride, has_native, has_precise, handle).launch(
                     grid=[1, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _publish_certified(corner: cute.Tensor, output: cute.Tensor, joint: cute.Tensor,
                       precise: cute.Tensor, state: cute.Tensor, has_precise: cutlass.Int32):
    tid = cute.arch.thread_idx()[0]
    if state[0] == 2:
        for j in cutlass.range(tid, cute.size(output, mode=[0]), 128):
            output[j] = corner[j]
            if has_precise != 0:
                precise[9 + j] = cutlass.Float64(corner[j])
        if tid < 9:
            joint[tid] = 1.0
            if has_precise != 0:
                precise[tid] = 1.0


@variants(())
@cute.jit
def publish_certified(corner: cute.Tensor, output: cute.Tensor, joint: cute.Tensor,
                      precise: cute.Tensor, state: cute.Tensor, has_precise: cutlass.Int32,
                      stream: cuda.CUstream):
    """Publish compose_selected only after check_all_rows and width routing."""
    _publish_certified(corner, output, joint, precise, state, has_precise).launch(
        grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.jit
def _scalar_publish(joint: cute.Tensor, cloth: cute.Tensor, j: cutlass.Int32, value: cutlass.Float32):
    rigid_columns = cute.size(joint, mode=[0])
    if j < rigid_columns:
        joint[j] = value
    else:
        cloth[j - rigid_columns] = value


@cute.kernel
def _scalar_corner_gate(total_rows: cute.Tensor, mixed_rows: cute.Tensor, row_count: cute.Tensor,
                        columns: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                        caps: cute.Tensor, costs: cute.Tensor, joint: cute.Tensor, cloth: cute.Tensor,
                        input_status: cute.Tensor, hits: cute.Tensor, stride: cutlass.Int32,
                        has_hits: cutlass.Int32, tolerance: cutlass.Float64, handle: cutlass.Uint64):
    tid = cute.arch.thread_idx()[0]
    rigid_columns = cute.size(joint, mode=[0])
    n, m = rigid_columns + cute.size(cloth, mode=[0]), total_rows[0]
    smem = SmemAllocator()
    result = smem.allocate_tensor(cutlass.Int32, cute.make_layout((3,)))
    leader = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)))
    parent = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)))
    upper = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    gain = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    bias = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)))
    flags = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)))
    # The native 256-thread CTA owns at most four rows per thread.
    predecessor = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    next_parent = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    next_upper = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float64)
    next_gain = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float64)
    next_bias = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float64)
    if tid == 0:
        result[0] = 0
        result[1] = 0
        result[2] = 0
        flags[0] = 0
        flags[1] = 0
        flags[2] = 0
        flags[3] = 0
    cute.arch.sync_threads()
    # Each comparison is independent and reads only scalar headers or tensor
    # descriptors. Avoid staging a long chain of short-circuit regions around
    # the whole CTA body; every thread obtains the same eligibility value.
    invalid = cutlass.Int32(input_status[2] != 0)
    invalid |= cutlass.Int32(mixed_rows[0] < 0)
    invalid |= cutlass.Int32(mixed_rows[0] > stride)
    invalid |= cutlass.Int32(m < mixed_rows[0])
    invalid |= cutlass.Int32(m <= 0)
    invalid |= cutlass.Int32(m > 1024)
    invalid |= cutlass.Int32(n < 1)
    invalid |= cutlass.Int32(n > 4096)
    invalid |= cutlass.Int32(m > cute.size(row_count, mode=[0]))
    invalid |= cutlass.Int32(m > cute.size(rhs, mode=[0]))
    invalid |= cutlass.Int32(m > cute.size(columns, mode=[1]))
    invalid |= cutlass.Int32(m > cute.size(matrix, mode=[1]))
    invalid |= cutlass.Int32(n > cute.size(caps, mode=[0]))
    invalid |= cutlass.Int32(n > cute.size(costs, mode=[0]))
    if invalid == 0:
        for j in cutlass.range(tid, n, 256):
            leader[j] = 2147483647
            if not (caps[j] >= 0.0 and cute.math.isfinite(caps[j]) and costs[j] >= 0.0 and cute.math.isfinite(costs[j])):
                cute.arch.atomic_or(flags.iterator, cutlass.Int32(1))
        cute.arch.sync_threads()
        for k in cutlass.range(4):
            i = tid + 256 * k
            predecessor[k] = -1
            if i < m:
                j, p, positive, negative = cutlass.Int32(-1), cutlass.Int32(-1), cutlass.Int32(0), cutlass.Int32(0)
                a, b = cutlass.Float64(0), cutlass.Float64(0)
                bound = rhs[i]
                excess = -bound
                bad = (not cute.math.isfinite(bound) or row_count[i] < 0
                       or row_count[i] > cute.size(columns, mode=[0])
                       or row_count[i] > cute.size(matrix, mode=[0]))
                for h in cutlass.range(min(max(row_count[i], 0), min(cute.size(columns, mode=[0]), cute.size(matrix, mode=[0])))):
                    v = matrix[h, i]
                    if v != 0.0:
                        c = columns[h, i]
                        bad = bad or c < 0 or c >= n or not cute.math.isfinite(v)
                        if c >= 0 and c < n:
                            term = cute.math.mul(v, cutlass.Float64(caps[c]), rounding=cute.math.RoundingMode.UP)
                            excess = cute.math.add(excess, term, rounding=cute.math.RoundingMode.UP)
                        if v > 0.0:
                            positive += 1
                            a, j = v, c
                        else:
                            negative += 1
                            b, p = -v, c
                if not (excess <= tolerance):
                    cute.arch.atomic_or(flags.iterator + 1, cutlass.Int32(1))
                upper[i] = 0.0
                gain[i] = 0.0
                bias[i] = 0.0
                parent[i] = -1
                predecessor[k] = -1
                if positive == 1 and negative <= 1 and j >= 0 and j < n and p < n and p != j:
                    cute.arch.atomic_min(leader.iterator + j, i)
                    d = cute.math.div(bound, a, rounding=cute.math.RoundingMode.UP)
                    g = cute.math.div(b, a, rounding=cute.math.RoundingMode.UP)
                    parent_cap = cutlass.Float64(0)
                    if p >= 0:
                        parent_cap = cutlass.Float64(caps[p])
                    hi = min(cutlass.Float64(caps[j]), cute.math.fma(g, parent_cap, d, rounding=cute.math.RoundingMode.UP))
                    bias[i] = d
                    gain[i] = g
                    upper[i] = hi
                    predecessor[k] = p
                    bad = bad or not cute.math.isfinite(g) or not cute.math.isfinite(d)
                    if hi < caps[j]:
                        cute.arch.atomic_or(flags.iterator + 2, cutlass.Int32(1))
                if bad:
                    cute.arch.atomic_or(flags.iterator, cutlass.Int32(1))
        cute.arch.sync_threads()
        if flags[0] == 0 and flags[1] == 0:
            for j in cutlass.range(tid, n, 256):
                _scalar_publish(joint, cloth, j, cutlass.Float32(caps[j]))
            if tid == 0:
                result[0] = 1
        elif flags[0] == 0 and flags[2] != 0:
            if tid == 0:
                result[2] = 1
            for k in cutlass.range(4):
                i = tid + 256 * k
                p = predecessor[k]
                if i < m and p >= 0 and leader[p] != 2147483647:
                    parent[i] = leader[p]
            cute.arch.sync_threads()
            span = cutlass.Int32(1)
            active = cutlass.Boolean(True)
            while span < m and active:
                if tid == 0:
                    flags[3] = 0
                cute.arch.sync_threads()
                for k in cutlass.range(4):
                    i = tid + 256 * k
                    next_parent[k] = -2
                    if i < m:
                        p = parent[i]
                        if p >= 0:
                            cute.arch.atomic_or(flags.iterator + 3, cutlass.Int32(1))
                            hi = min(upper[i], cute.math.fma(gain[i], upper[p], bias[i], rounding=cute.math.RoundingMode.UP))
                            d = cute.math.fma(gain[i], bias[p], bias[i], rounding=cute.math.RoundingMode.UP)
                            g = cute.math.mul(gain[i], gain[p], rounding=cute.math.RoundingMode.UP)
                            next_upper[k] = hi
                            next_gain[k] = g
                            next_bias[k] = d
                            next_parent[k] = parent[p]
                            if not cute.math.isfinite(hi) or not cute.math.isfinite(g) or not cute.math.isfinite(d) or hi < 0.0:
                                cute.arch.atomic_or(flags.iterator, cutlass.Int32(1))
                cute.arch.sync_threads()
                active = flags[3] != 0
                if active:
                    for k in cutlass.range(4):
                        if next_parent[k] != -2:
                            i = tid + 256 * k
                            upper[i] = next_upper[k]
                            gain[i] = next_gain[k]
                            bias[i] = next_bias[k]
                            parent[i] = next_parent[k]
                    cute.arch.sync_threads()
                    if tid == 0:
                        result[1] += 1
                    span *= 2
            for i in cutlass.range(tid, m, 256):
                excess = -rhs[i]
                bad = cutlass.Boolean(False)
                for h in cutlass.range(min(max(row_count[i], 0), min(cute.size(columns, mode=[0]), cute.size(matrix, mode=[0])))):
                    v = matrix[h, i]
                    if v != 0.0:
                        j = columns[h, i]
                        l = leader[j]
                        x = caps[j]
                        if l != 2147483647:
                            x = cutlass.Float64(_up32(upper[l]))
                        bad = bad or not (x >= 0.0 and x <= caps[j])
                        term = cute.math.mul(v, cutlass.Float64(x), rounding=cute.math.RoundingMode.UP)
                        excess = cute.math.add(excess, term, rounding=cute.math.RoundingMode.UP)
                if bad or not (excess <= tolerance):
                    cute.arch.atomic_or(flags.iterator, cutlass.Int32(1))
            cute.arch.sync_threads()
            if flags[0] == 0:
                for j in cutlass.range(tid, n, 256):
                    l = leader[j]
                    value = cutlass.Float32(caps[j])
                    if l != 2147483647:
                        value = _up32(upper[l])
                    _scalar_publish(joint, cloth, j, value)
                if tid == 0:
                    result[0] = 1
    cute.arch.sync_threads()
    if tid == 0:
        accepted = result[0] != 0
        if has_hits != 0:
            index = cutlass.Int32(0)
            if accepted:
                index = 2 if result[2] != 0 else 1
            cute.arch.atomic_add(hits.iterator + index * cute.get(hits.stride, mode=[0]), cutlass.Int32(1))
        set_conditional(handle, cutlass.Uint32(not accepted))


@variants(())
@cute.jit
def scalar_corner_gate(total_rows: cute.Tensor, mixed_rows: cute.Tensor, row_count: cute.Tensor,
                       columns: cute.Tensor, matrix: cute.Tensor, rhs: cute.Tensor,
                       caps: cute.Tensor, costs: cute.Tensor, joint: cute.Tensor, cloth: cute.Tensor,
                       input_status: cute.Tensor, hits: cute.Tensor, stride: cutlass.Int32,
                       has_hits: cutlass.Int32, tolerance: cutlass.Float64,
                       handle: cutlass.Uint64, stream: cuda.CUstream):
    """Certify scalar rows and gate the native solve on failure.

    Row arrays are [slot,row] with ordered nonzero FP64 values and Int32 column
    IDs. total_rows is mixed+4*active; include every VT/EE row (VT slot 3 is
    empty) and every mixed/joint row. caps and costs are FP64 arrays ordered
    [rigid columns, cloth columns], as emitted by assembly.scalar_sparse. Caps
    must be exact FP64 promotions of FP32 values, since accepted values are
    published as FP32. stride is mixed-row capacity. For an
    omitted hits buffer pass a dummy tensor and has_hits=0. Failed certification
    leaves joint/cloth unchanged; hits indices 0,1,2 count failure, original
    corner and eliminated corner respectively. The graph handle must be valid.
    """
    _scalar_corner_gate(total_rows, mixed_rows, row_count, columns, matrix, rhs, caps, costs,
                        joint, cloth, input_status, hits, stride, has_hits, tolerance, handle).launch(
                            grid=[1, 1, 1], block=[256, 1, 1], stream=stream)
