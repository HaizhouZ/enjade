"""Device-side page allocation, queue audits and outer iteration termination."""
import cutlass as c
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.backend import set_conditional
from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants, worker_kernel
from enjade.contact.dat_search import _primary_vertex


@cute.kernel
def _clear(control: cute.Tensor, dirty: cute.Tensor, free: cute.Tensor, pages: cute.Tensor,
           state: cute.Tensor, mask: cute.Tensor, status: cute.Tensor, workers: c.Int32):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    stride = workers * 128
    if control[0] != 0:
        if control[5] == 0:
            if i == 0:
                cute.arch.atomic_or(status.iterator + 2, c.Int32(5))
        else:
            n = cute.size(free)
            for j in range(i, cute.size(dirty), stride):
                dirty[j] = 0
            for j in range(i, n, stride):
                free[j] = n - 1 - j
                pages[3 * j] = -1
                pages[3 * j + 1] = -1
                pages[3 * j + 2] = 0
            for j in range(i, cute.size(mask) // 4, stride):
                for k in c.range_constexpr(4):
                    mask[4 * j + k] = 0
            if i == 0:
                state[0] = n
                state[1] = 0
                state[2] = 0


@cute.kernel
def _allocate(control: cute.Tensor, pages: cute.Tensor, state: cute.Tensor, heads: cute.Tensor,
              lengths: cute.Tensor, changed: cute.Tensor, mask: cute.Tensor, counts: cute.Tensor,
              status: cute.Tensor, integers: cute.Tensor, nt: c.Int32, nv: c.Int32, cap: c.Int32,
              workers: c.Int32):
    lane = cute.arch.thread_idx()[0] % 32
    npages = cute.size(pages) // 3
    groups = cute.size(counts)
    if control[0] != 0 and control[5] != 0:
        for tile in range(cute.arch.block_idx()[0], (groups + 127) // 128, workers):
            i = tile * 128 + cute.arch.thread_idx()[0]
            if i == 0:
                state[2] = min(control[1], cap)
            n = counts[i] if i < groups else 0
            k = (n + 15) // 16
            scan = k
            for level in c.range_constexpr(5):
                v = cute.arch.shuffle_sync_up(scan, 1 << level, mask_and_clamp=0)
                if lane >= (1 << level):
                    scan += v
            total = cute.arch.shuffle_sync(scan, 31)
            start = c.Int32(0)
            if lane == 0 and total != 0:
                start = npages - cute.arch.atomic_add(state.iterator, -total)
                cute.arch.atomic_max(state.iterator + 1, start + total)
            first = cute.arch.shuffle_sync(start, 0) + scan - k
            if i < groups:
                changed[i] = 1
                lengths[i] = n
                heads[i] = first if n > 0 else -1
                if n > 0:
                    if first + k > npages:
                        cute.arch.atomic_or(status.iterator + 2, c.Int32(5))
                    else:
                        for j in range(k):
                            at = 3 * (first + j)
                            pages[at] = first + j + 1 if j + 1 < k else -1
                            pages[at + 1] = i
                            pages[at + 2] = min(16, n - 16 * j)
                        for j in c.range_constexpr(3):
                            if j < 2 or i < nt:
                                bucket = _primary_vertex(integers, i, nt, j) * 1024 // nv
                                pos = 32 * i + bucket // 32
                                mask[pos] = mask[pos] | (c.Int32(1) << (bucket % 32))


@cute.kernel
def _visit(queue: cute.Tensor, sizes: cute.Tensor, cap: c.Int32, table: cute.Tensor,
           counts: cute.Tensor, phase: c.Int32, workers: c.Int32):
    bx, kind, _ = cute.arch.block_idx()
    tid = 128 * bx + cute.arch.thread_idx()[0]
    n = sizes[kind]
    slots = cute.size(table) // 2
    if tid == 0:
        cute.arch.atomic_add(counts.iterator + 3 * kind + phase, n)
        if n < 0 or n > cap or sizes[0] + sizes[1] > cap:
            cute.arch.atomic_add(counts.iterator + 3 * kind + 2, c.Int32(1))
    for i in range(tid, min(n, cap), workers * 128):
        idx = i if kind == 0 else cap - 1 - i
        x = queue[2 * idx]
        y = queue[2 * idx + 1]
        key = (c.Int64(x + 1) << 32) | c.Int64(c.Uint32(y))
        h = c.Uint32(x) * c.Uint32(2246822519) + c.Uint32(y) * c.Uint32(2654435761)
        p = c.Int32(h) & (slots - 1)
        attempt = c.Int32(0)
        done = c.Boolean(False)
        while not done:
            ptr = table.iterator + kind * slots + p
            expected = c.Int64(0) if phase == 0 else key
            value = key if phase == 0 else c.Int64(-1)
            prior = cute.arch.atomic_cas(ptr, cmp=expected, val=value)
            done = prior == expected
            if not done and (prior == 0 or prior == key or attempt == slots - 1):
                cute.arch.atomic_add(counts.iterator + 3 * kind + 2, c.Int32(1))
                done = c.Boolean(True)
            attempt += 1
            p = (p + 1) & (slots - 1)


@cute.jit
def _max_abs(values, n, start, stride):
    peak = c.Float32(0)
    for i in range(start, n, stride):
        x = abs(values[i])
        peak = max(peak, x) if cute.math.isfinite(x) else c.Float32(float("inf"))
    return peak


@cute.jit
def _block_max(value):
    tid = cute.arch.thread_idx()[0]
    scratch = SmemAllocator().allocate_tensor(c.Float32, cute.make_layout((8,)))
    for j in c.range_constexpr(5):
        value = max(value, cute.arch.shuffle_sync_down(value, 16 >> j))
    if tid % 32 == 0:
        scratch[tid // 32] = value
    cute.arch.sync_threads()
    if tid < 32:
        value = scratch[tid] if tid < 8 else 0.0
        for j in c.range_constexpr(5):
            value = max(value, cute.arch.shuffle_sync_down(value, 16 >> j))
    return value


@cute.kernel
def _maxima(values: cute.Tensor, n: c.Int32, maxima: cute.Tensor, workers: c.Int32):
    bx = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    x = _block_max(_max_abs(values, n, 256 * bx + tid, 256 * workers))
    if tid == 0:
        maxima[bx] = x


@cute.kernel
def _decide(values: cute.Tensor, n: c.Int32, body: cute.Tensor, nb: c.Int32,
            radius: c.Float32, counter: cute.Tensor, stats: cute.Tensor, budget: c.Int32,
            eps: c.Float32, repeat: c.Int64, middle: c.Int64):
    tid = cute.arch.thread_idx()[0]
    peak = _max_abs(values, n, tid, 256)
    for i in range(tid, 12 * nb, 256):
        x = abs(body[i]) * (1.0 if i % 12 < 3 else radius)
        peak = max(peak, 2.0 * x) if cute.math.isfinite(x) else c.Float32(float("inf"))
    peak = _block_max(peak)
    if tid == 0:
        k = budget - counter[0] + 1
        go = k < budget and not (peak < eps)
        if not go:
            stats[0] += 1
            stats[1] += k
            stats[2] += c.Int32(k < budget)
        counter[0] -= 1
        set_conditional(c.Uint64(repeat), c.Uint32(go))
        set_conditional(c.Uint64(middle), c.Uint32(go))


clear = worker_kernel(_clear, 128)
allocate = worker_kernel(_allocate, 128)


@variants(())
@kernel_launcher(_visit)
@cute.jit
def visit(*args):
    _visit(*args[:-1]).launch(grid=(args[-2], 2, 1), block=(128, 1, 1), stream=args[-1])


@variants(())
@kernel_launcher(_maxima)
@cute.jit
def maxima(*args):
    _maxima(*args[:-1]).launch(grid=(args[-2], 1, 1), block=(256, 1, 1), smem=32, stream=args[-1])


@variants(())
@kernel_launcher(_decide)
@cute.jit
def decide(*args):
    _decide(*args[:-1]).launch(grid=(1, 1, 1), block=(256, 1, 1), smem=32, stream=args[-1])


def aot_exports():
    return kernel_exports("schedule", clear, allocate, visit, maxima, decide)


def aot_arguments(function, choices):
    fields = {"table": "i64", "values": "f", "maxima": "f", "body": "f"}
    return tensor_arguments(function, choices, lambda name: (1, fields.get(name, "i")))
