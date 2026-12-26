"""Solid feedback and interface convergence for the ST-FLIP graph."""

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.backend import set_conditional
from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.common.math import dot
from enjade.solver._stflip_math import add, cross, norm, read, unit, vec, write


@cute.kernel
def _feedback(impulse: cute.Tensor, velocity: cute.Tensor, inv: cute.Tensor, nv: cutlass.Int32,
              workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(tid, nv, workers * 128):
        if inv[i] > 0:
            write(velocity, i, read(velocity, i) + read(impulse, i) * inv[i])


@cute.kernel
def _relax(impulse: cute.Tensor, guess: cute.Tensor, residual: cute.Tensor, relaxation: cutlass.Float32,
           nv: cutlass.Int32, workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(tid, nv, workers * 128):
        j = read(guess, i)
        r = read(impulse, i) - j
        write(residual, i, r)
        write(guess, i, j + r * relaxation)


@cute.kernel
def _affine(impulse: cute.Tensor, velocity: cute.Tensor, owner: cute.Tensor, weights: cute.Tensor,
            nv: cutlass.Int32, workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(tid, nv, workers * 128):
        if owner[i] >= 0:
            for k in cutlass.range_constexpr(4):
                w = weights[4 * i + k]
                if w != 0:
                    add(velocity, 4 * owner[i] + k, read(impulse, i) * w)


@cute.kernel
def _material(impulse: cute.Tensor, now: cute.Tensor, ids: cute.Tensor, x: cute.Tensor,
              velocity: cute.Tensor, mass: cute.Tensor, start: cutlass.Int32, n: cutlass.Int32,
              width: cutlass.Int32, h: cutlass.Float32, workers: cutlass.Int32):
    # The compact weights reproduce translations. Their weighted centroid
    # defines the origin of the zero-sum couple transferring the moment.
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(tid, n, workers * 128):
        j = read(impulse, start + i)
        if dot(j, j) != 0:
            p = read(now, start + i)
            center = vec(0, 0, 0)
            total = cutlass.Float32(0)
            length = cutlass.Int32(0)
            running = cutlass.Boolean(True)
            while length < width and running:
                q = ids[width * i + length]
                if q < 0:
                    running = False
                else:
                    pos = read(x, q)
                    d = pos - p
                    w = mass[q] / (0.25 * h * h + dot(d, d))
                    center = center + pos * w
                    total += w
                    length += 1
            center = center * (1.0 / total)
            a, b, c = vec(0, 0, 0), vec(0, 0, 0), vec(0, 0, 0)
            for t in range(length):
                q = ids[width * i + t]
                pos = read(x, q)
                d, r = pos - p, pos - center
                w = mass[q] / ((0.25 * h * h + dot(d, d)) * total)
                rr = dot(r, r)
                a = a + (unit(0) * rr - r * r[0]) * w
                b = b + (unit(1) * rr - r * r[1]) * w
                c = c + (unit(2) * rr - r * r[2]) * w
            m, u = cross(p - center, j), vec(0, 0, 0)
            det = dot(a, cross(b, c))
            if det > 1e-7 * cute.math.pow(a[0] + b[1] + c[2], cutlass.Float32(3)):
                u = (cross(b, c) * m[0] + cross(c, a) * m[1] + cross(a, b) * m[2]) * (1.0 / det)
            for t in range(length):
                q = ids[width * i + t]
                pos = read(x, q)
                d = pos - p
                w = 1.0 / ((0.25 * h * h + dot(d, d)) * total)
                add(velocity, q, (j + cross(u, pos - center)) * w)


@cute.jit
def _block_sum(v, scratch):
    for k in cutlass.range_constexpr(5):
        v += cute.arch.shuffle_sync_down(v, 16 >> k)
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    cute.arch.sync_threads()
    if lane == 0:
        scratch[tid // 32] = v
    cute.arch.sync_threads()
    v = scratch[lane] if lane < 8 else cutlass.Float64(0)
    for k in cutlass.range_constexpr(3):
        v += cute.arch.shuffle_sync_down(v, 4 >> k)
    return cute.arch.shuffle_sync(v, 0)


@cute.kernel
def _control(residual: cute.Tensor, impulse: cute.Tensor, guess: cute.Tensor, prev: cute.Tensor,
             state: cute.Tensor, nv: cutlass.Int32, relaxation: cutlass.Float32,
             steps: cutlass.Int32, tolerance: cutlass.Float64, handle: cutlass.Int64):
    tid = cute.arch.thread_idx()[0]
    scratch = SmemAllocator().allocate_tensor(cutlass.Float64, cute.make_layout((8,)))
    r2, j2, dr2, proj = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
    step = cutlass.Int32(state[0]) + 1
    omega = cutlass.Float64(relaxation) if step == 1 else state[2]
    cute.arch.sync_threads()
    for i in range(tid, nv, 256):
        r, j = read(residual, i), read(impulse, i)
        r2 += cutlass.Float64(dot(r, r))
        j2 += cutlass.Float64(dot(j, j))
        if step > 1:
            last = read(prev, i)
            d = r - last
            dr2 += cutlass.Float64(dot(d, d))
            proj += cutlass.Float64(dot(last, d))
        write(prev, i, r)
    r2 = _block_sum(r2, scratch)
    j2 = _block_sum(j2, scratch)
    dr2 = _block_sum(dr2, scratch)
    proj = _block_sum(proj, scratch)
    relative = cute.math.sqrt(r2) / max(cute.math.sqrt(j2), cutlass.Float64(1e-12))
    again = step < steps and relative > tolerance
    if again and step > 1:
        if dr2 > cutlass.Float64(1e-30):
            omega = min(cutlass.Float64(1), max(cutlass.Float64(0.05), -omega * proj / dr2))
        for i in range(tid, nv, 256):
            correction = read(residual, i) * cutlass.Float32(omega - cutlass.Float64(relaxation))
            write(guess, i, read(guess, i) + correction)
    if tid == 0:
        state[0] = cutlass.Float64(step)
        state[1] = relative
        state[2] = omega
        if handle != 0:
            set_conditional(cutlass.Uint64(handle), cutlass.Uint32(again))


@cute.jit
def inertia_solve(matrix, rhs):
    # Jacobi sweeps diagonalize the loaded interface inertia. Invert
    # only its nondegenerate axes to obtain a Moore-Penrose solution.
    axes = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float64)
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            axes[i, j] = cutlass.Float64(i == j)
    for _ in range(8):
        for p in cutlass.range_constexpr(3):
            q, r = (p + 1) % 3, (p + 2) % 3
            if abs(matrix[p, q]) > cutlass.Float64(1e-15) * (matrix[p, p] + matrix[q, q]):
                tau = 0.5 * (matrix[q, q] - matrix[p, p]) / matrix[p, q]
                t = cute.math.copysign(cutlass.Float64(1), tau) / (abs(tau) + cute.math.sqrt(1.0 + tau * tau))
                c = cute.math.rsqrt(1.0 + t * t)
                s = t * c
                matrix[p, p] -= t * matrix[p, q]
                matrix[q, q] += t * matrix[p, q]
                matrix[p, q] = cutlass.Float64(0)
                matrix[q, p] = cutlass.Float64(0)
                a, b = matrix[p, r], matrix[q, r]
                matrix[p, r], matrix[r, p] = c * a - s * b, c * a - s * b
                matrix[q, r], matrix[r, q] = s * a + c * b, s * a + c * b
                for k in cutlass.range_constexpr(3):
                    u, v = axes[p, k], axes[q, k]
                    axes[p, k], axes[q, k] = u * c - v * s, u * s + v * c
    x = vec(0, 0, 0, cutlass.Float64)
    threshold = cutlass.Float64(1e-7) * max(matrix[0, 0], max(matrix[1, 1], matrix[2, 2]))
    for k in cutlass.range_constexpr(3):
        axis = vec(axes[k, 0], axes[k, 1], axes[k, 2], cutlass.Float64)
        projected = dot(axis, rhs)
        scale = projected / matrix[k, k] if matrix[k, k] > threshold else cutlass.Float64(0)
        x = x + axis * scale
    return x


@cute.jit
def _sum3(v, scratch):
    return vec(_block_sum(v[0], scratch), _block_sum(v[1], scratch),
               _block_sum(v[2], scratch), cutlass.Float64)


@cute.kernel
def _centroid(x: cute.Tensor, centroid: cute.Tensor, n: cutlass.Int32):
    tid = cute.arch.thread_idx()[0]
    scratch = SmemAllocator().allocate_tensor(cutlass.Float64, cute.make_layout((8,)))
    center = vec(0, 0, 0, cutlass.Float64)
    for i in range(tid, n, 256):
        center = center + read(x, i).to(cutlass.Float64)
    center = _sum3(center, scratch) * (cutlass.Float64(1) / cutlass.Float64(n))
    if tid == 0:
        write(centroid, 0, center)


@cute.kernel
def _balance(impulse: cute.Tensor, now: cute.Tensor, centroid: cute.Tensor, ledger: cute.Tensor,
             guess: cute.Tensor, residual: cute.Tensor, coupled: cutlass.Int32, relaxation: cutlass.Float32,
             n: cutlass.Int32, nv: cutlass.Int32, dp: cutlass.Float32, dt: cutlass.Float32,
             gx: cutlass.Float32, gy: cutlass.Float32, gz: cutlass.Float32):
    tid = cute.arch.thread_idx()[0]
    allocator = SmemAllocator()
    scratch = allocator.allocate_tensor(cutlass.Float64, cute.make_layout((8,)))
    correction = allocator.allocate_tensor(cutlass.Float64, cute.make_layout((6,)))
    total = cutlass.Float64(0)
    center = vec(0, 0, 0, cutlass.Float64)
    for i in range(tid, nv, 256):
        weight = cutlass.Float64(norm(read(impulse, i)))
        total += weight
        center = center + read(now, i).to(cutlass.Float64) * weight
    total = _block_sum(total, scratch)
    if total != 0:
        center = _sum3(center, scratch) * (1.0 / total)
        matrix = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float64)
        matrix.fill(0.0)
        for i in range(tid, nv, 256):
            weight = cutlass.Float64(norm(read(impulse, i))) / total
            r = read(now, i).to(cutlass.Float64) - center
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(a, 3):
                    diag = dot(r, r) if cutlass.const_expr(a == b) else cutlass.Float64(0)
                    matrix[a, b] += weight * (diag - r[a] * r[b])
        for a in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(a, 3):
                value = _block_sum(matrix[a, b], scratch)
                matrix[b, a], matrix[a, b] = value, value
        if tid == 0:
            mass = cutlass.Float64(1000) * dp * dp * dp * n
            initial = vec(gx, gy, gz, cutlass.Float64) * (mass * dt)
            torque = cross(read(centroid, 0), initial)
            for k in cutlass.range_constexpr(2, 8):
                diff = cutlass.Float64(ledger[k]) - ledger[56 + k] - ledger[64 + k]
                correction[k - 2] = (initial[k - 2] if cutlass.const_expr(k < 5) else torque[k - 5]) + diff
            angular = inertia_solve(matrix, read(correction, 1) - cross(center, read(correction, 0)))
            write(correction, 1, angular)
        cute.arch.sync_threads()
        linear, angular = read(correction, 0), read(correction, 1)
        j, t = vec(0, 0, 0, cutlass.Float64), vec(0, 0, 0, cutlass.Float64)
        for i in range(tid, nv, 256):
            x = read(now, i).to(cutlass.Float64)
            d = (linear + cross(angular, x - center)) * (cutlass.Float64(norm(read(impulse, i))) / total)
            fix = d.to(cutlass.Float32)
            write(impulse, i, read(impulse, i) + fix)
            if coupled != 0:
                write(residual, i, read(residual, i) + fix)
                write(guess, i, read(guess, i) + fix * relaxation)
            j = j + d
            t = t + cross(x, d)
        j, t = _sum3(j, scratch), _sum3(t, scratch)
        if tid == 0:
            for k in cutlass.range_constexpr(3):
                ledger[66 + k] = cutlass.Float32(cutlass.Float64(ledger[66 + k]) + j[k])
                ledger[69 + k] = cutlass.Float32(cutlass.Float64(ledger[69 + k]) + t[k])


def _launch(kernel, single=False):
    @variants(())
    @kernel_launcher(kernel)
    @cute.jit
    def launch(*args):
        blocks = 1 if cutlass.const_expr(single) else args[-2]
        threads = 256 if cutlass.const_expr(single) else 128
        kernel(*args[:-1]).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=args[-1])
    launch.__name__ = kernel.__name__.lstrip("_")
    return launch


feedback = _launch(_feedback)
relax = _launch(_relax)
affine = _launch(_affine)
material = _launch(_material)
control = _launch(_control, True)
centroid = _launch(_centroid, True)
balance = _launch(_balance, True)


def aot_exports():
    return kernel_exports("solver_stflip_coupling", feedback, relax, affine, material, control, centroid, balance)


def aot_arguments(function, choices):
    def layout(name):
        if name in {"owner", "ids"}:
            return 1, "i"
        if name in {"state", "centroid"}:
            return 1, "d"
        return 1, "f"
    return tensor_arguments(function, choices, layout)
