"""Bilinear shell interface with deterministic fixed-order force gathering."""

import cutlass
from cutlass import Float64 as F, cute

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants, worker_kernel
from enjade.common.math import cross, dot
from enjade.common.views import local_arrays


@cute.jit
def _vec():
    x = cute.make_rmem_tensor(cute.make_layout((3,)), F)
    x.fill(0)
    return x


@cute.jit
def _weight(shape, p, j: cutlass.Constexpr, k: cutlass.Constexpr, mapped):
    weight = F(int(j % 3 == k))
    if mapped:
        weight = shape[18 * p + 9 * (j // 3) + 3 * k + j % 3]
    return weight


@cute.jit
def _triangle(p, x, geometry, peak, values, shape, error, mapped, stiffness, start, end, history):
    e0, e1, normal = _vec(), _vec(), _vec()
    for j in cutlass.range_constexpr(3):
        origin = x[0, j] + x[3, j]
        e0[j] = ((x[1, j] + x[4, j]) - origin) * 0.5
        e1[j] = ((x[2, j] + x[5, j]) - origin) * 0.5
    cross(e0, e1, normal)
    length = cute.math.sqrt(dot(normal, normal))
    if length > 1e-14 and cute.math.isfinite(length):
        for j in cutlass.range_constexpr(3):
            normal[j] *= F(1) / length
        g = 10 * p
        t = cute.make_rmem_tensor(cute.make_layout((3, 3)), F)
        grad, u, v = _vec(), _vec(), _vec()
        for k in cutlass.range_constexpr(3):
            h, l, r = geometry[g + 1 + k], geometry[g + 4 + 2 * k], geometry[g + 5 + 2 * k]
            d, effective = _vec(), _vec()
            for j in cutlass.range_constexpr(3):
                d[j] = x[k + 3, j] - x[k, j] - (e0[j] * l + e1[j] * r) - normal[j] * h
            compression = min(dot(normal, d), F(0))
            for j in cutlass.range_constexpr(3):
                effective[j] = d[j] - normal[j] * compression
            opening = cute.math.sqrt(dot(effective, effective))
            if not cute.math.isfinite(opening):
                cute.arch.atomic_or(error.iterator, cutlass.Int32(1))
            s = max(peak[3 * p + k], opening)
            peak[3 * p + k] = s
            if not history:
                damage = F(0)
                if s >= end:
                    damage = F(1)
                elif s > start:
                    damage = min(F(1), end / (end - start) * (1.0 - start / s))
                for j in cutlass.range_constexpr(3):
                    f = d[j] * ((stiffness * geometry[g] / 3.0) * (1.0 - damage))
                    t[k, j] = f
                    grad[j] -= f * h
                    u[j] -= f * l
                    v[j] -= f * r
        if not history:
            z, du, dv = _vec(), _vec(), _vec()
            projection = dot(normal, grad)
            for j in cutlass.range_constexpr(3):
                z[j] = (grad[j] - normal[j] * projection) * (F(1) / length)
            cross(e1, z, du)
            cross(z, e0, dv)
            bend = cute.make_rmem_tensor(cute.make_layout((3, 3)), F)
            for j in cutlass.range_constexpr(3):
                u[j] += du[j]
                v[j] += dv[j]
                bend[0, j] = (u[j] + v[j]) * 0.5
                bend[1, j] = u[j] * -0.5
                bend[2, j] = v[j] * -0.5
            for j in cutlass.range_constexpr(6):
                f = _vec()
                for k in cutlass.range_constexpr(3):
                    w = _weight(shape, p, j, k, mapped)
                    for axis in cutlass.range_constexpr(3):
                        t0 = t[k, axis] if cutlass.const_expr(j < 3) else -t[k, axis]
                        f[axis] += (bend[k, axis] + t0) * w
                for axis in cutlass.range_constexpr(3):
                    values[18 * p + 3 * j + axis] = f[axis]
    else:
        cute.arch.atomic_or(error.iterator, cutlass.Int32(1))
        if not history:
            for j in cutlass.range_constexpr(18):
                values[18 * p + j] = F(0)


@cute.kernel
def _evaluate(double: cutlass.Constexpr, q: cute.Tensor, pairs: cute.Tensor,
              shape: cute.Tensor, geometry: cute.Tensor, peak: cute.Tensor,
              values: cute.Tensor, error: cute.Tensor, count: cutlass.Int32,
              mapped: cutlass.Boolean, history: cutlass.Boolean, stiffness: F, start: F, end: F,
              workers: cutlass.Int32):
    tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for p in range(tid, count, 128 * workers):
        if peak[3 * p] >= end and peak[3 * p + 1] >= end and peak[3 * p + 2] >= end:
            if not history:
                for j in cutlass.range_constexpr(18):
                    values[18 * p + j] = F(0)
        else:
            x = cute.make_rmem_tensor(cute.make_layout((6, 3)), F)
            x.fill(0)
            for j in cutlass.range_constexpr(6):
                index = 3 * pairs[6 * p + j]
                if mapped:
                    for k in cutlass.range_constexpr(3):
                        w = _weight(shape, p, j, k, mapped)
                        for axis in cutlass.range_constexpr(3):
                            x[3 * (j // 3) + k, axis] += F(q[index + axis]) * w
                else:
                    for axis in cutlass.range_constexpr(3):
                        x[j, axis] = F(q[index + axis])
            _triangle(p, x, geometry, peak, values, shape, error, mapped, stiffness, start, end, history)


@cute.kernel
def _split(cells: cute.Tensor, faces: cute.Tensor, pairs: cute.Tensor, rows: cute.Tensor,
           order: cute.Tensor, scratch: cute.Tensor, events: cute.Tensor, count: cute.Tensor,
           workers: cutlass.Int32):
    """Partition only split vertices, keeping quadrature IDs and load order."""
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for slot in range(events[0]-count[0]+tid, events[0], 128*workers):
        v, child = events[slot+2], events[1]+slot
        lo, hi = rows[2*v], rows[2*v+1]
        left, right = lo, hi
        for j in range(lo, hi):
            c = order[j]
            u = cells[3*faces[c//3]+c%3]
            pairs[c] = u
            if u == child:
                right -= 1
                scratch[right] = c
            else:
                scratch[left] = c
                left += 1
        for j in range(lo, hi):
            order[j] = scratch[j if j < left else hi-1-(j-left)]
        rows[2*v+1], rows[2*child], rows[2*child+1] = left, left, hi


@cute.kernel
def _gather(double: cutlass.Constexpr, load: cute.Tensor, rows: cute.Tensor, order: cute.Tensor,
            values: cute.Tensor, extra: cute.Tensor, error: cute.Tensor, has_extra: cutlass.Boolean,
            n: cutlass.Int32, workers: cutlass.Int32):
    tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 128 * workers):
        f = _vec()
        for j in range(rows[2*i], rows[2*i+1]):
            for k in cutlass.range_constexpr(3):
                f[k] += values[3 * order[j] + k]
        for k in cutlass.range_constexpr(3):
            f[k] += F(load[3 * i + k])
            if has_extra:
                f[k] += extra[3 * i + k]
            result = load.element_type(f[k])
            if not cute.math.isfinite(result):
                cute.arch.atomic_or(error.iterator, cutlass.Int32(2))
            load[3 * i + k] = result


@cute.kernel
def _latch(error: cute.Tensor, status: cute.Tensor):
    if error[0] != 0:
        cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(512))


@cute.kernel
def _patches(cells: cute.Tensor, rest: cute.Tensor, faces: cute.Tensor, shape: cute.Tensor,
             reference: cute.Tensor, pairs: cute.Tensor, geometry: cute.Tensor, error: cute.Tensor,
             workers: cutlass.Int32):
    """Check correspondence and compute rest gaps and tangential connectors."""
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for p in range(tid, cute.size(faces)//2, workers*128):
        x, = local_arrays(1, (6,3), F)
        x.fill(0)
        for j in cutlass.range_constexpr(6):
            face = faces[2*p+j//3]
            v = cutlass.Int32(0)
            if face < 0 or face >= cute.size(cells)//3:
                cute.arch.atomic_or(error.iterator,cutlass.Int32(1))
            else:
                v = cells[3*face+j%3]
            pairs[6*p+j] = v
            for k in cutlass.range_constexpr(3):
                weight = _weight(shape,p,j,k,cute.size(shape) > 0)
                for r in cutlass.range_constexpr(3):
                    x[3*(j//3)+k,r] += weight*rest[3*v+r]
        a,b,n = _vec(),_vec(),_vec()
        for i in cutlass.range_constexpr(3):
            origin = x[0,i]+x[3,i]
            a[i] = (x[1,i]+x[4,i]-origin)*0.5
            b[i] = (x[2,i]+x[5,i]-origin)*0.5
        cross(a,b,n)
        det = dot(n,n)
        length = cute.math.sqrt(det)
        if length <= 1e-14 or not cute.math.isfinite(length):
            cute.arch.atomic_or(error.iterator,cutlass.Int32(2))
        else:
            base = 10*p
            geometry[base] = 0.5*length
            for j in cutlass.range_constexpr(3):
                d = _vec()
                for r in cutlass.range_constexpr(3):
                    d[r] = x[3+j,r]-x[j,r]
                    for side in cutlass.range_constexpr(2):
                        k = 3*side+j
                        if abs(x[k,r]-reference[18*p+3*k+r]) > 1e-10:
                            cute.arch.atomic_or(error.iterator,cutlass.Int32(4))
                l,rhs = dot(a,d),dot(b,d)
                geometry[base+1+j] = dot(d,n)/length
                geometry[base+4+2*j] = (l*dot(b,b)-rhs*dot(a,b))/det
                geometry[base+5+2*j] = (rhs*dot(a,a)-l*dot(a,b))/det


patches = worker_kernel(_patches,128)


evaluate = worker_kernel(_evaluate, 128, (False,), (True,))


split = worker_kernel(_split, 128)
gather = worker_kernel(_gather, 128, (False,), (True,))


@variants(())
@kernel_launcher(_latch)
@cute.jit
def latch(*args):
    _latch(*args[:-1]).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=args[-1])


def aot_exports():
    return kernel_exports("solver_cohesive", evaluate, split, gather, latch, patches)


def aot_arguments(function, choices):
    def layout(name):
        if function is split or name in {"pairs", "rows", "order", "error", "status", "cells", "faces"}:
            return 1, "i"
        return 1, "f" if name in {"q", "load"} and not choices[0] else "d"

    return tensor_arguments(function, choices, layout)
