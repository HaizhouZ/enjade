"""Resident MAC pressure PCG on the compact list of active cells."""

from typing import Optional

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.common.grid_sync import _grid_sync
from enjade.solver.pcg_vectors import reduce as _sum


@cute.jit
def _trial(faces, cells, active, warm, count, nx, ny, tid, stride):
    # Measure the residual at last frame's pressure, with zero pressure
    # wherever the current grid has no invertible row.
    total = cutlass.Float32(0)
    for k in range(tid, count, stride):
        j = active[k]
        c = 6 * j
        p = warm[j] if cells[c + 5] != 0.0 else 0.0
        r = cells[c + 2]
        for a in cutlass.range_constexpr(3):
            d = (1, nx, nx * ny)[a]
            f = 27 * j + 9 * a + 4
            lo = warm[j - d] if cells[c - 6 * d + 5] != 0.0 else 0.0
            hi = warm[j + d] if cells[c + 6 * d + 5] != 0.0 else 0.0
            r -= faces[f] * (p - lo) + faces[f + 27 * d] * (p - hi)
        cells[c + 4] = r
        total += cells[c + 5] * r * r
    return total


@cute.jit
def _initialize(cells, active, warm, count, tid, stride, accept):
    for k in range(tid, count, stride):
        j = active[k]
        c = 6 * j
        inv = cells[c + 5]
        pressure = cutlass.Float32(0)
        if cutlass.const_expr(warm is not None):
            if accept:
                pressure = warm[j] if inv != 0.0 else 0.0
                cells[c + 2] = cells[c + 4] if inv != 0.0 else 0.0
        cells[c + 1] = pressure
        cells[c + 3] = inv * cells[c + 2]


@cute.jit
def _start_pcg(stats, accept, poly: cutlass.Constexpr):
    if accept:
        stats[4] = stats[6]
    stats[6] = 0.0
    if cutlass.const_expr(poly):
        stats[4] = 0.0


@cute.jit
def _polynomial(faces, cells, active, count, nx, ny, tid, stride, first: cutlass.Constexpr):
    # Symmetric first-order Neumann expansion. Damping keeps it SPD.
    total = cutlass.Float32(0)
    for k in range(tid, count, stride):
        j = active[k]
        c = 6 * j
        r = cutlass.Float32(0)
        for a in cutlass.range_constexpr(3):
            d = (1, nx, nx * ny)[a]
            lo, hi = c - 6 * d, c + 6 * d
            f = 27 * j + 9 * a + 4
            r += (faces[f] * cells[lo + 5] * cells[lo + 2]
                  + faces[f + 27 * d] * cells[hi + 5] * cells[hi + 2])
        z = cells[c + 5] * (cells[c + 2] + 0.9 * r)
        cells[c + 4] = z
        if cutlass.const_expr(first):
            cells[c + 3] = z
        total += cells[c + 2] * z
    return total


@cute.kernel
def _pressure(poly: cutlass.Constexpr, warm_start: cutlass.Constexpr,
              faces: cute.Tensor, cells: cute.Tensor, warm: Optional[cute.Tensor],
              active: cute.Tensor, counts: cute.Tensor, stats: cute.Tensor,
              nx: cutlass.Int32, ny: cutlass.Int32, iterations: cutlass.Int32,
              tolerance: cutlass.Float32, workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    stride = workers * 128
    count = counts[0]
    if cutlass.const_expr(warm_start or poly):
        accept = cutlass.Boolean(False)
        if cutlass.const_expr(warm_start):
            _sum(_trial(faces, cells, active, warm, count, nx, ny, tid, stride), stats, 6)
            _grid_sync()
            accept = stats[6] < stats[4]
        _initialize(cells, active, warm, count, tid, stride, accept)
        # All workers must have sampled the same acceptance test before
        # the first thread can reset the pressure reduction slots.
        _grid_sync()
        if tid == 0:
            _start_pcg(stats, accept, poly)
        _grid_sync()
    if cutlass.const_expr(poly):
        _sum(_polynomial(faces, cells, active, count, nx, ny, tid, stride, True), stats, 4)
        _grid_sync()
    step = cutlass.Int32(0)
    while step < iterations and stats[4] > tolerance * tolerance * stats[7]:
        energy = cutlass.Float32(0)
        for k in range(tid, count, stride):
            j = active[k]
            c = 6 * j
            p = cells[c + 3]
            y = cutlass.Float32(0)
            for a in cutlass.range_constexpr(3):
                d = (1, nx, nx * ny)[a]
                f = 27 * j + 9 * a + 4
                y += (faces[f] * (p - cells[c - 6 * d + 3])
                      + faces[f + 27 * d] * (p - cells[c + 6 * d + 3]))
            if cells[c + 5] == 0.0:
                cells[c + 1] = 0.0
                y = 0.0
            cells[c + 4] = y
            energy += p * y
        _sum(energy, stats, 5)
        _grid_sync()
        alpha = stats[4] / stats[5] if stats[5] > 1e-25 else 0.0
        total = cutlass.Float32(0)
        for k in range(tid, count, stride):
            c = 6 * active[k]
            cells[c + 1] += alpha * cells[c + 3]
            r = cells[c + 2] - alpha * cells[c + 4]
            cells[c + 2] = r
            if cutlass.const_expr(not poly):
                total += r * r * cells[c + 5]
        if cutlass.const_expr(poly):
            _grid_sync()
            total = _polynomial(faces, cells, active, count, nx, ny, tid, stride, False)
        _sum(total, stats, 6)
        _grid_sync()
        if step + 1 < iterations:
            beta = stats[6] / stats[4] if stats[4] > 1e-25 else 0.0
            for k in range(tid, count, stride):
                c = 6 * active[k]
                z = cells[c + 4] if cutlass.const_expr(poly) else cells[c + 2] * cells[c + 5]
                cells[c + 3] = z + beta * cells[c + 3]
        _grid_sync()
        if tid == 0:
            if step == 0:
                stats[7] = stats[4]
            stats[4] = stats[6]
            stats[8] = stats[6]
            stats[6] = 0.0
            stats[5] = 0.0
        _grid_sync()
        step += 1


@variants((False, False), (False, True), (True, False), (True, True))
@kernel_launcher(_pressure)
@cute.jit
def pressure(*args):
    a = pressure.arguments(*args)
    _pressure(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(128, 1, 1),
                                cooperative=True, stream=a.stream)


def aot_exports():
    return kernel_exports("solver_pressure", pressure)


def aot_arguments(function, choices):
    return tensor_arguments(
        function, choices, lambda name: (1, "i" if name in {"active", "counts"} else "f"),
        enabled=lambda name: choices[1],
    )
