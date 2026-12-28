"""Cooperative PCG for the compact grid and six-DOF section operators."""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.solver import grid_product, pcg_vectors as vectors, rod_pcg as rod
from enjade.common.grid_sync import _grid_sync


@cute.jit
def _update(a, step, budget, width: cutlass.Constexpr, mpm: cutlass.Constexpr,
            chain: cutlass.Constexpr, start, count):
    if step == 0:
        vectors.update(a, 0, budget, True, width, mpm, chain, start, count)
    else:
        vectors.update(a, step - 1, budget, False, width, mpm, chain, start, count)


@cute.jit
def _precondition(a, step, budget, width: cutlass.Constexpr, mpm: cutlass.Constexpr,
                  chain: cutlass.Constexpr):
    # In the split schedule only the chain residual has to be ready before
    # factorization. The remaining blocks apply Jacobi concurrently.
    blocks = a.split if a.split > 0 else a.workers
    block = cute.arch.block_idx()[0]
    if block < blocks:
        _update(a, step, budget, width, mpm, chain, cutlass.Int32(0), blocks)
    _grid_sync()
    if cutlass.const_expr(chain):
        b = SmemAllocator().allocate_tensor(a.work.element_type, cute.make_layout((1536,)))
        cached = step != 0 and a.cached != 0
        if block >= blocks:
            _update(a, step, budget, width, mpm, True, blocks, a.workers - blocks)
        else:
            if cached:
                if block == 0:
                    rod.apply_short(a, step, budget, b)
            else:
                rod.factor(a, 4 * block + cute.arch.thread_idx()[0] // 32, 4 * blocks)
        _grid_sync()
        if not cached:
            src = rod.solve_levels(a)
            rod.publish_chain(a, src, step, budget)
            _grid_sync()


@cute.kernel
def _resident(mpm: cutlass.Constexpr, lanes: cutlass.Constexpr, width: cutlass.Constexpr,
              precision: cutlass.Constexpr,
              layout: cute.Tensor, diagnostic: cute.Tensor, rows: cute.Tensor,
              meta: cute.Tensor, coeff: cute.Tensor, inv: cute.Tensor, rhs: cute.Tensor,
              solution: cute.Tensor, r: cute.Tensor, p: cute.Tensor, ap: cute.Tensor,
              z: cute.Tensor, sum: cute.Tensor, stats: cute.Tensor, history: cute.Tensor,
              image: cute.Tensor, counters: cute.Tensor, soft_result: Optional[cute.Tensor],
              basis: Optional[cute.Tensor], body_direction: Optional[cute.Tensor], matrix: Optional[cute.Tensor],
              work: Optional[cute.Tensor], lever: Optional[cute.Tensor], rod_status: Optional[cute.Tensor],
              cells: Optional[cute.Tensor], tangent: Optional[cute.Tensor], ints: Optional[cute.Tensor], status: Optional[cute.Tensor],
              scalars: Optional[cute.Tensor], control: Optional[cute.Tensor], slots: Optional[cute.Tensor], mapped: Optional[cute.Tensor],
              inputs: Optional[cute.Tensor], weights: Optional[cute.Tensor], ends: Optional[cute.Tensor], law: Optional[cute.Tensor],
              axis: Optional[cute.Tensor], live_bonds: Optional[cute.Tensor],
              sections: cutlass.Int32, k: cutlass.Int32, cached: cutlass.Int32,
              longest: cutlass.Int32, split: cutlass.Int32,
              cap: cutlass.Int32, embedded: cutlass.Int32, grid_only: cutlass.Int32,
              surface: cutlass.Int32, sparse: cutlass.Int32, contact_cap: cutlass.Int32,
              stride: cutlass.Int32, bonds: cutlass.Int32, dt: cutlass.Float32,
              inner: cutlass.Int32, forward: cutlass.Int32, record: cutlass.Int32,
              tolerance2: cutlass.Float32, workers: cutlass.Int32):
    a = resident.arguments(
        mpm, lanes, width, precision, layout, diagnostic, rows, meta, coeff, inv, rhs,
        solution, r, p, ap, z, sum, stats, history, image, counters, soft_result, basis,
        body_direction, matrix, work, lever, rod_status, cells, tangent, ints, status,
        scalars, control, slots, mapped, inputs, weights, ends, law, axis, live_bonds,
        sections, k, cached, longest, split, cap, embedded, grid_only, surface,
        sparse, contact_cap, stride, bonds, dt, inner, forward, record, tolerance2, workers, None,
    )
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    threads = workers * 128
    budget = inner - forward
    for i in range(tid, 2 * inner + 1, threads):
        sum[i] = 0.0
    if forward != 0 or record != 0:
        for i in range(tid, 2 * inner + 6, threads):
            stats[i] = 0.0
    _grid_sync()
    if forward != 0:
        vectors.seed(a, precision != 0)
        _grid_sync()

    step = cutlass.Int32(0)
    done = cutlass.Boolean(False)
    while not done:
        if step > 0 or forward != 0:
            # The final scalar pair belongs to the history product.
            it = budget if step == 0 else step - 1
            if cutlass.const_expr(precision != 0):
                rod.lift(a, False)
                _grid_sync()
            if cutlass.const_expr(mpm):
                energy, bond_energy = grid_product.product(a, lanes == 0, tid, threads, width)
                vectors.reduce(energy, sum, 2 * it + 1)
                if bonds != 0:
                    vectors.reduce(bond_energy, sum, 2 * it + 1)
            else:
                vectors.mesh_action(a, it, width, lanes)
            _grid_sync()
            if cutlass.const_expr(precision != 0):
                rod.pull(a, it)
                _grid_sync()

        done = step == budget
        if done and forward == 0 and record == 0:
            vectors.finish_solution(a, step - 1)
        else:
            _precondition(a, step, budget, width, mpm, precision != 0)
            if record != 0:
                done = done or (cute.math.isfinite(stats[3]) and stats[4 + step] <= stats[3] * tolerance2)
                if done and tid == 0:
                    counters[0] += 1
                    counters[1] += step
                    counters[2] += cutlass.Int32(step < budget)
            if step != 0 or forward != 0:
                vectors.direction(a, step, budget, done)
        _grid_sync()
        step += 1
    if cutlass.const_expr(precision != 0):
        rod.lift(a, True)
        _grid_sync()
    if cutlass.const_expr(not mpm or width == 12):
        vectors.publish_mesh(a, width)


@variants((True, 0, 6, 0), (True, 32, 6, 0), (True, 32, 12, 0),
          *((mpm, lanes, width, precision) for mpm, lanes in ((True, 32), (False, 1), (False, 32))
            for width in (6, 12) for precision in (32, 64)))
@kernel_launcher(_resident)
@cute.jit
def resident(*args):
    a = resident.arguments(*args)
    _resident(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(128, 1, 1),
                                smem=1536 * (a.precision // 8), cooperative=True, stream=a.stream)


def aot_exports():
    return kernel_exports("solver_resident", resident)


def aot_arguments(function, choices):
    mpm, _, width, precision = choices
    enabled = set()
    if mpm:
        enabled.update(("cells", "tangent", "ints", "status", "scalars", "control", "slots",
                        "mapped", "inputs", "weights", "ends", "law", "axis", "live_bonds"))
    else:
        enabled.add("soft_result")
    if width == 12:
        enabled.update(("basis", "body_direction"))
    if precision:
        enabled.update(("matrix", "work", "lever", "rod_status"))
    integers = {"layout", "diagnostic", "rows", "meta", "counters", "rod_status", "cells",
                "ints", "status", "control", "slots", "mapped", "ends", "live_bonds"}
    doubles = {"matrix", "lever"}
    if precision == 64:
        doubles.add("work")
    return tensor_arguments(function, choices, lambda name: (
        1, "i" if name in integers else "d" if name in doubles else "f",
    ), enabled=enabled.__contains__)
