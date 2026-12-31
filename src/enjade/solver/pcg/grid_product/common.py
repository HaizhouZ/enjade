"""Matrix-free factored MPM and sparse contact products for resident PCG."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import SHELL_ROWS, Field
from enjade.core.operators.mpm_stencil.common import fluctuation
from enjade.core.operators.pcg_vectors.common import (
    bsr_block,
    bsr_row,
    free_soft,
    reduce_state,
)
from enjade.core.operators.pcg_vectors.components import ResidentState


@common_kernel
@cute.jit
def _apply_cell(a: ResidentState, i: int | Integer) -> float | Float:
    assert a.cells is not None
    assert a.tangent is not None
    energy = cutlass.Float32(0)
    cell = 9 * i
    if a.cells.load(cell) >= 0:
        d, out = local_arrays(2, (3, 3))
        d.fill(0.0)
        for corner in cutlass.range_constexpr(4):
            left = 3 * a.cells.load(cell + 1 + corner)
            right = 3 * a.cells.load(cell + 8 - corner)
            for j in cutlass.range_constexpr(3):
                diff = a.p.load(left + j) - a.p.load(right + j)
                for k in cutlass.range_constexpr(3):
                    d[j, k] += diff * (
                        1.0 if cutlass.const_expr(corner & 4 >> k) else -1.0
                    )
        base = 18 * i
        dv = cutlass.Float32(0)
        for j in cutlass.range_constexpr(3):
            row = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                row += a.tangent.load(base + 9 + 3 * j + k) * d[j, k]
            dv += row
        for j in cutlass.range_constexpr(3):
            row = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                y = cutlass.Float32(0)
                for h in cutlass.range_constexpr(3):
                    y += d[j, h] * a.tangent.load(base + 3 * h + k)
                out[j, k] = y + dv * a.tangent.load(base + 9 + 3 * j + k)
                row += d[j, k] * out[j, k]
            energy += row
        for corner in cutlass.range_constexpr(4):
            left = 3 * a.cells.load(cell + 1 + corner)
            right = 3 * a.cells.load(cell + 8 - corner)
            for j in cutlass.range_constexpr(3):
                force = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    force += out[j, k] * (
                        1.0 if cutlass.const_expr(corner & 4 >> k) else -1.0
                    )
                a.add_ap(cutlass.Int32(0 + left + j), cutlass.Float32(force))
                a.add_ap(cutlass.Int32(0 + right + j), cutlass.Float32(-force))
    return energy


@common_kernel
@cute.jit
def _plane_row(
    a: ResidentState, i: int | Integer, p: CuteTensorLike, y: CuteTensorLike
) -> float | Float:
    extra = cutlass.Float32(0)
    start = a.rows.load(4 * i)
    diag = 9 * start
    if (
        a.coeff.load(diag) != 0.0
        or a.coeff.load(diag + 4) != 0.0
        or a.coeff.load(diag + 8) != 0.0
    ):
        (q,) = local_arrays(1)
        for at in range(start, a.rows.load(4 * i + 1)):
            col, ref = (a.meta.load(2 * at), a.meta.load(2 * at + 1))
            q.fill(0.0)
            bsr_block(a, ref, col, q)
            for j in cutlass.range_constexpr(3):
                y[j] += q[j]
            if col != i:
                extra += dot(p, q)
                q.fill(0.0)
                bsr_block(a, ref ^ 1, i, q)
                for j in cutlass.range_constexpr(3):
                    a.add_ap(cutlass.Int32(0 + 3 * col + j), cutlass.Float32(q[j]))
    return extra


@common_kernel
@cute.jit
def _material_row(
    a: ResidentState,
    i: int | Integer,
    energy: float | Float,
    grid_only: Constexpr[bool],
) -> float | Float:
    assert a.ints is not None
    assert a.scalars is not None
    assert a.tangent is not None
    p, y = local_arrays(2)
    for j in cutlass.range_constexpr(3):
        p[j] = a.p.load(3 * i + j)
    y.fill(0.0)
    if i < a.layout.load(0):
        if a.tangent_count > 32 * (3 * SHELL_ROWS + 5) * (a.shell_rows // SHELL_ROWS):
            energy += _apply_cell(a, i)
        mass = a.scalars.load(a.ints.load(Field.particle_mass) + i) / (a.dt * a.dt)
        for j in cutlass.range_constexpr(3):
            y[j] = mass * p[j]
    if cutlass.const_expr(grid_only):
        lane_active = a.sparse != 0
        if lane_active:
            energy += _plane_row(a, i, p, y)
    for j in cutlass.range_constexpr(3):
        a.add_ap(cutlass.Int32(0 + 3 * i + j), cutlass.Float32(y[j]))
    return energy + dot(p, y)


@common_kernel
@cute.jit
def _mixed_product(
    a: ResidentState, tid: int | Integer, stride: int | Integer, width: Constexpr[int]
) -> float | Float:
    lane = tid % 32
    grid, rows = (a.layout.load(0), a.layout.load(2))
    material = (grid + 31) // 32
    energy = cutlass.Float32(0)
    for work in range(tid // 32, material + rows, stride // 32):
        if work < material:
            i = 32 * work + lane
            if i < grid:
                energy = _material_row(a, i, energy, False)
        else:
            i = work - material
            energy += bsr_row(a, i, lane, width, 32)
    return energy


@common_kernel
@cute.jit
def _pressure_product(
    a: ResidentState, tid: int | Integer, stride: int | Integer
) -> float | Float:
    assert a.pressure is not None
    assert a.pressure_count is not None
    energy = cutlass.Float32(0)
    lane = tid % 16
    end = min(a.pressure_count.load(0), a.pressure_size // 48)
    for pair in range(tid // 32, (end + 1) // 2, stride // 32):
        row = 2 * pair + tid % 32 // 16
        base = 48 * row + 4 * lane
        node = cutlass.Int32(-1)
        v = cutlass.Float32(0)
        if row < end and lane < 12:
            node = a.pressure.load(base).bitcast(cutlass.Int32)
            if node >= 0:
                for k in cutlass.range_constexpr(3):
                    v += a.pressure.load(base + 1 + k) * a.p.load(3 * node + k)
        for level in cutlass.range_constexpr(4):
            v += cute.arch.shuffle_sync(v, tid % 32 ^ 8 >> level)
        if lane == 0:
            energy += v * v
        if node >= 0:
            for k in cutlass.range_constexpr(3):
                a.add_ap(
                    cutlass.Int32(0 + 3 * node + k),
                    cutlass.Float32(a.pressure.load(base + 1 + k) * v),
                )
    return energy


@common_kernel
@cute.jit
def _shell_product(
    a: ResidentState, tid: int | Integer, stride: int | Integer
) -> float | Float:
    assert a.cells is not None
    assert a.tangent is not None
    energy = cutlass.Float32(0)
    lane = tid % 32
    start = a.tangent_count - 32 * (3 * SHELL_ROWS + 5) * (a.shell_rows // SHELL_ROWS)
    for row in range(tid // 32, a.shell_rows, stride // 32):
        node = a.cells.load(9 * a.cap + 32 * (row // SHELL_ROWS) + lane)
        at = start + 32 * (3 * row + 5 * (row // SHELL_ROWS)) + 3 * lane
        value = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            v = a.p.load(3 * max(node, 0) + k) if node >= 0 else cutlass.Float32(0)
            v -= cute.arch.shuffle_sync(v, 13)
            value += a.tangent.load(at + k) * v
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync(value, lane ^ 16 >> level)
        if lane == 0:
            energy += value * value
        if node >= 0:
            for k in cutlass.range_constexpr(3):
                a.add_ap(
                    cutlass.Int32(0 + 3 * node + k),
                    cutlass.Float32(value * a.tangent.load(at + k)),
                )
    for p in range(tid // 32, a.shell_rows // SHELL_ROWS, stride // 32):
        node = a.cells.load(9 * a.cap + 32 * p + lane)
        aux = start + 32 * ((3 * SHELL_ROWS + 5) * p + 3 * SHELL_ROWS) + 5 * lane
        weight, scale = (a.tangent.load(aux), a.tangent.load(aux + 1))
        (coord,) = local_arrays(1)
        for k in cutlass.range_constexpr(3):
            coord[k] = a.tangent.load(aux + 2 + k)
        for k in cutlass.range_constexpr(3):
            v = a.p.load(3 * max(node, 0) + k) if node >= 0 else cutlass.Float32(0)
            r = fluctuation(v, lane, weight, coord)
            energy += weight * scale * r * r
            if node >= 0:
                a.add_ap(
                    cutlass.Int32(0 + 3 * node + k), cutlass.Float32(weight * scale * r)
                )
    return energy


@common_kernel
@cute.jit
def _free(a: ResidentState, i: int | Integer) -> bool | Boolean:
    return (
        i < a.layout.load(0) or i >= a.layout.load(0) + a.sections * a.k
    ) and free_soft(a, i)


@common_kernel
@cute.jit
def translation_diagonal(
    a: ResidentState, tid: int | Integer, stride: int | Integer
) -> None:
    assert a.cells is not None
    assert a.ints is not None
    assert a.pressure is not None
    assert a.pressure_count is not None
    assert a.scalars is not None
    assert a.status is not None
    assert a.tangent is not None
    diag, lower = local_arrays(2)
    diag.fill(0.0)
    lower.fill(0.0)
    for i in range(tid, a.layout.load(1), stride):
        if _free(a, i):
            if i < a.layout.load(0):
                mass = a.scalars.load(a.ints.load(Field.particle_mass) + i) / (
                    a.dt * a.dt
                )
                for k in cutlass.range_constexpr(3):
                    diag[k] += mass
            if a.sparse != 0 and a.diagnostic.load(0) == 0 and (a.status.load(0) == 0):
                for at in range(a.rows.load(4 * i), a.rows.load(4 * i + 1), 1):
                    col = a.meta.load(2 * at)
                    if col < a.layout.load(1) and _free(a, col):
                        scale = 2.0 if a.grid_only != 0 and col != i else 1.0
                        base = a.meta.load(2 * at + 1) >> 2
                        for k in cutlass.range_constexpr(3):
                            diag[k] += scale * a.coeff.load(base + 4 * k)
                        lower[0] += scale * a.coeff.load(base + 3)
                        lower[1] += scale * a.coeff.load(base + 6)
                        lower[2] += scale * a.coeff.load(base + 7)
    lane = tid % 32
    start = a.tangent_count - 32 * (3 * SHELL_ROWS + 5) * (a.shell_rows // SHELL_ROWS)
    rows = a.shell_rows
    if a.pressure_count_size > 0:
        rows += min(a.pressure_count.load(0), a.pressure_size // 48)
    for row in range(tid // 32, rows, stride // 32):
        (z,) = local_arrays(1)
        z.fill(0.0)
        if row < a.shell_rows:
            node = a.cells.load(9 * a.cap + 32 * (row // SHELL_ROWS) + lane)
            if node >= 0 and _free(a, max(node, 0)):
                for k in cutlass.range_constexpr(3):
                    z[k] = a.tangent.load(
                        start + 32 * (3 * row + 5 * (row // SHELL_ROWS)) + 3 * lane + k
                    )
        elif lane < 12:
            base = 48 * (row - a.shell_rows) + 4 * lane
            node = a.pressure.load(base).bitcast(cutlass.Int32)
            if node >= 0 and node < a.layout.load(1):
                node_active = _free(a, node)
                if node_active:
                    for k in cutlass.range_constexpr(3):
                        z[k] = a.pressure.load(base + 1 + k)
        for k in cutlass.range_constexpr(3):
            value = z[k]
            for level in cutlass.range_constexpr(5):
                value += cute.arch.shuffle_sync_down(value, 16 >> level)
            z[k] = value
            if lane == 0:
                diag[k] += value * value
        if lane == 0:
            lower[0] += z[1] * z[0]
            lower[1] += z[2] * z[0]
            lower[2] += z[2] * z[1]
    for k in cutlass.range_constexpr(3):
        reduce_state(diag[k], a, 2 * a.inner + 6 + k, True)
        reduce_state(lower[k], a, 2 * a.inner + 6 + 3 * (a.inner + 2) + k, True)


@common_kernel
@cute.jit
def translate(
    a: ResidentState,
    step: int | Integer,
    budget: int | Integer,
    tid: int | Integer,
    stride: int | Integer,
) -> None:
    base = 2 * a.inner + 6
    (delta,) = local_arrays(1)
    delta.fill(0.0)
    for k in cutlass.range_constexpr(3):
        stiffness = a.stats.load(base + k)
        if stiffness > 0.0:
            delta[k] = a.stats.load(base + 3 + 3 * step + k) / stiffness
    projected = cutlass.Float32(0)
    for i in range(tid, a.layout.load(1), stride):
        if _free(a, i):
            for k in cutlass.range_constexpr(3):
                if step == 0 and a.forward == 0:
                    a.p.store(a.p.load(3 * i + k) + delta[k], 3 * i + k)
                else:
                    a.z.store(a.z.load(3 * i + k) + delta[k], 3 * i + k)
                if a.forward != 0:
                    projected += delta[k] * a.image.load(3 * i + k)
    if tid == 0:
        for k in cutlass.range_constexpr(3):
            a.sum.store(
                a.sum.load(2 * step) + delta[k] * a.stats.load(base + 3 + 3 * step + k),
                2 * step,
            )
    if a.forward != 0:
        reduce_state(projected, a, 5 + budget + step, True)


@common_kernel
@cute.jit
def finish_translation(
    a: ResidentState, step: int | Integer, tid: int | Integer, stride: int | Integer
) -> None:
    base = 2 * a.inner + 6
    low = base + 3 * (a.inner + 2)
    (delta,) = local_arrays(1)
    delta.fill(0.0)
    for k in cutlass.range_constexpr(3):
        r = a.stats.load(base + 3 + 3 * step + k)
        for j in cutlass.range_constexpr(k):
            r -= a.stats.load(low + k * (k - 1) // 2 + j) * delta[j]
        if a.stats.load(base + k) > 0.0:
            delta[k] = r / a.stats.load(base + k)
    for i in range(tid, a.layout.load(1), stride):
        if _free(a, i):
            for k in cutlass.range_constexpr(3):
                a.solution.store(a.solution.load(3 * i + k) + delta[k], 3 * i + k)


@common_kernel
@cute.jit
def product(
    a: ResidentState,
    grid_only: Constexpr[bool],
    tid: int | Integer,
    stride: int | Integer,
    width: Constexpr[int],
) -> float | Float:
    assert a.pressure_count is not None
    assert a.status is not None
    energy = cutlass.Float32(0)
    if a.diagnostic.load(0) == 0 and a.status.load(0) == 0:
        if cutlass.const_expr(grid_only):
            for i in range(tid, a.layout.load(2), stride):
                energy = _material_row(a, i, energy, True)
        else:
            energy = _mixed_product(a, tid, stride, width)
        if a.pressure_count_size > 0:
            energy += _pressure_product(a, tid, stride)
        if a.shell_rows > 0:
            energy += _shell_product(a, tid, stride)
    return energy
