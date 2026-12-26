"""Matrix-free factored MPM and sparse contact products for resident PCG."""

import cutlass
from cutlass import cute

from enjade.common.fields import Field
from enjade.common.math import dot
from enjade.common.views import local_arrays


@cute.jit
def _apply_cell(a, i):
    energy = cutlass.Float32(0)
    cell = 9 * i
    if a.cells[cell] >= 0:
        # Pair opposite corners so uniform translations cancel exactly.
        d, out = local_arrays(2, (3, 3))
        d.fill(0.0)
        for corner in cutlass.range_constexpr(4):
            left = 3 * a.cells[cell + 1 + corner]
            right = 3 * a.cells[cell + 8 - corner]
            for j in cutlass.range_constexpr(3):
                diff = a.p[left + j] - a.p[right + j]
                for k in cutlass.range_constexpr(3):
                    d[j, k] += diff * (1.0 if cutlass.const_expr(corner & (4 >> k)) else -1.0)

        # H[d] = d B + (C : d) C. Both factors already include grid spacing.
        base = 18 * i
        dv = cutlass.Float32(0)
        for j in cutlass.range_constexpr(3):
            row = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                row += a.tangent[base + 9 + 3 * j + k] * d[j, k]
            dv += row
        for j in cutlass.range_constexpr(3):
            row = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                y = cutlass.Float32(0)
                for h in cutlass.range_constexpr(3):
                    y += d[j, h] * a.tangent[base + 3 * h + k]
                out[j, k] = y + dv * a.tangent[base + 9 + 3 * j + k]
                row += d[j, k] * out[j, k]
            energy += row
        for corner in cutlass.range_constexpr(4):
            left = 3 * a.cells[cell + 1 + corner]
            right = 3 * a.cells[cell + 8 - corner]
            for j in cutlass.range_constexpr(3):
                force = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    force += out[j, k] * (1.0 if cutlass.const_expr(corner & (4 >> k)) else -1.0)
                cute.arch.atomic_add(a.ap.iterator + left + j, force)
                cute.arch.atomic_add(a.ap.iterator + right + j, -force)
    return energy


@cute.jit
def _block(a, ref, x, q):
    for j in cutlass.range_constexpr(3):
        y = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            offset = 3 * k + j if (ref & 1) != 0 else 3 * j + k
            y += a.coeff[(ref >> 2) + offset] * a.p[3 * x + k]
        q[j] = y


@cute.jit
def _plane_row(a, i, p, y):
    extra = cutlass.Float32(0)
    start = a.rows[4 * i]
    diag = 9 * start
    # A zero PSD diagonal implies an empty plane contact row.
    if a.coeff[diag] != 0.0 or a.coeff[diag + 4] != 0.0 or a.coeff[diag + 8] != 0.0:
        q, = local_arrays(1)
        for at in range(start, a.rows[4 * i + 1]):
            col, ref = a.meta[2 * at], a.meta[2 * at + 1]
            _block(a, ref, col, q)
            for j in cutlass.range_constexpr(3):
                y[j] += q[j]
            if col != i:
                extra += dot(p, q)
                _block(a, ref ^ 1, i, q)
                for j in cutlass.range_constexpr(3):
                    cute.arch.atomic_add(a.ap.iterator + 3 * col + j, q[j])
    return extra


@cute.jit
def _surface_contacts(a, tid, stride):
    # One warp per VT/EE constraint. Each of the first sixteen lanes
    # contributes one vertex-to-grid weight to Jp, then scatters J^T H Jp.
    lane = tid % 32
    energy = cutlass.Float32(0)
    end = min(a.control[1], a.contact_cap)
    for item in range(tid // 32, end, stride // 32):
        slot = a.slots[item]
        if slot >= 0:
            base = slot * a.stride
            vertex = a.inputs[base + lane // 4 % 4].bitcast(cutlass.Int32) - a.cap
            row = cutlass.Int32(-1)
            w = cutlass.Float32(0)
            if lane < 16 and vertex >= 0 and vertex < a.surface:
                index = 4 * vertex + lane % 4
                row = a.mapped[index]
                w = a.inputs[base + 4 + lane // 4] * a.weights[index]

            v, y = local_arrays(2)
            for j in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                if row >= 0:
                    value = w * a.p[3 * row + j]
                for level in cutlass.range_constexpr(4):
                    value += cute.arch.shuffle_sync(value, lane ^ (8 >> level))
                v[j] = value
            for j in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    index = (0, 1, 2, 1, 3, 4, 2, 4, 5)[3 * j + k]
                    value += a.inputs[base + 11 + index] * v[k]
                y[j] = value
            if lane == 0:
                energy += dot(v, y)
            if row >= 0:
                for j in cutlass.range_constexpr(3):
                    cute.arch.atomic_add(a.ap.iterator + 3 * row + j, w * y[j])
    return energy


@cute.jit
def _ligament(a, tid, stride):
    # Endpoint stencils live in distinct velocity fields. Use the
    # compression-projected transverse stiffness cached during assembly.
    energy = cutlass.Float32(0)
    for e in range(tid, a.live_bonds[0], stride):
        n, u, value = local_arrays(3)
        u.fill(0.0)
        for b in cutlass.range_constexpr(3):
            n[b] = a.axis[4 * e + b]
        transverse = a.axis[4 * e + 3]
        for j in cutlass.range_constexpr(8):
            at = 4 * a.ends[2 * e + j // 4] + j % 4
            row = a.mapped[at]
            if row >= 0:
                w = (1.0 if cutlass.const_expr(j < 4) else -1.0) * a.weights[at]
                for b in cutlass.range_constexpr(3):
                    u[b] += w * a.p[3 * row + b]
        axial = (a.law[2 * e + 1] - transverse) * dot(n, u)
        for b in cutlass.range_constexpr(3):
            value[b] = transverse * u[b] + axial * n[b]
        energy += dot(u, value)
        for j in cutlass.range_constexpr(8):
            at = 4 * a.ends[2 * e + j // 4] + j % 4
            row = a.mapped[at]
            if row >= 0:
                w = (1.0 if cutlass.const_expr(j < 4) else -1.0) * a.weights[at]
                for b in cutlass.range_constexpr(3):
                    cute.arch.atomic_add(a.ap.iterator + 3 * row + b, w * value[b])
    return energy


@cute.jit
def _bsr_row(a, i, lane, y):
    q, = local_arrays(1)
    y.fill(0.0)
    for at in range(a.rows[4 * i] + lane, a.rows[4 * i + 1], 32):
        _block(a, a.meta[2 * at + 1], a.meta[2 * at], q)
        for j in cutlass.range_constexpr(3):
            y[j] += q[j]
    for level in cutlass.range_constexpr(5):
        for j in cutlass.range_constexpr(3):
            y[j] += cute.arch.shuffle_sync_down(y[j], 16 >> level)


@cute.jit
def _material_row(a, i, energy, grid_only: cutlass.Constexpr):
    p, y = local_arrays(2)
    for j in cutlass.range_constexpr(3):
        p[j] = a.p[3 * i + j]
    y.fill(0.0)
    if i < a.layout[0]:
        energy += _apply_cell(a, i)
        mass = a.scalars[a.ints[Field.particle_mass] + i] / (a.dt * a.dt)
        for j in cutlass.range_constexpr(3):
            y[j] = mass * p[j]
    if cutlass.const_expr(grid_only):
        if a.sparse != 0:
            energy += _plane_row(a, i, p, y)
    for j in cutlass.range_constexpr(3):
        cute.arch.atomic_add(a.ap.iterator + 3 * i + j, y[j])
    return energy + dot(p, y)


@cute.jit
def _mixed_product(a, tid, stride):
    # One lane per material row and a full warp per sparse BSR row.
    lane = tid % 32
    grid, rows = a.layout[0], a.layout[2]
    material = (grid + 31) // 32
    energy = cutlass.Float32(0)
    for work in range(tid // 32, material + rows, stride // 32):
        if work < material:
            i = 32 * work + lane
            if i < grid:
                energy = _material_row(a, i, energy, False)
        else:
            i = work - material
            p, y = local_arrays(2)
            _bsr_row(a, i, lane, y)
            if lane == 0:
                if i < grid:
                    for j in cutlass.range_constexpr(3):
                        cute.arch.atomic_add(a.ap.iterator + 3 * i + j, y[j])
                else:
                    for j in cutlass.range_constexpr(3):
                        a.ap[3 * i + j] = y[j]
                # Rod work is accumulated in reduced coordinates by pull.
                if i < grid or i >= grid + a.sections * a.k:
                    for j in cutlass.range_constexpr(3):
                        p[j] = a.p[3 * i + j]
                    energy += dot(p, y)
    return energy


@cute.jit
def product(a, grid_only: cutlass.Constexpr, tid, stride):
    energy = cutlass.Float32(0)
    bond_energy = cutlass.Float32(0)
    if cutlass.const_expr(grid_only):
        if a.diagnostic[0] == 0 and a.status[0] == 0:
            for i in range(tid, a.layout[2], stride):
                energy = _material_row(a, i, energy, True)
        if a.surface != 0:
            energy += _surface_contacts(a, tid, stride)
    else:
        if a.diagnostic[0] == 0 and a.status[0] == 0:
            energy = _mixed_product(a, tid, stride)
    if a.bonds != 0:
        if a.diagnostic[0] == 0 and a.status[0] == 0:
            bond_energy = _ligament(a, tid, stride)
    return energy, bond_energy
