"""Optional Triton utilities for the frozen mesh adjoint. PCG itself stays AOT."""

import triton
import triton.language as tl


@triton.jit
def pack_rows(
    rows,
    meta,
    values,
    offsets,
    packed_rows,
    packed_meta,
    packed_values,
    capacity,
    diagnostic,
    BLOCK: tl.constexpr,
):
    # Only dereference live row intervals. Unused arena pages may not be backed.
    i = tl.program_id(0)
    first = tl.load(rows + 4 * i)
    lo = tl.load(offsets + i)
    hi = tl.load(offsets + i + 1)
    if (hi > capacity) | (lo < 0) | (hi < lo):
        tl.atomic_or(diagnostic, 2)
        tl.store(packed_rows + 4 * i, 0)
        tl.store(packed_rows + 4 * i + 1, 0)
        return
    tl.store(packed_rows + 4 * i, lo)
    tl.store(packed_rows + 4 * i + 1, hi)
    for start in range(0, hi - lo, BLOCK):
        j = start + tl.arange(0, BLOCK)
        active = j < hi - lo
        dst = lo + j
        col = tl.load(meta + 2 * (first + j), active, 0)
        ref = tl.load(meta + 2 * (first + j) + 1, active, 0)
        tl.store(packed_meta + 2 * dst, col, active)
        # Preserve transpose and packed-symmetric flags, expand only the stride.
        tl.store(packed_meta + 2 * dst + 1, 36 * dst + (ref & 3), active)
        for k in tl.static_range(9):
            take = active & (((ref & 2) == 0) | (k < 6))
            value = tl.load(values + (ref >> 2) + k, take, 0.0)
            tl.store(packed_values + 9 * dst + k, value, active)


@triton.jit
def pack_contacts(
    rows,
    control,
    packets,
    state,
    out_rows,
    out_control,
    out_packets,
    out_state,
    capacity,
    diagnostic,
    BLOCK: tl.constexpr,
):
    # Copy only valid slots. Contact input storage may be demand paged.
    count = tl.load(control + 1)
    if tl.program_id(0) == 0:
        if (count > capacity) | (count < 0):
            tl.atomic_or(diagnostic, 4)
        tl.store(out_control + 1, tl.minimum(count, capacity))
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = (row < count) & (row < capacity)
    slot = tl.load(rows + row, active, -1)
    valid = slot >= 0
    tl.store(out_rows + row, tl.where(valid, row, -1), active)
    for k in tl.static_range(20):
        value = tl.load(packets + 20 * slot + k, valid, 0.0)
        tl.store(out_packets + 20 * row + k, value, valid)
    for k in tl.static_range(4, 7):
        value = tl.load(state + 8 * slot + k, valid, 0.0)
        tl.store(out_state + 8 * row + k, value, valid)


@triton.jit
def pack_witnesses(
    rows, control, data, stride, ids, owners, weights, start, capacity, BLOCK: tl.constexpr
):
    """Give each analytic corner its own body-local material point."""
    point = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, corner = point // 4, point % 4
    active = point < 4 * capacity
    slot = tl.load(rows + row, active & (row < tl.load(control + 1)), -1)
    owner = tl.load(data + corner * stride + slot, slot >= 0, 0.0).to(tl.int32) - 1
    valid = owner >= 0
    tl.store(ids + row * 20 + corner, start + point, valid)
    tl.store(owners + point, tl.where(valid, owner, 0), active)
    tl.store(weights + 4 * point, 1.0, active)
    for k in tl.static_range(3):
        local = tl.load(data + (4 + 3 * corner + k) * stride + slot, valid, 0.0)
        tl.store(weights + 4 * point + 1 + k, local, active)


@triton.jit
def contact_vjp(rows, control, packets, state, point_adj, reaction, previous, BLOCK: tl.constexpr):
    """Apply -J^T K J to prescribed motion and +J^T K_t J to old positions."""
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(rows + row, row < tl.load(control + 1), -1)
    live = slot >= 0
    base = packets + slot * 20
    x = tl.full((BLOCK,), 0.0, tl.float32)
    y = tl.full((BLOCK,), 0.0, tl.float32)
    z = tl.full((BLOCK,), 0.0, tl.float32)
    for c in tl.static_range(4):
        v = tl.load(base + c, live, 0.0).to(tl.int32, bitcast=True)
        w = tl.load(base + 4 + c, live, 0.0)
        valid = live & (v >= 0)
        x += w * tl.load(point_adj + 3 * v, valid, 0.0)
        y += w * tl.load(point_adj + 3 * v + 1, valid, 0.0)
        z += w * tl.load(point_adj + 3 * v + 2, valid, 0.0)
    xx = tl.load(base + 11, live, 0.0)
    xy = tl.load(base + 12, live, 0.0)
    xz = tl.load(base + 13, live, 0.0)
    yy = tl.load(base + 14, live, 0.0)
    yz = tl.load(base + 15, live, 0.0)
    zz = tl.load(base + 16, live, 0.0)
    fx = xx * x + xy * y + xz * z
    fy = xy * x + yy * y + yz * z
    fz = xz * x + yz * y + zz * z
    nx = tl.load(state + 8 * slot + 4, live, 0.0)
    ny = tl.load(state + 8 * slot + 5, live, 0.0)
    nz = tl.load(state + 8 * slot + 6, live, 0.0)
    normal = nx * fx + ny * fy + nz * fz
    for c in tl.static_range(4):
        v = tl.load(base + c, live, 0.0).to(tl.int32, bitcast=True)
        w = tl.load(base + 4 + c, live, 0.0)
        valid = live & (v >= 0) & (w != 0.0)
        tl.atomic_add(reaction + 3 * v, -w * fx, valid, sem="relaxed")
        tl.atomic_add(reaction + 3 * v + 1, -w * fy, valid, sem="relaxed")
        tl.atomic_add(reaction + 3 * v + 2, -w * fz, valid, sem="relaxed")
        tl.atomic_add(previous + 3 * v, w * (fx - nx * normal), valid, sem="relaxed")
        tl.atomic_add(previous + 3 * v + 1, w * (fy - ny * normal), valid, sem="relaxed")
        tl.atomic_add(previous + 3 * v + 2, w * (fz - nz * normal), valid, sem="relaxed")
