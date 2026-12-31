from __future__ import annotations

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Int32, Integer, Uint32
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    common_kernel,
)
from kCuteDSL.dsl import cute
from kCuteDSL.dsl import cutlass as c
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.execution.scheduler.broadphase.components import (
    Scene,
)

CellQueue = tuple[
    GMemReadWrite[I32], GMemWrite[I32], GMemReadWrite[I32], Int32, Int32, Int32
]
MeshQuery = tuple[
    GMemRead[I32],
    GMemRead[I32],
    Int32,
    Int32,
    Int32,
    CuteTensorLike,
    Boolean,
    GMemRead[I32] | None,
]


@common_kernel
@cute.jit
def support(
    start: float | Float,
    end: float | Float,
    da: float | Float,
    db: float | Float,
    bend: float | Float,
    box: Constexpr[bool],
) -> tuple[float | Float, float | Float]:
    if c.const_expr(box):
        eps = 2e-06 * (abs(start) + abs(end) + bend) + 1e-06
        lo = min(end, start + min(0.0, da) + min(0.0, db)) - eps
        hi = max(end, start + max(0.0, da) + max(0.0, db)) + eps
    else:
        lo = min(start, end) - bend
        hi = max(start, end) + bend
    return (lo, hi)


@common_kernel
@cute.jit
def query_bounds(
    s: Scene,
    left: int | Integer,
    own: int | Integer,
    ee: Constexpr[bool],
    box: Constexpr[bool],
) -> LocalTensor:
    (b,) = local_arrays(1, (6,))
    for k in c.range_constexpr(3):
        if c.const_expr(ee):
            b[k] = s.bounds.load(6 * own + k)
            b[k + 3] = s.bounds.load(6 * own + 3 + k)
        else:
            x, d = (s.x.load(3 * left + k), s.step.load(4 * left + k))
            b[k], b[k + 3] = support(x, x + d, d, 0.0, s.step.load(4 * left + 3), box)
    return b


@common_kernel
@cute.jit
def eligible(
    items: GMemRead[I32],
    x: int | Integer,
    y: int | Integer,
    integers: GMemRead[I32],
    ee: Constexpr[bool],
) -> bool | Boolean:
    a, b = (4 * x, 4 * y)
    left, right = (items.load(a + 3), items.load(b + 3))
    group = left >> 2
    xa, xb = (items.load(a), items.load(a + 1))
    ya, yb = (items.load(b), items.load(b + 1))
    ok = (
        left & right & 3 == 1
        and (group == 0 or group != right >> 2)
        and (xa != ya)
        and (xa != yb)
    )
    if c.const_expr(ee):
        ok = ok and xb != ya and (xb != yb)
    else:
        ok = ok and xa != items.load(b + 2)
    nb = integers.load(Field.body_count)
    if ok and nb > 0:
        start = integers.load(Field.vertex_body)
        owner = integers.load(start + xa)
        other = integers.load(start + (yb if c.const_expr(ee) else items.load(b + 2)))
        if owner >= 0 and other >= 0:
            if owner == other and integers.load(start + ya) == owner:
                owner_active = (
                    integers.load(start + (xb if c.const_expr(ee) else yb)) == owner
                )
                if owner_active:
                    ok = c.Boolean(False)
            off = integers.load(Field.body_collision_filter)
            if off != 0:
                integers_active = integers.load(off + owner * nb + other) != 0
                if integers_active:
                    ok = c.Boolean(False)
    return ok


@common_kernel
@cute.jit
def first_lane(bits: Uint32) -> int | Integer:
    return 31 - c.Int32(cute.arch.clz(bits & ~bits + c.Uint32(1)))


@common_kernel
@cute.jit
def inspect(
    s: Scene,
    left: int | Integer,
    own: int | Integer,
    right: int | Integer,
    node: int | Integer,
    ee: Constexpr[bool],
    box: Constexpr[bool],
    source: CuteTensorLike | None = None,
    leaf: CuteTensorLike | None = None,
) -> None:
    pad = s.settings.load(1) + 2.0 * s.slack
    hit = c.Boolean(True)
    if c.const_expr(source is None):
        source = query_bounds(s, left, own, ee, box)
    assert source is not None
    for k in c.range_constexpr(3):
        lo, hi = (source[k], source[k + 3])
        if c.const_expr(leaf is None):
            l, h = (s.bounds.load(6 * node + k), s.bounds.load(6 * node + 3 + k))
        else:
            assert leaf is not None
            l, h = (leaf[k], leaf[k + 3])
        scale = max(1.0, max(abs(lo), abs(hi)))
        if c.const_expr(ee):
            scale = max(scale, max(abs(l), abs(h)))
        p = pad + 1e-06 * scale
        hit = hit and (not (lo > h + p or hi < l - p))
    if hit:
        for j in c.range_constexpr(6):
            if c.const_expr(ee):
                u = s.dop.load(12 * left + 2 * j)
                v = s.dop.load(12 * left + 2 * j + 1)
            else:
                r = 0 if c.const_expr(j < 4) else 1
                t = 1 if c.const_expr(j < 2) else 2
                sign = -1.0 if c.const_expr(j % 2) else 1.0
                a, b = (s.x.load(3 * left + r), s.x.load(3 * left + t))
                da, db = (s.step.load(4 * left + r), s.step.load(4 * left + t))
                bend = s.step.load(4 * left + 3)
                start = a + sign * b
                if c.const_expr(box):
                    u, v = support(
                        start, start + da + sign * db, da, sign * db, bend, True
                    )
                else:
                    x, y = (a + da, b + db)
                    u, v = support(
                        start, x + sign * y, da, sign * db, 2.0 * bend, False
                    )
                    f = 8e-06 * max(1.0, abs(a) + abs(b) + abs(x) + abs(y))
                    u -= f
                    v += f
            a0 = s.dop.load(12 * right + 2 * j)
            a1 = s.dop.load(12 * right + 2 * j + 1)
            hit = hit and (not (u - 2.0 * pad > a1 or v + 2.0 * pad < a0))
        bits = c.Uint32(cute.arch.vote_ballot_sync(hit, cute.arch.activemask()))
        if hit:
            lane = cute.arch.thread_idx()[0] % 32
            leader = first_lane(bits)
            base = c.Int32(0)
            if lane == leader:
                base = s.size.load((0, c.Int32(cute.arch.popc(bits))))
            base = cute.arch.shuffle_sync(base, leader, mask=bits)
            rank = base + c.Int32(
                cute.arch.popc(bits & (c.Uint32(1) << lane) - c.Uint32(1))
            )
            if rank < s.cap:
                s.rows.store(own if c.const_expr(ee) else left, 2 * rank)
                s.rows.store(node if c.const_expr(ee) else right, 2 * rank + 1)
            else:
                s.status.store(c.Int32(5), 2)


@common_kernel
@cute.jit
def read_bounds(
    bounds: GMemRead[F32] | GMemReadWrite[F32], offset: int | Integer
) -> LocalTensor:
    (result,) = local_arrays(1, (6,))
    for k in c.range_constexpr(6):
        result[k] = bounds.load(offset + k)
    return result


@common_kernel
@cute.jit
def grid_inside(
    x: CuteTensorLike, ref: CuteTensorLike, r: float | Float
) -> bool | Boolean:
    ok = c.Boolean(True)
    for k in c.range_constexpr(6):
        ok = ok and abs(x[k] - ref[k]) <= r
    return ok


@common_kernel
@cute.jit
def grid_overlaps(
    x: CuteTensorLike, y: CuteTensorLike, pad: float | Float
) -> bool | Boolean:
    ok = c.Boolean(True)
    for k in c.range_constexpr(3):
        mag = max(
            1.0, max(max(abs(x[k]), abs(x[k + 3])), max(abs(y[k]), abs(y[k + 3])))
        )
        p = pad + 4e-06 * mag
        ok = ok and x[k] <= y[k + 3] + p and (y[k] <= x[k + 3] + p)
    return ok


@common_kernel
@cute.jit
def grid_emit(
    s: Scene,
    left: int | Integer,
    own: int | Integer,
    prim: int | Integer,
    child: int | Integer,
    nodes: GMemRead[I32] | None,
    dirty: bool | Boolean,
    ee: Constexpr[bool],
    box: Constexpr[bool],
) -> None:
    test = dirty
    if c.const_expr(nodes is not None):
        assert nodes is not None
        dirty_active = not dirty
        if dirty_active:
            test = nodes.load(child) != 0
    if test:
        inspect(s, left, own, prim, child, ee, box)


@common_kernel
@cute.jit
def grid_key(
    x: int | Integer, y: int | Integer, z: int | Integer, mask: int | Integer
) -> int | Integer:
    h = (
        c.Uint32(x >> 2) * c.Uint32(73856093)
        ^ c.Uint32(y >> 2) * c.Uint32(19349663)
        ^ c.Uint32(z >> 2) * c.Uint32(83492791)
    )
    return (
        c.Int32((h ^ h >> 16) << 6) & mask
        | c.Int32(z & 3) << 4
        | c.Int32(y & 3) << 2
        | x & 3
    )


@common_kernel
@cute.jit
def grid_addresses(
    nl: int | Integer, bins: int | Integer
) -> tuple[int | Integer, int | Integer, int | Integer, int | Integer]:
    groups = (nl + 31) // 32
    full = bins + 4 + bins * (32 if nl <= 65536 else 64)
    leaves = full + 16 * groups
    return (full, full + 8 * groups, leaves, leaves + 8 * nl)


@common_kernel
@cute.jit
def grid_store(
    work: GMemReadWrite[I32],
    at: int | Integer,
    b: CuteTensorLike,
    bits: int | Integer,
    base: int | Integer,
) -> None:
    for k in c.range_constexpr(3):
        work.store(b[k].bitcast(c.Int32), at + k)
        work.store(b[k + 3].bitcast(c.Int32), at + 4 + k)
    work.store(c.Int32(bits), at + 3)
    work.store(base, at + 7)


@common_kernel
@cute.jit
def grid_group(
    work: GMemReadWrite[I32],
    at: int | Integer,
    b: CuteTensorLike,
    bits: int | Integer,
    base: int | Integer,
    bins: int | Integer,
    spill: Constexpr[bool],
) -> None:
    lane = cute.arch.thread_idx()[0] % 32
    (result,) = local_arrays(1, (6,))
    for k in c.range_constexpr(6):
        v = b[k] if c.const_expr(k < 3) else -b[k]
        if bits & c.Uint32(1) << lane == 0:
            v = c.Float32(float("inf"))
        for j in c.range_constexpr(5):
            v = min(v, cute.arch.shuffle_sync_down(v, 16 >> j))
        result[k] = v if c.const_expr(k < 3) else -v
    if lane == 0:
        if c.const_expr(spill):
            group = work.load(bins)
        else:
            group = base // 32
        grid_store(work, at + group * 8, result, bits, base)


@common_kernel
@cute.jit
def grid_read(
    work: GMemRead[I32], at: int | Integer
) -> tuple[LocalTensor, int | Integer, int | Integer]:
    record = work.load((at,))
    (b,) = local_arrays(1, (6,))
    for k in c.range_constexpr(3):
        b[k] = record[k].bitcast(c.Float32)
        b[k + 3] = record[k + 4].bitcast(c.Float32)
    return (b, record[3], record[7])


@common_kernel
@cute.jit
def grid_overlap(win: CuteTensorLike, b: CuteTensorLike) -> bool | Boolean:
    ok = c.Boolean(True)
    for k in c.range_constexpr(3):
        ok = ok and win[k] <= b[k + 3] and (win[k + 3] >= b[k])
    return ok


@common_kernel
@cute.jit
def grid_emit_cells(
    s: CellQueue, win: CuteTensorLike, leaf: CuteTensorLike, prim: int | Integer
) -> None:
    head, links, counters, nx, ny, link_size = s
    lo, hi = local_arrays(2, (3,), c.Int32)
    for k in c.range_constexpr(3):
        lo[k] = c.Int32(max(win[k], leaf[k]))
        hi[k] = c.Int32(min(win[k + 3], leaf[k + 3]))
    n = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)
    at = counters.load((1, n))
    if at + n > link_size // 2:
        counters.store(c.Int32(1), 2)
    else:
        for z in c.range(lo[2], hi[2] + 1):
            for y in c.range(lo[1], hi[1] + 1):
                for x in c.range(lo[0], hi[0] + 1):
                    cell = x + nx * (y + ny * z)
                    links.store(prim, 2 * at)
                    links.store(head.load((cell, at)), 2 * at + 1)
                    at += 1


@common_kernel
@cute.jit
def grid_visit(
    s: Scene | CellQueue,
    work: GMemRead[I32],
    at: int | Integer,
    mesh: MeshQuery | None,
    win: CuteTensorLike,
    ee: Constexpr[bool],
    box: Constexpr[bool],
) -> None:
    leaf, prim, node = grid_read(work, at)
    if grid_overlap(win, leaf):
        if c.const_expr(mesh is not None):
            assert isinstance(s, Scene)
            assert mesh is not None
            items, integers, left, own, item, b, dirty, nodes = mesh
            if c.const_expr(ee):
                if node > own:
                    if eligible(items, item, prim, integers, True):
                        inspect(s, left, own, prim, node, True, False, b, leaf)
                elif c.const_expr(nodes is not None):
                    assert nodes is not None
                    if nodes.load(node) == 0 and eligible(
                        items, prim, item, integers, True
                    ):
                        inspect(s, prim, node, left, own, True, False, leaf, b)
            else:
                active = dirty
                if c.const_expr(nodes is not None):
                    assert nodes is not None
                    active = dirty or nodes.load(node) != 0
                if active and eligible(items, item, prim, integers, False):
                    inspect(s, left, own, prim, node, False, box, b, leaf)
        elif prim >= 0:
            assert not isinstance(s, Scene)
            grid_emit_cells(s, win, leaf, prim)


@common_kernel
@cute.jit
def grid_probe(
    s: Scene | CellQueue,
    work: GMemRead[I32],
    bins: int | Integer,
    cell: float | Float,
    leaves: int | Integer,
    nl: int | Integer,
    mesh: MeshQuery | None,
    win: CuteTensorLike,
    part: int | Integer,
    lane: int | Integer,
    ee: Constexpr[bool],
    box: Constexpr[bool],
    warps: Constexpr[int],
) -> bool | Boolean:
    wide = c.Boolean(False)
    lo, dim = local_arrays(2, (3,), c.Int32)
    for k in c.range_constexpr(3):
        r = 1.0 / cell
        low, high = (win[k] * r - 0.50001, win[k + 3] * r + 0.50001)
        if abs(low) <= 1048576.0 and abs(high) <= 1048576.0:
            lo[k] = c.Int32(cute.math.floor(low))
            dim[k] = c.Int32(cute.math.floor(high)) - lo[k] + 1
            wide = wide or dim[k] < 1 or dim[k] > 4
        else:
            wide = c.Boolean(True)
    if not wide:
        rx, ry = (1.0 / c.Float32(dim[0]), 1.0 / c.Float32(dim[1]))
        cells = dim[0] * dim[1] * dim[2]
        for base in c.range(part, cells, 32 * warps):
            i = base + lane * warps
            h, count = (c.Int32(0), c.Int32(0))
            if i < cells:
                yz = c.Int32((c.Float32(i) + 0.25) * rx)
                z = c.Int32((c.Float32(yz) + 0.25) * ry)
                h = grid_key(
                    lo[0] + i - yz * dim[0],
                    lo[1] + yz - z * dim[1],
                    lo[2] + z,
                    bins - 1,
                )
                count = min(64, work.load(h))
            end = count
            for level in c.range_constexpr(5):
                prior = cute.arch.shuffle_sync_up(end, 1 << level, mask_and_clamp=0)
                if lane >= 1 << level:
                    end += prior
            total = cute.arch.shuffle_sync(end, 31)
            origin = 64 * h + count - end
            for batch in c.range(0, total, 32):
                k = batch + lane
                owner = c.Int32(0)
                for level in c.range_constexpr(5):
                    step = 16 >> level
                    if k >= cute.arch.shuffle_sync(end, owner + step - 1):
                        owner += step
                slot = cute.arch.shuffle_sync(origin, owner) + k
                if k < total:
                    idx = c.Int32(0)
                    if nl <= 65536:
                        idx = work.load((bins + 4, slot))
                    else:
                        idx = work.load(bins + 4 + slot)
                    grid_visit(s, work, leaves + 8 * idx, mesh, win, ee, box)
    return wide


@common_kernel
@cute.jit
def grid_traverse(
    s: Scene | CellQueue,
    work: GMemRead[I32],
    bins: int | Integer,
    cell: float | Float,
    nl: int | Integer,
    mesh: MeshQuery | None,
    win: CuteTensorLike,
    part: int | Integer,
    lane: int | Integer,
    ee: Constexpr[bool],
    box: Constexpr[bool],
    incremental: Constexpr[bool],
    warps: Constexpr[int],
    group_only: Constexpr[bool],
) -> None:
    full, spill, leaves, changed = grid_addresses(nl, bins)
    nchanged = c.Int32(33)
    if c.const_expr(incremental):
        assert mesh is not None
        dirty = mesh[6]
        if not dirty:
            nchanged = work.load(bins + 1)
    sparse = nchanged <= 32
    wide = c.Boolean(True)
    if c.const_expr(not group_only):
        bins_active = bins != 0 and (not sparse)
        if bins_active:
            wide = grid_probe(
                s, work, bins, cell, leaves, nl, mesh, win, part, lane, ee, box, warps
            )
    n = (nl + 31) // 32 if wide else work.load(bins)
    if sparse:
        n = nchanged
    groups = full if wide else spill
    first = c.Int32(0)
    if c.const_expr(ee and (not incremental)):
        wide_active = wide
        if wide_active:
            assert mesh is not None
            items, item = (mesh[0], mesh[4])
            first = items.load(4 * item + 2)
    for offset in c.range(first + part, n, 32 * warps):
        i = offset + lane * warps
        base, live = (c.Int32(0), c.Uint32(0))
        hit = c.Boolean(False)
        if i < n:
            index = work.load(changed + 2 * i) if sparse else i
            at = groups + 8 * index
            bounds, mask, base = grid_read(work, at)
            live = c.Uint32(work.load(changed + 2 * i + 1) if sparse else mask)
            hit = grid_overlap(win, bounds)
        bits = c.Uint32(cute.arch.vote_ballot_sync(hit))
        while bits != 0:
            owner = first_lane(bits)
            bits = bits & bits - c.Uint32(1)
            start = cute.arch.shuffle_sync(base, owner)
            valid = cute.arch.shuffle_sync(live, owner)
            if valid & c.Uint32(1) << lane != 0:
                grid_visit(s, work, leaves + 8 * (start + lane), mesh, win, ee, box)
