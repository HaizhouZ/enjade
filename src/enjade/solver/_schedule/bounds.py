"""Swept mesh intervals and the final AABB and DOP tests shared by all search routes."""

from dataclasses import dataclass

import cutlass as c
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.backend import set_conditional
from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants, worker_kernel
from enjade.common.fields import Field
from enjade.common.views import local_arrays
from enjade.contact.views import block_any


@dataclass(frozen=True)
class Scene:
    bounds: cute.Tensor
    dop: cute.Tensor
    x: cute.Tensor
    step: cute.Tensor
    settings: cute.Tensor
    control: cute.Tensor
    size: cute.Tensor
    rows: cute.Tensor
    status: cute.Tensor
    cap: c.Int32
    slack: c.Float32


@cute.jit
def support(start, end, da, db, bend, box: c.Constexpr):
    if c.const_expr(box):
        eps = 2e-6 * (abs(start) + abs(end) + bend) + 1e-6
        lo = min(end, start + min(0.0, da) + min(0.0, db)) - eps
        hi = max(end, start + max(0.0, da) + max(0.0, db)) + eps
    else:
        lo = min(start, end) - bend
        hi = max(start, end) + bend
    return lo, hi


@cute.jit
def query_bounds(s, left, own, ee: c.Constexpr, box: c.Constexpr):
    b, = local_arrays(1, (6,))
    for k in c.range_constexpr(3):
        if c.const_expr(ee):
            b[k] = s.bounds[6 * own + k]
            b[k + 3] = s.bounds[6 * own + 3 + k]
        else:
            x, d = s.x[3 * left + k], s.step[4 * left + k]
            b[k], b[k + 3] = support(x, x + d, d, 0.0, s.step[4 * left + 3], box)
    return b


@cute.jit
def eligible(items, x, y, integers, ee: c.Constexpr):
    a, b = 4 * x, 4 * y
    left, right = items[a + 3], items[b + 3]
    group = left >> 2
    xa, xb = items[a], items[a + 1]
    ya, yb = items[b], items[b + 1]
    ok = (left & right & 3) == 1 and (group == 0 or group != (right >> 2)) and xa != ya and xa != yb
    if c.const_expr(ee):
        ok = ok and xb != ya and xb != yb
    else:
        ok = ok and xa != items[b + 2]
    nb = integers[Field.body_count]
    if ok and nb > 0:
        start = integers[Field.vertex_body]
        owner = integers[start + xa]
        other = integers[start + (yb if c.const_expr(ee) else items[b + 2])]
        if owner >= 0 and other >= 0:
            if owner == other and integers[start + ya] == owner:
                if integers[start + (xb if c.const_expr(ee) else yb)] == owner:
                    ok = c.Boolean(False)
            off = integers[Field.body_collision_filter]
            if off != 0:
                if integers[off + owner * nb + other] != 0:
                    ok = c.Boolean(False)
    return ok


@cute.jit
def first_lane(bits):
    return 31 - c.Int32(cute.arch.clz(bits & (~bits + c.Uint32(1))))


@cute.jit
def inspect(s, left, own, right, node, ee: c.Constexpr, box: c.Constexpr, source=None, leaf=None):
    pad = s.settings[1] + 2.0 * s.slack
    hit = c.Boolean(True)
    if c.const_expr(source is None):
        source = query_bounds(s, left, own, ee, box)
    for k in c.range_constexpr(3):
        lo, hi = source[k], source[k + 3]
        if c.const_expr(leaf is None):
            l, h = s.bounds[6 * node + k], s.bounds[6 * node + 3 + k]
        else:
            l, h = leaf[k], leaf[k + 3]
        scale = max(1.0, max(abs(lo), abs(hi)))
        if c.const_expr(ee):
            scale = max(scale, max(abs(l), abs(h)))
        p = pad + 1e-6 * scale
        hit = hit and not (lo > h + p or hi < l - p)
    if hit:
        for j in c.range_constexpr(6):
            if c.const_expr(ee):
                u = s.dop[12 * left + 2 * j]
                v = s.dop[12 * left + 2 * j + 1]
            else:
                r = 0 if c.const_expr(j < 4) else 1
                t = 1 if c.const_expr(j < 2) else 2
                sign = -1.0 if c.const_expr(j % 2) else 1.0
                a, b = s.x[3 * left + r], s.x[3 * left + t]
                da, db = s.step[4 * left + r], s.step[4 * left + t]
                bend = s.step[4 * left + 3]
                start = a + sign * b
                if c.const_expr(box):
                    u, v = support(start, start + da + sign * db, da, sign * db, bend, True)
                else:
                    x, y = a + da, b + db
                    u, v = support(start, x + sign * y, da, sign * db, 2.0 * bend, False)
                    f = 8e-6 * max(1.0, abs(a) + abs(b) + abs(x) + abs(y))
                    u -= f
                    v += f
            a0 = s.dop[12 * right + 2 * j]
            a1 = s.dop[12 * right + 2 * j + 1]
            hit = hit and not (u - 2.0 * pad > a1 or v + 2.0 * pad < a0)
        bits = c.Uint32(cute.arch.vote_ballot_sync(hit, cute.arch.activemask()))
        if hit:
            lane = cute.arch.thread_idx()[0] % 32
            leader = first_lane(bits)
            base = c.Int32(0)
            if lane == leader:
                base = cute.arch.atomic_add(s.size.iterator, c.Int32(cute.arch.popc(bits)))
            base = cute.arch.shuffle_sync(base, leader, mask=bits)
            rank = base + c.Int32(cute.arch.popc(bits & ((c.Uint32(1) << lane) - c.Uint32(1))))
            if rank < s.cap:
                s.rows[2 * rank] = own if c.const_expr(ee) else left
                s.rows[2 * rank + 1] = node if c.const_expr(ee) else right
            else:
                cute.arch.atomic_or(s.status.iterator + 2, c.Int32(5))


@cute.kernel
def _pairs(ee: c.Constexpr, box: c.Constexpr, bounds: cute.Tensor, dop: cute.Tensor,
           x: cute.Tensor, step: cute.Tensor, settings: cute.Tensor, control: cute.Tensor,
           size: cute.Tensor, rows: cute.Tensor, status: cute.Tensor, cap: c.Int32, slack: c.Float32,
           pairs: cute.Tensor, workers: c.Int32):
    s = Scene(bounds, dop, x, step, settings, control, size, rows, status, cap, slack)
    tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    if control[0] != 0:
        for row in range(tid, cute.size(pairs) // 4, 128 * workers):
            i = 4 * row
            inspect(s, pairs[i], pairs[i + 1], pairs[i + 2], pairs[i + 3], ee, box)


@cute.kernel
def _guard(box: c.Constexpr, x: cute.Tensor, step: cute.Tensor, settings: cute.Tensor,
           control: cute.Tensor, limits: cute.Tensor, nv: c.Int32, outcomes: cute.Tensor,
           pad: c.Float32, slack: c.Float32, handle: c.Int64):
    # Start at the last failing tile. A hit still requires complete coverage.
    tid = cute.arch.thread_idx()[0]
    cursor = SmemAllocator().allocate_tensor(c.Int32, cute.make_layout((1,)))
    if tid == 0:
        cursor[0] = outcomes[2]
    cute.arch.sync_threads()
    tile = cursor[0]
    failed = not (settings[1] + 2.0 * slack <= pad) or control[5] == 0
    visited = c.Int32(0)
    while not failed and visited < nv:
        i = tile + tid
        outside = c.Boolean(False)
        if i < nv:
            bend = step[4 * i + 3]
            for k in c.range_constexpr(3):
                p, d = x[3 * i + k], step[4 * i + k]
                lo, hi = support(p, p + d, d, 0.0, bend, box)
                outside = outside or not (cute.math.isfinite(p) and cute.math.isfinite(d)
                    and cute.math.isfinite(bend) and lo >= limits[6 * i + k]
                    and hi <= limits[6 * i + 3 + k])
        failed = block_any(outside)
        visited += 256
        if not failed:
            tile += 256
            if tile >= nv:
                tile = 0
    if tid == 0:
        outcomes[c.Int32(failed)] += 1
        outcomes[2] = tile
        if failed and visited == 256 and nv > 256:
            outcomes[3] += 1
        set_conditional(c.Uint64(handle), c.Uint32(failed))


pairs = worker_kernel(_pairs, 128, (False, False), (False, True), (True, False))


@variants((False,), (True,))
@kernel_launcher(_guard)
@cute.jit
def guard(*args):
    _guard(*args[:-1]).launch(grid=(1, 1, 1), block=(256, 1, 1), smem=4, stream=args[-1])


def aot_exports():
    return kernel_exports("schedule", pairs, guard)


def layout(name):
    if name in {"bounds", "dop", "x", "step", "settings", "limits", "previous", "changes", "cache"}:
        return 1, "f"
    return 1, "i64" if name == "stats" else "i"


def aot_arguments(function, choices):
    return tensor_arguments(function, choices, layout)
