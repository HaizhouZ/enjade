"""Free-surface ST-FLIP transfers and compact MAC-grid scheduling.

The integer view of each nine-word face stores its triangle at offset 5.
The active list doubles as component parents and particle bins in disjoint stages.
"""

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.common.math import dot
from enjade.solver._stflip_math import (
    at, center, count, cross, hit, index, poly, read, tile_count, unit, vec, weight, write,
)
from enjade.solver.pcg_vectors import reduce
from enjade.solver import _stflip_grid as grid, _stflip_particles as particles


@cute.jit
def _changed(g, i):
    x = read(g.cached, i)
    a, b = x - read(g.prev, i), x - read(g.now, i)
    if max(dot(a, a), dot(b, b)) > 0.04 * g.h * g.h:
        cute.arch.atomic_exch(g.dirty.iterator, cutlass.Int32(1))


@cute.jit
def _mark(g, cell):
    # Halo for transfers, smoothed normals and curvature differences.
    pad = 4 if g.sigma > 0 else 2
    x, y, z = cell % g.nx, cell // g.nx % g.ny, cell // (g.nx * g.ny)
    for c in range(max(z - pad, 0) // 4, min(z + pad, g.nz - 1) // 4 + 1):
        for b in range(max(y - pad, 0) // 4, min(y + pad, g.ny - 1) // 4 + 1):
            for a in range(max(x - pad, 0) // 8, min(x + pad, g.nx - 1) // 8 + 1):
                k = a + ((g.nx + 7) // 8) * (b + ((g.ny + 3) // 4) * c)
                if cute.arch.atomic_exch(g.tiles.iterator + 1 + k, cutlass.Int32(1)) == 0:
                    pos = cute.arch.atomic_add(g.tiles.iterator, cutlass.Int32(1))
                    g.tiles[1 + tile_count(g) + pos] = index(g, a * 8, b * 4, c * 4)


@cute.jit
def _clear(g, i):
    for a in cutlass.range_constexpr(6):
        g.cells[6 * i + a] = 0.0
    for a in cutlass.range_constexpr(27):
        g.faces[27 * i + a] = 0.0
    if g.vertical != 0:
        g.moments[i] = 0.0
        for a in cutlass.range_constexpr(4):
            g.field[4 * i + a] = 0.0
    if g.sigma > 0:
        g.color[i], g.curvature[i] = 0.0, 0.0
        write(g.normal, i, vec(0, 0, 0))


@cute.jit
def _bucket(g, i):
    x = min(15, cutlass.Int32(16.0 * g.x[3 * i] / g.bx))
    y = min(7, cutlass.Int32(8.0 * g.x[3 * i + 1] / g.by))
    z = min(7, cutlass.Int32(8.0 * g.x[3 * i + 2] / g.bz))
    return x + 16 * (y + 8 * z)


@cute.jit
def _prefix(order, lane):
    sums = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((1024,)))
    sums[lane] = order[lane]
    cute.arch.sync_threads()
    for level in cutlass.range_constexpr(10):
        d = 1 << level
        inc = sums[lane - d] if lane >= d else 0
        cute.arch.sync_threads()
        sums[lane] += inc
        cute.arch.sync_threads()
    order[lane] = sums[lane - 1] if lane > 0 else 0


@cute.jit
def _log(g, x, v, mass, particle: cutlass.Constexpr):
    momentum = v * mass
    torque = cross(x, v) * mass
    energy = cutlass.Float32(0) if g.k == 8 else 0.5 * mass * dot(v, v)
    potential = -mass * dot(x, vec(g.gx, g.gy, g.gz)) if cutlass.const_expr(particle) else cutlass.Float32(0)
    values = (energy, potential, momentum[0], momentum[1], momentum[2], torque[0], torque[1], torque[2])
    mask = cute.arch.activemask()
    for a in cutlass.range_constexpr(8):
        pos = 8 * g.k + a
        if mask == cutlass.Uint32(0xffffffff):
            reduce(values[a], g.ledger, pos)
        else:
            cute.arch.atomic_add(g.ledger.iterator + pos, values[a])


@cute.jit
def _grid_state(g, i):
    for a in cutlass.range_constexpr(3):
        f = 27 * i + 9 * a
        if g.faces[f] > 0:
            x = center(g, i) - unit(a) * (0.5 * g.h)
            speed = g.faces[f + 2] if g.k == 1 else g.faces[f + 3]
            _log(g, x, unit(a) * speed, 1000.0 * g.h * g.h * g.h * g.faces[f], False)


@cute.jit
def _occluded(g, p, q):
    link = g.head[at(g, (p + q) * 0.5)]
    blocked = cutlass.Boolean(False)
    while link >= 0 and not blocked:
        tri = read(g.tri, g.links[2 * link])
        blocked, _, _ = hit(p, q, read(g.prev, tri[0]), read(g.prev, tri[1]), read(g.prev, tri[2]))
        link = g.links[2 * link + 1]
    return blocked


@cute.jit
def _deposit(g, i, a, k):
    # A warp covers all four staggered stencils. Each octet restores the
    # quadrature weight removed by the thin-wall visibility test.
    x = read(g.x, i)
    p = x * (1.0 / g.h) + 0.5 + unit(a) * 0.5
    u, b, c = cutlass.Int32(p[0]) + (k & 1), cutlass.Int32(p[1]) + ((k >> 1) & 1), cutlass.Int32(p[2]) + (k >> 2)
    j = index(g, u, b, c)
    full = cutlass.Float32(0)
    if u < g.nx and b < g.ny and c < g.nz:
        full = weight(p - vec(u, b, c))
    w = full
    if g.nt != 0 and g.balanced != 0:
        if full != 0:
            if _occluded(g, x, center(g, j) - unit(a) * (0.5 * g.h)):
                w = 0.0
        total = w
        for level in cutlass.range_constexpr(3):
            full += cute.arch.shuffle_sync_bfly(full, 4 >> level)
            total += cute.arch.shuffle_sync_bfly(total, 4 >> level)
        if total > 0:
            w *= full / total
    if w != 0:
        vol = g.dp / g.h
        w *= (35.0 / 16.0) * poly(-g.lag[i] / g.dt - 0.5) * vol * vol * vol
        if a == 3:
            cute.arch.atomic_add(g.cells.iterator + 6 * j, w)
            if g.vertical != 0:
                cute.arch.atomic_add(g.moments.iterator + j, (x[2] - center(g, j)[2]) * w)
        else:
            offset = 27 * j + 9 * a
            cute.arch.atomic_add(g.faces.iterator + offset, w)
            cute.arch.atomic_add(g.faces.iterator + offset + 1, w * g.v[3 * i + a])


_GRID = {
    "smooth_phase": grid.smooth_phase, "normals": grid.normals, "curvature": grid.curvature,
    "tension": grid.tension, "columns": grid.columns, "surface_height": grid.surface_height,
    "hydrostatic": grid.hydrostatic, "diffuse": grid.diffuse, "apply_velocity": grid.apply_velocity,
    "normalize": grid.normalize, "project": grid.project, "system_rhs": grid.system_rhs,
    "clear": _clear, "grid_state": _grid_state,
}
_SAMPLES = ("advect", "solve", "shift", "move_samples", "export_samples")
_PARTICLE = ("histogram", "permute", "mark", "bin_water", *_SAMPLES)
_STAGES = ("components", "sum_sealed", "gauge", "begin", "changed", "invalidate", "remember", "prefix",
           "particles_state", "deposit", "latch", *_GRID, *_PARTICLE)


@cute.kernel
def _transport(op: cutlass.Constexpr,
               x: cute.Tensor, v: cute.Tensor, render: cute.Tensor, lag: cute.Tensor,
               prev: cute.Tensor, now: cute.Tensor, impulse: cute.Tensor, tri: cute.Tensor,
               faces: cute.Tensor, face_ids: cute.Tensor, cells: cute.Tensor, stats: cute.Tensor,
               sums: cute.Tensor, active: cute.Tensor, head: cute.Tensor, links: cute.Tensor,
               air: cute.Tensor, tmp: cute.Tensor, normal: cute.Tensor, color: cute.Tensor,
               curvature: cute.Tensor, tiles: cute.Tensor, ledger: cute.Tensor, moments: cute.Tensor,
               field: cute.Tensor, warm: cute.Tensor, cached: cute.Tensor, dirty: cute.Tensor,
               order: cute.Tensor, multiplier: cute.Tensor, status: cute.Tensor,
               n: cutlass.Int32, nx: cutlass.Int32, ny: cutlass.Int32, nz: cutlass.Int32,
               nt: cutlass.Int32, nv: cutlass.Int32, seed: cutlass.Int32,
               sparse: cutlass.Int32, sorted_ids: cutlass.Int32, vertical: cutlass.Int32,
               balanced: cutlass.Int32, cache: cutlass.Int32, warm_start: cutlass.Int32,
               dt: cutlass.Float32, h: cutlass.Float32, dp: cutlass.Float32, radius: cutlass.Float32,
               flip: cutlass.Float32, gamma: cutlass.Float32, eta: cutlass.Float32,
               bx: cutlass.Float32, by: cutlass.Float32, bz: cutlass.Float32,
               gx: cutlass.Float32, gy: cutlass.Float32, gz: cutlass.Float32,
               nu: cutlass.Float32, sigma: cutlass.Float32, theta: cutlass.Float32,
               hysteresis: cutlass.Float32, wet_speed: cutlass.Float32, air_density: cutlass.Float32,
               slip: cutlass.Float32, k: cutlass.Int32, workers: cutlass.Int32):
    g = transport.arguments(
        None, x, v, render, lag, prev, now, impulse, tri, faces, face_ids, cells, stats,
        sums, active, head, links, air, tmp, normal, color, curvature, tiles, ledger,
        moments, field, warm, cached, dirty, order, multiplier, status, n, nx, ny, nz,
        nt, nv, seed, sparse, sorted_ids, vertical, balanced, cache, warm_start,
        dt, h, dp, radius, flip, gamma, eta, bx, by, bz, gx, gy, gz, nu, sigma, theta,
        hysteresis, wet_speed, air_density, slip, k, workers, None,
    )
    lane, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    tid, threads = block * 128 + lane, workers * 128
    if cutlass.const_expr(op == "begin"):
        stats[0], stats[1], stats[3] = 0, 0, stats[3] + 1
        for i in cutlass.range_constexpr(4, 9):
            sums[i] = 0.0
    if cutlass.const_expr(op == "latch"):
        failed = stats[2] != 0
        for i in cutlass.range_constexpr(4, 9):
            failed = failed or not cute.math.isfinite(sums[i])
        if failed:
            cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(256))
    if cutlass.const_expr(op == "changed"):
        for i in range(tid, nv, threads):
            _changed(g, i)
    if cutlass.const_expr(op == "invalidate"):
        if dirty[0] != 0:
            for i in range(tid, nv, threads):
                write(cached, i, read(prev, i))
            for i in range(tid, count(g), threads):
                head[i] = -1
    if cutlass.const_expr(op == "remember"):
        if dirty[0] != 0:
            dirty[1], dirty[0] = stats[1], 0
        else:
            stats[1] = dirty[1]
    if cutlass.const_expr(op == "prefix"):
        _prefix(order, lane)
    if cutlass.const_expr(op == "particles_state"):
        for i in range(tid, nv if k == 8 else n, threads):
            if k == 8:
                _log(g, read(now, i), read(impulse, i), cutlass.Float32(1), False)
            else:
                _log(g, read(x, i), read(v, i), 1000.0 * dp * dp * dp, True)
    if cutlass.const_expr(op == "deposit"):
        for particle in range(tid // 32, n, threads // 32):
            i = order[1024 + particle] if sorted_ids != 0 else particle
            _deposit(g, i, lane // 8 % 4, lane % 8)
    if cutlass.const_expr(op in _PARTICLE):
        for particle in range(tid, n, threads):
            if cutlass.const_expr(op == "histogram"):
                cute.arch.atomic_add(order.iterator + _bucket(g, particle), cutlass.Int32(1))
            if cutlass.const_expr(op == "permute"):
                pos = cute.arch.atomic_add(order.iterator + _bucket(g, particle), cutlass.Int32(1))
                order[1024 + pos] = particle
            if cutlass.const_expr(op == "mark"):
                _mark(g, at(g, read(x, particle)))
            if cutlass.const_expr(op == "bin_water"):
                particles.bin_water(g, particle)
            if cutlass.const_expr(op in _SAMPLES):
                i = order[1024 + particle] if sorted_ids != 0 else particle
                if cutlass.const_expr(op == "advect"):
                    particles.advect(g, i)
                if cutlass.const_expr(op in ("solve", "shift")):
                    particles.shift(g, i, op == "solve")
                if cutlass.const_expr(op == "move_samples"):
                    particles.move_samples(g, i)
                if cutlass.const_expr(op == "export_samples"):
                    particles.export_samples(g, i)
    if cutlass.const_expr(op in ("components", "sum_sealed", "gauge")):
        grid.connected(g, tid, threads, op)
    if cutlass.const_expr(op in _GRID):
        size = count(g)
        end = tiles[0] if sparse != 0 else (size + 127) // 128
        for tile in range(block, end, workers):
            i = tile * 128 + lane
            if sparse != 0:
                base = tiles[1 + tile_count(g) + tile]
                dx, dy, dz = lane % 8, lane // 8 % 4, lane // 32
                i = size
                if base % nx + dx < nx and base // nx % ny + dy < ny:
                    i = base + index(g, dx, dy, dz)
            if i < size:
                _GRID[op](g, i)


@variants(*((stage,) for stage in _STAGES))
@kernel_launcher(_transport)
@cute.jit
def transport(*args):
    threads = 128
    if cutlass.const_expr(args[0] == "prefix"):
        threads = 1024
    if cutlass.const_expr(args[0] in ("begin", "latch", "remember")):
        threads = 1
    _transport(*args[:-1]).launch(grid=(args[-2], 1, 1), block=(threads, 1, 1), stream=args[-1])


def aot_exports():
    return kernel_exports("solver_stflip_transport", transport)


def aot_arguments(function, choices):
    integers = {"tri", "face_ids", "stats", "active", "head", "links", "tiles", "dirty", "order", "status"}
    return tensor_arguments(function, choices, lambda name: (1, "i" if name in integers else "f"))
