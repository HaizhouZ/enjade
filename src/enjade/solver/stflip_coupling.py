"""Solid feedback and interface convergence for the ST-FLIP graph."""

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.backend import set_conditional
from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants, worker_kernel
from enjade.common.math import block_sum, dot
from enjade.common.views import local_arrays, view
from enjade.solver.mpm_stencil import lattice, lattice_pos
from enjade.model.body_math import quaternion_matrix
from enjade.solver._stflip_math import add, cross, norm, read, vec, write


@cute.kernel
def _shells(radius: cute.Tensor, ids: cute.Tensor, unit: cute.Tensor, local: cute.Tensor,
            owner: cute.Tensor, faces: cute.Tensor, offset: cutlass.Int32, workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(tid, cute.size(radius), workers * 128):
        for k in cutlass.range_constexpr(6):
            owner[6*i+k] = -2 - ids[i]
            for axis in cutlass.range_constexpr(3):
                local[18*i+3*k+axis] = radius[i] * cutlass.Float32((int(k < 3)*2-1) * int(k % 3 == axis))
        for j in cutlass.range_constexpr(24):
            faces[24*i+j] = offset + 6*i + unit[j]


@cute.kernel
def _boundary(now: cute.Tensor, local: cute.Tensor, owner: cute.Tensor, pose: cute.Tensor,
              x: cute.Tensor, start: cutlass.Int32, nv: cutlass.Int32, stride: cutlass.Int32,
              workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(start + tid, nv, workers * 128):
        b = owner[i]
        point = read(local, i - start)
        if b >= 0:
            R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
            if stride == 12:
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        R[j, k] = pose[12 * b + 3 + 3 * k + j]
            else:
                q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                for j in cutlass.range_constexpr(4):
                    q[j] = pose[stride * b + 3 + j]
                quaternion_matrix(q, R)
            for j in cutlass.range_constexpr(3):
                value = pose[stride * b + j]
                for k in cutlass.range_constexpr(3):
                    value += R[j, k] * point[k]
                now[3 * i + j] = value
        elif b == -1:
            write(now, i, point)
        else:
            write(now, i, point + read(x, -2 - b))


@cute.jit
def _spin(G, x, p, mass, nodes, h, torque):
    # The staggered APIC second moment is diagonal. Apply only spin,
    # with inertia about each axis equal to the other two moments.
    phase, = local_arrays(1)
    lattice(view(x, (3,), offset=3 * p), nodes - 1, h, 0.5, phase)
    for k in cutlass.range_constexpr(3):
        u, v = (k + 1) % 3, (k + 2) % 3
        inertia = 0.5 + phase[u] * (1.0 - phase[u]) + phase[v] * (1.0 - phase[v])
        omega = torque[k] / (mass[p] * h * h * inertia)
        cute.arch.atomic_add(G.iterator + 9*p + 3*v + u, omega)
        cute.arch.atomic_add(G.iterator + 9*p + 3*u + v, -omega)


@cute.kernel
def _particle_feedback(impulse: cute.Tensor, velocity: cute.Tensor, mass: cute.Tensor,
                       owner: cute.Tensor, now: cute.Tensor, x: cute.Tensor, G: cute.Tensor,
                       nodes: cutlass.Int32, h: cutlass.Float32, start: cutlass.Int32, n: cutlass.Int32, workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(tid, n, workers * 128):
        first = start + 6 * i
        p = -2 - owner[first]
        total, torque = vec(0, 0, 0), vec(0, 0, 0)
        for k in cutlass.range_constexpr(3):
            j = first + k
            a, b = read(impulse, j), read(impulse, j + 3)
            arm = (read(now, j) - read(now, j + 3)) * 0.5
            total += a + b
            torque += cross(arm, a - b)
        write(velocity, p, read(velocity, p) + total / mass[p])
        _spin(G, x, p, mass, nodes, h, torque)


@cute.kernel
def _feedback(impulse: cute.Tensor, velocity: cute.Tensor, mass: cute.Tensor, flags: cute.Tensor,
              first: cutlass.Int32, stop: cutlass.Int32, workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(first + tid, stop, workers * 128):
        if (flags[i] & 1) != 0 and mass[i] > 0:
            write(velocity, i, read(velocity, i) + read(impulse, i) * (cutlass.Float32(1) / mass[i]))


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
def _rigid(impulse: cute.Tensor, velocity: cute.Tensor, owner: cute.Tensor, weights: cute.Tensor,
           pose: cute.Tensor, rate: cute.Tensor, inverse: cute.Tensor, nv: cutlass.Int32, workers: cutlass.Int32):
    # Store the angular kick in the same Rdot predictor used by the 6D body step.
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for i in range(tid, nv, workers * 128):
        body = owner[i]
        if body >= 0 and weights[4 * i] > 0:
            kick = read(impulse, i)
            if dot(kick, kick) > 0:
                add(velocity, body, kick * weights[4 * i])
                q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                for k in cutlass.range_constexpr(4):
                    q[k] = pose[7 * body + 3 + k]
                quaternion_matrix(q, R)
                local = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                omega = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                for j in cutlass.range_constexpr(3):
                    local[j] = 0.
                    for k in cutlass.range_constexpr(3):
                        local[j] += R[k, j] * kick[k]
                torque = cross(vec(weights[4*i+1], weights[4*i+2], weights[4*i+3]), local.load())
                for j in cutlass.range_constexpr(3):
                    omega[j] = 0.
                    for k in cutlass.range_constexpr(3):
                        omega[j] += inverse[9 * body + 3 * j + k] * torque[k]
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        a, b = (k + 1) % 3, (k + 2) % 3
                        cute.arch.atomic_add(rate.iterator + 9 * body + 3 * j + k,
                                             R[j, a] * omega[b] - R[j, b] * omega[a])


@cute.kernel
def _material(stage: cutlass.Constexpr, impulse: cute.Tensor, now: cute.Tensor,
              ids: cute.Tensor, weights: cute.Tensor,
              samples: cute.Tensor, mask: cute.Tensor, grid: cute.Tensor, kicks: cute.Tensor, stats: cute.Tensor,
              status: cute.Tensor, x: cute.Tensor, velocity: cute.Tensor, mass: cute.Tensor,
              G: cute.Tensor, nodes: cutlass.Int32, start: cutlass.Int32, h: cutlass.Float32,
              workers: cutlass.Int32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    size = cute.size(grid)
    if cutlass.const_expr(stage == 1):
        # The transpose of the solid skin embedding. Keep the moment about
        # each node even for face interpolation, which snaps one coordinate.
        for i in range(tid, cute.size(ids) // 4, workers * 128):
            j = read(impulse, start + i)
            if dot(j, j) != 0:
                total = cutlass.Float32(0)
                for k in cutlass.range_constexpr(4):
                    at = 4 * i + k
                    if grid[ids[at]] > 0:
                        total += weights[at]
                if total > 0:
                    for k in cutlass.range_constexpr(4):
                        at = 4 * i + k
                        idx = ids[at]
                        if weights[at] > 0 and grid[idx] > 0:
                            q, = local_arrays(1)
                            lattice_pos(idx, nodes, h, q)
                            dv = j * (weights[at] / total / grid[idx])
                            add(kicks, idx, dv)
                            add(kicks, size + idx, cross(read(now, start + i) - q.load(), dv))
                else:
                    cute.arch.atomic_or(stats.iterator + 2, cutlass.Int32(8))
                    cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(256))
    else:
        # Collapse P2G's two trilinear centres and their two corners per
        # axis. The three nodal weights are (1-r, 1, r)/2.
        for p in range(tid, cute.size(mass), workers * 128):
            exposed = cutlass.Boolean(False)
            if cute.size(samples) > 0:
                slot = samples[p]
                if slot >= 0:
                    exposed = mask[slot] != 0
            r, = local_arrays(1)
            m = nodes - 1
            cell, valid = lattice(view(x, (3,), offset=3 * p), m, h, 0.5, r)
            if valid and not exposed:
                base = (cell // (m * m) * nodes + cell // m % m) * nodes + cell % m
                dv, spin = vec(0, 0, 0), vec(0, 0, 0)
                for t in cutlass.range_constexpr(27):
                    a, b, c = t // 9, t // 3 % 3, t % 3
                    idx = base + (a * nodes + b) * nodes + c
                    w = cutlass.Float32(0.125)
                    for axis in cutlass.range_constexpr(3):
                        if cutlass.const_expr((a, b, c)[axis] == 0):
                            w *= 1 - r[axis]
                        elif cutlass.const_expr((a, b, c)[axis] == 2):
                            w *= r[axis]
                    if cutlass.const_expr(stage == 0):
                        cute.arch.atomic_add(grid.iterator + idx, mass[p] * w)
                    else:
                        u = read(kicks, idx)
                        arm = vec(a, b, c) - r.load() - vec(.5, .5, .5)
                        dv += u * w
                        spin += (read(kicks, size + idx) + cross(arm * h, u)) * w
                if cutlass.const_expr(stage == 2):
                    write(velocity, p, read(velocity, p) + dv)
                    _spin(G, x, p, mass, nodes, h, spin * mass[p])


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
    r2 = block_sum(r2, scratch)
    j2 = block_sum(j2, scratch)
    dr2 = block_sum(dr2, scratch)
    proj = block_sum(proj, scratch)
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
    return vec(block_sum(v[0], scratch), block_sum(v[1], scratch),
               block_sum(v[2], scratch), cutlass.Float64)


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
    total = block_sum(total, scratch)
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
                value = block_sum(matrix[a, b], scratch)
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


shells = _launch(_shells)
boundary = _launch(_boundary)
particle_feedback = _launch(_particle_feedback)
feedback = _launch(_feedback)
relax = _launch(_relax)
rigid = _launch(_rigid)
affine = _launch(_affine)
material = worker_kernel(_material, 128, (0,), (1,), (2,))
control = _launch(_control, True)
centroid = _launch(_centroid, True)
balance = _launch(_balance, True)


def aot_exports():
    return kernel_exports("solver_stflip_coupling", shells, boundary, particle_feedback, feedback, relax, rigid, affine, material, control, centroid, balance)


def aot_arguments(function, choices):
    def layout(name):
        if name in {"flags", "faces", "unit", "slots", "owner", "ids", "samples", "mask", "stats", "status"}:
            return 1, "i"
        if name in {"state", "centroid"}:
            return 1, "d"
        return 1, "f"
    return tensor_arguments(function, choices, layout)
