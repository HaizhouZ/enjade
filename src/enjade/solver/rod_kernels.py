"""Cosserat section assembly, rotation update and contact projection."""

from typing import Optional

import cutlass
from cutlass import Float32 as S, Float64 as F, Int32 as I, cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel
from enjade.common.math import cross, dot
from enjade.solver.rod_pcg import _section_sum


@cute.extern(name="__nv_hypot", overloaded=False)
def _hypot(x: F, y: F) -> F:
    ...


@cute.jit
def _vec():
    v = cute.make_rmem_tensor(cute.make_layout((3,)), F)
    v.fill(0)
    return v


@cute.jit
def _read(x, start):
    v = _vec()
    for i in cutlass.range_constexpr(3):
        v[i] = F(x[start + i])
    return v


@cute.jit
def _write(x, start, v):
    for i in cutlass.range_constexpr(3):
        x[start + i] = x.element_type(v[i])


@cute.jit
def _mat():
    return cute.make_rmem_tensor(cute.make_layout((3, 3)), F)


@cute.jit
def _rotation(x, start):
    r = _mat()
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            r[i, j] = x[start + 3 * i + j]
    return r


@cute.jit
def _write_rotation(x, start, r):
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            x[start + 3 * i + j] = r[i, j]


@cute.jit
def _scale(a, s):
    v = _vec()
    for j in cutlass.range_constexpr(3):
        v[j] = a[j] * s
    return v


@cute.jit
def _add(a, b, sign: cutlass.Constexpr = 1):
    v = _vec()
    for j in cutlass.range_constexpr(3):
        v[j] = a[j] + sign * b[j]
    return v


@cute.jit
def _cross(a, b):
    v = _vec()
    cross(a, b, v)
    return v


@cute.jit
def _mag(a):
    return cute.math.sqrt(dot(a, a))


@cute.jit
def _unit(a):
    return _scale(a, F(1) / max(F(1e-30), _mag(a)))


@cute.jit
def _transpose(a):
    r = _mat()
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            r[i, j] = a[j, i]
    return r


@cute.jit
def _mv(a, b):
    v = _vec()
    for i in cutlass.range_constexpr(3):
        v[i] = a[i, 0] * b[0] + a[i, 1] * b[1] + a[i, 2] * b[2]
    return v


@cute.jit
def _mm(a, b):
    r = _mat()
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            r[i, j] = a[i, 0] * b[0, j] + a[i, 1] * b[1, j] + a[i, 2] * b[2, j]
    return r


@cute.jit
def _hat(w):
    r = _mat()
    for i in cutlass.range_constexpr(3):
        r[i, i] = F(0)
        r[i, (i + 1) % 3] = -w[(i + 2) % 3]
        r[i, (i + 2) % 3] = w[(i + 1) % 3]
    return r


@cute.jit
def _rodrigues(w, first, second):
    skew = _hat(w)
    sq = _mm(skew, skew)
    r = _mat()
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            r[i, j] = F(int(i == j)) + skew[i, j] * first + sq[i, j] * second
    return r


@cute.jit
def _expmap(w):
    t = _mag(w)
    a, b = F(1), F(0.5)
    if t >= F(1e-7):
        a = cute.math.sin(t) / t
        b = (F(1) - cute.math.cos(t)) / (t * t)
    return _rodrigues(w, a, b)


@cute.jit
def _logmap(r, status):
    v = _vec()
    for i in cutlass.range_constexpr(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        v[i] = (r[k, j] - r[j, k]) * 0.5
    s = _mag(v)
    t = cute.math.atan2(s, (r[0, 0] + r[1, 1] + r[2, 2] - 1.0) * 0.5)
    if t > F(3.14159) or not cute.math.isfinite(t):
        cute.arch.atomic_or(status.iterator, I(1))
    return _scale(v, F(1) if s < F(1e-12) else t / s)


@cute.jit
def _jinv(w):
    t = _mag(w)
    b = F(1.0 / 12.0) + t * t / 720.0
    if t >= F(0.001):
        b = (1.0 - 0.5 * t / cute.math.tan(0.5 * t)) / (t * t)
    return _rodrigues(w, F(-0.5), b)


@cute.jit
def _segment(trial, e, status):
    left = _rotation(trial, 18 * e + 3)
    right = _rotation(trial, 18 * e + 21)
    v = _add(_read(trial, 18 * e + 18), _read(trial, 18 * e), -1)
    u = _logmap(_mm(_transpose(left), right), status)
    mid = _transpose(_mm(left, _expmap(_scale(u, 0.5))))
    return left, v, u, mid


@cute.kernel
def _section_load(commands: cute.Tensor, props: cute.Tensor, load: cute.Tensor,
                  gx: F, gy: F, gz: F, workers: I):
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for i in range(tid, cute.size(load)//6, workers*128):
        for j in cutlass.range_constexpr(3):
            load[6*i+j] = commands[6*i+j]+props[15*i]*(gx, gy, gz)[j]
            load[6*i+3+j] = commands[6*i+3+j]


@cute.jit
def _strand_id(limits, i):
    lo, hi = I(0), cute.size(limits)//3
    while lo < hi:
        mid = (lo+hi)//2
        if i >= I(limits[3*mid+1]):
            lo = mid+1
        else:
            hi = mid
    return lo


@cute.kernel
def _tube(limits: cute.Tensor, props: cute.Tensor, basis: cute.Tensor, ring: cute.Tensor,
          faces: cute.Tensor, masses: cute.Tensor, flags: cute.Tensor, thickness: cute.Tensor,
          k: I, first: I, workers: I):
    """Generate the initial closed contact tubes."""
    tid = first+128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for v in range(tid, cute.size(masses), workers*128):
        i, j = v//k, v%k
        s = _strand_id(limits, i)
        start, end = I(limits[3*s])*k, (I(limits[3*s+1])-1)*k
        radius = limits[3*s+2]
        for axis in cutlass.range_constexpr(3):
            ring[3*v+axis] = 0.98*radius*basis[3*j+axis]
        masses[v] = S(props[15*i]/F(k))
        flags[v] = I(props[15*i+5] == 0.0)
        thickness[v] = S(0.02*radius)
        # Two unused fan corners per preceding strand.
        row = 6*(v-2*s)
        if v < end:
            b = i*k+(j+1)%k
            faces[row], faces[row+1], faces[row+2] = v, b, b+k
            faces[row+3], faces[row+4], faces[row+5] = v, b+k, v+k
        elif j < k-2:
            faces[row], faces[row+1], faces[row+2] = start, start+j+2, start+j+1
            faces[row+3], faces[row+4], faces[row+5] = end, end+j+1, end+j+2


@cute.jit
def _edge(col, trial, props, rest, status, i, e, side, lane, length):
    left, v, u, mid = _segment(trial, e, status)
    s = _mm(mid, _hat(v))
    g = _mm(_jinv(u), _transpose(left))
    t = _mag(u)
    scale = F(-0.125) if t < F(1e-7) else -0.5 * cute.math.tan(0.25 * t) / t
    h = _hat(_mv(left, u))
    other = _mat()
    for j in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            eye = F(int(j == k))
            h[j, k] = 0.5 * eye + h[j, k] * scale
            other[j, k] = eye - h[j, k]
    sh, alt = _mm(s, h), _mm(s, other)
    shear = _add(_mv(mid, v), _scale(_read(rest, 6 * e), length), -1)
    bend = _add(u, _scale(_read(rest, 6 * e + 3), length), -1)
    active = lane < 6 or (lane // 6 == side + 1 and props[15 * (2 * e + 1 - i) + 5] == 0)
    right_end = side == 0 if lane < 6 else side == 1
    sign = F(1) if right_end else F(-1)
    mode = lane % 6
    for k in cutlass.range_constexpr(3):
        js, jb = F(0), F(0)
        # Keep all row accesses static so the local 3x3 matrices stay in registers.
        for c in cutlass.range_constexpr(3):
            if mode == c:
                js = sign * mid[k, c]
            if mode == c + 3:
                js = sh[k, c] if right_end else alt[k, c]
                jb = sign * g[k, c]
        ds = -shear[k] if lane == 18 else (js if active else F(0))
        db = -bend[k] if lane == 18 else (jb if active else F(0))
        ds = ds * props[15 * i + 6 + k] / length
        db = db * props[15 * i + 9 + k] / length
        for j in cutlass.range_constexpr(6):
            col[j] += cute.arch.shuffle_sync(js, j) * ds
            if cutlass.const_expr(j >= 3):
                col[j] += cute.arch.shuffle_sync(jb, j) * db


@cute.kernel
def _assemble(coupled: cutlass.Constexpr, matrix: cute.Tensor, props: cute.Tensor,
              nodes: cute.Tensor, trial: cute.Tensor, rest: cute.Tensor, load: cute.Tensor,
              status: cute.Tensor, ring: Optional[cute.Tensor], lever: Optional[cute.Tensor],
              q: Optional[cute.Tensor], target: Optional[cute.Tensor], force: Optional[cute.Tensor],
              layout: Optional[cute.Tensor], grid: cutlass.Boolean,
              dt: F, n: I, k: I, workers: I):
    # Each warp holds an augmented 6x19 block, one column per lane.
    lane = cute.arch.thread_idx()[0] % 32
    for i in range(2 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0] // 32, n, 2 * workers):
        col = cute.make_rmem_tensor(cute.make_layout((6,)), F)
        col.fill(0)
        pin = props[15 * i + 5] != 0
        y = _rotation(trial, 18 * i + 3)
        if pin:
            for j in cutlass.range_constexpr(6):
                col[j] = F(I(lane == j))
        else:
            m = props[15 * i] / (dt * dt)
            r = _rotation(nodes, 18 * i + 3)
            inertia = _read(props, 15 * i + 1)
            weighted = _mat()
            for j in cutlass.range_constexpr(3):
                for c in cutlass.range_constexpr(3):
                    weighted[j, c] = r[j, c] * inertia[c]
            w = _mm(weighted, _transpose(r))
            omega = _read(nodes, 18 * i + 15)
            torque = _add(_read(load, 6 * i + 3), _cross(omega, _mv(w, omega)), -1)
            alpha = _mv(_transpose(r), torque)
            for j in cutlass.range_constexpr(3):
                alpha[j] /= inertia[j]
            phi = _logmap(_mm(y, _transpose(r)), status)
            dx = _add(_read(nodes, 18 * i), _read(trial, 18 * i), -1)
            dx = _add(_scale(_add(dx, _scale(_read(nodes, 18 * i + 12), dt)), m), _read(load, 6 * i))
            dw = _add(_scale(_add(omega, _scale(_mv(r, alpha), dt)), dt), phi, -1)
            jac = _jinv(phi)
            a = _mm(_transpose(jac), w)
            for j in cutlass.range_constexpr(3):
                for c in cutlass.range_constexpr(3):
                    a[j, c] *= F(1) / (dt * dt)
            drot, rhs = _mm(a, jac), _mv(a, dw)
            if cutlass.const_expr(coupled):
                # Replace the collision sample inertia exactly once.
                base = layout[0] if grid else 0
                total, moment = _vec(), _vec()
                for j in range(i * k + lane, (i + 1) * k, 32):
                    v = _read(force, 3 * (base + j))
                    for c in cutlass.range_constexpr(3):
                        v[c] -= F(target[3 * j + c] - q[3 * j + c]) * (m / F(k))
                    torque = _cross(_mv(y, _read(ring, 3 * j)), v)
                    for c in cutlass.range_constexpr(3):
                        total[c] += v[c]
                        moment[c] += torque[c]
                for j in cutlass.range_constexpr(3):
                    dx[j] += _section_sum(total[j])
                    rhs[j] += _section_sum(moment[j])
            for j in cutlass.range_constexpr(3):
                col[j] = dx[j] if lane == 18 else (m if lane == j else F(0))
                if lane == 18:
                    col[3 + j] = rhs[j]
                for c in cutlass.range_constexpr(3):
                    if lane == 3 + c:
                        col[3 + j] = drot[j, c]
            for side in range(2):
                e = i + side - 1
                if e >= 0 and e + 1 < n:
                    length = props[15 * e + 4]
                    if length > 0:
                        _edge(col, trial, props, rest, status, i, e, side, lane, length)
        if cutlass.const_expr(coupled):
            if lane == 0:
                matrix[121 * i + 114] = F(0) if pin else props[15 * i] / (dt * dt * F(k))
            for j in range(i * k + lane, (i + 1) * k, 32):
                _write(lever, 3 * j, _mv(y, _read(ring, 3 * j)))
        if lane < 19:
            for j in cutlass.range_constexpr(6):
                matrix[121 * i + 19 * j + lane] = col[j]


@cute.kernel
def _retract(mixed: cutlass.Constexpr, props: cute.Tensor, trial: cute.Tensor,
             work: cute.Tensor, status: cute.Tensor, n: I, workers: I):
    tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 64 * workers):
        if props[15 * i + 5] == 0:
            dx, dw = _vec(), _vec()
            for j in cutlass.range_constexpr(3):
                dx[j] = F(work[114 * i + 19 * j + 12])
                dw[j] = F(work[114 * i + 19 * (j + 3) + 12])
            scale = F(0.5) / max(F(0.5), _mag(dw))
            pos = _add(_read(trial, 18 * i), _scale(dx, scale))
            rot = _mm(_expmap(_scale(dw, scale)), _rotation(trial, 18 * i + 3))
            _write(trial, 18 * i, pos)
            _write_rotation(trial, 18 * i + 3, rot)
            if not cute.math.isfinite(dot(pos, pos) + dot(dw, dw)):
                cute.arch.atomic_or(status.iterator, I(4))


@cute.kernel
def _predict(props: cute.Tensor, nodes: cute.Tensor, load: cute.Tensor, ring: cute.Tensor,
             q: cute.Tensor, velocity: cute.Tensor, gravity: cute.Tensor, dt: F, n: I, k: I, workers: I):
    tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n * k, 128 * workers):
        a = i // k
        pos = _read(nodes, 18 * a)
        rot = _rotation(nodes, 18 * a + 3)
        if props[15 * a + 5] == 0:
            pos = _add(_add(pos, _scale(_read(nodes, 18 * a + 12), dt)),
                       _scale(_read(load, 6 * a), dt * dt / props[15 * a]))
            rot = _mm(_expmap(_scale(_read(nodes, 18 * a + 15), dt)), rot)
        marker = _add(pos, _mv(rot, _read(ring, 3 * i)))
        v = _scale(_add(marker, _read(q, 3 * i), -1), F(1) / dt)
        # The shared vertex predictor adds the gravity increment later.
        _write(velocity, 3 * i, _add(v, _scale(_read(gravity, 0), dt), -1))


@cute.jit
def _frame(i, k, ring, q, delta, offset, status, moved: cutlass.Constexpr):
    a, b, center = _vec(), _vec(), _vec()
    for t in range(k):
        j = k * i + t
        v = _read(q, 3 * (offset + j))
        if cutlass.const_expr(moved):
            v = _add(v, _read(delta, 3 * (offset + j)))
        for axis in cutlass.range_constexpr(3):
            center[axis] += v[axis]
            a[axis] += v[axis] * ring[3 * j]
            b[axis] += v[axis] * ring[3 * j + 1]
    c = _unit(_cross(a, b))
    u = _unit(_add(a, _cross(b, c)))
    v = _cross(c, u)
    if _mag(v) < F(0.99):
        cute.arch.atomic_or(status.iterator + (2 if cutlass.const_expr(moved) else 0), I(32))
    rot = _mat()
    for j in cutlass.range_constexpr(3):
        rot[j, 0] = u[j]
        rot[j, 1] = v[j]
        rot[j, 2] = c[j]
    return _scale(center, F(1) / F(k)), rot


@cute.kernel
def _fit(props: cute.Tensor, trial: cute.Tensor, ring: cute.Tensor, q: cute.Tensor,
         status: cute.Tensor, n: I, k: I, workers: I):
    tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 64 * workers):
        if props[15 * i + 5] == 0:
            center, rot = _frame(i, k, ring, q, q, 0, status, False)
            _write(trial, 18 * i, center)
            _write_rotation(trial, 18 * i + 3, rot)


@cute.kernel
def _commit(props: cute.Tensor, nodes: cute.Tensor, trial: cute.Tensor, rest: cute.Tensor,
            status: cute.Tensor, contact: cute.Tensor, coupled: cutlass.Boolean, dt: F, n: I, workers: I):
    tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 64 * workers):
        accepted = cutlass.Boolean(True)
        if coupled:
            accepted = contact[2] == 0
        if accepted:
            dx = _add(_read(trial, 18 * i), _read(nodes, 18 * i), -1)
            dw = _logmap(_mm(_rotation(trial, 18 * i + 3),
                             _transpose(_rotation(nodes, 18 * i + 3))), status)
            for j in cutlass.range_constexpr(12):
                nodes[18 * i + j] = trial[18 * i + j]
            _write(nodes, 18 * i + 12, _scale(dx, F(1) / dt))
            _write(nodes, 18 * i + 15, _scale(dw, F(1) / dt))
            length = props[15 * i + 4]
            if length > 0:
                left, v, u, mid = _segment(trial, i, status)
                shear = _scale(_mv(mid, v), F(1) / length)
                bend = _scale(u, F(1) / length)
                limit = _read(props, 15 * i + 12)
                z = shear[2] - rest[6 * i + 2]
                if limit[0] > 0:
                    rest[6 * i + 2] += z - min(limit[0], max(-limit[0], z))
                b = _add(bend, _read(rest, 6 * i + 3), -1)
                norm = _hypot(b[0], b[1])
                if limit[1] > 0 and norm > limit[1]:
                    for j in cutlass.range_constexpr(2):
                        rest[6 * i + 3 + j] += b[j] * (1.0 - limit[1] / norm)
                if limit[2] > 0:
                    rest[6 * i + 5] += b[2] - min(limit[2], max(-limit[2], b[2]))


@cute.kernel
def _latch(status: cute.Tensor, contact: cute.Tensor, workers: I):
    if status[0] != 0:
        cute.arch.atomic_or(contact.iterator + 2, I(128))


@cute.kernel
def _motion(ring: cute.Tensor, anchor: cute.Tensor, delta: cute.Tensor,
            status: cute.Tensor, offset: I, n: I, k: I, workers: I):
    tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 64 * workers):
        center, rot = _frame(i, k, ring, anchor, delta, offset, status, True)
        for j in range(i * k, (i + 1) * k):
            xyz = 3 * (offset + j)
            p = _add(center, _mv(rot, _read(ring, 3 * j)))
            _write(delta, xyz, _add(p, _read(anchor, xyz), -1))


@cute.kernel
def _caps(cap: cute.Tensor, offset: I, n: I, k: I, workers: I):
    tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 64 * workers):
        bound = S(1)
        for j in range(k):
            bound = min(bound, cap[offset + i * k + j])
        for j in range(k):
            cap[offset + i * k + j] = bound


@cute.kernel
def _rows(count: cute.Tensor, columns: cute.Tensor, values: cute.Tensor, packed: cute.Tensor,
          cols: I, stride: I, offset: I, n: I, k: I, workers: I):
    tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 64 * workers):
        base = cols + 9 + stride * (offset + i * k)
        total = S(0)
        for j in range(k):
            total += packed[base + stride * j]
            packed[base + stride * j] = S(0)
        packed[base] = total
    rows = count[0]
    first, last = stride * offset, stride * (offset + n * k)
    for r in range(tid, rows, 64 * workers):
        a, b = columns[2 * r], columns[2 * r + 1]
        if a < 0 and b == a - 7:
            # Indirect grid rows may contain multiple markers from one section.
            base = ~a
            for j in range(14):
                c = columns[base + j]
                if c >= first and c < last and values[j * rows + r] != 0:
                    c -= (c - first) % (stride * k)
                    columns[base + j] = c
                    l = I(0)
                    while l < j:
                        if columns[base + l] == c:
                            values[l * rows + r] += values[j * rows + r]
                            values[j * rows + r] = F(0)
                            l = j
                        l += 1
        else:
            if a >= first and a < last:
                a -= (a - first) % (stride * k)
                columns[2 * r] = a
            if b >= first and b < last:
                b -= (b - first) % (stride * k)
                columns[2 * r + 1] = b
            if a == b and a >= first and a < last:
                values[r] += values[7 * rows + r]
                values[7 * rows + r] = F(0)


@cute.kernel
def _pair_rows(count: cute.Tensor, columns: cute.Tensor, coeffs: cute.Tensor,
               offset: I, n: I, k: I, workers: I):
    """Fold both signed pair endpoints onto the section before LP normalization."""
    tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for r in range(tid, count[0], 64 * workers):
        for h in cutlass.range_constexpr(2):
            j = 2 * r + h
            c = columns[j]
            if offset <= c and c < offset + n * k:
                columns[j] = c - (c - offset) % k
        if columns[2*r] == columns[2*r+1]:
            coeffs[2*r] += coeffs[2*r+1]
            coeffs[2*r+1] = S(0)


@cute.kernel
def _accept(unit: cute.Tensor, stride: I, offset: I, n: I, k: I, workers: I):
    tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 64 * workers):
        for j in range(1, k):
            unit[stride * (offset + i * k + j)] = unit[stride * (offset + i * k)]


@cute.kernel
def _feedback(force: cute.Tensor, nodes: cute.Tensor, q: cute.Tensor, props: cute.Tensor,
              n: I, k: I, workers: I):
    tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for i in range(tid, n, 128 * workers):
        if props[15 * i + 5] == 0:
            impulse, torque = _vec(), _vec()
            for a in range(i * k, (i + 1) * k):
                f = _read(force, 3 * a)
                t = _cross(_add(_read(q, 3 * a), _read(nodes, 18 * i), -1), f)
                for j in cutlass.range_constexpr(3):
                    impulse[j] += f[j]
                    torque[j] += t[j]
            rot = _rotation(nodes, 18 * i + 3)
            angular = _mv(_transpose(rot), torque)
            for j in cutlass.range_constexpr(3):
                angular[j] /= props[15 * i + 1 + j]
                nodes[18 * i + 12 + j] += impulse[j] * (F(1) / props[15 * i])
            _write(nodes, 18 * i + 15, _add(_read(nodes, 18 * i + 15), _mv(rot, angular)))


@cute.kernel
def _record(nodes: cute.Tensor, output: cute.Tensor, clock: cute.Tensor, initial: I,
            snapshot: cutlass.Boolean, frames: I, n: I, workers: I):
    tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    frame = I(0)
    ok = cutlass.Boolean(True)
    if not snapshot:
        frame = clock[1] + 1 - initial
        ok = clock[2] == 0
    if frame < frames and ok:
        for i in range(tid, n, 128 * workers):
            _write(output, 3 * (frame * n + i), _read(nodes, 18 * i))


section_load = worker_kernel(_section_load, 128)
tube = worker_kernel(_tube, 128)
assemble = worker_kernel(_assemble, 64, (False,), (True,))
retract = worker_kernel(_retract, 64, (False,), (True,))
predict = worker_kernel(_predict, 128)
fit = worker_kernel(_fit, 64)
commit = worker_kernel(_commit, 64)
latch = worker_kernel(_latch, 1)
motion = worker_kernel(_motion, 64)
caps = worker_kernel(_caps, 64)
rows = worker_kernel(_rows, 64)
pair_rows = worker_kernel(_pair_rows, 64)
accept = worker_kernel(_accept, 64)
feedback = worker_kernel(_feedback, 128)
record = worker_kernel(_record, 128)


def aot_exports():
    return kernel_exports("solver_rod_kernels", section_load, tube, assemble, retract, predict, fit, commit, latch, motion, caps, rows, pair_rows, accept, feedback, record)


def aot_arguments(function, choices):
    def layout(name):
        if name in {"faces", "flags", "source", "changed", "groups", "parent", "bands", "layout", "status", "contact", "clock", "count", "columns"}:
            return 1, "i"
        if name in {"masses", "thickness", "target", "force", "q", "velocity", "gravity", "anchor", "delta", "cap",
                    "packed", "unit", "output", "coeffs"} or (name == "work" and choices[0]):
            return 1, "f"
        return 1, "d"

    return tensor_arguments(function, choices, layout, lambda _: choices[0])
