"""Seven-mode final DAT for floating spheres and capsules on a horizontal ground plane."""

import cutlass
from cutlass import cute
import numpy as np
from enjade.common.views import view
from enjade.contact.dat_joint import motion

F = cutlass.Float64


ROWS_PER_AXIS = 6
ROWS_PER_SHAPE = 3 * ROWS_PER_AXIS


@cute.jit
def support_row(q, u, modes, shape, axis, row, v):
    """Bound accepted and remaining displacement on a segment plus a radius ball.

    Test the sign with the combined motion, including cancellation. For
    nonnegative scales x, split off min(x) of the combined linear motion.
    Its support is smaller than the sum of the separate supports by gain.
    The three linear bounds below implement that minimum, also for 1-x.
    """
    first = 3 + (axis + 1) % 3
    second = 3 + (axis + 2) % 3
    translation = F(u[axis]) - F(q[axis])
    center = translation
    axial, mag = F(0), F(0)
    for j in cutlass.range_constexpr(3):
        z = F(u[3 + 3 * j + axis]) - F(q[3 + 3 * j + axis])
        center += z * shape[j]
        axial += z * shape[4 + j]
        mag += z * z
    extent = abs(axial) + shape[3] * cute.math.sqrt(mag)
    h = F(0)
    tied = cutlass.Int32(0)
    if abs(center) >= extent:
        sign = F(1 if center >= 0 else -1)
        gain = -extent
        for k in cutlass.range_constexpr(7):
            v[k] = sign * motion(q, u, modes, shape, axis, k, True)
            if k >= 3:
                axial, mag = F(0), F(0)
                for j in cutlass.range_constexpr(3):
                    z = modes[9 * (k - 3) + 3 * axis + j]
                    axial += z * shape[4 + j]
                    mag += z * z
                radius = abs(axial) + shape[3] * cute.math.sqrt(mag)
                gain += radius
                v[k] -= radius
        # The rotation about this coordinate has identically zero contribution.
        selected = first if row < 2 else (second if row < 4 else 6)
        for k in cutlass.range_constexpr(7):
            if k == selected:
                v[k] += max(F(0), gain)
            if row % 2 == 0:
                v[k] = -v[k]
        if row % 2 == 1:
            h = abs(center) - extent
    else:
        # A sign change inside the solid requires both affine fields to
        # vanish on the same plane. A cycle ties the participating scales.
        if row == 0:
            # All cycles share the residual mode (6), including cycles from
            # different shapes of this body. Only nonzero translations join.
            tied = (1 << first) | (1 << second)
            if translation != 0:
                tied |= 1 << axis
        if row < 4:
            left = axis if row == 0 else (first if row == 1 else (second if row == 2 else 6))
            right = first if row == 0 else (second if row == 1 else (6 if row == 2 else axis))
            if translation == 0:
                left = first if row == 0 else left
                right = first if row == 3 else right
            for k in cutlass.range_constexpr(7):
                v[k] = F(k == left) - F(k == right)
    return h, tied


@cute.kernel
def pack_spatial(a, t, m, points, body, cols, jv, jh, owners, vals, bounds, nj, nf, n, shapes, shape_body, nm, ties):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < n:
        v = cute.make_rmem_tensor(cute.make_layout((14,)), F)
        for k in cutlass.range_constexpr(14):
            v[k] = F(0)
        h = F(0)
        if i < nj:
            owners[2 * i] = cols[14 * i]
            owners[2 * i + 1] = cols[14 * i + 7]
            h = jh[i]
            for k in cutlass.range_constexpr(14):
                v[k] = jv[14 * i + k]
        elif i < nj + nm:
            shape_id = (i - nj) // ROWS_PER_SHAPE
            b = shape_body[shape_id]
            owners[2 * i] = 7 * b
            owners[2 * i + 1] = 7 * b
            h, tied = support_row(
                view(a, (12,), offset=12 * b), view(t, (12,), offset=12 * b),
                view(m, (36,), offset=36 * b), view(shapes, (7,), offset=7 * shape_id),
                (i - nj) // ROWS_PER_AXIS % 3, (i - nj) % ROWS_PER_AXIS, v,
            )
            if tied != 0:
                cute.arch.atomic_or(ties.iterator + b, tied)
        else:
            floor = i >= nj + nm + nf
            r = (i - nj - nm) // 6
            axis = (i - nj - nm) // 2 % 3
            if floor:
                r = nf // 6 + i - nj - nm - nf
                axis = 2
            b = body[r]
            owners[2 * i] = 7 * b
            owners[2 * i + 1] = 7 * b
            p = view(points, (4,), offset=4 * r)
            q = view(a, (12,), offset=12 * b)
            u = view(t, (12,), offset=12 * b)
            modes = view(m, (36,), offset=36 * b)
            sign = F(-1 if floor or (i - nj) % 2 == 1 else 1)
            for k in cutlass.range_constexpr(7):
                v[k] = sign * motion(q, u, modes, p, axis, k, True)
                h += v[k]
            h = max(F(0), h)
            if floor:
                # Bound the change in the support radius by the quadratic norm remainder.
                gap = F(q[2])
                norm = F(0)
                total = F(0)
                for j in cutlass.range_constexpr(3):
                    z = F(q[5 + 3 * j])
                    gap += z * p[j]
                    norm += z * z
                norm = cute.math.sqrt(norm)
                h = max(F(0), F(0.9) * (gap - p[3] * norm - F(8e-7)) - F(8e-7))
                for k in cutlass.range_constexpr(4):
                    mag = F(0)
                    for j in cutlass.range_constexpr(3):
                        z = modes[9 * k + 6 + j]
                        mag += z * z
                    total += cute.math.sqrt(mag)
                for k in cutlass.range_constexpr(4):
                    mag, dot = F(0), F(0)
                    for j in cutlass.range_constexpr(3):
                        z = modes[9 * k + 6 + j]
                        mag += z * z
                        dot += z * F(q[5 + 3 * j])
                    v[3 + k] += (
                        p[3] * (dot + F(0.5) * total * cute.math.sqrt(mag)) / norm
                    )
        scale, top = h, F(0)
        for k in cutlass.range_constexpr(14):
            scale = max(scale, abs(v[k]))
            top += max(F(0), v[k])
        bounds[i] = h / scale if top > h else F(0)
        for k in cutlass.range_constexpr(14):
            vals[k * n + i] = v[k] / scale if top > h else F(0)


@cute.kernel
def fold_modes(owners, original, reduced, ties, cost, rows, points):
    """Substitute each tied variable by mode 6 in every incident row."""
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < points:
        mask = ties[i // 7]
        weight = cutlass.Int32(1)
        if i % 7 == 6:
            weight += cutlass.Int32(cute.arch.popc(cutlass.Uint32(mask)))
        elif mask & (1 << (i % 7)):
            weight = cutlass.Int32(0)
        cost[points + 9 + i] = cutlass.Float32(weight)
    if i < 2 * rows:
        row = i % rows
        side = i // rows
        mask = ties[owners[2 * row + side] // 7]
        total = F(0)
        for k in cutlass.range_constexpr(6):
            pos = (7 * side + k) * rows + row
            value = original[pos]
            if mask & (1 << k):
                total += value
                value = F(0)
            reduced[pos] = value
        last = (7 * side + 6) * rows + row
        reduced[last] = original[last] + total


@cute.kernel
def check_modes(owners, original, rhs, ties, candidate, result, rows, points, error, tolerance):
    """Recover the seven scales and certify the original FP64 inequalities."""
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < points:
        mode = i % 7
        result[i] = candidate[i + 6 - mode] if ties[i // 7] & (1 << mode) else candidate[i]
    if i < rows:
        excess = -rhs[i]
        for side in cutlass.range_constexpr(2):
            base = owners[2 * i + side]
            mask = ties[base // 7]
            for k in cutlass.range_constexpr(7):
                value = candidate[base + 6] if mask & (1 << k) else candidate[base + k]
                excess += original[(side * 7 + k) * rows + i] * F(value)
        if not (excess <= tolerance):
            cute.arch.atomic_or(error.iterator + 2, cutlass.Int32(32))


def _bind_folded(owners, values, rhs, count, source, x, status, tol, bind, ties, budget=None):
    """Keep the reduction and its errors private until the original rows pass."""
    from enjade.common import runtime as gpu
    from enjade.contact.dat_rows import _simplex_bank, bind_admission, state_gate
    from .bounded_admission import AdmissionGraph

    rows, points = rhs.numel(), x.numel()
    compact = gpu.empty_like(values)
    candidate = gpu.zeros_like(x)
    cost = source.clone()
    error = gpu.zeros_like(status)
    dims = cutlass.Int32(rows), cutlass.Int32(points)
    fold = bind(fold_modes, owners, values, compact, ties, cost, *dims,
                blocks=(max(2 * rows, points) + 127) // 128)
    check = bind(check_modes, owners, values, rhs, ties, candidate, x, *dims, error, F(tol),
                 blocks=(max(rows, points) + 127) // 128)
    # Both admissions have identical dimensions and run in sequence. A
    # fallback starts cold and never needs the reduced inverse or row table.
    bank = _simplex_bank(points, rows)
    reduced, solve = bind_admission(owners, compact, rhs, count, cost, candidate, error, tol, bind, bank=bank, budget=budget)
    cold, fallback = bind_admission(owners, values, rhs, count, source, x, status, tol, bind, bank=bank, budget=budget)
    retry = gpu.conditional_stream()
    failed = bind(state_gate, error[2:], cutlass.Int32(32), blocks=1, threads=1, conditional=True)

    def enqueue():
        error.zero_()
        fold()
        solve()
        check()
        with gpu.conditional(gpu.ConditionalMode.IF, retry, failed):
            fallback()

    graph = AdmissionGraph(enqueue, reduced.admission_state, reduced.stats,
                           reduced.direct_counts, reduced.buffers)
    return graph, graph.solve, cold


def _motion_shapes(model):
    """Validate that the analytic solids contain all old motion witnesses."""
    from enjade.model.primitive import PrimitiveKind

    shapes, owners = [], []
    for i, body in enumerate(model.bodies):
        if body.convex_parts or len(body.collision_surface):
            raise ValueError("Primitive motion bounds require sphere/capsule collision geometry only")
        points = np.asarray(body.points, dtype=np.float64)
        covered = np.zeros(len(points), dtype=bool)
        for shape in body.primitives:
            if shape.kind not in (PrimitiveKind.SPHERE, PrimitiveKind.CAPSULE):
                raise ValueError("Expected sphere or capsule motion geometry")
            axis = np.zeros(3)
            if shape.kind == PrimitiveKind.CAPSULE:
                axis = shape.rotation[:, 2].astype(float) * shape.size[1]
            center = shape.translation.astype(float)
            delta = points - center
            length2 = axis @ axis
            if length2:
                delta -= np.clip(delta @ axis / length2, -1, 1)[:, None] * axis
            radius = float(shape.size[0])
            # Input geometry is stored as FP32, including independently rounded surface points.
            scale = np.linalg.norm(center) + np.sqrt(length2) + radius
            covered |= np.linalg.norm(delta, axis=1) <= radius + 4 * np.finfo(np.float32).eps * scale
            shapes.append([*center, radius, *axis])
            owners.append(i)
        if not covered.all():
            raise ValueError(f"Body {i} has motion points outside its sphere/capsule geometry")
    return shapes, owners


def bind_spatial(solver, model, record_stats, *, motion_bounds=False):
    from enjade.solver._hybrid_dat import joint_tables, model_metadata
    from enjade.contact import dat_joint as dk
    from enjade.contact.dat_rows import bind_admission
    from .bounded_admission import direct_passes
    from enjade.common import runtime as gpu
    from copy import copy

    j = solver.joint_acceptance
    desc, frames, cols = joint_tables(model_metadata(model))
    ps = []
    bs = []
    shapes, shape_body = [], []
    if motion_bounds:
        shapes, shape_body = _motion_shapes(model)
    else:
        for i, b in enumerate(model.bodies):
            for x in b.points:
                ps.append([*x, 0.0])
                bs.append(i)
    nf = len(ps) * 6
    for i, b in enumerate(model.bodies):
        for shape in b.primitives:
            c = shape.translation
            sz = shape.size
            for s in [-1, 1] if len(sz) == 2 else [0]:
                ps.append([*(c + s * sz[-1] * shape.rotation[:, 2]), sz[0]])
                bs.append(i)
    nj = len(cols)
    nm = ROWS_PER_SHAPE * len(shapes)
    n = nj + nm + nf + len(ps) - nf // 6
    nb = len(model.bodies)

    def arr(x, d="d"):
        return gpu.tensor(np.asarray(x, d))

    def dp(k):
        return gpu.empty(k, dtype="float64")

    bind = dk.bind_program
    I = cutlass.Int32
    a, t = j.rigid.anchor, j.rigid.trial
    st = j.integration.status
    m, jv, jh = dp(nb * 36), dp(nj * 14), dp(nj)
    owners, vals, rhs = gpu.empty(2 * n, dtype="int32"), dp(14 * n), dp(n)
    count = arr([n], "i")
    source = gpu.zeros(14 * nb + 9)
    source[: 7 * nb].fill_(1.0)
    source[7 * nb + 9 :].fill_(1.0)
    x = gpu.zeros(7 * nb)
    caps = arr(np.ones(7 * nb))
    ties = gpu.zeros(nb, dtype="int32")
    budget = solver.contact.world_group[0].mesh_budget
    inputs = owners, vals, rhs, count, source, x, st, 8e-7, bind
    if motion_bounds:
        device, solve, cold = _bind_folded(*inputs, ties, budget)
    else:
        device, solve = bind_admission(*inputs, budget=budget)
    steps = [
        bind(dk.decompose_velocity, a, t, I(nb), m, st, blocks=(nb + 3) // 4),
        bind(
            dk.joint_rows,
            a,
            t,
            m,
            arr(desc, "i"),
            arr(frames),
            st,
            jv,
            jh,
            blocks=len(desc),
        ),
        *([ties.zero_] if motion_bounds else []),
        bind(
            pack_spatial,
            a,
            t,
            m,
            arr(ps),
            arr(bs, "i"),
            arr(cols, "i"),
            jv,
            jh,
            owners,
            vals,
            rhs,
            I(nj),
            I(nf),
            I(n),
            arr(shapes or [[0.] * 7]), arr(shape_body or [0], "i"), I(nm), ties,
            blocks=(n + 127) // 128,
        ),
        solve,
        bind(
            dk.accept_spatial_motion,
            x,
            caps,
            a,
            t,
            m,
            j.integration.displacement,
            I(0),
            I(nb),
            st,
            j.integration.displacement,
            j.integration.factors,
            a,
            arr([0], "i"),  # No cloth vertices in this rigid-only launch.
            blocks=(nb * 12 + 127) // 128,
        ),
    ]
    final = copy(solver)
    jj = copy(j)
    final.joint_acceptance = jj

    def coupled():
        for step in steps:
            step()

    jj.solve = coupled
    jj.call_publish = lambda: None
    solver.final_accept = final.accept
    def report():
        result = dict(final_columns=nb * 7, intermediate_block_jacobi_sweeps=j.rounds,
                      lp_coordinates="unit")
        if record_stats:
            if motion_bounds:
                result["unfolded_retry_stats"] = cold.stats.numpy().tolist()
            result.update(final_rows=n, final_dual=device.stats.numpy().tolist(),
                          final_direct_passes=direct_passes(device),
                          motion_rows=nf + nm, joint_rows=nj, plane_rows=n - nj - nf - nm)
        return result
    return report
