"""Analytic support, motion basis and signed scalar endpoints."""

from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, U32, CuteTensorLike

from enjade.backend.math.common import nextafter
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.features.common import grid_stride
from enjade.core.geometry.indices.common import joint_tile_slot
from enjade.solver.hybrid_dat.admission.components import BoundMinimum, Publication

F = cutlass.Float64


@common_kernel
@cute.jit
def motion(
    qa: GMemRead[F32],
    qt: GMemRead[F32],
    modes: GMemRead[F64],
    r: GMemRead[F64],
    axis: int | Integer,
    component: int | Integer,
    point: bool | Boolean,
) -> Float:
    value = cutlass.Float64(0.0)
    if component < 3:
        if point and component == axis:
            value = cutlass.Float64(qt.load(axis)) - cutlass.Float64(qa.load(axis))
    else:
        for j in cutlass.range_constexpr(3):
            value += modes.load(9 * (component - 3) + 3 * axis + j) * r.load(j)
    return value


@common_kernel
@cute.jit
def support_row(
    q: GMemRead[F32],
    u: GMemRead[F32],
    modes: GMemRead[F64],
    shape: GMemRead[F64],
    axis: int | Integer,
    row: int | Integer,
    v: CuteTensorLike,
) -> tuple[Float, Integer]:
    "Bound accepted and remaining displacement on a segment plus a radius ball.\n\n    Test the sign with the combined motion, including cancellation. For\n    nonnegative scales x, split off min(x) of the combined linear motion.\n    Its support is smaller than the sum of the separate supports by gain.\n    The three linear bounds below implement that minimum, also for 1-x.\n"
    first = 3 + (axis + 1) % 3
    second = 3 + (axis + 2) % 3
    translation = F(u.load(axis)) - F(q.load(axis))
    center = translation
    axial, mag = (F(0), F(0))
    for j in cutlass.range_constexpr(3):
        z = F(u.load(3 + 3 * j + axis)) - F(q.load(3 + 3 * j + axis))
        center += z * shape.load(j)
        axial += z * shape.load(4 + j)
        mag += z * z
    extent = abs(axial) + shape.load(3) * cute.math.sqrt(mag)
    h = F(0)
    tied = cutlass.Int32(0)
    if abs(center) >= extent:
        sign = F(1 if center >= 0 else -1)
        gain = -extent
        for k in cutlass.range_constexpr(7):
            v[k] = sign * motion(q, u, modes, shape, axis, k, True)
            if k >= 3:
                axial, mag = (F(0), F(0))
                for j in cutlass.range_constexpr(3):
                    z = modes.load(9 * (k - 3) + 3 * axis + j)
                    axial += z * shape.load(4 + j)
                    mag += z * z
                radius = abs(axial) + shape.load(3) * cute.math.sqrt(mag)
                gain += radius
                v[k] -= radius
        selected = first if row < 2 else second if row < 4 else 6
        for k in cutlass.range_constexpr(7):
            if k == selected:
                v[k] += max(F(0), gain)
            if row % 2 == 0:
                v[k] = -v[k]
        if row % 2 == 1:
            h = abs(center) - extent
    else:
        if row == 0:
            tied = cutlass.Int32(1 << first | 1 << second)
            if translation != 0:
                tied = cutlass.Int32(tied | (1 << axis))
        if row < 4:
            left = (
                axis if row == 0 else first if row == 1 else second if row == 2 else 6
            )
            right = (
                first if row == 0 else second if row == 1 else 6 if row == 2 else axis
            )
            if translation == 0:
                left = first if row == 0 else left
                right = first if row == 3 else right
            for k in cutlass.range_constexpr(7):
                v[k] = F(k == left) - F(k == right)
    return (h, cutlass.Int32(tied))


@common_kernel
@cute.jit
def pack_rigid_row(
    local: GMemRead[F32],
    budget: GMemRead[F32],
    count: GMemRead[I32],
    owners: GMemWrite[I32],
    values: GMemWrite[F64],
    rhs: GMemWrite[F64],
    ids: GMemRead[I32],
    src: int | Integer,
    row: int | Integer,
) -> None:
    left, right = (cutlass.Int32(0), cutlass.Int32(0))
    a, b = (cutlass.Float64(0), cutlass.Float64(0))
    for h in cutlass.range_constexpr(2):
        j = ids.load(2 * src + h)
        v = local.load((src >> 5) * 64 + joint_tile_slot(h, src))
        if v != 0:
            if a == 0:
                left, a = (j, cutlass.Float64(v))
            else:
                right, b = (j, cutlass.Float64(v))
    write_scalar_row(
        count,
        owners,
        values,
        rhs,
        row,
        cutlass.Float64(budget.load(src)),
        left,
        right,
        a,
        b,
    )


@common_kernel
@cute.jit
def write_scalar_row(
    count: GMemRead[I32],
    owners: GMemWrite[I32],
    values: GMemWrite[F64],
    rhs: GMemWrite[F64],
    row: int | Integer,
    bound: float | Float,
    left: int | Integer,
    right: int | Integer,
    a: float | Float,
    b: float | Float,
) -> None:
    "Each scalar owner occupies one entry in its seven-wide spatial span."
    rhs.store(bound, row)
    for h in cutlass.range_constexpr(2):
        column = left if h == 0 else right
        value = a if h == 0 else b
        base = max(0, column - 6)
        owners.store(base, 2 * row + h)
        for k in cutlass.range_constexpr(7):
            values.store(
                value if k == column - base else cutlass.Float64(0),
                (7 * h + k) * count.load(0) + row,
            )


@common_kernel
@cute.jit
def matrix_lane(value: Float, row: int | Integer, col: int | Integer) -> Float:
    return cute.arch.shuffle_sync(value, 3 * row + col)


@common_kernel
@cute.jit
def column(bases: GMemRead[I32], i: int | Integer, k: int | Integer) -> Integer:
    """Indirect endpoints store the complemented offset of their seven-column table."""
    base = cutlass.Int32(bases.load(2 * i + k // 7))
    col = base + k % 7
    if base < -1:
        col = bases.load((-1 - base) + k % 7)
    return col


@common_kernel
@cute.jit
def float_up(value: Float) -> Float:
    result = cutlass.Float32(value)
    if cutlass.Float64(result) < value:
        result = nextafter(result, cutlass.Float32(float("inf")))
    return result


@common_kernel
@cute.jit
def contract_term(
    out: GMemWrite[U32] | BoundMinimum, j: Integer, a: Float, budget: Float
) -> None:
    if a > 0.0:
        cap64 = cute.math.div(max(0.0, budget), a, rounding=cute.math.RoundingMode.UP)
        cap = cutlass.Float32(cap64)
        bits = cap.bitcast(cutlass.Uint32)
        if cutlass.Float64(cap) < cap64:
            bits += cutlass.Uint32(1)
        out.store(bits, j)


@common_kernel
@cute.jit
def propagate_bounds(
    rows: GMemRead[I32],
    bases: GMemRead[I32],
    matrix: GMemRead[F64],
    rhs: GMemRead[F64],
    previous: GMemRead[F32],
    next_bound: GMemWrite[U32] | BoundMinimum,
    leaders: BoundMinimum | None,
    select_leaders: bool,
) -> None:
    "Propagate bounds, using separate outward rounding for the admission screen."
    m = rows.load(0)
    t, step = grid_stride()
    for i in cutlass.range(t, m, step):
        budget = rhs.load(i)
        positives, negatives = (cutlass.Int32(0), cutlass.Int32(0))
        slot = cutlass.Int32(-1)
        for k in cutlass.range_constexpr(14):
            z = matrix.load(k * m + i)
            if z > 0.0:
                positives += 1
                slot = k
            if z < 0.0:
                negatives += 1
                j = column(bases, i, k)
                upper = cutlass.Float64(previous.load(j))
                if cutlass.const_expr(leaders is None):
                    budget = cute.math.fma(
                        -z, upper, budget, rounding=cute.math.RoundingMode.UP
                    )
                else:
                    term = cute.math.mul(-z, upper, rounding=cute.math.RoundingMode.UP)
                    budget = cute.math.add(
                        budget, term, rounding=cute.math.RoundingMode.UP
                    )
        if cutlass.const_expr(select_leaders):
            assert leaders is not None
            positives_active = (
                positives == 1
                and negatives <= 1
                and (rhs.load(i) >= 0.0)
                and cute.math.isfinite(budget)
            )
            if positives_active:
                j = column(bases, i, slot)
                implied = float_up(
                    cute.math.div(
                        budget,
                        matrix.load(slot * m + i),
                        rounding=cute.math.RoundingMode.UP,
                    )
                )
                key = cutlass.Uint64(
                    cutlass.Float32(implied).bitcast(cutlass.Uint32)
                ) << 32 | cutlass.Uint64(i)
                leaders.store(key, j)
        for k in cutlass.range_constexpr(14):
            z = matrix.load(k * m + i)
            if z > 0.0:
                j = column(bases, i, k)
                if cutlass.const_expr(leaders is None):
                    contract_term(next_bound, j, z, budget)
                elif budget >= 0.0:
                    product = cute.math.mul(
                        z,
                        cutlass.Float64(previous.load(j)),
                        rounding=cute.math.RoundingMode.DOWN,
                    )
                    if product > budget:
                        cap = float_up(
                            cute.math.div(budget, z, rounding=cute.math.RoundingMode.UP)
                        )
                        if cap >= 0.0 and cap < previous.load(j):
                            bits = max(cutlass.Float32(0.0), cap).bitcast(
                                cutlass.Uint32
                            )
                            next_bound.store(bits, j)


@common_kernel
@cute.jit
def joint_tolerance(point: bool | Boolean) -> Float:
    # Select in FP64 before subtracting the current attachment error.
    return (
        cutlass.Float64(1e-4 / 1.7320508075688772)
        if point
        else cutlass.Float64(0.01 / 1.7320508075688772)
    )


@common_kernel
@cute.jit
def _joint_value(
    q: GMemRead[F32],
    frames: GMemRead[F64],
    body: int | Integer,
    offset: int | Integer,
    dim: int | Integer,
    point: bool | Boolean,
) -> Float:
    value = cutlass.Float64(0)
    if body < 0:
        value = frames.load(offset + dim)
    else:
        # Accumulate the linear terms before translation in the grouped solve.
        for j in cutlass.range_constexpr(3):
            value += cutlass.Float64(q.load(12 * body + 3 + 3 * j + dim)) * frames.load(
                offset + j
            )
        if point:
            value += cutlass.Float64(q.load(12 * body + dim))
    return value


@common_kernel
@cute.jit
def cofactor_component(
    a: CuteTensorLike,
    da: CuteTensorLike,
    k: int | Integer,
    degree: int | Integer,
    component: int | Integer,
) -> Float:
    i, j = (k + 1) % 3, (k + 2) % 3
    x, y = (component + 1) % 3, (component + 2) % 3
    value = cutlass.Float64(0.0)
    if degree == 0:
        value = a[i, x] * a[j, y] - a[i, y] * a[j, x]
    elif degree == 1:
        first = da[i, x] * a[j, y] - da[i, y] * a[j, x]
        value = first + (a[i, x] * da[j, y] - a[i, y] * da[j, x])
    else:
        value = da[i, x] * da[j, y] - da[i, y] * da[j, x]
    return value


@common_kernel
@cute.jit
def slide_bound(
    det: CuteTensorLike,
    pure: CuteTensorLike,
    mixed: CuteTensorLike,
    sign: int | Integer,
    status: GMemWrite[I32],
) -> tuple[Float, Float, float | Float, Boolean]:
    """Bound transverse motion over both link fractions in the unit square."""
    gp, gc, bound = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
    valid = det[0] + min(0.0, det[1]) + min(0.0, det[2]) + min(0.0, det[3]) > 0.0
    if valid:
        limit = max(cutlass.Float64(1e-4 / 2**0.5), abs(pure[0] / det[0]))
        for j in cutlass.range_constexpr(4):
            pure[j] = sign * pure[j] - limit * det[j]
        gp = pure[1] + max(0.0, pure[2]) + max(0.0, pure[3])
        gc, bound = mixed[0], max(0.0, -pure[0])
        for j in cutlass.range(1, 3):
            term = max(0.0, mixed[j]) / (j + 1)
            gp += j * term
            gc += term
    else:
        status.store(cutlass.Int32(32), 2)
    return gp, gc, bound, valid


@common_kernel
@cute.jit
def jacobi_joint_bound(
    anchor: GMemRead[F32],
    trial: GMemRead[F32],
    frames: GMemRead[F64],
    joint: int | Integer,
    p: int | Integer,
    c: int | Integer,
    slide: bool | Boolean,
    rows: int | Integer,
    k: int | Integer,
    sign: int | Integer,
    status: GMemWrite[I32],
) -> tuple[Float, Float, float | Float, Boolean]:
    """One signed row. Preserve each backend's FP64 summation order."""
    gp, gc, bound = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
    valid = cutlass.Boolean(True)
    pf, cf = 24 * joint, 24 * joint + 12
    if slide and k < 2:
        axes, da = local_arrays(2, (3, 3), cutlass.Float64)
        delta, dp, dc = local_arrays(3, (3,), cutlass.Float64)
        for i in cutlass.range_constexpr(3):
            ap = _joint_value(anchor, frames, p, pf, i, True)
            bp = _joint_value(anchor, frames, c, cf, i, True)
            delta[i] = bp - ap
            dp[i] = _joint_value(trial, frames, p, pf, i, True) - ap
            dc[i] = _joint_value(trial, frames, c, cf, i, True) - bp
            for j in cutlass.range_constexpr(3):
                offset = pf + 3 + 3 * j
                axes[j, i] = _joint_value(anchor, frames, p, offset, i, False)
                da[j, i] = _joint_value(trial, frames, p, offset, i, False) - axes[j, i]
        det, pure = local_arrays(2, (4,), cutlass.Float64)
        (mixed,) = local_arrays(1, (3,), cutlass.Float64)
        det[0], pure[0] = 0.0, 0.0
        for degree in cutlass.range_constexpr(3):
            zero = cutlass.Float64(0)
            dv, dd, pv, pd, cv = zero, zero, zero, zero, zero
            for i in cutlass.range_constexpr(3):
                v = cofactor_component(axes, da, k, degree, i)
                w = cofactor_component(axes, da, 0, degree, i)
                dv += w * axes[0, i]
                dd += w * da[0, i]
                pv += v * delta[i]
                pd += v * dp[i]
                cv += v * dc[i]
            dv, pv = det[degree] + dv, pure[degree] + pv
            det[degree], det[degree + 1] = dv, dd
            pure[degree], pure[degree + 1] = pv, -pd
            mixed[degree] = sign * cv
        gp, gc, bound, valid = slide_bound(det, pure, mixed, sign, status)
    else:
        point = not slide and k < 3
        axis = (k - 2) // 3 if slide else (k // 3 - 1 if rows == 24 else 2)
        dim = (k - 2) % 3 if slide else k % 3
        offset = 0 if point else 3 + 3 * axis
        parent = _joint_value(anchor, frames, p, pf + offset, dim, point)
        child = _joint_value(anchor, frames, c, cf + offset, dim, point)
        gp = -sign * (_joint_value(trial, frames, p, pf + offset, dim, point) - parent)
        gc = sign * (_joint_value(trial, frames, c, cf + offset, dim, point) - child)
        r = child - parent
        bound = max(joint_tolerance(point), abs(r)) - sign * r
        valid = cutlass.Boolean(True)
    return gp, gc, bound, valid


@common_kernel
@cute.jit
def endpoint_before(
    ids: CuteTensorLike,
    values: CuteTensorLike,
    limits: CuteTensorLike,
    i: int | Integer,
    j: int | Integer,
) -> bool | Boolean:
    less, equal = cutlass.Boolean(False), cutlass.Boolean(True)
    for h in cutlass.range_constexpr(2):
        a, b = ids[2 * i + h], ids[2 * j + h]
        less = less or (equal and a < b)
        equal = equal and a == b
    for h in cutlass.range_constexpr(2):
        a, b = values[2 * i + h], values[2 * j + h]
        less = less or (equal and a < b)
        equal = equal and a == b
    a, b = limits[i], limits[j]
    return less or (equal and (a < b or (a == b and i < j)))


@common_kernel
@cute.jit
def publish_result(
    points: int | Integer,
    header: GMemRead[I32] | GMemReadWrite[I32],
    x: GMemRead[F32] | GMemReadWrite[F32],
    soft: GMemWrite[F32],
    status: GMemRead[I32] | GMemReadWrite[I32],
    stats: GMemWrite[I32],
    publication: Publication,
) -> None:
    i, stride = grid_stride()
    if not i and not status.load(2):
        publication.record(header.load(0), header.load(1))
        if header.load(3):
            stats.store(header.load(3), 0)
            stats.store(header.load(0), 4)
            stats.store(header.load(1), 5)
            publication.fail()
    if header.load(3) == 0 and status.load(2) == 0:
        for j in cutlass.range(i, points, stride):
            soft.store(x.load(j + 9), j)
