"""Common scalar bounds and ordered endpoint scan."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    SMemProducer,
    SMemReadView,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.solver.hybrid_dat.joint_sources.components import SourceRows
from enjade.solver.hybrid_dat.joint_sources.spec import JointSourceSpec
from enjade.solver.hybrid_dat.joint_sources.workspace import (
    EndpointScanWorkspace,
    EndpointValueWorkspace,
)


@common_kernel
@cute.jit
def normalized_bound(
    a: float | Float, b: float | Float, rhs: float | Float, parent_cap: float | Float
) -> tuple[Float, Float, Float]:
    up = cute.math.RoundingMode.UP
    gain = cute.math.div(b, a, rounding=up)
    bias = cute.math.div(rhs, a, rounding=up)
    return (cute.math.fma(gain, parent_cap, bias, rounding=up), gain, bias)


@common_kernel
@cute.jit
def scan_segments(
    totals: GMemReadWrite[I32],
    warps: int | Integer,
    selected: GMemReadWrite[I32],
    selected_offset: int | Integer,
    scratch: CuteTensorLike,
) -> None:
    thread = cute.arch.thread_idx()[0]
    total = cutlass.Int32(0)
    for base in cutlass.range(0, warps, 128):
        with EndpointScanWorkspace(JointSourceSpec(), scratch) as workspace:
            i = base + thread
            value = cutlass.Int32(totals.load(i)) if i < warps else cutlass.Int32(0)
            acc = value
            for level in cutlass.range_constexpr(7):
                distance = 1 << level
                with workspace.produce_stage() as dst:
                    dst.store(acc, thread)
                cute.arch.sync_threads()
                with workspace.consume_stage() as src:
                    previous = (
                        src.as_read_view().load(thread - distance)
                        if thread >= distance
                        else cutlass.Int32(0)
                    )
                cute.arch.sync_threads()
                acc += previous
            with workspace.produce_stage() as dst:
                dst.store(acc, thread)
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                last = src.as_read_view().load(127)
            if i < warps:
                totals.store(total + acc - value, i)
            total += last
            cute.arch.sync_threads()
    if thread == 0:
        selected.store(total, selected_offset)


@common_kernel
@cute.jit
def words_per_warp(count: int | Integer, capacity: int | Integer) -> int | Integer:
    words = (min(max(0, count), capacity) + 7) // 8
    warps = cute.arch.grid_dim()[0] * (cute.arch.block_dim()[0] // 32)
    return (words + warps - 1) // warps


@common_kernel
@cute.jit
def write_box_cost(
    v: int | Integer,
    soft: GMemRead[F32],
    plane: GMemRead[F32],
    fixed: GMemRead[I32],
    ns: int | Integer,
    nb: int | Integer,
    caps: GMemWrite[F64],
    packed: GMemWrite[F32],
    scalar_cloth: GMemRead[I32],
) -> None:
    n = 3 * ns + 7 * nb
    if v < ns:
        norm = cutlass.Float64(0.0)
        for k in cutlass.range_constexpr(3):
            d = cutlass.Float64(soft.load(3 * v + k))
            norm += d * d
        for k in cutlass.range_constexpr(3):
            j = 3 * v + k
            cap = plane.load(v) if k == 2 else cutlass.Float32(1.0)
            if scalar_cloth.load(v):
                cap = plane.load(v) if k == 0 else cutlass.Float32(0.0)
            caps.store(cap, j)
            d = cutlass.Float64(soft.load(j))
            packed.store(
                cutlass.Float32(
                    d * d / norm * cap if norm != 0.0 else cutlass.Float64(0.0)
                ),
                n + 9 + j,
            )
    elif v < ns + nb:
        b = v - ns
        cap = 0.0 if fixed.load(b) else 1.0
        for k in cutlass.range_constexpr(7):
            j = 3 * ns + 7 * b + k
            caps.store(cap, j)
            packed.store(cutlass.Float32(cap / 7.0), n + 9 + j)


@common_kernel
@cute.jit
def cloth_column(
    s: SourceRows, v: int | Integer, mode: int | Integer, normal: CuteTensorLike
) -> float | Float:
    j = 3 * v
    value = cutlass.Float64(normal[mode]) * s.soft.load(j + mode)
    if s.scalar_cloth.load(v):
        value = cutlass.Float64(0.0)
        if mode == 0:
            for axis in cutlass.range_constexpr(3):
                value += cutlass.Float64(normal[axis]) * s.soft.load(j + axis)
    return value


@common_kernel
@cute.jit
def endpoint_value(
    s: SourceRows,
    v: int | Integer,
    mode: int | Integer,
    normal: CuteTensorLike,
    point_modes: GMemRead[F64],
) -> tuple[float | Float, int | Integer]:
    value, col = (cutlass.Float64(0.0), cutlass.Int32(0))
    if v < s.ns and mode < 3:
        col = 3 * v + mode
        value = cloth_column(s, v, mode, normal)
    elif v >= s.ns:
        body = s.owner.load(v)
        col = 3 * s.ns + 7 * body + mode
        for axis in cutlass.range_constexpr(3):
            component = cutlass.Float64(0.0)
            if mode >= 3:
                component = point_modes.load(12 * (v - s.ns) + 4 * axis + mode - 3)
            elif mode == axis:
                component = cutlass.Float64(
                    s.trial.load(12 * body + axis)
                ) - s.anchor.load(12 * body + axis)
            value += cutlass.Float64(normal[axis]) * component
    return (value, col)


@common_kernel
@cute.jit
def rigid_floor_budget(s: SourceRows, vertex: int | Integer) -> float | Float:
    budget = cutlass.Float32(float("inf"))
    if not s.has_plane_mask or s.plane_mask.load(vertex) != 0:
        gap = s.xyz.load(3 * vertex + 2) - s.thickness.load(vertex)
        if gap < -s.allowance:
            s.status.overflow()
        budget = cutlass.Float32(s.gamma) * max(cutlass.Float32(0.0), gap - s.allowance)
        budget = max(
            cutlass.Float32(0.0),
            cute.math.add(budget, -s.push, rounding=cute.math.RoundingMode.DOWN),
        )
    return budget


@common_kernel
@cute.jit
def pack_endpoint(
    s: SourceRows,
    left: int | Integer,
    right: int | Integer,
    normal: CuteTensorLike,
    bound: float | Float,
    row: int | Integer,
    rows: int | Integer,
    columns: GMemWrite[I32],
    values: GMemWrite[F64],
    bounds: GMemWrite[F64],
    width: Constexpr[int],
    point_modes: GMemRead[F64],
) -> None:
    first = 3 * left if left < s.ns else 3 * s.ns + 7 * s.owner.load(left)
    second = 3 * right if right < s.ns else 3 * s.ns + 7 * s.owner.load(right)
    cols, used = local_arrays(2, (2 * width,), cutlass.Int32)
    (coeff,) = local_arrays(1, (2 * width,), cutlass.Float64)
    top, mag, scale = (cutlass.Float64(0.0), cutlass.Float64(0.0), abs(bound))
    for k in cutlass.range_constexpr(2 * width):
        mode = k % width
        from_left = (k < width) == (first <= second)
        v = left if from_left else right
        if cutlass.const_expr(width == 3):
            col = 3 * v + mode
            value = cloth_column(s, v, mode, normal)
        else:
            value, col = endpoint_value(s, v, mode, normal, point_modes)
        cols[k], coeff[k] = (col, -value if from_left else value)
    for k in cutlass.range_constexpr(2 * width):
        value = coeff[k]
        present = value != 0.0
        if first == second:
            if k < width:
                other = coeff[k + width]
                if other != 0.0:
                    value += other
                    present = True
            else:
                present = False
        used[k] = cutlass.Int32(present)
        scaled = value * s.caps.load(cols[k]) if present else cutlass.Float64(0.0)
        coeff[k] = scaled
        top, mag, scale = (
            top + max(0.0, scaled),
            mag + abs(scaled),
            max(scale, abs(scaled)),
        )
    if scale == 0.0:
        scale = cutlass.Float64(1.0)
    inv = 1.0 / scale
    retain = top + 64.0 * 2.220446049250313e-16 * (mag + abs(bound)) > bound
    if not retain:
        bound = cutlass.Float64(0.0)
    columns.store(min(first, second), 2 * row)
    columns.store(max(first, second), 2 * row + 1)
    for k in cutlass.range_constexpr(14):
        mode = k % 7
        v = cutlass.Float64(0.0)
        if mode < width:
            i = k // 7 * width + mode
            if retain and used[i] != 0:
                v = coeff[i] * inv if cute.math.isfinite(inv) else coeff[i] / scale
        values.store(v, k * rows + row)
    bounds.store(bound / scale, row)


@common_kernel
@cute.jit
def write_velocity_endpoints(
    block: int | Integer,
    blocks: int | Integer,
    s: SourceRows,
    columns: GMemWrite[I32],
    values: GMemWrite[F64],
    bounds: GMemWrite[F64],
    point_modes: GMemRead[F64],
) -> None:
    base = s.boxes + s.joints
    mesh_rows = min(s.mesh_count.load(0), s.capacity)
    rows = base + mesh_rows
    for i in cutlass.range(
        block * cute.arch.block_dim()[0] + cute.arch.thread_idx()[0],
        mesh_rows,
        blocks * cute.arch.block_dim()[0],
    ):
        row = base + i
        code = s.mesh_ids.load(i)
        pair, h = (code // 4, code % 4)
        edge = s.pairs.load(5 * pair) != 0
        left = s.pairs.load(5 * pair + 1 + (h // 2 if edge else 0))
        right = s.pairs.load(5 * pair + 1 + (2 + h % 2 if edge else 1 + h))
        bound = s.gamma * s.coeff.load(8 * pair + h)
        (normal,) = local_arrays(1, (3,))
        for axis in cutlass.range_constexpr(3):
            normal[axis] = s.geometry.load(s.stride * pair + axis)
        if left < s.ns and right < s.ns:
            pack_endpoint(
                s,
                left,
                right,
                normal,
                bound,
                row,
                rows,
                columns,
                values,
                bounds,
                3,
                point_modes,
            )
        else:
            pack_endpoint(
                s,
                left,
                right,
                normal,
                max(0.0, bound - 8e-07),
                row,
                rows,
                columns,
                values,
                bounds,
                7,
                point_modes,
            )


@common_kernel
@cute.jit
def write_velocity_rows(
    s: SourceRows,
    count: GMemWrite[I32],
    columns: GMemWrite[I32],
    values: GMemWrite[F64],
    bounds: GMemWrite[F64],
    point_modes: GMemRead[F64],
    planes_scratch: CuteTensorLike,
    scales_scratch: CuteTensorLike,
    redundant_scratch: CuteTensorLike,
) -> None:
    lane, warp = (cute.arch.thread_idx()[0] % 32, cute.arch.thread_idx()[0] // 32)
    row = 32 * cute.arch.block_idx()[0] + lane
    base = s.boxes + s.joints
    rows = base + min(s.mesh_count.load(0), s.capacity)
    if row == 0 and warp == 0:
        count.store(rows, 0)
    bound = cutlass.Float64(0.0)
    body, axis, sign, vertex = (0, 0, 1, 0)
    if row < s.boxes:
        vertex = s.box.load(2 * row)
        signed_axis = s.box.load(2 * row + 1)
        axis, sign = (abs(signed_axis) - 1, -1 if signed_axis < 0 else 1)
        body = s.owner.load(vertex)
        if warp == 0:
            chord = cutlass.Float64(s.trial.load(12 * body + axis)) - s.anchor.load(
                12 * body + axis
            )
            for k in cutlass.range_constexpr(3):
                i = 12 * body + 3 + 3 * k + axis
                chord += s.points.load(3 * (vertex - s.ns) + k) * (
                    cutlass.Float64(s.trial.load(i)) - s.anchor.load(i)
                )
            bound = max(0.0, sign * chord)
            if axis == 2 and sign < 0:
                bound = min(bound, rigid_floor_budget(s, vertex))
    elif row < base:
        bound = s.joint_bounds.load(row - s.boxes)
    with (
        EndpointValueWorkspace(JointSourceSpec(), planes_scratch) as planes_workspace,
        EndpointValueWorkspace(JointSourceSpec(), scales_scratch) as scales_workspace,
        EndpointScanWorkspace(
            JointSourceSpec(), redundant_scratch
        ) as redundant_workspace,
    ):
        with planes_workspace.produce_stage() as planes:
            if row < base:
                first, second = (3 * s.ns + 7 * body, 3 * s.ns + 7 * body)
                if row >= s.boxes:
                    j = row - s.boxes
                    first, second = (
                        s.joint_cols.load(14 * j),
                        s.joint_cols.load(14 * j + 7),
                    )
                left, right = (min(first, second), max(first, second))
                if warp == 0:
                    columns.store(left, 2 * row)
                    columns.store(right, 2 * row + 1)
                for k in cutlass.range(warp, 14, 4):
                    value = cutlass.Float64(0.0)
                    if row < s.boxes:
                        if k < 7:
                            if k >= 3:
                                value = sign * point_modes.load(
                                    12 * (vertex - s.ns) + 4 * axis + k - 3
                                )
                            elif k == axis:
                                value = sign * (
                                    cutlass.Float64(s.trial.load(12 * body + axis))
                                    - s.anchor.load(12 * body + axis)
                                )
                    else:
                        j = row - s.boxes
                        if left != right:
                            source = k if first <= second else k + 7 if k < 7 else k - 7
                            value = s.joint_values.load(14 * j + source)
                        elif k < 7:
                            value = s.joint_values.load(
                                14 * j + k
                            ) + s.joint_values.load(14 * j + k + 7)
                    planes.store(
                        cutlass.Float64(0.0)
                        if value == 0.0
                        else value * s.caps.load((left if k < 7 else right) + k % 7),
                        (k, lane),
                    )
        cute.arch.sync_threads()
        with planes_workspace.consume_stage() as planes_input:
            with (
                scales_workspace.produce_stage() as scales,
                redundant_workspace.produce_stage() as redundant,
            ):
                if warp == 0 and row < base:
                    top, mag, scale = (
                        cutlass.Float64(0.0),
                        cutlass.Float64(0.0),
                        abs(bound),
                    )
                    for k in cutlass.range_constexpr(14):
                        value = planes_input.as_read_view().load((k, lane))
                        top += max(0.0, value)
                        mag += abs(value)
                        scale = max(scale, abs(value))
                    is_redundant = cutlass.Int32(
                        top + 64.0 * 2.220446049250313e-16 * (mag + abs(bound)) <= bound
                    )
                    redundant.store(is_redundant, lane)
                    scales.store(cutlass.Float64(1.0) if scale == 0.0 else scale, lane)
                    bounds.store(
                        (cutlass.Float64(0.0) if is_redundant else bound)
                        / (cutlass.Float64(1.0) if scale == 0.0 else scale),
                        row,
                    )
            cute.arch.sync_threads()
            with (
                scales_workspace.consume_stage() as scales,
                redundant_workspace.consume_stage() as redundant,
            ):
                if row < base:
                    scale = scales.as_read_view().load(lane)
                    reciprocal = 1.0 / scale
                    for k in cutlass.range(warp, 14, 4):
                        value = (
                            cutlass.Float64(0.0)
                            if redundant.as_read_view().load(lane)
                            else planes_input.as_read_view().load((k, lane))
                        )
                        values.store(
                            value * reciprocal
                            if cute.math.isfinite(reciprocal)
                            else value / scale,
                            k * rows + row,
                        )


@common_kernel
@cute.jit
def attachment_at(
    qa: GMemRead[F32],
    offset: int | Integer,
    frame: CuteTensorLike,
    frame_offset: int | Integer,
    axis: int | Integer,
    point: bool | Boolean,
) -> float | Float:
    x = cutlass.Float64(qa.load(offset + axis)) if point else cutlass.Float64(0.0)
    for j in cutlass.range_constexpr(3):
        x += (
            cutlass.Float64(qa.load(offset + 3 + 3 * j + axis))
            * frame[frame_offset + j]
        )
    return x


@common_kernel
@cute.jit
def motion_at(
    qa: GMemRead[F32],
    qt: GMemRead[F32],
    modes: GMemRead[F64],
    pose_offset: int | Integer,
    modes_offset: int | Integer,
    r: CuteTensorLike,
    r_offset: int | Integer,
    axis: int | Integer,
    component: int | Integer,
    point: bool | Boolean,
) -> Float:
    value = cutlass.Float64(0.0)
    if component < 3:
        if point and component == axis:
            value = cutlass.Float64(qt.load(pose_offset + axis)) - cutlass.Float64(
                qa.load(pose_offset + axis)
            )
    else:
        for j in cutlass.range_constexpr(3):
            value += (
                modes.load(modes_offset + 9 * (component - 3) + 3 * axis + j)
                * r[r_offset + j]
            )
    return value


@common_kernel
@cute.jit
def inverse_shared(
    a: SMemReadView[F64], offset: int | Integer, inv: SMemProducer[F64]
) -> bool | Boolean:
    t = cute.arch.thread_idx()[0]
    i, j = (t // 3, t % 3)
    cofactor = cutlass.Float64(0.0)
    if t < 9:
        u, v = ((j + 1) % 3, (j + 2) % 3)
        k, l = ((i + 1) % 3, (i + 2) % 3)
        cofactor = a.load(offset + (3 * u + k)) * a.load(offset + (3 * v + l)) - a.load(
            offset + (3 * u + l)
        ) * a.load(offset + (3 * v + k))
    c0 = cute.arch.shuffle_sync(cofactor, 0)
    c1 = cute.arch.shuffle_sync(cofactor, 3)
    c2 = cute.arch.shuffle_sync(cofactor, 6)
    det = (
        a.load(offset + (3 * 0 + 0)) * c0
        + a.load(offset + (3 * 0 + 1)) * c1
        + a.load(offset + (3 * 0 + 2)) * c2
    )
    valid = det > 0.0 and cute.math.isfinite(det)
    if valid and t < 9:
        inv.store(cofactor / det, (i, j))
    cute.arch.sync_warp()
    return valid
