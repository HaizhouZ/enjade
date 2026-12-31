"""Local MPM chord screening and projection."""

from typing import Protocol

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Float64, Int32, Integer, Pointer
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    LaunchConfig,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.domains.mpm.mpm_chords.components import Counter, Minimum
from enjade.domains.mpm.mpm_chords.spec import LocalSpec
from enjade.domains.mpm.mpm_chords.workspace import ChordWorkspace


class FloatRead(Protocol):
    def load(self, coord: int | Integer) -> Float32: ...


@cute.extern(name="__nv_double2float_rd", overloaded=False)
def _down(x: Float64) -> Float32: ...


@common_kernel
@cute.jit
def load_rw3(x: GMemReadWrite[F32], offset: int | Integer) -> LocalTensor:
    (v,) = local_arrays(1)
    for j in cutlass.range_constexpr(3):
        v[j] = x.load(offset + j)
    return v


@common_kernel
@cute.jit
def load_read3(x: GMemRead[F32], offset: int | Integer) -> LocalTensor:
    (v,) = local_arrays(1)
    for j in cutlass.range_constexpr(3):
        v[j] = x.load(offset + j)
    return v


@common_kernel
@cute.jit
def load_read4(x: GMemRead[F32], offset: int | Integer) -> LocalTensor:
    (v,) = local_arrays(1, (4,))
    for j in cutlass.range_constexpr(4):
        v[j] = x.load(offset + j)
    return v


@common_kernel
@cute.jit
def load_int5(x: GMemRead[I32], offset: int | Integer) -> LocalTensor:
    (v,) = local_arrays(1, (5,), cutlass.Int32)
    for j in cutlass.range_constexpr(5):
        v[j] = x.load(offset + j)
    return v


@common_kernel
@cute.jit
def _insert(
    ids: LocalTensor,
    values: LocalTensor,
    size: int | Integer,
    col: int | Integer,
    x: float | Float,
) -> int | Integer:
    if x != 0.0:
        p = cutlass.Int32(0)
        while p < size and ids[p] < col:
            p += 1
        if p < size and ids[p] == col:
            values[p] += x
        else:
            j = size
            while j > p:
                ids[j] = ids[j - 1]
                values[j] = values[j - 1]
                j -= 1
            ids[p] = col
            values[p] = x
            size += 1
    return size


@common_kernel
@cute.jit
def _cap(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    col: int | Integer,
) -> float | Float:
    result = cutlass.Float32(1)
    if col >= g_first:
        i = col + (g_last - g_first)
        if i < g_soft:
            result = g_caps.load(i)
        else:
            result = g_group_cap.load(i - g_soft)
    return result


@common_kernel
@cute.jit
def _groups(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    tid: int | Integer,
    step: int | Integer,
) -> None:
    lane = tid % 32
    for group in cutlass.range(tid // 32, g_groups, step // 32):
        bound, cost = (cutlass.Float32(1), cutlass.Float32(0))
        for k in cutlass.range(g_offsets.load(group), g_offsets.load(group + 1)):
            b = g_members.load(k)
            bound = min(bound, g_caps.load(g_vertices + b))
            if g_terminal != 0:
                begin, end = (g_ranges.load(b), g_ranges.load(b + 1))
                length = cutlass.Float32(0)
                for v in cutlass.range(begin + lane, end, 32):
                    length += g_coverage.load(5 * (g_soft + v) + 4)
                if end > begin:
                    cost += length / cutlass.Float32(end - begin)
        if g_terminal != 0:
            for level in cutlass.range_constexpr(5):
                cost += cute.arch.shuffle_sync_down(cost, 16 >> level)
        if lane == 0:
            g_group_cap.store(bound, group)
            if g_terminal != 0:
                i = g_n - g_groups + group
                g_packed.store(1.0, i)
                g_packed.store(1000.0 * cost * bound, g_n + 9 + i)


@common_kernel
@cute.jit
def _publish(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    i: int | Integer,
    x: float | Float,
) -> None:
    if packed_count == 0:
        g_factor.store(1.0, i)
        if i < g_first or i >= g_last:
            for b in cutlass.range_constexpr(3):
                g_delta.store(g_delta.load(3 * i + b) * x, 3 * i + b)
    else:
        v = i if i < g_first else i + g_last - g_first
        fraction = x * _cap(
            g_workers,
            g_first,
            g_last,
            g_n,
            g_capacity,
            g_stride,
            g_gamma,
            g_mapped,
            g_weights,
            g_coverage,
            g_delta,
            g_pairs,
            g_live,
            g_normal,
            g_coeff,
            g_cloth,
            g_status,
            g_ids,
            g_count,
            g_cols,
            g_values,
            g_bounds,
            g_unit,
            g_result,
            g_factor,
            g_soft,
            g_vertices,
            g_groups,
            g_owners,
            g_caps,
            g_body_factor,
            g_packed,
            g_group_of,
            g_offsets,
            g_members,
            g_ranges,
            g_group_cap,
            g_positions,
            g_anchor,
            g_motion,
            g_radius,
            g_slack,
            g_passes,
            g_terminal,
            packed_count,
            motion_count,
            status_flag,
            counter,
            i,
        )
        if v < g_soft:
            for b in cutlass.range_constexpr(3):
                g_delta.store(g_delta.load(3 * v + b) * fraction, 3 * v + b)
            g_factor.store(1.0, v)
        else:
            group = v - g_soft
            for k in cutlass.range(g_offsets.load(group), g_offsets.load(group + 1)):
                g_body_factor.store(fraction, g_members.load(k))


@common_kernel
@cute.jit
def _cover(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    i: int | Integer,
) -> None:
    pos, neg, above, below, extent = local_arrays(5)
    pos.fill(0.0)
    neg.fill(0.0)
    above.fill(0.0)
    below.fill(0.0)
    chord = load_rw3(g_delta, 3 * (g_first + i))
    total = cutlass.Float32(0)
    for k in cutlass.range_constexpr(4):
        node = g_mapped.load(4 * i + k)
        if node >= 0:
            w = g_weights.load(4 * i + k)
            total += w
            for j in cutlass.range_constexpr(3):
                d = g_delta.load(3 * node + j) * w
                pos[j] += max(0.0, d)
                neg[j] += max(0.0, -d)
                r = d - w * chord[j]
                above[j] += max(0.0, r)
                below[j] += max(0.0, -r)
    extra = cutlass.Float32(0)
    for j in cutlass.range_constexpr(3):
        overshoot = max(0.0, total - 1.0) * abs(chord[j])
        extra = max(extra, max(above[j], below[j]) + overshoot)
        extent[j] = max(pos[j], neg[j])
    radius = cute.math.sqrt(dot(extent, extent))
    g_radius.store(radius * (1.0 + 2e-06), i)
    bend = max(extra + 2e-06 * radius, g_slack / 8.0)
    g_coverage.store(8.0 * bend, 5 * (g_first + i) + 3)
    g_coverage.store(
        max(g_radius.load(i), cute.math.sqrt(dot(chord, chord)) + 1.732051 * bend),
        5 * (g_first + i) + 4,
    )


@common_kernel
@cute.jit
def _endpoint(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    ids: LocalTensor,
    values: LocalTensor,
    size: int | Integer,
    i: int | Integer,
    normal: LocalTensor,
    sign: float | Float,
    direction: float | Float,
) -> int | Integer:
    mixed = packed_count > 0
    if i >= g_first and i < g_last:
        for j in cutlass.range_constexpr(4):
            at = 4 * (i - g_first) + j
            node = g_mapped.load(at)
            if node >= 0:
                d = cutlass.Float64(0)
                for k in cutlass.range_constexpr(3):
                    d += cutlass.Float64(normal[k]) * cutlass.Float64(
                        g_delta.load(3 * node + k)
                    )
                col = node if mixed else 3 * node
                size = _insert(
                    ids,
                    values,
                    size,
                    col,
                    sign * cutlass.Float64(g_weights.load(at)) * d,
                )
    elif mixed:
        vertex = i
        if i >= g_soft:
            vertex = g_soft + g_group_of.load(g_owners.load(i))
        col = vertex - (g_last - g_first)
        if col < g_first or col >= g_n:
            status_flag.store(cutlass.Int32(32), 0 + 2)
        else:
            x = -cutlass.Float64(direction) * cutlass.Float64(
                _cap(
                    g_workers,
                    g_first,
                    g_last,
                    g_n,
                    g_capacity,
                    g_stride,
                    g_gamma,
                    g_mapped,
                    g_weights,
                    g_coverage,
                    g_delta,
                    g_pairs,
                    g_live,
                    g_normal,
                    g_coeff,
                    g_cloth,
                    g_status,
                    g_ids,
                    g_count,
                    g_cols,
                    g_values,
                    g_bounds,
                    g_unit,
                    g_result,
                    g_factor,
                    g_soft,
                    g_vertices,
                    g_groups,
                    g_owners,
                    g_caps,
                    g_body_factor,
                    g_packed,
                    g_group_of,
                    g_offsets,
                    g_members,
                    g_ranges,
                    g_group_cap,
                    g_positions,
                    g_anchor,
                    g_motion,
                    g_radius,
                    g_slack,
                    g_passes,
                    g_terminal,
                    packed_count,
                    motion_count,
                    status_flag,
                    counter,
                    col,
                )
            )
            size = _insert(ids, values, size, col, x)
    else:
        scalar = cutlass.Boolean(True)
        if g_terminal != 0:
            scalar = g_cloth.load(i) != 0
        for k in cutlass.range_constexpr(3):
            col = 3 * i + (0 if scalar else k)
            x = (
                sign
                * cutlass.Float64(normal[k])
                * cutlass.Float64(g_delta.load(3 * i + k))
            )
            size = _insert(ids, values, size, col, x)
    return size


@common_kernel
@cute.jit
def _rotating(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    pair: LocalTensor,
    normal: LocalTensor,
    direction: LocalTensor,
) -> tuple[Boolean, Float32]:
    point = pair[1]
    valid = motion_count > 0 and point >= g_first and (point < g_last)
    for i in cutlass.range_constexpr(2, 5):
        valid = valid and pair[i] >= g_soft and (pair[i] < g_vertices)
    body = cutlass.Int32(-1)
    if valid:
        body = g_owners.load(pair[2])
        valid = (
            body >= 0
            and g_owners.load(pair[3]) == body
            and (g_owners.load(pair[4]) == body)
        )
    relative = cutlass.Float32(0)
    if valid:
        t = load_read3(g_motion, 6 * body)
        w = load_read3(g_motion, 6 * body + 3)
        valid = w[0] != 0.0 or w[1] != 0.0 or w[2] != 0.0
        if valid:
            arm, h, curvature = local_arrays(3, (3,), cutlass.Float64)
            theta2, ht, kr = (
                cutlass.Float64(0),
                cutlass.Float64(0),
                cutlass.Float64(0),
            )
            n2, u2, t2, closing = (
                cutlass.Float64(0),
                cutlass.Float64(0),
                cutlass.Float64(0),
                cutlass.Float64(0),
            )
            for j in cutlass.range_constexpr(3):
                arm[j] = cutlass.Float64(
                    g_positions.load(3 * point + j)
                ) - cutlass.Float64(g_anchor.load(7 * body + j))
            for j in cutlass.range_constexpr(3):
                k, l = ((j + 1) % 3, (j + 2) % 3)
                r = cutlass.Float64(w[k]) * arm[l] - cutlass.Float64(w[l]) * arm[k]
                h[j] = cutlass.Float64(w[k]) * cutlass.Float64(
                    normal[l]
                ) - cutlass.Float64(w[l]) * cutlass.Float64(normal[k])
                theta2 += cutlass.Float64(w[j]) * cutlass.Float64(w[j])
                ht += h[j] * cutlass.Float64(t[j])
                kr -= h[j] * r
                n2 += h[j] * h[j]
                u2 += r * r
                t2 += cutlass.Float64(t[j]) * cutlass.Float64(t[j])
                closing += cutlass.Float64(normal[j]) * (cutlass.Float64(t[j]) + r)
            radius = cutlass.Float64(g_radius.load(point - g_first))
            error = cute.math.sqrt(n2) * (
                0.5 * cute.math.sqrt(u2) + cute.math.sqrt(t2) + radius
            )
            if theta2 < 1.0:
                for j in cutlass.range_constexpr(3):
                    k, l = ((j + 1) % 3, (j + 2) % 3)
                    curvature[j] = (
                        cutlass.Float64(w[k]) * h[l] - cutlass.Float64(w[l]) * h[k]
                    )
                loss = max(cutlass.Float64(0), ht - 0.5 * kr)
                for i in cutlass.range_constexpr(4):
                    at = 4 * (point - g_first) + i
                    node = g_mapped.load(at)
                    if node >= 0:
                        hv, kv = (cutlass.Float64(0), cutlass.Float64(0))
                        for j in cutlass.range_constexpr(3):
                            hv += h[j] * cutlass.Float64(g_delta.load(3 * node + j))
                            kv += curvature[j] * cutlass.Float64(
                                g_delta.load(3 * node + j)
                            )
                        loss += cutlass.Float64(g_weights.load(at)) * max(
                            cutlass.Float64(0), max(-hv, -hv - 0.5 * kv)
                        )
                theta = cute.math.sqrt(theta2)
                loss += (
                    cute.math.sqrt(n2)
                    * theta
                    * (
                        (cute.math.sqrt(u2) + theta * radius) / 6.0
                        + 0.5 * cute.math.sqrt(t2)
                    )
                )
                error = min(error, loss)
            relative = cutlass.Float32(_down(-closing - error))
            valid = cute.math.isfinite(relative) and relative > min(
                direction[1], min(direction[2], direction[3])
            )
    return (valid, relative)


@common_kernel
@cute.jit
def _row(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    i: int | Integer,
    count: int | Integer,
    code: int | Integer,
    pack: Constexpr[bool],
) -> None:
    p, h = (code // 4, code % 4)
    pair = load_int5(g_pairs, 5 * p)
    edge = pair[0] != 0
    if edge or h != 3:
        left = h // 2 if edge else 0
        right = 2 + h % 2 if edge else 1 + h
        l, r = (pair[1 + left], pair[1 + right])
        vertices = g_vertices if packed_count > 0 else g_n
        normal = load_read3(g_normal, g_stride * p)
        direction = load_read4(g_coeff, 8 * p + 4)
        limit = cutlass.Float64(g_gamma) * cutlass.Float64(g_coeff.load(8 * p + h))
        right_projection = direction[right]
        valid = (
            l >= 0
            and l < vertices
            and (r >= 0)
            and (r < vertices)
            and cute.math.isfinite(limit)
            and cute.math.isfinite(right_projection)
            and cute.math.isfinite(direction[left])
        )
        if not valid:
            status_flag.store(cutlass.Int32(32), 0 + 2)
        else:
            if not edge and g_groups != 0:
                rotate, relative = _rotating(
                    g_workers,
                    g_first,
                    g_last,
                    g_n,
                    g_capacity,
                    g_stride,
                    g_gamma,
                    g_mapped,
                    g_weights,
                    g_coverage,
                    g_delta,
                    g_pairs,
                    g_live,
                    g_normal,
                    g_coeff,
                    g_cloth,
                    g_status,
                    g_ids,
                    g_count,
                    g_cols,
                    g_values,
                    g_bounds,
                    g_unit,
                    g_result,
                    g_factor,
                    g_soft,
                    g_vertices,
                    g_groups,
                    g_owners,
                    g_caps,
                    g_body_factor,
                    g_packed,
                    g_group_of,
                    g_offsets,
                    g_members,
                    g_ranges,
                    g_group_cap,
                    g_positions,
                    g_anchor,
                    g_motion,
                    g_radius,
                    g_slack,
                    g_passes,
                    g_terminal,
                    packed_count,
                    motion_count,
                    status_flag,
                    counter,
                    pair,
                    normal,
                    direction,
                )
                if rotate:
                    valid = h == 0
                    right_projection = relative
                    gap = min(
                        g_coeff.load(8 * p),
                        min(g_coeff.load(8 * p + 1), g_coeff.load(8 * p + 2)),
                    )
                    limit = cutlass.Float64(g_gamma) * cutlass.Float64(gap)
            if cutlass.const_expr(not pack):
                valid_active = valid and packed_count > 0 and (limit > 0.0)
                if valid_active:
                    norm2 = cutlass.Float64(0)
                    for k in cutlass.range_constexpr(3):
                        norm2 += cutlass.Float64(normal[k]) * cutlass.Float64(normal[k])
                    norm, bound = (cute.math.sqrt(norm2), cutlass.Float64(0))
                    for j in cutlass.range_constexpr(2):
                        v = l if cutlass.const_expr(j == 0) else r
                        proj = (
                            direction[left]
                            if cutlass.const_expr(j == 0)
                            else right_projection
                        )
                        if v >= g_first and v < g_last:
                            bound += norm * cutlass.Float64(g_radius.load(v - g_first))
                        elif proj < 0.0:
                            bound -= cutlass.Float64(proj)
                    if (
                        bound < limit - 1e-14
                        and cute.math.isfinite(bound)
                        and cute.math.isfinite(limit)
                    ):
                        valid = cutlass.Boolean(False)
            if valid:
                (ids,) = local_arrays(1, (8,), cutlass.Int32)
                (values,) = local_arrays(1, (8,), cutlass.Float64)
                ids.fill(0)
                values.fill(0.0)
                size = _endpoint(
                    g_workers,
                    g_first,
                    g_last,
                    g_n,
                    g_capacity,
                    g_stride,
                    g_gamma,
                    g_mapped,
                    g_weights,
                    g_coverage,
                    g_delta,
                    g_pairs,
                    g_live,
                    g_normal,
                    g_coeff,
                    g_cloth,
                    g_status,
                    g_ids,
                    g_count,
                    g_cols,
                    g_values,
                    g_bounds,
                    g_unit,
                    g_result,
                    g_factor,
                    g_soft,
                    g_vertices,
                    g_groups,
                    g_owners,
                    g_caps,
                    g_body_factor,
                    g_packed,
                    g_group_of,
                    g_offsets,
                    g_members,
                    g_ranges,
                    g_group_cap,
                    g_positions,
                    g_anchor,
                    g_motion,
                    g_radius,
                    g_slack,
                    g_passes,
                    g_terminal,
                    packed_count,
                    motion_count,
                    status_flag,
                    counter,
                    ids,
                    values,
                    cutlass.Int32(0),
                    l,
                    normal,
                    cutlass.Float64(-1),
                    direction[left],
                )
                size = _endpoint(
                    g_workers,
                    g_first,
                    g_last,
                    g_n,
                    g_capacity,
                    g_stride,
                    g_gamma,
                    g_mapped,
                    g_weights,
                    g_coverage,
                    g_delta,
                    g_pairs,
                    g_live,
                    g_normal,
                    g_coeff,
                    g_cloth,
                    g_status,
                    g_ids,
                    g_count,
                    g_cols,
                    g_values,
                    g_bounds,
                    g_unit,
                    g_result,
                    g_factor,
                    g_soft,
                    g_vertices,
                    g_groups,
                    g_owners,
                    g_caps,
                    g_body_factor,
                    g_packed,
                    g_group_of,
                    g_offsets,
                    g_members,
                    g_ranges,
                    g_group_cap,
                    g_positions,
                    g_anchor,
                    g_motion,
                    g_radius,
                    g_slack,
                    g_passes,
                    g_terminal,
                    packed_count,
                    motion_count,
                    status_flag,
                    counter,
                    ids,
                    values,
                    size,
                    r,
                    normal,
                    cutlass.Float64(1),
                    right_projection,
                )
                top, scale = (cutlass.Float64(0), abs(limit))
                for j in cutlass.range(size):
                    top += max(cutlass.Float64(0), values[j])
                    scale = max(scale, abs(values[j]))
                    if not cute.math.isfinite(values[j]):
                        status_flag.store(cutlass.Int32(32), 0 + 2)
                if not cute.math.isfinite(limit):
                    status_flag.store(cutlass.Int32(32), 0 + 2)
                elif cutlass.const_expr(not pack):
                    if top >= limit - 1e-14 and (top > 0.0 or limit < 0.0):
                        idx = counter.load((0, cutlass.Int32(1)))
                        g_ids.store(code, idx)
                else:
                    at = 2 * count + 14 * i
                    g_cols.store(~at, 2 * i)
                    g_cols.store(~(at + 7), 2 * i + 1)
                    inv = 1.0 / scale if scale > 0.0 else cutlass.Float64(1)
                    for j in cutlass.range_constexpr(14):
                        col, value = (cutlass.Int32(1), cutlass.Float64(0))
                        if cutlass.const_expr(j < 8):
                            size_active = j < size
                            if size_active:
                                col, value = (ids[j], values[j] * inv)
                        g_cols.store(col, at + j)
                        g_values.store(value, j * count + i)
                    g_bounds.store(limit * inv, i)


@common_kernel
@cute.jit
def _expand(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    tid: int | Integer,
    step: int | Integer,
    pack: Constexpr[bool],
) -> None:
    live = g_live.load(0)
    if live < 0 or live > g_capacity:
        if tid == 0:
            status_flag.store(cutlass.Int32(32), 0 + 2)
    else:
        count = g_count.load(0) if cutlass.const_expr(pack) else 4 * live
        for i in cutlass.range(tid, count, step):
            code = g_ids.load(i) if cutlass.const_expr(pack) else i
            _row(
                g_workers,
                g_first,
                g_last,
                g_n,
                g_capacity,
                g_stride,
                g_gamma,
                g_mapped,
                g_weights,
                g_coverage,
                g_delta,
                g_pairs,
                g_live,
                g_normal,
                g_coeff,
                g_cloth,
                g_status,
                g_ids,
                g_count,
                g_cols,
                g_values,
                g_bounds,
                g_unit,
                g_result,
                g_factor,
                g_soft,
                g_vertices,
                g_groups,
                g_owners,
                g_caps,
                g_body_factor,
                g_packed,
                g_group_of,
                g_offsets,
                g_members,
                g_ranges,
                g_group_cap,
                g_positions,
                g_anchor,
                g_motion,
                g_radius,
                g_slack,
                g_passes,
                g_terminal,
                packed_count,
                motion_count,
                status_flag,
                counter,
                i,
                count,
                code,
                pack,
            )


@common_kernel
@cute.jit
def _relax(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    tid: int | Integer,
    step: int | Integer,
    x: FloatRead,
    minimum: Minimum,
) -> None:
    count = g_count.load(0)
    divisor = 1 if packed_count > 0 else 3
    for i in cutlass.range(tid, count, step):
        pos, budget = (cutlass.Float64(0), g_bounds.load(i))
        for k in cutlass.range(8):
            c = g_values.load(k * count + i)
            if c > 0.0:
                pos += c
            elif c < 0.0:
                budget -= c * cutlass.Float64(
                    x.load(g_cols.load(2 * count + 14 * i + k) // divisor)
                )
        if pos > budget and pos > 0.0:
            cap = cutlass.Float32(_down(max(cutlass.Float64(0), budget) / pos))
            for k in cutlass.range(8):
                if g_values.load(k * count + i) > 0.0:
                    col = g_cols.load(2 * count + 14 * i + k) // divisor
                    minimum[col] = cap.bitcast(cutlass.Uint32)


@common_kernel
@cute.jit
def _patch(
    g_workers: Int32,
    g_first: Int32,
    g_last: Int32,
    g_n: Int32,
    g_capacity: Int32,
    g_stride: Int32,
    g_gamma: Float32,
    g_mapped: GMemRead[I32],
    g_weights: GMemRead[F32],
    g_coverage: GMemReadWrite[F32],
    g_delta: GMemReadWrite[F32],
    g_pairs: GMemRead[I32],
    g_live: GMemRead[I32],
    g_normal: GMemRead[F32],
    g_coeff: GMemRead[F32],
    g_cloth: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_ids: GMemReadWrite[I32],
    g_count: GMemReadWrite[I32],
    g_cols: GMemReadWrite[I32],
    g_values: GMemReadWrite[F64],
    g_bounds: GMemReadWrite[F64],
    g_unit: GMemReadWrite[F32],
    g_result: GMemReadWrite[F32],
    g_factor: GMemReadWrite[F32],
    g_soft: Int32,
    g_vertices: Int32,
    g_groups: Int32,
    g_owners: GMemRead[I32],
    g_caps: GMemRead[F32],
    g_body_factor: GMemReadWrite[F32],
    g_packed: GMemReadWrite[F32],
    g_group_of: GMemRead[I32],
    g_offsets: GMemRead[I32],
    g_members: GMemRead[I32],
    g_ranges: GMemRead[I32],
    g_group_cap: GMemReadWrite[F32],
    g_positions: GMemRead[F32],
    g_anchor: GMemRead[F32],
    g_motion: GMemRead[F32],
    g_radius: GMemReadWrite[F32],
    g_slack: Float32,
    g_passes: Int32,
    g_terminal: Int32,
    packed_count: Int32,
    motion_count: Int32,
    status_flag: GMemWrite[I32],
    counter: GMemReadWrite[I32],
    tid: int | Integer,
    step: int | Integer,
    scratch: Pointer,
    spec: LocalSpec,
) -> None:
    if g_count.load(0) == 0:
        for i in cutlass.range(tid, g_n, step):
            _publish(
                g_workers,
                g_first,
                g_last,
                g_n,
                g_capacity,
                g_stride,
                g_gamma,
                g_mapped,
                g_weights,
                g_coverage,
                g_delta,
                g_pairs,
                g_live,
                g_normal,
                g_coeff,
                g_cloth,
                g_status,
                g_ids,
                g_count,
                g_cols,
                g_values,
                g_bounds,
                g_unit,
                g_result,
                g_factor,
                g_soft,
                g_vertices,
                g_groups,
                g_owners,
                g_caps,
                g_body_factor,
                g_packed,
                g_group_of,
                g_offsets,
                g_members,
                g_ranges,
                g_group_cap,
                g_positions,
                g_anchor,
                g_motion,
                g_radius,
                g_slack,
                g_passes,
                g_terminal,
                packed_count,
                motion_count,
                status_flag,
                counter,
                i,
                1.0,
            )
    else:
        layout = cute.make_layout((g_n,))
        first = cute.make_tensor(scratch, layout)
        with ChordWorkspace(spec, first) as initial, initial.produce_stage() as dst:
            for i in cutlass.range(tid, g_n, step):
                dst.store(0.0, i)
        for j in cutlass.range(g_passes):
            src_ptr = scratch + (j % 2) * g_n
            dst_ptr = scratch + ((j + 1) % 2) * g_n
            src_tensor = cute.make_tensor(src_ptr, layout)
            dst_tensor = cute.make_tensor(dst_ptr, layout)
            with ChordWorkspace(spec, src_tensor) as source:
                with source.produce_stage():
                    pass
                with (
                    source.consume_stage() as src,
                    ChordWorkspace(spec, dst_tensor) as destination,
                    destination.produce_stage() as dst,
                ):
                    for i in cutlass.range(tid, g_n, step):
                        dst.store(1.0, i)
                    cute.arch.sync_threads()
                    minimum = Minimum(
                        spec, cute.recast_ptr(dst_ptr, dtype=cutlass.Uint32)
                    )
                    _relax(
                        g_workers,
                        g_first,
                        g_last,
                        g_n,
                        g_capacity,
                        g_stride,
                        g_gamma,
                        g_mapped,
                        g_weights,
                        g_coverage,
                        g_delta,
                        g_pairs,
                        g_live,
                        g_normal,
                        g_coeff,
                        g_cloth,
                        g_status,
                        g_ids,
                        g_count,
                        g_cols,
                        g_values,
                        g_bounds,
                        g_result,
                        g_factor,
                        g_soft,
                        g_vertices,
                        g_groups,
                        g_owners,
                        g_caps,
                        g_body_factor,
                        g_packed,
                        g_group_of,
                        g_offsets,
                        g_members,
                        g_ranges,
                        g_group_cap,
                        g_positions,
                        g_anchor,
                        g_motion,
                        g_radius,
                        g_slack,
                        g_passes,
                        g_terminal,
                        packed_count,
                        motion_count,
                        status_flag,
                        counter,
                        tid,
                        step,
                        src.as_read_view(),
                        minimum,
                    )
                    cute.arch.sync_threads()
        final = cute.make_tensor(scratch + (g_passes % 2) * g_n, layout)
        with ChordWorkspace(spec, final) as result:
            with result.produce_stage():
                pass
            with result.consume_stage() as src:
                for i in cutlass.range(tid, g_n, step):
                    _publish(
                        g_workers,
                        g_first,
                        g_last,
                        g_n,
                        g_capacity,
                        g_stride,
                        g_gamma,
                        g_mapped,
                        g_weights,
                        g_coverage,
                        g_delta,
                        g_pairs,
                        g_live,
                        g_normal,
                        g_coeff,
                        g_cloth,
                        g_status,
                        g_ids,
                        g_count,
                        g_cols,
                        g_values,
                        g_bounds,
                        g_unit,
                        g_result,
                        g_factor,
                        g_soft,
                        g_vertices,
                        g_groups,
                        g_owners,
                        g_caps,
                        g_body_factor,
                        g_packed,
                        g_group_of,
                        g_offsets,
                        g_members,
                        g_ranges,
                        g_group_cap,
                        g_positions,
                        g_anchor,
                        g_motion,
                        g_radius,
                        g_slack,
                        g_passes,
                        g_terminal,
                        packed_count,
                        motion_count,
                        status_flag,
                        counter,
                        i,
                        src.as_read_view().load(i),
                    )


@aot_kernel("solver_mpm_local_local")
@variants(*(LocalSpec(i) for i in range(12)))
class ChordKernel(CuteKernel[LocalSpec]):
    @classmethod
    def default_spec(cls) -> LocalSpec:
        return LocalSpec(0)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="local",
            tensors=(
                SymbolicTensorSpec("mapped", "int32", (SymDim("mapped0"),), 4, "read"),
                SymbolicTensorSpec(
                    "weights", "float32", (SymDim("weights0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "coverage", "float32", (SymDim("coverage0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "delta", "float32", (SymDim("delta0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("pairs", "int32", (SymDim("pairs0"),), 4, "read"),
                SymbolicTensorSpec("live", "int32", (SymDim("live0"),), 4, "read"),
                SymbolicTensorSpec(
                    "normal", "float32", (SymDim("normal0"),), 4, "read"
                ),
                SymbolicTensorSpec("coeff", "float32", (SymDim("coeff0"),), 4, "read"),
                SymbolicTensorSpec("cloth", "int32", (SymDim("cloth0"),), 4, "read"),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("ids", "int32", (SymDim("ids0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "count", "int32", (SymDim("count0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("cols", "int32", (SymDim("cols0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "values", "float64", (SymDim("values0"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "bounds", "float64", (SymDim("bounds0"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "unit", "float32", (SymDim("unit0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "result", "float32", (SymDim("result0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "factor", "float32", (SymDim("factor0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("owners", "int32", (SymDim("owners0"),), 4, "read"),
                SymbolicTensorSpec("caps", "float32", (SymDim("caps0"),), 4, "read"),
                SymbolicTensorSpec(
                    "body_factor", "float32", (SymDim("body_factor0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "packed", "float32", (SymDim("packed0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "group_of", "int32", (SymDim("group_of0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "offsets", "int32", (SymDim("offsets0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "members", "int32", (SymDim("members0"),), 4, "read"
                ),
                SymbolicTensorSpec("ranges", "int32", (SymDim("ranges0"),), 4, "read"),
                SymbolicTensorSpec(
                    "group_cap", "float32", (SymDim("group_cap0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "positions", "float32", (SymDim("positions0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "anchor", "float32", (SymDim("anchor0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "motion", "float32", (SymDim("motion0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "radius", "float32", (SymDim("radius0"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        threads = 256 if self.spec.stage in (3, 6, 7) else 128
        return LaunchConfig(grid=(workers, 1, 1), block=(threads, 1, 1))

    @cute.jit
    def launch(
        self,
        workers: Int32,
        first: Int32,
        last: Int32,
        n: Int32,
        capacity: Int32,
        stride: Int32,
        gamma: Float32,
        mapped: CuteTensorLike,
        weights: CuteTensorLike,
        coverage: CuteTensorLike,
        delta: CuteTensorLike,
        pairs: CuteTensorLike,
        live: CuteTensorLike,
        normal: CuteTensorLike,
        coeff: CuteTensorLike,
        cloth: CuteTensorLike,
        status: Addressable,
        ids: CuteTensorLike,
        count: Addressable,
        cols: CuteTensorLike,
        values: CuteTensorLike,
        bounds: CuteTensorLike,
        unit: CuteTensorLike,
        result: Addressable,
        factor: CuteTensorLike,
        soft: Int32,
        vertices: Int32,
        groups: Int32,
        owners: CuteTensorLike,
        caps: CuteTensorLike,
        body_factor: CuteTensorLike,
        packed: CuteTensorLike,
        group_of: CuteTensorLike,
        offsets: CuteTensorLike,
        members: CuteTensorLike,
        ranges: CuteTensorLike,
        group_cap: CuteTensorLike,
        positions: CuteTensorLike,
        anchor: CuteTensorLike,
        motion: CuteTensorLike,
        radius: CuteTensorLike,
        slack: Float32,
        passes: Int32,
        terminal: Int32,
        stream: CuteStreamLike,
    ) -> None:
        mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        coverage_view: GMemReadWrite[F32] = GMemReadWrite(coverage, alignment_bytes=4)
        delta_view: GMemReadWrite[F32] = GMemReadWrite(delta, alignment_bytes=4)
        pairs_view: GMemRead[I32] = GMemRead(pairs, alignment_bytes=4)
        live_view: GMemRead[I32] = GMemRead(live, alignment_bytes=4)
        normal_view: GMemRead[F32] = GMemRead(normal, alignment_bytes=4)
        coeff_view: GMemRead[F32] = GMemRead(coeff, alignment_bytes=4)
        cloth_view: GMemRead[I32] = GMemRead(cloth, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        ids_view: GMemReadWrite[I32] = GMemReadWrite(ids, alignment_bytes=4)
        count_view: GMemReadWrite[I32] = GMemReadWrite(count, alignment_bytes=4)
        cols_view: GMemReadWrite[I32] = GMemReadWrite(cols, alignment_bytes=4)
        values_view: GMemReadWrite[F64] = GMemReadWrite(values, alignment_bytes=8)
        bounds_view: GMemReadWrite[F64] = GMemReadWrite(bounds, alignment_bytes=8)
        unit_view: GMemReadWrite[F32] = GMemReadWrite(unit, alignment_bytes=4)
        result_view: GMemReadWrite[F32] = GMemReadWrite(result, alignment_bytes=4)
        factor_view: GMemReadWrite[F32] = GMemReadWrite(factor, alignment_bytes=4)
        owners_view: GMemRead[I32] = GMemRead(owners, alignment_bytes=4)
        caps_view: GMemRead[F32] = GMemRead(caps, alignment_bytes=4)
        body_factor_view: GMemReadWrite[F32] = GMemReadWrite(
            body_factor, alignment_bytes=4
        )
        packed_view: GMemReadWrite[F32] = GMemReadWrite(packed, alignment_bytes=4)
        group_of_view: GMemRead[I32] = GMemRead(group_of, alignment_bytes=4)
        offsets_view: GMemRead[I32] = GMemRead(offsets, alignment_bytes=4)
        members_view: GMemRead[I32] = GMemRead(members, alignment_bytes=4)
        ranges_view: GMemRead[I32] = GMemRead(ranges, alignment_bytes=4)
        group_cap_view: GMemReadWrite[F32] = GMemReadWrite(group_cap, alignment_bytes=4)
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        anchor_view: GMemRead[F32] = GMemRead(anchor, alignment_bytes=4)
        motion_view: GMemRead[F32] = GMemRead(motion, alignment_bytes=4)
        radius_view: GMemReadWrite[F32] = GMemReadWrite(radius, alignment_bytes=4)
        status_component = AtomicFlags(self.spec, status.iterator)
        count_component = Counter(self.spec, count.iterator)
        minimum_component = Minimum(
            self.spec, cute.recast_ptr(result.iterator, dtype=cutlass.Uint32)
        )
        threads = 256 if cutlass.const_expr(self.spec.stage in (3, 6, 7)) else 128
        shared = 8 * n if cutlass.const_expr(self.spec.stage in (6, 7)) else 0
        self.kernel(
            workers,
            first,
            last,
            n,
            capacity,
            stride,
            gamma,
            mapped_view,
            weights_view,
            coverage_view,
            delta_view,
            pairs_view,
            live_view,
            normal_view,
            coeff_view,
            cloth_view,
            status_view,
            ids_view,
            count_view,
            cols_view,
            values_view,
            bounds_view,
            unit_view,
            result_view,
            factor_view,
            soft,
            vertices,
            groups,
            owners_view,
            caps_view,
            body_factor_view,
            packed_view,
            group_of_view,
            offsets_view,
            members_view,
            ranges_view,
            group_cap_view,
            positions_view,
            anchor_view,
            motion_view,
            radius_view,
            slack,
            passes,
            terminal,
            cute.size(packed, mode=[0]),
            cute.size(motion, mode=[0]),
            status_component,
            count_component,
            minimum_component,
        ).launch(
            grid=(workers, 1, 1), block=(threads, 1, 1), smem=shared, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        g_workers: Int32,
        g_first: Int32,
        g_last: Int32,
        g_n: Int32,
        g_capacity: Int32,
        g_stride: Int32,
        g_gamma: Float32,
        g_mapped: GMemRead[I32],
        g_weights: GMemRead[F32],
        g_coverage: GMemReadWrite[F32],
        g_delta: GMemReadWrite[F32],
        g_pairs: GMemRead[I32],
        g_live: GMemRead[I32],
        g_normal: GMemRead[F32],
        g_coeff: GMemRead[F32],
        g_cloth: GMemRead[I32],
        g_status: GMemReadWrite[I32],
        g_ids: GMemReadWrite[I32],
        g_count: GMemReadWrite[I32],
        g_cols: GMemReadWrite[I32],
        g_values: GMemReadWrite[F64],
        g_bounds: GMemReadWrite[F64],
        g_unit: GMemReadWrite[F32],
        g_result: GMemReadWrite[F32],
        g_factor: GMemReadWrite[F32],
        g_soft: Int32,
        g_vertices: Int32,
        g_groups: Int32,
        g_owners: GMemRead[I32],
        g_caps: GMemRead[F32],
        g_body_factor: GMemReadWrite[F32],
        g_packed: GMemReadWrite[F32],
        g_group_of: GMemRead[I32],
        g_offsets: GMemRead[I32],
        g_members: GMemRead[I32],
        g_ranges: GMemRead[I32],
        g_group_cap: GMemReadWrite[F32],
        g_positions: GMemRead[F32],
        g_anchor: GMemRead[F32],
        g_motion: GMemRead[F32],
        g_radius: GMemReadWrite[F32],
        g_slack: Float32,
        g_passes: Int32,
        g_terminal: Int32,
        packed_count: Int32,
        motion_count: Int32,
        status_component: AtomicFlags[LocalSpec],
        count_component: Counter,
        minimum_component: Minimum,
    ) -> None:
        status_flag: GMemWrite[I32] = GMemWrite(status_component, alignment_bytes=4)
        counter: GMemReadWrite[I32] = GMemReadWrite(count_component, alignment_bytes=4)
        stage = cutlass.const_expr(self.spec.stage)
        scratch = cute.arch.get_dyn_smem(cutlass.Float32)
        tid = (
            cute.arch.block_idx()[0] * cute.arch.block_dim()[0]
            + cute.arch.thread_idx()[0]
        )
        step = g_workers * cute.arch.block_dim()[0]
        if cutlass.const_expr(stage == 0):
            for v in cutlass.range(g_soft + tid, g_vertices, step):
                for k in cutlass.range_constexpr(3):
                    g_delta.store(g_coverage.load(5 * v + k), 3 * v + k)
            for i in cutlass.range(tid, g_last - g_first, step):
                _cover(
                    g_workers,
                    g_first,
                    g_last,
                    g_n,
                    g_capacity,
                    g_stride,
                    g_gamma,
                    g_mapped,
                    g_weights,
                    g_coverage,
                    g_delta,
                    g_pairs,
                    g_live,
                    g_normal,
                    g_coeff,
                    g_cloth,
                    g_status,
                    g_ids,
                    g_count,
                    g_cols,
                    g_values,
                    g_bounds,
                    g_unit,
                    g_result,
                    g_factor,
                    g_soft,
                    g_vertices,
                    g_groups,
                    g_owners,
                    g_caps,
                    g_body_factor,
                    g_packed,
                    g_group_of,
                    g_offsets,
                    g_members,
                    g_ranges,
                    g_group_cap,
                    g_positions,
                    g_anchor,
                    g_motion,
                    g_radius,
                    g_slack,
                    g_passes,
                    g_terminal,
                    packed_count,
                    motion_count,
                    status_flag,
                    counter,
                    i,
                )
        elif cutlass.const_expr(stage == 1):
            _groups(
                g_workers,
                g_first,
                g_last,
                g_n,
                g_capacity,
                g_stride,
                g_gamma,
                g_mapped,
                g_weights,
                g_coverage,
                g_delta,
                g_pairs,
                g_live,
                g_normal,
                g_coeff,
                g_cloth,
                g_status,
                g_ids,
                g_count,
                g_cols,
                g_values,
                g_bounds,
                g_unit,
                g_result,
                g_factor,
                g_soft,
                g_vertices,
                g_groups,
                g_owners,
                g_caps,
                g_body_factor,
                g_packed,
                g_group_of,
                g_offsets,
                g_members,
                g_ranges,
                g_group_cap,
                g_positions,
                g_anchor,
                g_motion,
                g_radius,
                g_slack,
                g_passes,
                g_terminal,
                packed_count,
                motion_count,
                status_flag,
                counter,
                tid,
                step,
            )
        elif cutlass.const_expr(stage == 2):
            for i in cutlass.range(tid, g_n - g_groups, step):
                v = i if i < g_first else i + g_last - g_first
                cost = (
                    abs(g_delta.load(3 * v))
                    + abs(g_delta.load(3 * v + 1))
                    + abs(g_delta.load(3 * v + 2))
                )
                g_packed.store(1.0, i)
                g_packed.store(
                    1000.0
                    * cost
                    * _cap(
                        g_workers,
                        g_first,
                        g_last,
                        g_n,
                        g_capacity,
                        g_stride,
                        g_gamma,
                        g_mapped,
                        g_weights,
                        g_coverage,
                        g_delta,
                        g_pairs,
                        g_live,
                        g_normal,
                        g_coeff,
                        g_cloth,
                        g_status,
                        g_ids,
                        g_count,
                        g_cols,
                        g_values,
                        g_bounds,
                        g_unit,
                        g_result,
                        g_factor,
                        g_soft,
                        g_vertices,
                        g_groups,
                        g_owners,
                        g_caps,
                        g_body_factor,
                        g_packed,
                        g_group_of,
                        g_offsets,
                        g_members,
                        g_ranges,
                        g_group_cap,
                        g_positions,
                        g_anchor,
                        g_motion,
                        g_radius,
                        g_slack,
                        g_passes,
                        g_terminal,
                        packed_count,
                        motion_count,
                        status_flag,
                        counter,
                        i,
                    ),
                    g_n + 9 + i,
                )
        elif cutlass.const_expr(stage in (3, 6)):
            if tid == 0:
                g_count.store(0, 0)
            cute.arch.sync_threads()
            _expand(
                g_workers,
                g_first,
                g_last,
                g_n,
                g_capacity,
                g_stride,
                g_gamma,
                g_mapped,
                g_weights,
                g_coverage,
                g_delta,
                g_pairs,
                g_live,
                g_normal,
                g_coeff,
                g_cloth,
                g_status,
                g_ids,
                g_count,
                g_cols,
                g_values,
                g_bounds,
                g_unit,
                g_result,
                g_factor,
                g_soft,
                g_vertices,
                g_groups,
                g_owners,
                g_caps,
                g_body_factor,
                g_packed,
                g_group_of,
                g_offsets,
                g_members,
                g_ranges,
                g_group_cap,
                g_positions,
                g_anchor,
                g_motion,
                g_radius,
                g_slack,
                g_passes,
                g_terminal,
                packed_count,
                motion_count,
                status_flag,
                counter,
                tid,
                step,
                False,
            )
            cute.arch.sync_threads()
            if g_count.load(0) != 0:
                _expand(
                    g_workers,
                    g_first,
                    g_last,
                    g_n,
                    g_capacity,
                    g_stride,
                    g_gamma,
                    g_mapped,
                    g_weights,
                    g_coverage,
                    g_delta,
                    g_pairs,
                    g_live,
                    g_normal,
                    g_coeff,
                    g_cloth,
                    g_status,
                    g_ids,
                    g_count,
                    g_cols,
                    g_values,
                    g_bounds,
                    g_unit,
                    g_result,
                    g_factor,
                    g_soft,
                    g_vertices,
                    g_groups,
                    g_owners,
                    g_caps,
                    g_body_factor,
                    g_packed,
                    g_group_of,
                    g_offsets,
                    g_members,
                    g_ranges,
                    g_group_cap,
                    g_positions,
                    g_anchor,
                    g_motion,
                    g_radius,
                    g_slack,
                    g_passes,
                    g_terminal,
                    packed_count,
                    motion_count,
                    status_flag,
                    counter,
                    tid,
                    step,
                    True,
                )
            if cutlass.const_expr(stage == 6):
                cute.arch.sync_threads()
                _patch(
                    g_workers,
                    g_first,
                    g_last,
                    g_n,
                    g_capacity,
                    g_stride,
                    g_gamma,
                    g_mapped,
                    g_weights,
                    g_coverage,
                    g_delta,
                    g_pairs,
                    g_live,
                    g_normal,
                    g_coeff,
                    g_cloth,
                    g_status,
                    g_ids,
                    g_count,
                    g_cols,
                    g_values,
                    g_bounds,
                    g_unit,
                    g_result,
                    g_factor,
                    g_soft,
                    g_vertices,
                    g_groups,
                    g_owners,
                    g_caps,
                    g_body_factor,
                    g_packed,
                    g_group_of,
                    g_offsets,
                    g_members,
                    g_ranges,
                    g_group_cap,
                    g_positions,
                    g_anchor,
                    g_motion,
                    g_radius,
                    g_slack,
                    g_passes,
                    g_terminal,
                    packed_count,
                    motion_count,
                    status_flag,
                    counter,
                    tid,
                    step,
                    scratch,
                    self.spec,
                )
        elif cutlass.const_expr(stage in (4, 5)):
            _expand(
                g_workers,
                g_first,
                g_last,
                g_n,
                g_capacity,
                g_stride,
                g_gamma,
                g_mapped,
                g_weights,
                g_coverage,
                g_delta,
                g_pairs,
                g_live,
                g_normal,
                g_coeff,
                g_cloth,
                g_status,
                g_ids,
                g_count,
                g_cols,
                g_values,
                g_bounds,
                g_unit,
                g_result,
                g_factor,
                g_soft,
                g_vertices,
                g_groups,
                g_owners,
                g_caps,
                g_body_factor,
                g_packed,
                g_group_of,
                g_offsets,
                g_members,
                g_ranges,
                g_group_cap,
                g_positions,
                g_anchor,
                g_motion,
                g_radius,
                g_slack,
                g_passes,
                g_terminal,
                packed_count,
                motion_count,
                status_flag,
                counter,
                tid,
                step,
                stage == 5,
            )
        elif cutlass.const_expr(stage == 7):
            _patch(
                g_workers,
                g_first,
                g_last,
                g_n,
                g_capacity,
                g_stride,
                g_gamma,
                g_mapped,
                g_weights,
                g_coverage,
                g_delta,
                g_pairs,
                g_live,
                g_normal,
                g_coeff,
                g_cloth,
                g_status,
                g_ids,
                g_count,
                g_cols,
                g_values,
                g_bounds,
                g_unit,
                g_result,
                g_factor,
                g_soft,
                g_vertices,
                g_groups,
                g_owners,
                g_caps,
                g_body_factor,
                g_packed,
                g_group_of,
                g_offsets,
                g_members,
                g_ranges,
                g_group_cap,
                g_positions,
                g_anchor,
                g_motion,
                g_radius,
                g_slack,
                g_passes,
                g_terminal,
                packed_count,
                motion_count,
                status_flag,
                counter,
                tid,
                step,
                scratch,
                self.spec,
            )
        elif cutlass.const_expr(stage == 8):
            _relax(
                g_workers,
                g_first,
                g_last,
                g_n,
                g_capacity,
                g_stride,
                g_gamma,
                g_mapped,
                g_weights,
                g_coverage,
                g_delta,
                g_pairs,
                g_live,
                g_normal,
                g_coeff,
                g_cloth,
                g_status,
                g_ids,
                g_count,
                g_cols,
                g_values,
                g_bounds,
                g_result,
                g_factor,
                g_soft,
                g_vertices,
                g_groups,
                g_owners,
                g_caps,
                g_body_factor,
                g_packed,
                g_group_of,
                g_offsets,
                g_members,
                g_ranges,
                g_group_cap,
                g_positions,
                g_anchor,
                g_motion,
                g_radius,
                g_slack,
                g_passes,
                g_terminal,
                packed_count,
                motion_count,
                status_flag,
                counter,
                tid,
                step,
                g_unit,
                minimum_component,
            )
        elif cutlass.const_expr(stage == 9):
            for i in cutlass.range(tid, g_n, step):
                fraction = (
                    1.0 if g_terminal != 0 and g_count.load(0) == 0 else g_unit.load(i)
                )
                _publish(
                    g_workers,
                    g_first,
                    g_last,
                    g_n,
                    g_capacity,
                    g_stride,
                    g_gamma,
                    g_mapped,
                    g_weights,
                    g_coverage,
                    g_delta,
                    g_pairs,
                    g_live,
                    g_normal,
                    g_coeff,
                    g_cloth,
                    g_status,
                    g_ids,
                    g_count,
                    g_cols,
                    g_values,
                    g_bounds,
                    g_unit,
                    g_result,
                    g_factor,
                    g_soft,
                    g_vertices,
                    g_groups,
                    g_owners,
                    g_caps,
                    g_body_factor,
                    g_packed,
                    g_group_of,
                    g_offsets,
                    g_members,
                    g_ranges,
                    g_group_cap,
                    g_positions,
                    g_anchor,
                    g_motion,
                    g_radius,
                    g_slack,
                    g_passes,
                    g_terminal,
                    packed_count,
                    motion_count,
                    status_flag,
                    counter,
                    i,
                    fraction,
                )
        elif cutlass.const_expr(stage == 10):
            for i in cutlass.range(tid, g_last - g_first, step):
                (out,) = local_arrays(1)
                out.fill(0.0)
                for k in cutlass.range_constexpr(4):
                    at = 4 * i + k
                    node = g_mapped.load(at)
                    if node >= 0:
                        for j in cutlass.range_constexpr(3):
                            out[j] += g_weights.load(at) * g_delta.load(3 * node + j)
                for j in cutlass.range_constexpr(3):
                    g_delta.store(out[j], 3 * (g_first + i) + j)
                if packed_count > 0:
                    g_factor.store(1.0, g_first + i)
        else:
            for i in cutlass.range(tid, g_n, step):
                g_unit.store(cutlass.Float32(g_terminal), i)
