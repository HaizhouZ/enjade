"""Resident sparse assembly and numeric row publication."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Int32, Integer, Numeric
from cutlass.utils import SmemAllocator
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    LaunchConfig,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I8, I32, U32, CuteStreamLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import (
    cofactor,
    determinant,
    packed_read,
    sym_index,
)
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.operators.blocks.common import (
    add_inertia,
    block_scan,
    body_coefficient,
    contact_point,
    factor_add,
    find_column,
    jacobian,
    joint_affine_cross,
    material_pair_sum,
    plane_axis_response,
    rest_gradient_factors,
    tet_component_factors,
    vertex_force,
)
from enjade.core.operators.blocks.components import MaterialFactors
from enjade.core.operators.blocks.spec import FactorSpec
from enjade.solver.assembly.bsr.numeric.components import (
    ContactLeverData,
    ContactTileData,
    RowAtomic,
)
from enjade.solver.assembly.bsr.numeric.spec import (
    BodySpec,
    MaterialSpec,
    OrderSpec,
    PrefixSpec,
    RowSpec,
)

CONTACT_WARPS = 4


@common_kernel
@cute.jit
def factor_add_diag(
    f: GMemRead[F32],
    element: int | Integer,
    a: int | Integer,
    d: LocalTensor,
    membranes: int | Integer,
    tetrahedral: Constexpr[bool],
    reinforced: Constexpr[bool],
) -> None:
    if element < membranes:
        if f.load((element, 19, tetrahedral)) != 0:
            m0, m1 = rest_gradient_factors(f, element, a, tetrahedral)
            dp = m0 * m0 + m1 * m1
            nc = m0 * (
                f.load((element, 27, tetrahedral)) * m0
                + f.load((element, 28, tetrahedral)) * m1
            ) + m1 * (
                f.load((element, 28, tetrahedral)) * m0
                + f.load((element, 29, tetrahedral)) * m1
            )
            diagonal = f.load((element, 30, tetrahedral)) * dp
            f16 = f.load((element, 16, tetrahedral))
            f17 = f.load((element, 17, tetrahedral))
            f18 = f.load((element, 18, tetrahedral))
            for i in cutlass.range_constexpr(3):
                ga = m0 * f.load((element, 9 + i, tetrahedral)) + m1 * f.load(
                    (element, 12 + i, tetrahedral)
                )
                fi0 = f.load((element, i, tetrahedral))
                fi3 = f.load((element, 3 + i, tetrahedral))
                fa = m0 * fi0 + m1 * fi3
                f24 = f.load((element, 24 + i, tetrahedral))
                value = (
                    f16 * ga * ga
                    + diagonal
                    - f24 * f24 * nc
                    + f18 * (dp * (fi0 * fi0 + fi3 * fi3) + fa * fa)
                )
                if cutlass.const_expr(reinforced):
                    value += (
                        f.load((element, 20, tetrahedral)) * m0 * m0 * fi0 * fi0
                        + f.load((element, 21, tetrahedral)) * m1 * m1 * fi3 * fi3
                    )
                d[i] += value * f17
    else:
        kind = f.load((element, 31, tetrahedral))
        if kind == 3.0:
            w = f.load((element, a, tetrahedral))
            val = w * w * f.load((element, 4, tetrahedral))
            for i in cutlass.range_constexpr(3):
                d[i] += val
        elif kind == 1.0 if tetrahedral else True:
            k = f.load((element, 12, tetrahedral))
            for i in cutlass.range_constexpr(3):
                v = f.load((element, a * 3 + i, tetrahedral))
                d[i] += k * v * v
        else:
            left = cute.make_rmem_tensor(
                cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
            )
            tet_diagonal = cutlass.Float32(0.0)
            for column in cutlass.range_constexpr(3):
                val = tet_component_factors(f, element, a, 9, column)
                left[column] = val
                tet_diagonal += val * val
            diag_term = f.load((element, 27, tetrahedral)) * tet_diagonal
            f28 = f.load((element, 28, tetrahedral))
            f29 = f.load((element, 29, tetrahedral))
            for axis in cutlass.range_constexpr(3):
                lc = tet_component_factors(f, element, a, 18, axis)
                d[axis] += diag_term + f28 * lc * lc
            if f29 > 0:
                for i in cutlass.range_constexpr(3):
                    fi0 = f.load((element, i, tetrahedral))
                    fi1 = f.load((element, 3 + i, tetrahedral))
                    fi2 = f.load((element, 6 + i, tetrahedral))
                    fl_i = fi0 * left[0] + fi1 * left[1] + fi2 * left[2]
                    b_ii = fi0 * fi0 + fi1 * fi1 + fi2 * fi2
                    d[i] += f29 * (tet_diagonal * b_ii + fl_i * fl_i)


@common_kernel
@cute.jit
def body_jacobian(
    basis: GMemRead[F32] | None,
    body: int | Integer,
    weight: Float,
    material: LocalTensor,
    axis: int | Integer,
    dof: int | Integer,
    body_dofs: Constexpr[int],
) -> float | Float:
    value = cutlass.Float32(0.0)
    if cutlass.const_expr(body_dofs == 12):
        assert basis is not None
        value = weight * basis.load((0, body, axis, dof))
        for part in cutlass.range_constexpr(3):
            value += material[part] * basis.load((0, body, 3 + 3 * part + axis, dof))
    else:
        value = (
            weight * cutlass.Float32(axis == dof)
            if dof < 3
            else jacobian(material, axis, dof)
        )
    return value


@common_kernel
@cute.jit
def inverse_row(
    h: LocalTensor,
    inverse: GMemReadWrite[F32],
    vertex: int | Integer,
    axis: int | Integer,
) -> None:
    det = cutlass.Float32(determinant(h))
    for j in cutlass.range_constexpr(3):
        inverse.store(
            cofactor(h, j, axis) / det if det > 0 else 0.0, (vertex * 3 + axis, j)
        )


@common_kernel
@cute.jit
def collect_lever(
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    body_points: GMemRead[F32] | None,
    history_data: GMemRead[F32],
    trial: GMemRead[F32] | None,
    lever_data: ContactLeverData,
    contact_ids: GMemRead[I32],
    contact_weights: GMemRead[F32],
    index: int | Integer,
    slot: int | Integer,
    body: int | Integer,
    analytic: Boolean,
    body_dofs: Constexpr[int],
    body_points_dim0: Int32,
    positions_dim1: Int32,
    history: Constexpr[bool],
) -> None:
    point = cute.make_rmem_tensor(
        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
    )
    lever_data.weight[0], lever_data.first[0], lever_data.present[0] = (
        cutlass.Float32(0),
        4,
        0,
    )
    for k in cutlass.range_constexpr(3):
        lever_data.lever[k] = cutlass.Float32(0)
    for corner in cutlass.range_constexpr(4):
        if cutlass.const_expr(history):
            vertex = contact_ids.load((0, corner, index))
            weight = contact_weights.load((0, corner, index))
        else:
            vertex = contact_ids.load((corner, index))
            weight = contact_weights.load((corner, index))
        if vertex >= 0:
            body_active = (
                integers.load(
                    (0, cutlass.Int32(integers.load((0, Field.vertex_body))) + vertex)
                )
                == body
            )
            if body_active:
                lever_data.weight[0] += weight
                lever_data.first[0] = min(lever_data.first[0], corner)
                lever_data.present[0] = 1
                if cutlass.const_expr(body_dofs == 12):
                    assert body_points is not None
                    soft = positions_dim1 - body_points_dim0
                    for k in cutlass.range_constexpr(3):
                        point[k] = cutlass.Float32(
                            body_points.load((vertex - soft, k, 0))
                        )
                        if analytic:
                            history_data_active = (
                                cutlass.Float32(
                                    history_data.load((0, 16 + corner, slot))
                                )
                                > 0
                            )
                            if history_data_active:
                                point[k] = history_data.load(
                                    (0, 20 + 3 * corner + k, slot)
                                )
                        lever_data.lever[k] += point[k] * weight
                else:
                    assert trial is not None
                    contact_point(
                        positions,
                        history_data,
                        trial,
                        slot,
                        corner,
                        vertex,
                        point,
                        analytic,
                    )
                    for k in cutlass.range_constexpr(3):
                        lever_data.lever[k] += (
                            point[k] - cutlass.Float32(trial.load((0, body, k)))
                        ) * weight


@common_kernel
@cute.jit
def size_order(size: int | Integer) -> int | Integer:
    return (
        cutlass.Int32(0)
        if size <= 1
        else cutlass.Int32(32 - cute.arch.clz(cutlass.Uint32(size - 1)))
    )


@common_kernel
@cute.jit
def arena_take(
    tree: GMemReadWrite[I8],
    pool: int | Integer,
    unit: int | Integer,
    length: int | Integer,
    result: LocalTensor,
) -> None:
    want, height = (size_order(cute.ceil_div(length, unit)), size_order(pool // unit))
    result[0] = -1
    if cutlass.Int32(tree.load(1)) >= want:
        level = cutlass.Int32(height)
        node = cutlass.Int32(1)
        base = cutlass.Int32(0)
        span = cutlass.Int32(pool)
        while level > want:
            if cutlass.Int32(tree.load(node)) == level:
                tree.store(cutlass.Int8(level - 1), 2 * node)
                tree.store(cutlass.Int8(level - 1), 2 * node + 1)
            span //= 2
            level -= 1
            if cutlass.Int32(tree.load(2 * node)) >= want:
                node *= 2
            else:
                node = 2 * node + 1
                base += span
        tree.store(cutlass.Int8(-1), node)
        while node > 1:
            node //= 2
            tree.store(max(tree.load(2 * node), tree.load(2 * node + 1)), node)
        result[0] = base


@common_kernel
@cute.jit
def arena_release(
    tree: GMemReadWrite[I8],
    pool: int | Integer,
    unit: int | Integer,
    base: int | Integer,
    size: int | Integer,
) -> None:
    node = cutlass.Int32(pool // size + base // size)
    level = cutlass.Int32(size_order(size // unit))
    tree.store(cutlass.Int8(level), node)
    while node > 1:
        node //= 2
        level += 1
        left, right = (
            cutlass.Int32(tree.load(2 * node)),
            cutlass.Int32(tree.load(2 * node + 1)),
        )
        tree.store(
            cutlass.Int8(
                level if left == level - 1 and right == level - 1 else max(left, right)
            ),
            node,
        )


@common_kernel
@cute.jit
def source_less(
    a: int | Integer, b: int | Integer, keys: GMemRead[I32]
) -> Boolean | bool:
    sa, sb = (a // 4, b // 4)
    return keys.load((0, 0, sa)) < keys.load((0, 0, sb)) or (
        keys.load((0, 0, sa)) == keys.load((0, 0, sb))
        and (
            keys.load((0, 1, sa)) < keys.load((0, 1, sb))
            or (keys.load((0, 1, sa)) == keys.load((0, 1, sb)) and a % 4 < b % 4)
        )
    )


@common_kernel
@cute.jit
def order_sources(
    births: GMemReadWrite[I32],
    order_work: GMemReadWrite[I32],
    keys: GMemRead[I32],
    begin: int | Integer,
    end: int | Integer,
    thread: int | Integer,
) -> None:
    """NOTE# Each warp sorts a different number of incoming contacts."""
    width = cutlass.Int32(1)
    parity = cutlass.Int32(0)
    while width < end - begin:
        for at in cutlass.range(begin + thread, end, 32):
            relative = at - begin
            base = relative // (2 * width) * (2 * width)
            right = relative - base >= width
            start = begin + base + (0 if right else width)
            low = cutlass.Int32(start)
            high = cutlass.Int32(min(start + width, end))
            value = (
                cutlass.Int32(births.load((0, at)))
                if parity == 0
                else cutlass.Int32(order_work.load((0, at)))
            )
            while low < high:
                middle = (low + high) // 2
                other = (
                    cutlass.Int32(births.load((0, middle)))
                    if parity == 0
                    else cutlass.Int32(order_work.load((0, middle)))
                )
                before = source_less(other, value, keys)
                if before:
                    low = middle + 1
                else:
                    high = middle
            destination = begin + base + (relative - base) % width + low - start
            if parity == 0:
                order_work.store(value, (0, destination))
            else:
                births.store(value, (0, destination))
        cute.arch.sync_warp()
        width *= 2
        parity = 1 - parity
    if parity != 0:
        for at in cutlass.range(begin + thread, end, 32):
            births.store(cutlass.Int32(order_work.load((0, at))), (0, at))
    cute.arch.sync_warp()


@common_kernel
@cute.jit
def scan_strips(
    values: LocalTensor,
    scratch: LocalTensor,
    thread: int | Integer,
    carry: int | Integer,
    levels: Constexpr[int],
) -> Int32:
    """Exclusive offsets in one block, four ordered strips per warp."""
    lane, warp = (thread % 32, thread // 32)
    total = cutlass.Int32(0)
    for j in cutlass.range_constexpr(4):
        n = cutlass.Int32(values[j])
        value = n
        for level in cutlass.range_constexpr(5):
            prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
            if lane >= 1 << level:
                value += prior
        values[j] = total + (value - n)
        total += cute.arch.shuffle_sync(value, 31)
    if lane == 31:
        scratch[warp] = total
    cute.arch.sync_threads()
    value = cutlass.Int32(0)
    if lane < 1 << levels:
        value = scratch[lane]
    cute.arch.sync_threads()
    for level in cutlass.range_constexpr(levels):
        prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
        if lane >= 1 << level:
            value += prior
    offset = carry + (cute.arch.shuffle_sync(value, warp) - total)
    for j in cutlass.range_constexpr(4):
        values[j] += offset
    return carry + cute.arch.shuffle_sync(value, (1 << levels) - 1)


@common_kernel
@cute.jit
def balance_partitions(
    partition_prefix: GMemReadWrite[I32],
    bounds: GMemReadWrite[I32],
    degrees: GMemReadWrite[I32],
    integers: GMemRead[I32],
    body_parts: Constexpr[int],
    thread: int | Integer,
    bounds_dim0: Int32,
    partition_prefix_dim0: Int32,
) -> None:
    soft = cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
    nodes = soft + body_parts * cutlass.Int32(integers.load((0, Field.body_count)))
    units = partition_prefix_dim0 - 1
    blocks = bounds_dim0 - 1
    scan = SmemAllocator().allocate_tensor(
        cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)), 16
    )
    # The first 384 bytes are reserved for votes and scan scratch.
    # Both reductions must leave the candidate boundaries intact.
    candidate = cute.make_tensor(
        cute.arch.get_dyn_smem(cutlass.Int32) + 96, cute.make_layout(bounds_dim0)
    )
    (weights,) = local_arrays(1, (4,), cutlass.Int32)
    carry = cutlass.Int32(0)
    for start in cutlass.range(0, units, 4096):
        base = start + 128 * (thread // 32) + thread % 32
        for j in cutlass.range_constexpr(4):
            unit = base + 32 * j
            weight = cutlass.Int32(0)
            if unit < units:
                row = min(unit, soft) + body_parts * max(unit - soft, 0)
                weight = 1 + cutlass.Int32(degrees.load(row))
                if unit >= soft:
                    for part in cutlass.range_constexpr(1, body_parts):
                        weight += 1 + cutlass.Int32(degrees.load(row + part))
            weights[j] = weight
        carry = scan_strips(weights, scan, thread, carry, 5)
        for j in cutlass.range_constexpr(4):
            unit = base + 32 * j
            if unit < units:
                partition_prefix.store(weights[j], unit)
    if thread == 0:
        partition_prefix.store(carry, units)
    cute.arch.sync_threads()
    old_max = cutlass.Int32(0)
    for part in cutlass.range(thread, blocks, 1024):
        begin, end = (
            cutlass.Int32(bounds.load(part)) // 3,
            cutlass.Int32(bounds.load(part + 1)) // 3,
        )
        a = min(begin, soft) + max(begin - soft, 0) // body_parts
        b = min(end, soft) + max(end - soft, 0) // body_parts
        old_max = max(
            old_max,
            cutlass.Int32(partition_prefix.load(b))
            - cutlass.Int32(partition_prefix.load(a)),
        )
    for level in cutlass.range_constexpr(5):
        old_max = max(old_max, cute.arch.shuffle_sync_down(old_max, 16 >> level))
    if thread % 32 == 0:
        scan[thread // 32] = old_max
    cute.arch.sync_threads()
    if thread == 0:
        for warp in cutlass.range_constexpr(32):
            old_max = max(old_max, scan[warp])
        scan[0] = old_max
    cute.arch.sync_threads()
    # No partition can beat the mean. Avoid boundary searches when even this
    # lower bound cannot cover the required improvement.
    old_max = cutlass.Int32(scan[0])
    cute.arch.sync_threads()
    if cutlass.Int64(old_max) * 7 * blocks >= cutlass.Int64(carry) * 8:
        # Search independently. The ordered clamp below enforces the previous
        # boundary as a lower bound just as a search starting there would.
        for part in cutlass.range(thread + 1, blocks, 1024):
            target = cutlass.Int32(cutlass.Int64(carry) * part // blocks)
            low = cutlass.Int32(0)
            high = cutlass.Int32(units)
            while low < high:
                middle = (low + high) // 2
                if cutlass.Int32(partition_prefix.load(middle)) < target:
                    low = middle + 1
                else:
                    high = middle
            candidate[part] = low
        cute.arch.sync_threads()
        if thread == 0:
            candidate[0] = 0
            candidate[blocks] = units
        if nodes == soft:
            # With no rigid groups the raw targets are monotone. Subtract
            # 96*i from each boundary to turn the upper clamp into a prefix
            # minimum. The lower clamp in these coordinates is constant.
            if thread < 32:
                limit = cutlass.Int32(0)
                for start in cutlass.range(1, blocks, 32):
                    part = start + thread
                    delta = cutlass.Int32(0)
                    if part < blocks:
                        delta = cutlass.Int32(candidate[part]) - 96 * part
                    delta = min(limit, delta)
                    for level in cutlass.range_constexpr(5):
                        prev = cute.arch.shuffle_sync_up(
                            delta, 1 << level, mask_and_clamp=0
                        )
                        if thread >= 1 << level:
                            delta = min(delta, prev)
                    limit = cute.arch.shuffle_sync(delta, 31)
                    if part < blocks:
                        candidate[part] = 96 * part + max(nodes - 96 * blocks, delta)
        elif thread == 0:
            previous = cutlass.Int32(0)
            for part in cutlass.range(1, blocks):
                # Never split a rigid preconditioner or exceed 96 vertices.
                first = min(previous, soft) + body_parts * max(previous - soft, 0)
                lower = max(0, nodes - 96 * (blocks - part))
                upper = min(nodes, first + 96)
                lower_unit = min(lower, soft) + cute.ceil_div(
                    max(lower - soft, 0), body_parts
                )
                upper_unit = min(upper, soft) + max(upper - soft, 0) // body_parts
                previous = max(
                    max(previous, lower_unit), min(candidate[part], upper_unit)
                )
                candidate[part] = previous
        cute.arch.sync_threads()
        new_max = cutlass.Int32(0)
        for part in cutlass.range(thread, blocks, 1024):
            work = cutlass.Int32(
                partition_prefix.load(candidate[part + 1])
            ) - cutlass.Int32(partition_prefix.load(candidate[part]))
            new_max = max(new_max, work)
        for level in cutlass.range_constexpr(5):
            new_max = max(new_max, cute.arch.shuffle_sync_down(new_max, 16 >> level))
        if thread % 32 == 0:
            scan[thread // 32] = new_max
        cute.arch.sync_threads()
        if thread == 0:
            for warp in cutlass.range_constexpr(32):
                new_max = max(new_max, scan[warp])
            scan[0] = new_max
        cute.arch.sync_threads()
        if cutlass.Int64(scan[0]) * 8 <= cutlass.Int64(old_max) * 7:
            for part in cutlass.range(thread + 1, blocks, 1024):
                unit = candidate[part]
                bounds.store(
                    3 * (min(unit, soft) + body_parts * max(unit - soft, 0)), part
                )


@common_kernel
@cute.jit
def plane_diagonal(
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    positions: GMemRead[F32],
    plane_table: GMemRead[F32],
    plane_active: GMemRead[I32],
    plane_state: GMemRead[F32],
    plane_tangent: GMemRead[F32],
    plane_compliance: GMemRead[F32],
    vertex: int | Integer,
    axis: int | Integer,
    diagonal: LocalTensor,
    force: LocalTensor,
    initial_dt: Float32,
    plane_state_dim2: Int32,
    plane_table_dim1: Int32,
) -> None:
    plane_axis_response(
        integers,
        scalars,
        positions,
        plane_table,
        plane_active,
        plane_state,
        (plane_tangent,),
        (plane_compliance,),
        vertex,
        axis,
        diagonal,
        force,
        plane_table_dim1,
        plane_state_dim2,
    )
    force[0] += add_inertia(
        integers, scalars, positions, vertex, axis, diagonal, initial_dt
    )


@common_kernel
@cute.jit
def finish_vertex(
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    positions: GMemRead[F32],
    plane_table: GMemRead[F32],
    plane_active: GMemRead[I32],
    plane_state: GMemRead[F32],
    plane_tangent: GMemRead[F32],
    plane_compliance: GMemRead[F32],
    material_offsets: GMemRead[I32],
    incidence: GMemRead[I32],
    forces: GMemRead[F32],
    rhs: GMemReadWrite[F32],
    inverse: GMemReadWrite[F32],
    vertex: int | Integer,
    h: LocalTensor,
    initial_dt: Float32,
    inverse_dim1: Int32,
    plane_state_dim2: Int32,
    plane_table_dim1: Int32,
) -> None:
    plane_force = cute.make_rmem_tensor(
        cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
    )
    total = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    vertex_force(material_offsets, incidence, forces, vertex, total)
    for axis in cutlass.range_constexpr(3):
        force = cutlass.Float32(total[axis])
        plane_diagonal(
            integers,
            scalars,
            positions,
            plane_table,
            plane_active,
            plane_state,
            plane_tangent,
            plane_compliance,
            vertex,
            axis,
            h,
            plane_force,
            initial_dt,
            plane_state_dim2,
            plane_table_dim1,
        )
        force += plane_force[0]
        rhs.store(force, vertex * 3 + axis)
    for axis in cutlass.range_constexpr(3):
        for j in cutlass.range(6, inverse_dim1):
            inverse.store(0.0, (vertex * 3 + axis, j))
        for j in cutlass.range_constexpr(3):
            inverse.store(h[axis, j], (vertex * 3 + axis, j + 3))
        inverse_row(h, inverse, vertex, axis)


@common_kernel
@cute.jit
def contact_blocks(
    inverse: GMemReadWrite[F32],
    rows: GMemRead[I32],
    metadata: GMemRead[I32],
    coefficients: GMemReadWrite[F32],
    reserve: GMemRead[I32],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    numeric_counts: GMemRead[I32],
    history_data: GMemRead[F32],
    contact_inputs: GMemRead[F32],
    births: GMemRead[I32],
    body_basis: GMemRead[F32] | None,
    body_points: GMemRead[F32] | None,
    body_trial: GMemRead[F32] | None,
    tile: ContactTileData,
    row: int | Integer,
    thread: int | Integer,
    h: LocalTensor,
    force: LocalTensor,
    diagonal: LocalTensor,
    analytic: Boolean,
    body_dofs: Constexpr[int],
    body_points_dim0: Int32,
    positions_dim1: Int32,
) -> None:
    degree = cutlass.Int32(rows.load(4 * row + 1)) - cutlass.Int32(rows.load(4 * row))
    begin = cutlass.Int32(reserve.load(3 * positions_dim1 + row))
    end = begin + cutlass.Int32(numeric_counts.load((0, row + 1)))
    result = ContactLeverData.local(BodySpec(body_dofs))
    packet = cute.make_rmem_tensor(
        cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32
    )
    # Only the upper triangle has a writer. Skip the lower prefix together.
    lower = cutlass.Int32(0)
    origin = cutlass.Int32(rows.load(4 * row))
    scan = cutlass.Int32(0)
    while scan < degree:
        at = scan + thread
        prior = cutlass.Boolean(False)
        if at < degree:
            prior = cutlass.Int32(metadata.load((origin + at, 0))) < row
        nprior = cutlass.Int32(cute.arch.popc(cute.arch.vote_ballot_sync(prior)))
        lower += nprior
        scan = scan + 32 if nprior == 32 else degree
    for base in cutlass.range(lower, degree + 1, 32):
        k = base + thread
        column = (
            cutlass.Int32(metadata.load((cutlass.Int32(rows.load(4 * row)) + k, 0)))
            if k < degree
            else row
        )
        owns = k <= degree and column >= row
        reference = cutlass.Int32(0)
        if owns and k < degree:
            reference = cutlass.Int32(metadata.load((origin + k, 1)))
        for a in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[a, j] = cutlass.Float32(0)
                if owns:
                    if k < degree:
                        if reference & 2 == 0 and column < cutlass.Int32(
                            integers.load((0, Field.soft_vertex_count))
                        ):
                            h[a, j] = packed_read(coefficients, reference, a, j)
                    else:
                        h[a, j] = cutlass.Float32(inverse.load((row * 3 + a, 3 + j)))
        for start in cutlass.range(begin, end, 32):
            tile.masks[thread] = cutlass.Uint32(0)
            if start + thread < end:
                code = cutlass.Int32(births.load((0, start + thread)))
                slot = code // 4
                # Publication already excluded zero force/weight entries.
                for j in cutlass.range_constexpr(4):
                    packet[j] = contact_inputs.load((0, slot, 8 + j))
                for j in cutlass.range_constexpr(3):
                    tile.response[j, thread] = packet[j]
                tile.stiffness[0, thread] = packet[3]
                for j in cutlass.range_constexpr(4):
                    packet[j] = contact_inputs.load((0, slot, j))
                for j in cutlass.range_constexpr(4):
                    tile.ids[j, thread] = packet[j].bitcast(cutlass.Int32)
                for j in cutlass.range_constexpr(4):
                    packet[j] = contact_inputs.load((0, slot, 4 + j))
                for j in cutlass.range_constexpr(4):
                    tile.weights[j, thread] = packet[j]
                tile.wa[thread] = packet[code % 4]
                for j in cutlass.range_constexpr(4):
                    packet[j] = contact_inputs.load((0, slot, 12 + j))
                for j in cutlass.range_constexpr(4):
                    tile.stiffness[1 + j, thread] = packet[j]
                tile.stiffness[5, thread] = contact_inputs.load((0, slot, 16))
                tile.slots[thread] = slot
            else:
                tile.wa[thread] = cutlass.Float32(0)
                for j in cutlass.range_constexpr(3):
                    tile.response[j, thread] = cutlass.Float32(0)
            cute.arch.sync_warp()
            # Hash collisions add candidates only. Check exact IDs before accumulating.
            contributing = start + thread < end
            live_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(contributing))
            # One warp owns one row. A bit identifies a packet in this tile.
            # The separate rigid mask avoids visiting all soft packets for each body.
            soft_count = cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
            rigid_mask = cutlass.Boolean(False)
            if contributing:
                for corner in cutlass.range_constexpr(4):
                    vertex = cutlass.Int32(tile.ids[corner, thread])
                    rigid_mask = rigid_mask or vertex >= soft_count
                    if (
                        vertex > row
                        and vertex < soft_count
                        and (tile.weights[corner, thread] != 0)
                    ):
                        bucket = (vertex ^ vertex >> 5) & 31
                        cute.arch.atomic_or(
                            tile.masks.iterator + bucket, cutlass.Uint32(1) << thread
                        )
            rigid_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(rigid_mask))
            cute.arch.sync_warp()
            if base == lower and thread < 3:
                for j in cutlass.range(min(32, end - start)):
                    force[0] += tile.wa[j] * tile.response[thread, j]
            if owns:
                bits = live_bits
                if k < degree:
                    if column < soft_count:
                        bits = cutlass.Uint32(
                            tile.masks[
                                (cutlass.Int32(column) ^ cutlass.Int32(column) >> 5)
                                & 31
                            ]
                        )
                    else:
                        bits = rigid_bits
                while bits != 0:
                    local = cute.arch.clz(cute.arch.brev(bits))
                    bits &= bits - cutlass.Uint32(1)
                    slot, wa = (tile.slots[local], tile.wa[local])
                    if column < cutlass.Int32(
                        integers.load((0, Field.soft_vertex_count))
                    ):
                        w = cutlass.Float32(0)
                        for corner in cutlass.range_constexpr(4):
                            if tile.ids[corner, local] == column:
                                w += tile.weights[corner, local]
                        if w != 0:
                            scale = wa * w
                            for a in cutlass.range_constexpr(3):
                                for j in cutlass.range_constexpr(3):
                                    h[a, j] += (
                                        scale
                                        * tile.stiffness[sym_index(a, j, 3), local]
                                    )
                    else:
                        body, part = (
                            (
                                column
                                - cutlass.Int32(
                                    integers.load((0, Field.soft_vertex_count))
                                )
                            )
                            // (body_dofs // 3),
                            (
                                column
                                - cutlass.Int32(
                                    integers.load((0, Field.soft_vertex_count))
                                )
                            )
                            % (body_dofs // 3),
                        )
                        collect_lever(
                            integers,
                            positions,
                            body_points if body_dofs == 12 else None,
                            history_data,
                            body_trial,
                            result,
                            GMemRead(tile.ids, alignment_bytes=4),
                            GMemRead(tile.weights, alignment_bytes=4),
                            local,
                            slot,
                            body,
                            analytic,
                            body_dofs,
                            body_points_dim0,
                            positions_dim1,
                            False,
                        )
                        if result.present[0] != 0:
                            for a in cutlass.range_constexpr(3):
                                for j in cutlass.range_constexpr(3):
                                    value = cutlass.Float32(0)
                                    for b in cutlass.range_constexpr(3):
                                        jac = body_jacobian(
                                            body_basis if body_dofs == 12 else None,
                                            body,
                                            result.weight[0],
                                            result.lever,
                                            b,
                                            3 * part + j,
                                            body_dofs,
                                        )
                                        value += (
                                            wa
                                            * tile.stiffness[sym_index(a, b, 3), local]
                                            * jac
                                        )
                                    h[a, j] += value
            cute.arch.sync_warp()
        if owns:
            for a in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    if k < degree:
                        if reference & 2 == 0 or a <= j:
                            offset = (
                                sym_index(a, j, 3) if reference & 2 != 0 else a * 3 + j
                            )
                            coefficients.store(h[a, j], (reference >> 2) + offset)
                    else:
                        diagonal[a, j] = h[a, j]


@common_kernel
@cute.jit
def body_cross_contacts(
    rows: GMemRead[I32],
    metadata: GMemRead[I32],
    coefficients: GMemReadWrite[F32],
    contact_ends: GMemRead[I32],
    contact_sources: GMemRead[I32],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    history_data: GMemRead[F32],
    history_ids: GMemRead[I32],
    history_weights: GMemRead[F32],
    contact_inputs: GMemRead[F32],
    contact_offsets: GMemRead[I32],
    body_ranges: GMemRead[I32],
    body_basis: GMemRead[F32] | None,
    body_points: GMemRead[F32] | None,
    body_trial: GMemRead[F32] | None,
    body: int | Integer,
    peer: int | Integer,
    thread: int | Integer,
    records: LocalTensor,
    valid: LocalTensor,
    analytic: Boolean,
    body_dofs: Constexpr[int],
    body_points_dim0: Int32,
    positions_dim1: Int32,
) -> None:
    """One shared contact record supplies every ordered cross coefficient."""
    total = cutlass.Float32(0)
    destination = cutlass.Int32(0)
    a, b = (thread // body_dofs, thread % body_dofs)
    if thread < body_dofs * body_dofs:
        node = (
            cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
            + body_dofs // 3 * body
            + a // 3
        )
        column = (
            cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
            + body_dofs // 3 * peer
            + b // 3
        )
        at = find_column(
            metadata,
            cutlass.Int32(rows.load(4 * node)),
            cutlass.Int32(rows.load(4 * node + 1)),
            column,
        )
        destination = (cutlass.Int32(metadata.load((at, 1))) >> 2) + a % 3 * 3 + b % 3
        total = cutlass.Float32(coefficients.load(destination))
    for vertex in cutlass.range(
        cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
        + cutlass.Int32(body_ranges.load(body)),
        cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
        + cutlass.Int32(body_ranges.load(body + 1)),
    ):
        begin, end = (
            cutlass.Int32(contact_offsets.load((0, vertex))),
            cutlass.Int32(contact_ends.load((0, vertex))),
        )
        for base in cutlass.range(begin, end, 32):
            if thread < 32:
                valid[thread] = 0
                if base + thread < end:
                    code = cutlass.Int32(contact_sources.load((0, base + thread)))
                    slot = code // 4
                    ra, rb = (
                        ContactLeverData.local(BodySpec(body_dofs)),
                        ContactLeverData.local(BodySpec(body_dofs)),
                    )
                    collect_lever(
                        integers,
                        positions,
                        body_points if body_dofs == 12 else None,
                        history_data,
                        body_trial,
                        ra,
                        history_ids,
                        history_weights,
                        slot,
                        slot,
                        body,
                        analytic,
                        body_dofs,
                        body_points_dim0,
                        positions_dim1,
                        True,
                    )
                    collect_lever(
                        integers,
                        positions,
                        body_points if body_dofs == 12 else None,
                        history_data,
                        body_trial,
                        rb,
                        history_ids,
                        history_weights,
                        slot,
                        slot,
                        peer,
                        analytic,
                        body_dofs,
                        body_points_dim0,
                        positions_dim1,
                        True,
                    )
                    if code % 4 == ra.first[0] and rb.present[0] != 0:
                        valid[thread] = 1
                        records[0, thread] = ra.weight[0]
                        records[1, thread] = rb.weight[0]
                        for k in cutlass.range_constexpr(3):
                            records[2 + k, thread] = ra.lever[k]
                            records[5 + k, thread] = rb.lever[k]
                        for k in cutlass.range_constexpr(6):
                            records[8 + k, thread] = contact_inputs.load(
                                (0, slot, 11 + k)
                            )
            cute.arch.sync_threads()
            if thread < body_dofs * body_dofs:
                la, lb = local_arrays(2)
                for j in cutlass.range(min(32, end - base)):
                    if valid[j] != 0:
                        for k in cutlass.range_constexpr(3):
                            la[k] = records[2 + k, j]
                            lb[k] = records[5 + k, j]
                        for i in cutlass.range_constexpr(3):
                            for k in cutlass.range_constexpr(3):
                                left = body_jacobian(
                                    body_basis if body_dofs == 12 else None,
                                    body,
                                    records[0, j],
                                    la,
                                    i,
                                    a,
                                    body_dofs,
                                )
                                right = body_jacobian(
                                    body_basis if body_dofs == 12 else None,
                                    peer,
                                    records[1, j],
                                    lb,
                                    k,
                                    b,
                                    body_dofs,
                                )
                                total += (
                                    left * records[8 + sym_index(i, k, 3), j] * right
                                )
            cute.arch.sync_threads()
    if thread < body_dofs * body_dofs:
        coefficients.store(total, destination)


@common_kernel
@cute.jit
def prescribed_vertex(
    integers: GMemRead[I32], scalars: GMemRead[F32], vertex: int | Integer
) -> Boolean | bool:
    flags = cutlass.Int32(integers.load((0, Field.particle_flags)))
    mass = cutlass.Int32(integers.load((0, Field.particle_mass)))
    return (
        cutlass.Int32(integers.load((0, flags + vertex))) & 1 == 0
        or cutlass.Float32(scalars.load((0, mass + vertex))) <= 0
    )


@common_kernel
@cute.jit
def warp_tile(
    warp: int | Integer, dtype: type[Numeric], rows: Constexpr[int]
) -> LocalTensor:
    storage = SmemAllocator().allocate_tensor(
        dtype, cute.make_ordered_layout((CONTACT_WARPS, rows, 32), order=(2, 1, 0)), 16
    )
    return storage[warp, None, None]


@common_kernel
@cute.jit
def clear_prescribed_block(
    vertex: int | Integer,
    at: int | Integer,
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    metadata: GMemRead[I32],
    coefficients: GMemReadWrite[F32],
) -> None:
    """NOTE# The lower endpoint owns fixed/fixed pairs. The only fixed endpoint"""
    # owns a mixed pair, including the transposed reference.
    col = cutlass.Int32(metadata.load((at, 0)))
    clear = col >= vertex
    if col < vertex:
        clear = not prescribed_vertex(integers, scalars, col)
    if clear:
        ref = cutlass.Int32(metadata.load((at, 1)))
        for k in cutlass.range_constexpr(9):
            if ref & 2 == 0 or k < 6:
                coefficients.store(cutlass.Float32(0), (ref >> 2) + k)


@aot_kernel("counts")
class CountsKernel(CuteKernel[RowSpec]):
    @classmethod
    def default_spec(cls) -> RowSpec:
        return RowSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="counts",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers_0"),
                        SymDim("integers_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (
                        SymDim("status_0"),
                        SymDim("status_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_ends",
                    "int32",
                    (
                        SymDim("contact_ends_0"),
                        SymDim("contact_ends_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "reserve",
                    "int32",
                    (SymDim("reserve_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arena",
                    "int8",
                    (SymDim("arena_0"),),
                    1,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (
                        SymDim("control_0"),
                        SymDim("control_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (
                        SymDim("ids_0"),
                        SymDim("ids_1"),
                        SymDim("ids_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order_work",
                    "int32",
                    (
                        SymDim("order_work_0"),
                        SymDim("order_work_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_counts",
                    "int32",
                    (SymDim("plane_counts_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cursor",
                    "int32",
                    (
                        SymDim("cursor_0"),
                        SymDim("cursor_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "vertex_degrees",
                    "int32",
                    (
                        SymDim("vertex_degrees_0"),
                        SymDim("vertex_degrees_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_offsets",
                    "int32",
                    (
                        SymDim("contact_offsets_0"),
                        SymDim("contact_offsets_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(1024, 1, 1))

    @cute.jit
    def launch(
        self,
        integers: Addressable,
        status: Addressable,
        contact_ends: Addressable,
        reserve: Addressable,
        arena: Addressable,
        control: Addressable,
        ids: Addressable,
        order_work: Addressable,
        plane_counts: Addressable,
        cursor: Addressable,
        vertex_degrees: Addressable,
        contact_offsets: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        integers_view: GMemReadWrite[I32] = GMemReadWrite(integers, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        contact_ends_view: GMemReadWrite[I32] = GMemReadWrite(
            contact_ends, alignment_bytes=4
        )
        reserve_view: GMemReadWrite[I32] = GMemReadWrite(reserve, alignment_bytes=4)
        arena_view: GMemReadWrite[I8] = GMemReadWrite(arena, alignment_bytes=1)
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        order_work_view: GMemReadWrite[I32] = GMemReadWrite(
            order_work, alignment_bytes=4
        )
        plane_counts_view: GMemRead[I32] = GMemRead(plane_counts, alignment_bytes=4)
        cursor_view: GMemRead[I32] = GMemRead(cursor, alignment_bytes=4)
        vertex_degrees_view: GMemRead[I32] = GMemRead(vertex_degrees, alignment_bytes=4)
        contact_offsets_view: GMemReadWrite[I32] = GMemReadWrite(
            contact_offsets, alignment_bytes=4
        )
        self.kernel(
            integers_view,
            status_view,
            contact_ends_view,
            reserve_view,
            arena_view,
            control_view,
            ids_view,
            order_work_view,
            plane_counts_view,
            cursor_view,
            vertex_degrees_view,
            contact_offsets_view,
            cutlass.Int32(cute.size(arena, mode=[0])),
            cutlass.Int32(cute.size(cursor, mode=[1])),
            cutlass.Int32(cute.size(ids, mode=[2])),
            RowAtomic(
                self.spec,
                status.iterator + 2 * cutlass.Int32(cute.get(status.stride, mode=[1])),
            ),
        ).launch(grid=(1, 1, 1), block=(1024, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        integers: GMemReadWrite[I32],
        status: GMemReadWrite[I32],
        contact_ends: GMemReadWrite[I32],
        reserve: GMemReadWrite[I32],
        arena: GMemReadWrite[I8],
        control: GMemRead[I32],
        ids: GMemRead[I32],
        order_work: GMemReadWrite[I32],
        plane_counts: GMemRead[I32],
        cursor: GMemRead[I32],
        vertex_degrees: GMemRead[I32],
        contact_offsets: GMemReadWrite[I32],
        arena_dim0: Int32,
        cursor_dim1: Int32,
        ids_dim2: Int32,
        status_counter: RowAtomic[RowSpec],
    ) -> None:

        thread = cute.arch.thread_idx()[0]
        scan = SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)), 16
        )
        carry = cutlass.Int32(0)
        requests = SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)), 16
        )
        (offsets,) = local_arrays(1, (4,), cutlass.Int32)
        allocated = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32
        )
        if thread == 0:
            integers.store(min(cutlass.Int32(status.load((0, 0))), ids_dim2), (0, 2))
            integers.store(min(cutlass.Int32(status.load((0, 1))), ids_dim2), (0, 3))
            if (
                cutlass.Int32(status.load((0, 1))) + cutlass.Int32(plane_counts.load(0))
                > ids_dim2
            ):
                status_counter.flag()
        cute.arch.sync_threads()
        if (
            cutlass.Int32(control.load((0, 3))) != 0
            or cutlass.Int32(control.load((0, 0))) == 1
        ) and cutlass.Int32(status.load((0, 2))) == 0:
            if thread == 0:
                requests[0] = 0
            cute.arch.sync_threads()
            count = cursor_dim1
            for first in cutlass.range(0, count, 4096):
                base_vertex = first + 128 * (thread // 32) + thread % 32
                for j in cutlass.range_constexpr(4):
                    vertex = base_vertex + 32 * j
                    value = cutlass.Int32(0)
                    resize = cutlass.Boolean(False)
                    if vertex < count:
                        value = cutlass.Int32(vertex_degrees.load((0, vertex + 1)))
                        contact_ends.store(
                            cutlass.Int32(contact_offsets.load((0, vertex))) + value,
                            (0, vertex),
                        )
                        resize = cutlass.Int32(
                            reserve.load(2 * count + vertex)
                        ) > 0 or value > cutlass.Int32(reserve.load(vertex))
                    offsets[j] = value
                    mask = cutlass.Uint32(
                        cute.arch.vote_ballot_sync(cutlass.Boolean(resize))
                    )
                    start = cutlass.Int32(0)
                    if thread % 32 == 0 and mask != 0:
                        start = cute.arch.atomic_add(
                            requests.iterator + 0 * 1,
                            cutlass.Int32(cute.arch.popc(mask)),
                        )
                    start = cute.arch.shuffle_sync(start, 0)
                    if resize:
                        at = start + cutlass.Int32(
                            cute.arch.popc(
                                mask
                                & (cutlass.Uint32(1) << thread % 32) - cutlass.Uint32(1)
                            )
                        )
                        if at < 8 * ids_dim2:
                            order_work.store(vertex, (0, at))
                        else:
                            status_counter.flag()
                carry = scan_strips(offsets, scan, thread, carry, 5)
                for j in cutlass.range_constexpr(4):
                    vertex = base_vertex + 32 * j
                    if vertex < count:
                        reserve.store(offsets[j], 3 * count + vertex)
            if thread == 0:
                contact_offsets.store(carry, (0, cursor_dim1))
                if carry > 4 * ids_dim2:
                    status_counter.flag()
            cute.arch.sync_threads()
            if cutlass.Int32(status.load((0, 2))) == 0 and thread < 32:
                for first in cutlass.range(0, requests[0], 32):
                    vertex = (
                        cutlass.Int32(order_work.load((0, first + thread)))
                        if first + thread < requests[0]
                        else cursor_dim1
                    )
                    size = (
                        cutlass.Int32(reserve.load(2 * cursor_dim1 + vertex))
                        if vertex < cursor_dim1
                        else 0
                    )
                    pending = cutlass.Uint32(
                        cutlass.Uint32(
                            cute.arch.vote_ballot_sync(cutlass.Boolean(size > 0))
                        )
                    )
                    while pending != 0:
                        lane = cute.arch.clz(cute.arch.brev(pending))
                        pending &= pending - cutlass.Uint32(1)
                        base = cute.arch.shuffle_sync(
                            cutlass.Int32(reserve.load(cursor_dim1 + vertex))
                            if vertex < cursor_dim1
                            else 0,
                            lane,
                        )
                        count = cute.arch.shuffle_sync(size, lane)
                        if thread == 0:
                            arena_release(arena, 4 * arena_dim0, 8, base, count)
                    if size > 0:
                        reserve.store(0, 2 * cursor_dim1 + vertex)
                for first in cutlass.range(0, requests[0], 32):
                    vertex = (
                        cutlass.Int32(order_work.load((0, first + thread)))
                        if first + thread < requests[0]
                        else cursor_dim1
                    )
                    length = (
                        cutlass.Int32(vertex_degrees.load((0, vertex + 1)))
                        if vertex < cursor_dim1
                        else 0
                    )
                    capacity = (
                        cutlass.Int32(reserve.load(vertex))
                        if vertex < cursor_dim1
                        else 0
                    )
                    resize = vertex < cursor_dim1 and length > capacity
                    pending = cutlass.Uint32(
                        cutlass.Uint32(
                            cute.arch.vote_ballot_sync(cutlass.Boolean(resize))
                        )
                    )
                    while pending != 0:
                        lane = cute.arch.clz(cute.arch.brev(pending))
                        pending &= pending - cutlass.Uint32(1)
                        requested = cute.arch.shuffle_sync(length, lane)
                        allocated[0] = 0
                        if thread == 0 and requested != 0:
                            arena_take(arena, 4 * arena_dim0, 8, requested, allocated)
                        base = cute.arch.shuffle_sync(allocated[0], 0)
                        if thread == lane:
                            if base < 0:
                                status_counter.flag()
                            else:
                                reserve.store(
                                    cutlass.Int32(contact_offsets.load((0, vertex))),
                                    cursor_dim1 + vertex,
                                )
                                reserve.store(capacity, 2 * cursor_dim1 + vertex)
                                reserve.store(
                                    8 << size_order(cute.ceil_div(requested, 8))
                                    if requested != 0
                                    else 0,
                                    vertex,
                                )
                                contact_offsets.store(base, (0, vertex))
                    if vertex < cursor_dim1:
                        contact_ends.store(
                            cutlass.Int32(contact_offsets.load((0, vertex))) + length,
                            (0, vertex),
                        )


@aot_kernel("order")
@variants(OrderSpec(False, 2), OrderSpec(False, 4), OrderSpec(True, 2))
class OrderKernel(CuteKernel[OrderSpec]):
    @classmethod
    def default_spec(cls) -> OrderSpec:
        return OrderSpec(False, 2)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="order",
            tensors=(
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (
                        SymDim("status_0"),
                        SymDim("status_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers_0"),
                        SymDim("integers_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (
                        SymDim("control_0"),
                        SymDim("control_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_ids",
                    "int32",
                    (
                        SymDim("contact_ids_0"),
                        SymDim("contact_ids_1"),
                        SymDim("contact_ids_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order_rank",
                    "int32",
                    (
                        SymDim("order_rank_0"),
                        SymDim("order_rank_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "keys",
                    "int32",
                    (
                        SymDim("keys_0"),
                        SymDim("keys_1"),
                        SymDim("keys_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order_work",
                    "int32",
                    (
                        SymDim("order_work_0"),
                        SymDim("order_work_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order_offsets",
                    "int32",
                    (
                        SymDim("order_offsets_0"),
                        SymDim("order_offsets_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_ends",
                    "int32",
                    (
                        SymDim("contact_ends_0"),
                        SymDim("contact_ends_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "reserve",
                    "int32",
                    (SymDim("reserve_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_sources",
                    "int32",
                    (
                        SymDim("contact_sources_0"),
                        SymDim("contact_sources_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cursor",
                    "int32",
                    (
                        SymDim("cursor_0"),
                        SymDim("cursor_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_offsets",
                    "int32",
                    (
                        SymDim("contact_offsets_0"),
                        SymDim("contact_offsets_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "births",
                    "int32",
                    (
                        SymDim("births_0"),
                        SymDim("births_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "material_rows",
                    "int32",
                    (
                        SymDim("material_rows_0"),
                        SymDim("material_rows_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.indices_only,
                ),
                SymbolicTensorSpec(
                    "material_columns",
                    "int32",
                    (SymDim("material_columns_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.indices_only,
                ),
                SymbolicTensorSpec(
                    "support_bits",
                    "uint32",
                    (
                        SymDim("support_bits_0"),
                        SymDim("support_bits_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.indices_only,
                ),
                SymbolicTensorSpec(
                    "degrees",
                    "int32",
                    (SymDim("degrees_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.indices_only,
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, warps: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(32 * warps, 1, 1))

    @cute.jit
    def launch(
        self,
        status: Addressable,
        integers: Addressable,
        control: Addressable,
        contact_ids: Addressable,
        order_rank: Addressable,
        keys: Addressable,
        order_work: Addressable,
        order_offsets: Addressable,
        contact_ends: Addressable,
        reserve: Addressable,
        contact_sources: Addressable,
        cursor: Addressable,
        contact_offsets: Addressable,
        births: Addressable,
        material_rows: Addressable | None,
        material_columns: Addressable | None,
        support_bits: Addressable | None,
        degrees: Addressable | None,
        stream: CuteStreamLike,
    ) -> None:
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        contact_ids_view: GMemRead[I32] = GMemRead(contact_ids, alignment_bytes=4)
        order_rank_view: GMemReadWrite[I32] = GMemReadWrite(
            order_rank, alignment_bytes=4
        )
        keys_view: GMemRead[I32] = GMemRead(keys, alignment_bytes=4)
        order_work_view: GMemReadWrite[I32] = GMemReadWrite(
            order_work, alignment_bytes=4
        )
        order_offsets_view: GMemRead[I32] = GMemRead(order_offsets, alignment_bytes=4)
        contact_ends_view: GMemRead[I32] = GMemRead(contact_ends, alignment_bytes=4)
        reserve_view: GMemRead[I32] = GMemRead(reserve, alignment_bytes=4)
        contact_sources_view: GMemReadWrite[I32] = GMemReadWrite(
            contact_sources, alignment_bytes=4
        )
        cursor_view: GMemRead[I32] = GMemRead(cursor, alignment_bytes=4)
        contact_offsets_view: GMemRead[I32] = GMemRead(
            contact_offsets, alignment_bytes=4
        )
        births_view: GMemReadWrite[I32] = GMemReadWrite(births, alignment_bytes=4)
        material_rows_view: GMemRead[I32] | None = None
        if cutlass.const_expr(not self.spec.indices_only):
            assert material_rows is not None
            material_rows_view = GMemRead(material_rows, alignment_bytes=4)
        material_columns_view: GMemRead[I32] | None = None
        if cutlass.const_expr(not self.spec.indices_only):
            assert material_columns is not None
            material_columns_view = GMemRead(material_columns, alignment_bytes=4)
        support_bits_view: GMemReadWrite[U32] | None = None
        if cutlass.const_expr(not self.spec.indices_only):
            assert support_bits is not None
            support_bits_view = GMemReadWrite(support_bits, alignment_bytes=4)
        degrees_view: GMemReadWrite[I32] | None = None
        if cutlass.const_expr(not self.spec.indices_only):
            assert degrees is not None
            degrees_view = GMemReadWrite(degrees, alignment_bytes=4)
        nodes = 0
        if cutlass.const_expr(not self.spec.indices_only):
            assert support_bits is not None
            nodes = cute.size(support_bits, mode=[0])
        count = max(cute.size(cursor, mode=[1]), nodes)
        shared = cute.ceil_div(max(1, cute.ceil_div(nodes, 32)) * 4, 16) * 16
        warps = max(1, min(4, 48 * 1024 // shared))
        if count > 0:
            self.kernel(
                status_view,
                integers_view,
                control_view,
                contact_ids_view,
                order_rank_view,
                keys_view,
                order_work_view,
                order_offsets_view,
                contact_ends_view,
                reserve_view,
                contact_sources_view,
                cursor_view,
                contact_offsets_view,
                births_view,
                (material_rows_view,) if material_rows_view is not None else (),
                (material_columns_view,) if material_columns_view is not None else (),
                (support_bits_view,) if support_bits_view is not None else (),
                (degrees_view,) if degrees_view is not None else (),
                cutlass.Int32(cute.size(contact_ids, mode=[2])),
                cutlass.Int32(cute.size(cursor, mode=[1])),
                cutlass.Int32(cute.size(support_bits, mode=[0]))
                if cutlass.const_expr(support_bits is not None)
                else cutlass.Int32(0),
                cutlass.Int32(cute.size(support_bits, mode=[1]))
                if cutlass.const_expr(support_bits is not None)
                else cutlass.Int32(0),
            ).launch(
                grid=(cute.ceil_div(count, warps), 1, 1),
                block=(32 * warps, 1, 1),
                smem=warps * shared,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        status: GMemRead[I32],
        integers: GMemRead[I32],
        control: GMemRead[I32],
        contact_ids: GMemRead[I32],
        order_rank: GMemReadWrite[I32],
        keys: GMemRead[I32],
        order_work: GMemReadWrite[I32],
        order_offsets: GMemRead[I32],
        contact_ends: GMemRead[I32],
        reserve: GMemRead[I32],
        contact_sources: GMemReadWrite[I32],
        cursor: GMemRead[I32],
        contact_offsets: GMemRead[I32],
        births: GMemReadWrite[I32],
        material_rows_views: tuple[GMemRead[I32], ...],
        material_columns_views: tuple[GMemRead[I32], ...],
        support_bits_views: tuple[GMemReadWrite[U32], ...],
        degrees_views: tuple[GMemReadWrite[I32], ...],
        contact_ids_dim2: Int32,
        cursor_dim1: Int32,
        support_bits_dim0: Int32,
        support_bits_dim1: Int32,
    ) -> None:
        indices_only = self.spec.indices_only
        body_parts = self.spec.body_parts
        material_rows = (
            material_rows_views[0]
            if cutlass.const_expr(len(material_rows_views) != 0)
            else None
        )
        material_columns = (
            material_columns_views[0]
            if cutlass.const_expr(len(material_columns_views) != 0)
            else None
        )
        support_bits = (
            support_bits_views[0]
            if cutlass.const_expr(len(support_bits_views) != 0)
            else None
        )
        degrees = (
            degrees_views[0] if cutlass.const_expr(len(degrees_views) != 0) else None
        )
        warp = cute.arch.thread_idx()[0] // 32
        row = cute.arch.block_idx()[0] * (cute.arch.block_dim()[0] // 32) + warp
        thread = cute.arch.thread_idx()[0] % 32
        # One private bitset per warp, including an incomplete final group.
        nodes = cutlass.Int32(0)
        if cutlass.const_expr(not indices_only):
            assert support_bits is not None
            nodes = support_bits_dim0
        pitch = max(1, cute.ceil_div(nodes, 32))
        bits = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Uint32) + warp * pitch,
            cute.make_layout(pitch),
        )
        if (
            cutlass.Int32(control.load((0, 3))) != 0
            or cutlass.Int32(control.load((0, 0))) == 1
        ) and cutlass.Int32(status.load((0, 2))) == 0:
            changed = cutlass.Boolean(False)
            if row < cursor_dim1:
                changed = (
                    cutlass.Int32(control.load((0, 0))) <= 1
                    or cutlass.Int32(cursor.load((0, row))) > 0
                    or cutlass.Int32(contact_ends.load((0, row)))
                    - cutlass.Int32(contact_offsets.load((0, row)))
                    != cutlass.Int32(order_offsets.load((0, cursor_dim1 + row)))
                    - cutlass.Int32(order_offsets.load((0, row)))
                )
            rebuild = (
                not indices_only
                and row < cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
                and changed
            )
            if changed:
                begin, birth_count = (
                    cutlass.Int32(contact_offsets.load((0, row))),
                    cutlass.Int32(cursor.load((0, row))),
                )
                old_begin, old_end = (
                    cutlass.Int32(order_offsets.load((0, row))),
                    cutlass.Int32(order_offsets.load((0, cursor_dim1 + row))),
                )
                temporary = cutlass.Int32(reserve.load(3 * cursor_dim1 + row))
                total = old_end - old_begin + birth_count
                if total <= 32:
                    # A warp can load the entire old row before replacing any entries.
                    code = cutlass.Int32(-1)
                    if thread < old_end - old_begin:
                        code = cutlass.Int32(
                            contact_sources.load((0, old_begin + thread))
                        )
                    elif thread < total:
                        code = cutlass.Int32(
                            births.load((0, temporary + thread - (old_end - old_begin)))
                        )
                    live = cutlass.Uint32(cute.arch.vote_ballot_sync(code >= 0))
                    # Surviving entries retain their relative order on deletion.
                    rank = cutlass.Int32(
                        cute.arch.popc(
                            live & (cutlass.Uint32(1) << thread) - cutlass.Uint32(1)
                        )
                    )
                    if birth_count != 0:
                        first = cutlass.Int32(0)
                        second = cutlass.Int32(0)
                        if code >= 0:
                            first = cutlass.Int32(keys.load((0, 0, code // 4)))
                            second = cutlass.Int32(keys.load((0, 1, code // 4)))
                        rank = cutlass.Int32(0)
                        while live != 0:
                            lane = cute.arch.clz(cute.arch.brev(live))
                            live &= live - cutlass.Uint32(1)
                            x = cute.arch.shuffle_sync(first, lane)
                            y = cute.arch.shuffle_sync(second, lane)
                            z = cute.arch.shuffle_sync(code, lane)
                            prior = x < first or (
                                x == first
                                and (y < second or (y == second and z % 4 < code % 4))
                            )
                            rank += cutlass.Int32(prior)
                    cute.arch.sync_warp()
                    if code >= 0:
                        contact_sources.store(code, (0, begin + rank))
                        order_rank.store(begin + rank, (0, code))
                else:
                    kept = cutlass.Int32(0)
                    for base in cutlass.range(old_begin, old_end, 32):
                        code = (
                            cutlass.Int32(contact_sources.load((0, base + thread)))
                            if base + thread < old_end
                            else -1
                        )
                        mask = cute.arch.vote_ballot_sync(code >= 0)
                        rank = cute.arch.popc(
                            mask & (cutlass.Uint32(1) << thread) - cutlass.Uint32(1)
                        )
                        if code >= 0:
                            order_work.store(
                                code,
                                (0, 4 * contact_ids_dim2 + temporary + kept + rank),
                            )
                        kept += cutlass.Int32(cute.arch.popc(mask))
                    cute.arch.sync_warp()
                    if birth_count > 0:
                        order_sources(
                            births,
                            order_work,
                            keys,
                            temporary,
                            temporary + birth_count,
                            thread,
                        )
                    for j in cutlass.range(thread, kept + birth_count, 32):
                        old = j < kept
                        own = j if old else j - kept
                        code = (
                            order_work.load((0, 4 * contact_ids_dim2 + temporary + own))
                            if old
                            else cutlass.Int32(births.load((0, temporary + own)))
                        )
                        low = cutlass.Int32(0)
                        high = cutlass.Int32(birth_count if old else kept)
                        while low < high:
                            middle = (low + high) // 2
                            other = (
                                cutlass.Int32(births.load((0, temporary + middle)))
                                if old
                                else order_work.load(
                                    (0, 4 * contact_ids_dim2 + temporary + middle)
                                )
                            )
                            before = source_less(other, code, keys)
                            if before:
                                low = middle + 1
                            else:
                                high = middle
                        at = begin + own + low
                        contact_sources.store(code, (0, at))
                        order_rank.store(at, (0, code))
            if cutlass.const_expr(not indices_only):
                assert material_rows is not None and material_columns is not None
                assert support_bits is not None and degrees is not None
                # The material queue can change a row without any contact births.
                if row < cutlass.Int32(integers.load((0, Field.soft_vertex_count))):
                    rebuild = rebuild or degrees.load(row) < 0
                if rebuild:
                    for word in cutlass.range(
                        thread,
                        cute.ceil_div(
                            cutlass.Int32(0)
                            if indices_only
                            else cutlass.Int32(
                                integers.load((0, Field.soft_vertex_count))
                            )
                            + body_parts
                            * cutlass.Int32(integers.load((0, Field.body_count))),
                            32,
                        ),
                        32,
                    ):
                        bits[word] = cutlass.Uint32(0)
                    cute.arch.sync_warp()
                    for j in cutlass.range(
                        cutlass.Int32(material_rows.load((row, 0))) + thread,
                        cutlass.Int32(material_rows.load((row, 1))),
                        32,
                    ):
                        column = cutlass.Int32(material_columns.load(j))
                        if column != row:
                            cute.arch.atomic_or(
                                bits.iterator + column // 32 * 1,
                                cutlass.Uint32(1) << column % 32,
                            )
                    for at in cutlass.range(
                        cutlass.Int32(contact_offsets.load((0, row))) + thread,
                        cutlass.Int32(contact_ends.load((0, row))),
                        32,
                    ):
                        slot = cutlass.Int32(contact_sources.load((0, at))) // 4
                        for corner in cutlass.range_constexpr(4):
                            vertex = cutlass.Int32(contact_ids.load((0, corner, slot)))
                            if vertex >= 0:
                                body = (
                                    -1
                                    if vertex
                                    < cutlass.Int32(
                                        integers.load((0, Field.soft_vertex_count))
                                    )
                                    else cutlass.Int32(
                                        integers.load(
                                            (
                                                0,
                                                cutlass.Int32(
                                                    integers.load(
                                                        (0, Field.vertex_body)
                                                    )
                                                )
                                                + vertex,
                                            )
                                        )
                                    )
                                )
                                if body < 0:
                                    if vertex != row:
                                        cute.arch.atomic_or(
                                            bits.iterator + vertex // 32 * 1,
                                            cutlass.Uint32(1) << vertex % 32,
                                        )
                                else:
                                    for part in cutlass.range_constexpr(body_parts):
                                        column = (
                                            cutlass.Int32(
                                                integers.load(
                                                    (0, Field.soft_vertex_count)
                                                )
                                            )
                                            + body_parts * body
                                            + part
                                        )
                                        cute.arch.atomic_or(
                                            bits.iterator + column // 32 * 1,
                                            cutlass.Uint32(1) << column % 32,
                                        )
                    cute.arch.sync_warp()
                soft = cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
                nodes = soft + body_parts * cutlass.Int32(
                    integers.load((0, Field.body_count))
                )
                if rebuild or (row >= soft and row < nodes):
                    count = cutlass.Int32(0)
                    words = cute.ceil_div(nodes, 32)
                    if rebuild and support_bits_dim1 > words:
                        # Each warp owns one soft row. Only live 1024-column tiles
                        # are materialized. All-zero tiles may retain stale storage.
                        mask = cutlass.Uint32(0)
                        for base in cutlass.range(0, words, 32):
                            word = base + thread
                            value = cutlass.Uint32(bits[word] if word < words else 0)
                            count += cutlass.Int32(cute.arch.popc(value))
                            if cute.arch.vote_any_sync(value != 0):
                                mask |= cutlass.Uint32(1) << base // 32
                                if word < words:
                                    support_bits.store(value, (row, word))
                        if thread == 0:
                            support_bits.store(mask, (row, words))
                    else:
                        for word in cutlass.range(thread, words, 32):
                            value = cutlass.Uint32(0)
                            if rebuild:
                                value = cutlass.Uint32(bits[word])
                                support_bits.store(value, (row, word))
                            else:
                                value = cutlass.Uint32(support_bits.load((row, word)))
                            count += cutlass.Int32(cute.arch.popc(value))
                    for level in cutlass.range_constexpr(5):
                        count += cute.arch.shuffle_sync_down(count, 16 >> level)
                    if thread == 0:
                        degrees.store(~count, row)


@aot_kernel("prefix")
@variants(
    PrefixSpec(
        2,
    ),
    PrefixSpec(
        4,
    ),
)
class PrefixKernel(CuteKernel[PrefixSpec]):
    @classmethod
    def default_spec(cls) -> PrefixSpec:
        return PrefixSpec(
            2,
        )

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="prefix",
            tensors=(
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "degrees",
                    "int32",
                    (SymDim("degrees_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "active",
                    "int32",
                    (SymDim("active_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bounds",
                    "int32",
                    (SymDim("bounds_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "partition_prefix",
                    "int32",
                    (SymDim("partition_prefix_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic_0"),
                        SymDim("diagnostic_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (
                        SymDim("status_0"),
                        SymDim("status_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers_0"),
                        SymDim("integers_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (
                        SymDim("control_0"),
                        SymDim("control_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(1024, 1, 1))

    @cute.jit
    def launch(
        self,
        rows: Addressable,
        degrees: Addressable,
        active: Addressable,
        bounds: Addressable,
        partition_prefix: Addressable,
        diagnostic: Addressable,
        status: Addressable,
        integers: Addressable,
        control: Addressable,
        row_pool: Int32,
        stream: CuteStreamLike,
    ) -> None:
        rows_view: GMemReadWrite[I32] = GMemReadWrite(rows, alignment_bytes=4)
        degrees_view: GMemReadWrite[I32] = GMemReadWrite(degrees, alignment_bytes=4)
        active_view: GMemReadWrite[I32] = GMemReadWrite(active, alignment_bytes=4)
        bounds_view: GMemReadWrite[I32] = GMemReadWrite(bounds, alignment_bytes=4)
        partition_prefix_view: GMemReadWrite[I32] = GMemReadWrite(
            partition_prefix, alignment_bytes=4
        )
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        shared = cute.ceil_div(cute.size(bounds, mode=[0]) * 4, 16) * 16 + 384
        self.kernel(
            rows_view,
            degrees_view,
            active_view,
            bounds_view,
            partition_prefix_view,
            diagnostic_view,
            status_view,
            integers_view,
            control_view,
            row_pool,
            cutlass.Int32(cute.size(bounds, mode=[0])),
            cutlass.Int32(cute.size(partition_prefix, mode=[0])),
            cutlass.Int32(cute.size(rows, mode=[0])),
            RowAtomic(self.spec, diagnostic.iterator),
        ).launch(grid=(1, 1, 1), block=(1024, 1, 1), smem=shared, stream=stream)

    @cute.kernel
    def kernel(
        self,
        rows: GMemReadWrite[I32],
        degrees: GMemReadWrite[I32],
        active: GMemReadWrite[I32],
        bounds: GMemReadWrite[I32],
        partition_prefix: GMemReadWrite[I32],
        diagnostic: GMemReadWrite[I32],
        status: GMemRead[I32],
        integers: GMemRead[I32],
        control: GMemRead[I32],
        row_pool: Int32,
        bounds_dim0: Int32,
        partition_prefix_dim0: Int32,
        rows_dim0: Int32,
        diagnostic_counter: RowAtomic[PrefixSpec],
    ) -> None:
        body_parts = self.spec.body_parts
        thread = cute.arch.thread_idx()[0]
        if thread == 0:
            active.store(0, 0)
        if cutlass.Int32(status.load((0, 2))) != 0:
            if thread == 0:
                diagnostic_counter.increment()
        elif (
            cutlass.Int32(control.load((0, 3))) != 0
            or cutlass.Int32(control.load((0, 0))) <= 1
        ):
            grow = cutlass.Boolean(False)
            changed = cutlass.Boolean(False)
            row_count = cutlass.Int32(
                integers.load((0, Field.soft_vertex_count))
            ) + body_parts * cutlass.Int32(integers.load((0, Field.body_count)))
            for row in cutlass.range(thread, row_count, 1024):
                dirty = (
                    cutlass.Int32(degrees.load(row)) < 0
                    or cutlass.Int32(control.load((0, 0))) <= 1
                )
                rows.store(cutlass.Int32(dirty), 4 * row + 3)
                if cutlass.Int32(degrees.load(row)) < 0:
                    degrees.store(~cutlass.Int32(degrees.load(row)), row)
                if bounds_dim0 > 2:
                    changed = changed or cutlass.Int32(
                        degrees.load(row)
                    ) != cutlass.Int32(rows.load(4 * row + 1)) - cutlass.Int32(
                        rows.load(4 * row)
                    )
                grow = grow or cutlass.Int32(degrees.load(row)) > cutlass.Int32(
                    rows.load(4 * row + 2)
                )
                rows.store(
                    cutlass.Int32(rows.load(4 * row))
                    + cutlass.Int32(degrees.load(row)),
                    4 * row + 1,
                )
            votes = SmemAllocator().allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((2,), order=(0,)), 16
            )
            if thread == 0:
                votes[0], votes[1] = (0, 0)
            cute.arch.sync_threads()
            if changed:
                cute.arch.atomic_or(votes.iterator, cutlass.Int32(1))
            if grow:
                cute.arch.atomic_or(votes.iterator + 1, cutlass.Int32(1))
            cute.arch.sync_threads()
            changing, growing = (votes[0], votes[1])
            if growing != 0:
                # Append only the rows that outgrew their slots. The trailing
                # entry of rows, zeroed by intervals, tracks the high-water mark.
                # A tight parallel repack reclaims old slots when the pool fills.
                nodes = (rows_dim0 - 1) // 4
                scratch = SmemAllocator().allocate_tensor(
                    cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)), 16
                )
                offsets = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32
                )
                tail = cutlass.Int32(rows.load(4 * nodes))
                for mode in cutlass.range_constexpr(2):
                    if tail > row_pool or mode == 0:
                        if cutlass.const_expr(mode == 1):
                            tail = cutlass.Int32(0)
                        for base in cutlass.range(0, nodes, 1024):
                            row = base + thread
                            count = cutlass.Int32(0)
                            size = cutlass.Int32(0)
                            if row < nodes:
                                count = cutlass.Int32(degrees.load(row))
                                if cutlass.const_expr(mode == 0):
                                    if count > cutlass.Int32(rows.load(4 * row + 2)):
                                        size = max(32, 2 * count + 7 & ~7)
                                else:
                                    size = count
                            block_scan(size, scratch, offsets, thread, 1024)
                            if row < nodes and (size != 0 or mode == 1):
                                start = tail + offsets[0]
                                rows.store(start, 4 * row)
                                rows.store(start + count, 4 * row + 1)
                                rows.store(size, 4 * row + 2)
                                rows.store(1, 4 * row + 3)
                            tail += offsets[1]
                if thread == 0:
                    rows.store(tail, 4 * nodes)
                    if tail > row_pool:
                        diagnostic_counter.increment()
                cute.arch.sync_threads()
            if bounds_dim0 > 2 and changing != 0:
                balance_partitions(
                    partition_prefix,
                    bounds,
                    degrees,
                    integers,
                    body_parts,
                    thread,
                    bounds_dim0,
                    partition_prefix_dim0,
                )


@aot_kernel("soft_bulk")
@variants(
    MaterialSpec(False, False),
    MaterialSpec(False, True),
    MaterialSpec(True, False),
    MaterialSpec(True, True),
)
class SoftBulkKernel(CuteKernel[MaterialSpec]):
    @classmethod
    def default_spec(cls) -> MaterialSpec:
        return MaterialSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="soft_bulk",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers_0"),
                        SymDim("integers_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars_0"),
                        SymDim("scalars_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "offsets",
                    "int32",
                    (
                        SymDim("offsets_0"),
                        SymDim("offsets_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "incidence",
                    "int32",
                    (SymDim("incidence_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic_0"),
                        SymDim("diagnostic_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bulk_diagonal",
                    "float32",
                    (
                        SymDim("bulk_diagonal_0"),
                        SymDim("bulk_diagonal_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factors",
                    "float32",
                    (
                        SymDim("factors_0"),
                        SymDim("factors_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        integers: Addressable,
        scalars: Addressable,
        offsets: Addressable,
        incidence: Addressable,
        diagnostic: Addressable,
        bulk_diagonal: Addressable,
        factors: Addressable,
        tri_count: Int32,
        stream: CuteStreamLike,
    ) -> None:
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        offsets_view: GMemRead[I32] = GMemRead(offsets, alignment_bytes=4)
        incidence_view: GMemRead[I32] = GMemRead(incidence, alignment_bytes=4)
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        bulk_diagonal_view: GMemReadWrite[F32] = GMemReadWrite(
            bulk_diagonal, alignment_bytes=4
        )
        factors_view: GMemRead[F32] = GMemRead(
            MaterialFactors(FactorSpec(), factors), alignment_bytes=4
        )
        count = cute.size(offsets, mode=[0])
        if count > 0:
            vertices = 16 if cutlass.const_expr(self.spec.tetrahedral) else 128
            self.kernel(
                integers_view,
                scalars_view,
                offsets_view,
                incidence_view,
                diagnostic_view,
                bulk_diagonal_view,
                factors_view,
                tri_count,
                cutlass.Int32(cute.size(offsets, mode=[0])),
                RowAtomic(self.spec, diagnostic.iterator),
            ).launch(
                grid=(cute.ceil_div(count, vertices), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        offsets: GMemRead[I32],
        incidence: GMemRead[I32],
        diagnostic: GMemReadWrite[I32],
        bulk_diagonal: GMemReadWrite[F32],
        factors: GMemRead[F32],
        tri_count: Int32,
        offsets_dim0: Int32,
        diagnostic_counter: RowAtomic[MaterialSpec],
    ) -> None:
        tetrahedral = self.spec.tetrahedral
        reinforced = self.spec.reinforced
        block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        # Surface contact compliance is sensitive to FP32 accumulation order.
        # Keep one lane per surface vertex and stripe high-valence volume rows.
        width = 8 if cutlass.const_expr(tetrahedral) else 1
        vertex = (block * 128 + thread) // width
        sublane = thread % width
        valid = vertex < offsets_dim0 and diagnostic.load((0, 0)) == 0
        mass = cutlass.Float32(0.0)
        movable = cutlass.Boolean(False)
        d = cute.make_rmem_tensor(
            cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
        )
        for i in cutlass.range_constexpr(3):
            d[i] = cutlass.Float32(0.0)
        h = cute.make_rmem_tensor(
            cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
        )
        if cutlass.const_expr(not tetrahedral):
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    h[i, j] = 0.0
        if valid:
            mass = cutlass.Float32(
                scalars.load(
                    (0, cutlass.Int32(integers.load((0, Field.particle_mass))) + vertex)
                )
            )
            movable = (
                cutlass.Int32(
                    integers.load(
                        (
                            0,
                            cutlass.Int32(integers.load((0, Field.particle_flags)))
                            + vertex,
                        )
                    )
                )
                & 1
                != 0
                and mass > 0
            )
            if movable:
                begin = cutlass.Int32(offsets.load((vertex, 0)))
                end = cutlass.Int32(offsets.load((vertex, 1)))
                for at in cutlass.range(begin + sublane, end, width):
                    code = cutlass.Int32(incidence.load(at))
                    if cutlass.const_expr(tetrahedral):
                        factor_add_diag(
                            factors,
                            code // 4,
                            code % 4,
                            d,
                            tri_count,
                            tetrahedral,
                            reinforced,
                        )
                    else:
                        factor_add(
                            factors,
                            code // 4,
                            code % 4,
                            code % 4,
                            h,
                            tri_count,
                            False,
                            reinforced,
                        )
        if cutlass.const_expr(not tetrahedral):
            for i in cutlass.range_constexpr(3):
                d[i] = h[i, i]
        d0 = cutlass.Float32(d[0])
        d1 = cutlass.Float32(d[1])
        d2 = cutlass.Float32(d[2])
        for level in cutlass.range_constexpr(3 if tetrahedral else 0):
            step = 4 >> level
            d0 += cute.arch.shuffle_sync_down(d0, step)
            d1 += cute.arch.shuffle_sync_down(d1, step)
            d2 += cute.arch.shuffle_sync_down(d2, step)
        if valid and sublane == 0:
            dt = cutlass.Float32(
                scalars.load((0, cutlass.Int32(integers.load((0, Field.dt)))))
            )
            inv_dt2 = mass / (dt * dt)
            vals = (d0, d1, d2)
            for axis in cutlass.range_constexpr(3):
                value = cutlass.Float32(0.0)
                if movable:
                    value = vals[axis] + inv_dt2
                    if value <= 0 or not cute.math.isfinite(value):
                        diagnostic_counter.flag()
                bulk_diagonal.store(value, (0, 3 * vertex + axis))


@aot_kernel("material")
@variants(
    MaterialSpec(False, False),
    MaterialSpec(False, True),
    MaterialSpec(True, False),
    MaterialSpec(True, True),
)
class MaterialKernel(CuteKernel[MaterialSpec]):
    @classmethod
    def default_spec(cls) -> MaterialSpec:
        return MaterialSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="material",
            tensors=(
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic_0"),
                        SymDim("diagnostic_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "tiles",
                    "int32",
                    (
                        SymDim("tiles_0"),
                        SymDim("tiles_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_ends",
                    "int32",
                    (
                        SymDim("contact_ends_0"),
                        SymDim("contact_ends_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "active",
                    "int32",
                    (SymDim("active_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse_0"),
                        SymDim("inverse_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "forces",
                    "float32",
                    (
                        SymDim("forces_0"),
                        SymDim("forces_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contributions",
                    "int32",
                    (
                        SymDim("contributions_0"),
                        SymDim("contributions_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "sources",
                    "int32",
                    (SymDim("sources_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "material_offsets",
                    "int32",
                    (
                        SymDim("material_offsets_0"),
                        SymDim("material_offsets_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "incidence",
                    "int32",
                    (SymDim("incidence_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_offsets",
                    "int32",
                    (
                        SymDim("contact_offsets_0"),
                        SymDim("contact_offsets_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers_0"),
                        SymDim("integers_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars_0"),
                        SymDim("scalars_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (
                        SymDim("positions_0"),
                        SymDim("positions_1"),
                        SymDim("positions_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_table",
                    "float32",
                    (
                        SymDim("plane_table_0"),
                        SymDim("plane_table_1"),
                        SymDim("plane_table_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_active",
                    "int32",
                    (
                        SymDim("plane_active_0"),
                        SymDim("plane_active_1"),
                        SymDim("plane_active_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_state",
                    "float32",
                    (
                        SymDim("plane_state_0"),
                        SymDim("plane_state_1"),
                        SymDim("plane_state_2"),
                        SymDim("plane_state_3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_tangent",
                    "float32",
                    (
                        SymDim("plane_tangent_0"),
                        SymDim("plane_tangent_1"),
                        SymDim("plane_tangent_2"),
                        SymDim("plane_tangent_3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_compliance",
                    "float32",
                    (
                        SymDim("plane_compliance_0"),
                        SymDim("plane_compliance_1"),
                        SymDim("plane_compliance_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factors_out",
                    "float32",
                    (
                        SymDim("factors_out_0"),
                        SymDim("factors_out_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        diagnostic: Addressable,
        tiles: Addressable,
        contact_ends: Addressable,
        active: Addressable,
        coefficients: Addressable,
        inverse: Addressable,
        rhs: Addressable,
        forces: Addressable,
        contributions: Addressable,
        sources: Addressable,
        material_offsets: Addressable,
        incidence: Addressable,
        contact_offsets: Addressable,
        integers: Addressable,
        scalars: Addressable,
        positions: Addressable,
        plane_table: Addressable,
        plane_active: Addressable,
        plane_state: Addressable,
        plane_tangent: Addressable,
        plane_compliance: Addressable,
        factors_out: Addressable,
        tri_count: Int32,
        initial_dt: Float32,
        stream: CuteStreamLike,
    ) -> None:
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        tiles_view: GMemRead[I32] = GMemRead(tiles, alignment_bytes=4)
        contact_ends_view: GMemRead[I32] = GMemRead(contact_ends, alignment_bytes=4)
        active_view: GMemReadWrite[I32] = GMemReadWrite(active, alignment_bytes=4)
        coefficients_view: GMemReadWrite[F32] = GMemReadWrite(
            coefficients, alignment_bytes=4
        )
        inverse_view: GMemReadWrite[F32] = GMemReadWrite(inverse, alignment_bytes=4)
        rhs_view: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=4)
        forces_view: GMemRead[F32] = GMemRead(forces, alignment_bytes=4)
        contributions_view: GMemRead[I32] = GMemRead(contributions, alignment_bytes=4)
        sources_view: GMemRead[I32] = GMemRead(sources, alignment_bytes=4)
        material_offsets_view: GMemRead[I32] = GMemRead(
            material_offsets, alignment_bytes=4
        )
        incidence_view: GMemRead[I32] = GMemRead(incidence, alignment_bytes=4)
        contact_offsets_view: GMemRead[I32] = GMemRead(
            contact_offsets, alignment_bytes=4
        )
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        plane_active_view: GMemRead[I32] = GMemRead(plane_active, alignment_bytes=4)
        plane_state_view: GMemRead[F32] = GMemRead(plane_state, alignment_bytes=4)
        plane_tangent_view: GMemRead[F32] = GMemRead(plane_tangent, alignment_bytes=4)
        plane_compliance_view: GMemRead[F32] = GMemRead(
            plane_compliance, alignment_bytes=4
        )
        factors_out_view: GMemRead[F32] = GMemRead(
            MaterialFactors(FactorSpec(), factors_out), alignment_bytes=4
        )
        count = cute.size(tiles, mode=[1])
        if count > 0:
            tasks_per_block = 32 if cutlass.const_expr(self.spec.tetrahedral) else 128
            self.kernel(
                diagnostic_view,
                tiles_view,
                contact_ends_view,
                active_view,
                coefficients_view,
                inverse_view,
                rhs_view,
                forces_view,
                contributions_view,
                sources_view,
                material_offsets_view,
                incidence_view,
                contact_offsets_view,
                integers_view,
                scalars_view,
                positions_view,
                plane_table_view,
                plane_active_view,
                plane_state_view,
                plane_tangent_view,
                plane_compliance_view,
                factors_out_view,
                tri_count,
                initial_dt,
                cutlass.Int32(cute.size(inverse, mode=[1])),
                cutlass.Int32(cute.size(plane_state, mode=[2])),
                cutlass.Int32(cute.size(plane_table, mode=[1])),
                cutlass.Int32(cute.size(tiles, mode=[1])),
                RowAtomic(self.spec, active.iterator),
            ).launch(
                grid=(cute.ceil_div(count, tasks_per_block), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        diagnostic: GMemRead[I32],
        tiles: GMemRead[I32],
        contact_ends: GMemRead[I32],
        active: GMemReadWrite[I32],
        coefficients: GMemReadWrite[F32],
        inverse: GMemReadWrite[F32],
        rhs: GMemReadWrite[F32],
        forces: GMemRead[F32],
        contributions: GMemRead[I32],
        sources: GMemRead[I32],
        material_offsets: GMemRead[I32],
        incidence: GMemRead[I32],
        contact_offsets: GMemRead[I32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        positions: GMemRead[F32],
        plane_table: GMemRead[F32],
        plane_active: GMemRead[I32],
        plane_state: GMemRead[F32],
        plane_tangent: GMemRead[F32],
        plane_compliance: GMemRead[F32],
        factors_out: GMemRead[F32],
        tri_count: Int32,
        initial_dt: Float32,
        inverse_dim1: Int32,
        plane_state_dim2: Int32,
        plane_table_dim1: Int32,
        tiles_dim1: Int32,
        active_counter: RowAtomic[MaterialSpec],
    ) -> None:
        tetrahedral = self.spec.tetrahedral
        reinforced = self.spec.reinforced
        _block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        h = cute.make_rmem_tensor(
            cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
        )
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                h[i, j] = cutlass.Float32(0)
        width = 4 if cutlass.const_expr(tetrahedral) else 1
        lane = (_block * 128 + thread) // width
        sublane = thread % width
        task, vertex = (cutlass.Int32(-1), cutlass.Int32(0))
        if lane < tiles_dim1:
            task = cutlass.Int32(tiles.load((0, lane)))
            vertex = cutlass.Int32(tiles.load((1, lane)))
        valid = diagnostic.load((0, 0)) == 0 and task >= 0
        if valid:
            material_pair_sum(
                factors_out,
                contributions,
                sources,
                task,
                h,
                tri_count,
                tetrahedral,
                reinforced,
                sublane,
                width,
            )
        if cutlass.const_expr(tetrahedral):
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    val = cutlass.Float32(h[i, j])
                    val += cute.arch.shuffle_sync_down(val, 2)
                    val += cute.arch.shuffle_sync_down(val, 1)
                    h[i, j] = val
        if valid and sublane == 0:
            diagonal = vertex >= 0
            direct = cutlass.Boolean(False)
            if diagonal:
                if cutlass.Int32(contact_offsets.load((0, vertex))) == cutlass.Int32(
                    contact_ends.load((0, vertex))
                ):
                    finish_vertex(
                        integers,
                        scalars,
                        positions,
                        plane_table,
                        plane_active,
                        plane_state,
                        plane_tangent,
                        plane_compliance,
                        material_offsets,
                        incidence,
                        forces,
                        rhs,
                        inverse,
                        vertex,
                        h,
                        initial_dt,
                        inverse_dim1,
                        plane_state_dim2,
                        plane_table_dim1,
                    )
                    direct = True
                else:
                    at = active_counter.increment()
                    active.store(vertex, 1 + at)
            if not direct:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        if diagonal:
                            inverse.store(h[i, j], (3 * vertex + i, 3 + j))
                        else:
                            coefficients.store(h[i, j], 9 * task + 3 * i + j)


@aot_kernel("contact")
@variants(
    BodySpec(
        6,
    ),
    BodySpec(
        12,
    ),
)
class ContactKernel(CuteKernel[BodySpec]):
    @classmethod
    def default_spec(cls) -> BodySpec:
        return BodySpec(
            6,
        )

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="contact",
            tensors=(
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic_0"),
                        SymDim("diagnostic_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "active_rows",
                    "int32",
                    (SymDim("active_rows_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse_0"),
                        SymDim("inverse_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (
                        SymDim("metadata_0"),
                        SymDim("metadata_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "forces",
                    "float32",
                    (
                        SymDim("forces_0"),
                        SymDim("forces_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "reserve",
                    "int32",
                    (SymDim("reserve_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers_0"),
                        SymDim("integers_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars_0"),
                        SymDim("scalars_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (
                        SymDim("positions_0"),
                        SymDim("positions_1"),
                        SymDim("positions_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "numeric_counts",
                    "int32",
                    (
                        SymDim("numeric_counts_0"),
                        SymDim("numeric_counts_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data_0"),
                        SymDim("history_data_1"),
                        SymDim("history_data_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_inputs",
                    "float32",
                    (
                        SymDim("contact_inputs_0"),
                        SymDim("contact_inputs_1"),
                        SymDim("contact_inputs_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "material_offsets",
                    "int32",
                    (
                        SymDim("material_offsets_0"),
                        SymDim("material_offsets_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "incidence",
                    "int32",
                    (SymDim("incidence_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "births",
                    "int32",
                    (
                        SymDim("births_0"),
                        SymDim("births_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_basis",
                    "float32",
                    (
                        SymDim("body_basis_0"),
                        SymDim("body_basis_1"),
                        SymDim("body_basis_2"),
                        SymDim("body_basis_3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_points",
                    "float32",
                    (
                        SymDim("body_points_0"),
                        SymDim("body_points_1"),
                        SymDim("body_points_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_trial",
                    "float32",
                    (
                        SymDim("body_trial_0"),
                        SymDim("body_trial_1"),
                        SymDim("body_trial_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 6,
                ),
                SymbolicTensorSpec(
                    "plane_table",
                    "float32",
                    (
                        SymDim("plane_table_0"),
                        SymDim("plane_table_1"),
                        SymDim("plane_table_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_active",
                    "int32",
                    (
                        SymDim("plane_active_0"),
                        SymDim("plane_active_1"),
                        SymDim("plane_active_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_state",
                    "float32",
                    (
                        SymDim("plane_state_0"),
                        SymDim("plane_state_1"),
                        SymDim("plane_state_2"),
                        SymDim("plane_state_3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_tangent",
                    "float32",
                    (
                        SymDim("plane_tangent_0"),
                        SymDim("plane_tangent_1"),
                        SymDim("plane_tangent_2"),
                        SymDim("plane_tangent_3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_compliance",
                    "float32",
                    (
                        SymDim("plane_compliance_0"),
                        SymDim("plane_compliance_1"),
                        SymDim("plane_compliance_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(32 * CONTACT_WARPS, 1, 1))

    @cute.jit
    def launch(
        self,
        diagnostic: Addressable,
        active_rows: Addressable,
        inverse: Addressable,
        rows: Addressable,
        metadata: Addressable,
        coefficients: Addressable,
        forces: Addressable,
        reserve: Addressable,
        rhs: Addressable,
        integers: Addressable,
        scalars: Addressable,
        positions: Addressable,
        numeric_counts: Addressable,
        history_data: Addressable,
        contact_inputs: Addressable,
        material_offsets: Addressable,
        incidence: Addressable,
        births: Addressable,
        body_basis: Addressable | None,
        body_points: Addressable | None,
        body_trial: Addressable | None,
        plane_table: Addressable,
        plane_active: Addressable,
        plane_state: Addressable,
        plane_tangent: Addressable,
        plane_compliance: Addressable,
        analytic: Boolean,
        initial_dt: Float32,
        stream: CuteStreamLike,
    ) -> None:
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        active_rows_view: GMemRead[I32] = GMemRead(active_rows, alignment_bytes=4)
        inverse_view: GMemReadWrite[F32] = GMemReadWrite(inverse, alignment_bytes=4)
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        metadata_view: GMemRead[I32] = GMemRead(metadata, alignment_bytes=4)
        coefficients_view: GMemReadWrite[F32] = GMemReadWrite(
            coefficients, alignment_bytes=4
        )
        forces_view: GMemRead[F32] = GMemRead(forces, alignment_bytes=4)
        reserve_view: GMemRead[I32] = GMemRead(reserve, alignment_bytes=4)
        rhs_view: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        numeric_counts_view: GMemRead[I32] = GMemRead(numeric_counts, alignment_bytes=4)
        history_data_view: GMemRead[F32] = GMemRead(history_data, alignment_bytes=4)
        contact_inputs_view: GMemRead[F32] = GMemRead(contact_inputs, alignment_bytes=4)
        material_offsets_view: GMemRead[I32] = GMemRead(
            material_offsets, alignment_bytes=4
        )
        incidence_view: GMemRead[I32] = GMemRead(incidence, alignment_bytes=4)
        births_view: GMemRead[I32] = GMemRead(births, alignment_bytes=4)
        body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_basis is not None
            body_basis_view = GMemRead(body_basis, alignment_bytes=4)
        body_points_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_points is not None
            body_points_view = GMemRead(body_points, alignment_bytes=4)
        body_trial_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 6):
            assert body_trial is not None
            body_trial_view = GMemRead(body_trial, alignment_bytes=4)
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        plane_active_view: GMemRead[I32] = GMemRead(plane_active, alignment_bytes=4)
        plane_state_view: GMemRead[F32] = GMemRead(plane_state, alignment_bytes=4)
        plane_tangent_view: GMemRead[F32] = GMemRead(plane_tangent, alignment_bytes=4)
        plane_compliance_view: GMemRead[F32] = GMemRead(
            plane_compliance, alignment_bytes=4
        )
        count = cute.size(active_rows, mode=[0]) - 1
        if count > 0:
            self.kernel(
                diagnostic_view,
                active_rows_view,
                inverse_view,
                rows_view,
                metadata_view,
                coefficients_view,
                forces_view,
                reserve_view,
                rhs_view,
                integers_view,
                scalars_view,
                positions_view,
                numeric_counts_view,
                history_data_view,
                contact_inputs_view,
                material_offsets_view,
                incidence_view,
                births_view,
                (body_basis_view,) if body_basis_view is not None else (),
                (body_points_view,) if body_points_view is not None else (),
                (body_trial_view,) if body_trial_view is not None else (),
                plane_table_view,
                plane_active_view,
                plane_state_view,
                plane_tangent_view,
                plane_compliance_view,
                analytic,
                initial_dt,
                cutlass.Int32(cute.size(body_points, mode=[0]))
                if cutlass.const_expr(body_points is not None)
                else cutlass.Int32(0),
                cutlass.Int32(cute.size(inverse, mode=[1])),
                cutlass.Int32(cute.size(plane_state, mode=[2])),
                cutlass.Int32(cute.size(plane_table, mode=[1])),
                cutlass.Int32(cute.size(positions, mode=[1])),
            ).launch(
                grid=(cute.ceil_div(count, CONTACT_WARPS), 1, 1),
                block=(32 * CONTACT_WARPS, 1, 1),
                smem=3072 * CONTACT_WARPS,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        diagnostic: GMemRead[I32],
        active_rows: GMemRead[I32],
        inverse: GMemReadWrite[F32],
        rows: GMemRead[I32],
        metadata: GMemRead[I32],
        coefficients: GMemReadWrite[F32],
        forces: GMemRead[F32],
        reserve: GMemRead[I32],
        rhs: GMemReadWrite[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        positions: GMemRead[F32],
        numeric_counts: GMemRead[I32],
        history_data: GMemRead[F32],
        contact_inputs: GMemRead[F32],
        material_offsets: GMemRead[I32],
        incidence: GMemRead[I32],
        births: GMemRead[I32],
        body_basis_views: tuple[GMemRead[F32], ...],
        body_points_views: tuple[GMemRead[F32], ...],
        body_trial_views: tuple[GMemRead[F32], ...],
        plane_table: GMemRead[F32],
        plane_active: GMemRead[I32],
        plane_state: GMemRead[F32],
        plane_tangent: GMemRead[F32],
        plane_compliance: GMemRead[F32],
        analytic: Boolean,
        initial_dt: Float32,
        body_points_dim0: Int32,
        inverse_dim1: Int32,
        plane_state_dim2: Int32,
        plane_table_dim1: Int32,
        positions_dim1: Int32,
    ) -> None:
        body_dofs = self.spec.body_dofs
        body_basis = (
            body_basis_views[0]
            if cutlass.const_expr(len(body_basis_views) != 0)
            else None
        )
        body_points = (
            body_points_views[0]
            if cutlass.const_expr(len(body_points_views) != 0)
            else None
        )
        body_trial = (
            body_trial_views[0]
            if cutlass.const_expr(len(body_trial_views) != 0)
            else None
        )
        warp = cute.arch.thread_idx()[0] // 32
        task = cute.arch.block_idx()[0] * CONTACT_WARPS + warp
        thread = cute.arch.thread_idx()[0] % 32
        # The row owner uses its own packet tile until it writes the inverse.
        tile = ContactTileData(
            self.spec,
            ids=warp_tile(warp, cutlass.Int32, 4),
            weights=warp_tile(warp, cutlass.Float32, 4),
            response=warp_tile(warp, cutlass.Float32, 3),
            stiffness=warp_tile(warp, cutlass.Float32, 6),
            wa=warp_tile(warp, cutlass.Float32, 1)[0, None],
            slots=warp_tile(warp, cutlass.Int32, 1)[0, None],
            masks=warp_tile(warp, cutlass.Uint32, 1)[0, None],
        )
        blocks = SmemAllocator().allocate_tensor(
            cutlass.Float32,
            cute.make_ordered_layout((CONTACT_WARPS, 3, 3), order=(2, 1, 0)),
            16,
        )
        diagonal = blocks[warp, None, None]
        h = cute.make_rmem_tensor(
            cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
        )
        force = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
        )
        row_diagonal = cute.make_rmem_tensor(
            cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
        )
        plane_force = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
        )
        if diagnostic.load((0, 0)) == 0 and task < cutlass.Int32(active_rows.load(0)):
            vertex = cutlass.Int32(active_rows.load(task + 1))
            # The publisher masks prescribed rows, including their shared blocks.
            # Do not drop any contact packets used by free vertices or recovery.
            if not prescribed_vertex(integers, scalars, vertex):
                force[0] = cutlass.Float32(0)
                if cutlass.Int32(numeric_counts.load((0, vertex + 1))) != 0:
                    contact_blocks(
                        inverse,
                        rows,
                        metadata,
                        coefficients,
                        reserve,
                        integers,
                        positions,
                        numeric_counts,
                        history_data,
                        contact_inputs,
                        births,
                        body_basis,
                        body_points,
                        body_trial,
                        tile,
                        vertex,
                        thread,
                        h,
                        force,
                        diagonal,
                        analytic,
                        body_dofs,
                        body_points_dim0,
                        positions_dim1,
                    )
                elif thread < 3:
                    # An active row can have an empty numerical contact list.
                    for j in cutlass.range_constexpr(3):
                        diagonal[thread, j] = inverse.load((vertex * 3 + thread, 3 + j))
                cute.arch.sync_warp()
                # Reuse the contact tile to gather one incidence per lane. The
                # three component owners still sum in the original incidence order.
                begin = cutlass.Int32(material_offsets.load((vertex, 0)))
                end = cutlass.Int32(material_offsets.load((vertex, 1)))
                r = cutlass.Float32(0)
                for start in cutlass.range(begin, end, 32):
                    cute.arch.sync_warp()
                    if start + thread < end:
                        code = cutlass.Int32(incidence.load(start + thread))
                        for j in cutlass.range_constexpr(3):
                            tile.response[j, thread] = forces.load(
                                (code % 4 * 3 + j, code // 4)
                            )
                    cute.arch.sync_warp()
                    if thread < 3:
                        for j in cutlass.range(min(32, end - start)):
                            r += tile.response[thread, j]
                if thread < 3:
                    r += force[0]
                    for j in cutlass.range_constexpr(3):
                        row_diagonal[j] = diagonal[thread, j]
                    plane_diagonal(
                        integers,
                        scalars,
                        positions,
                        plane_table,
                        plane_active,
                        plane_state,
                        plane_tangent,
                        plane_compliance,
                        vertex,
                        thread,
                        row_diagonal,
                        plane_force,
                        initial_dt,
                        plane_state_dim2,
                        plane_table_dim1,
                    )
                    r += plane_force[0]
                    rhs.store(r, vertex * 3 + thread)
                    for j in cutlass.range(6, inverse_dim1):
                        inverse.store(0.0, (vertex * 3 + thread, j))
                    for j in cutlass.range_constexpr(3):
                        diagonal[thread, j] = row_diagonal[j]
                        inverse.store(row_diagonal[j], (vertex * 3 + thread, 3 + j))
                cute.arch.sync_warp()
                if thread < 3:
                    inverse_row(diagonal, inverse, vertex, thread)


@aot_kernel("body")
@variants(
    BodySpec(
        6,
    ),
    BodySpec(
        12,
    ),
)
class BodyKernel(CuteKernel[BodySpec]):
    @classmethod
    def default_spec(cls) -> BodySpec:
        return BodySpec(
            6,
        )

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="body",
            tensors=(
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic_0"),
                        SymDim("diagnostic_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse_0"),
                        SymDim("inverse_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (
                        SymDim("metadata_0"),
                        SymDim("metadata_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_ends",
                    "int32",
                    (
                        SymDim("contact_ends_0"),
                        SymDim("contact_ends_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_sources",
                    "int32",
                    (
                        SymDim("contact_sources_0"),
                        SymDim("contact_sources_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "residual",
                    "float32",
                    (
                        SymDim("residual_0"),
                        SymDim("residual_1"),
                        SymDim("residual_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers_0"),
                        SymDim("integers_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (
                        SymDim("positions_0"),
                        SymDim("positions_1"),
                        SymDim("positions_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data_0"),
                        SymDim("history_data_1"),
                        SymDim("history_data_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_ids",
                    "int32",
                    (
                        SymDim("history_ids_0"),
                        SymDim("history_ids_1"),
                        SymDim("history_ids_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_weights",
                    "float32",
                    (
                        SymDim("history_weights_0"),
                        SymDim("history_weights_1"),
                        SymDim("history_weights_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_inputs",
                    "float32",
                    (
                        SymDim("contact_inputs_0"),
                        SymDim("contact_inputs_1"),
                        SymDim("contact_inputs_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_offsets",
                    "int32",
                    (
                        SymDim("contact_offsets_0"),
                        SymDim("contact_offsets_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_mode",
                    "int32",
                    (SymDim("body_mode_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_ranges",
                    "int32",
                    (SymDim("body_ranges_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_inverse",
                    "float32",
                    (
                        SymDim("body_inverse_0"),
                        SymDim("body_inverse_1"),
                        SymDim("body_inverse_2"),
                        SymDim("body_inverse_3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mass_matrix",
                    "float32",
                    (
                        SymDim("mass_matrix_0"),
                        SymDim("mass_matrix_1"),
                        SymDim("mass_matrix_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 6,
                ),
                SymbolicTensorSpec(
                    "body_partial",
                    "float32",
                    (
                        SymDim("body_partial_0"),
                        SymDim("body_partial_1"),
                        SymDim("body_partial_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 6,
                ),
                SymbolicTensorSpec(
                    "body_basis",
                    "float32",
                    (
                        SymDim("body_basis_0"),
                        SymDim("body_basis_1"),
                        SymDim("body_basis_2"),
                        SymDim("body_basis_3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_points",
                    "float32",
                    (
                        SymDim("body_points_0"),
                        SymDim("body_points_1"),
                        SymDim("body_points_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_trial",
                    "float32",
                    (
                        SymDim("body_trial_0"),
                        SymDim("body_trial_1"),
                        SymDim("body_trial_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 6,
                ),
                SymbolicTensorSpec(
                    "body_diagonal",
                    "float32",
                    (
                        SymDim("body_diagonal_0"),
                        SymDim("body_diagonal_1"),
                        SymDim("body_diagonal_2"),
                        SymDim("body_diagonal_3"),
                        SymDim("body_diagonal_4"),
                        SymDim("body_diagonal_5"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_rhs",
                    "float32",
                    (
                        SymDim("body_rhs_0"),
                        SymDim("body_rhs_1"),
                        SymDim("body_rhs_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "joint_offsets",
                    "int32",
                    (SymDim("joint_offsets_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_entries",
                    "int32",
                    (SymDim("joint_entries_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_ids",
                    "int32",
                    (
                        SymDim("joint_ids_0"),
                        SymDim("joint_ids_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_partial",
                    "float32",
                    (
                        SymDim("joint_partial_0"),
                        SymDim("joint_partial_1"),
                        SymDim("joint_partial_2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_cross",
                    "float32",
                    (
                        SymDim("joint_cross_0"),
                        SymDim("joint_cross_1"),
                        SymDim("joint_cross_2"),
                        SymDim("joint_cross_3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(
            grid=(blocks, 1, 1), block=(256 if self.spec.body_dofs == 12 else 128, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        diagnostic: Addressable,
        inverse: Addressable,
        rows: Addressable,
        metadata: Addressable,
        coefficients: Addressable,
        contact_ends: Addressable,
        contact_sources: Addressable,
        rhs: Addressable,
        residual: Addressable,
        integers: Addressable,
        positions: Addressable,
        history_data: Addressable,
        history_ids: Addressable,
        history_weights: Addressable,
        contact_inputs: Addressable,
        contact_offsets: Addressable,
        body_mode: Addressable,
        body_ranges: Addressable,
        body_inverse: Addressable,
        mass_matrix: Addressable | None,
        body_partial: Addressable | None,
        body_basis: Addressable | None,
        body_points: Addressable | None,
        body_trial: Addressable | None,
        body_diagonal: Addressable | None,
        body_rhs: Addressable | None,
        joint_offsets: Addressable,
        joint_entries: Addressable,
        joint_ids: Addressable,
        joint_partial: Addressable,
        joint_cross: Addressable,
        analytic: Boolean,
        stream: CuteStreamLike,
    ) -> None:
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        inverse_view: GMemReadWrite[F32] = GMemReadWrite(inverse, alignment_bytes=4)
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        metadata_view: GMemRead[I32] = GMemRead(metadata, alignment_bytes=4)
        coefficients_view: GMemReadWrite[F32] = GMemReadWrite(
            coefficients, alignment_bytes=4
        )
        contact_ends_view: GMemRead[I32] = GMemRead(contact_ends, alignment_bytes=4)
        contact_sources_view: GMemRead[I32] = GMemRead(
            contact_sources, alignment_bytes=4
        )
        rhs_view: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=4)
        residual_view: GMemRead[F32] = GMemRead(residual, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        history_data_view: GMemRead[F32] = GMemRead(history_data, alignment_bytes=4)
        history_ids_view: GMemRead[I32] = GMemRead(history_ids, alignment_bytes=4)
        history_weights_view: GMemRead[F32] = GMemRead(
            history_weights, alignment_bytes=4
        )
        contact_inputs_view: GMemRead[F32] = GMemRead(contact_inputs, alignment_bytes=4)
        contact_offsets_view: GMemRead[I32] = GMemRead(
            contact_offsets, alignment_bytes=4
        )
        body_mode_view: GMemRead[I32] = GMemRead(body_mode, alignment_bytes=4)
        body_ranges_view: GMemRead[I32] = GMemRead(body_ranges, alignment_bytes=4)
        body_inverse_view: GMemRead[F32] = GMemRead(body_inverse, alignment_bytes=4)
        mass_matrix_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 6):
            assert mass_matrix is not None
            mass_matrix_view = GMemRead(mass_matrix, alignment_bytes=4)
        body_partial_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 6):
            assert body_partial is not None
            body_partial_view = GMemRead(body_partial, alignment_bytes=4)
        body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_basis is not None
            body_basis_view = GMemRead(body_basis, alignment_bytes=4)
        body_points_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_points is not None
            body_points_view = GMemRead(body_points, alignment_bytes=4)
        body_trial_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 6):
            assert body_trial is not None
            body_trial_view = GMemRead(body_trial, alignment_bytes=4)
        body_diagonal_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_diagonal is not None
            body_diagonal_view = GMemRead(body_diagonal, alignment_bytes=4)
        body_rhs_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_rhs is not None
            body_rhs_view = GMemRead(body_rhs, alignment_bytes=4)
        joint_offsets_view: GMemRead[I32] = GMemRead(joint_offsets, alignment_bytes=4)
        joint_entries_view: GMemRead[I32] = GMemRead(joint_entries, alignment_bytes=4)
        joint_ids_view: GMemRead[I32] = GMemRead(joint_ids, alignment_bytes=4)
        joint_partial_view: GMemRead[F32] = GMemRead(joint_partial, alignment_bytes=4)
        joint_cross_view: GMemRead[F32] = GMemRead(joint_cross, alignment_bytes=4)
        count = cute.size(body_mode, mode=[0])
        threads = 256 if cutlass.const_expr(self.spec.body_dofs == 12) else 128
        shared = cute.ceil_div(count, 128) * 16 + 4096
        if count > 0:
            self.kernel(
                diagnostic_view,
                inverse_view,
                rows_view,
                metadata_view,
                coefficients_view,
                contact_ends_view,
                contact_sources_view,
                rhs_view,
                residual_view,
                integers_view,
                positions_view,
                history_data_view,
                history_ids_view,
                history_weights_view,
                contact_inputs_view,
                contact_offsets_view,
                body_mode_view,
                body_ranges_view,
                body_inverse_view,
                (mass_matrix_view,) if mass_matrix_view is not None else (),
                (body_partial_view,) if body_partial_view is not None else (),
                (body_basis_view,) if body_basis_view is not None else (),
                (body_points_view,) if body_points_view is not None else (),
                (body_trial_view,) if body_trial_view is not None else (),
                (body_diagonal_view,) if body_diagonal_view is not None else (),
                (body_rhs_view,) if body_rhs_view is not None else (),
                joint_offsets_view,
                joint_entries_view,
                joint_ids_view,
                joint_partial_view,
                joint_cross_view,
                analytic,
                cutlass.Int32(cute.size(body_mode, mode=[0])),
                cutlass.Int32(cute.size(body_points, mode=[0]))
                if cutlass.const_expr(body_points is not None)
                else cutlass.Int32(0),
                cutlass.Int32(cute.size(contact_ends, mode=[1])),
                cutlass.Int32(cute.size(positions, mode=[1])),
            ).launch(
                grid=(count, 1, 1), block=(threads, 1, 1), smem=shared, stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        diagnostic: GMemRead[I32],
        inverse: GMemReadWrite[F32],
        rows: GMemRead[I32],
        metadata: GMemRead[I32],
        coefficients: GMemReadWrite[F32],
        contact_ends: GMemRead[I32],
        contact_sources: GMemRead[I32],
        rhs: GMemReadWrite[F32],
        residual: GMemRead[F32],
        integers: GMemRead[I32],
        positions: GMemRead[F32],
        history_data: GMemRead[F32],
        history_ids: GMemRead[I32],
        history_weights: GMemRead[F32],
        contact_inputs: GMemRead[F32],
        contact_offsets: GMemRead[I32],
        body_mode: GMemRead[I32],
        body_ranges: GMemRead[I32],
        body_inverse: GMemRead[F32],
        mass_matrix_views: tuple[GMemRead[F32], ...],
        body_partial_views: tuple[GMemRead[F32], ...],
        body_basis_views: tuple[GMemRead[F32], ...],
        body_points_views: tuple[GMemRead[F32], ...],
        body_trial_views: tuple[GMemRead[F32], ...],
        body_diagonal_views: tuple[GMemRead[F32], ...],
        body_rhs_views: tuple[GMemRead[F32], ...],
        joint_offsets: GMemRead[I32],
        joint_entries: GMemRead[I32],
        joint_ids: GMemRead[I32],
        joint_partial: GMemRead[F32],
        joint_cross: GMemRead[F32],
        analytic: Boolean,
        body_mode_dim0: Int32,
        body_points_dim0: Int32,
        contact_ends_dim1: Int32,
        positions_dim1: Int32,
    ) -> None:
        body_dofs = self.spec.body_dofs
        mass_matrix = (
            mass_matrix_views[0]
            if cutlass.const_expr(len(mass_matrix_views) != 0)
            else None
        )
        body_partial = (
            body_partial_views[0]
            if cutlass.const_expr(len(body_partial_views) != 0)
            else None
        )
        body_basis = (
            body_basis_views[0]
            if cutlass.const_expr(len(body_basis_views) != 0)
            else None
        )
        body_points = (
            body_points_views[0]
            if cutlass.const_expr(len(body_points_views) != 0)
            else None
        )
        body_trial = (
            body_trial_views[0]
            if cutlass.const_expr(len(body_trial_views) != 0)
            else None
        )
        body_diagonal = (
            body_diagonal_views[0]
            if cutlass.const_expr(len(body_diagonal_views) != 0)
            else None
        )
        body_rhs = (
            body_rhs_views[0] if cutlass.const_expr(len(body_rhs_views) != 0) else None
        )
        threads = 256 if body_dofs == 12 else 128
        body = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        soft = cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
        # Cross-body contact work follows occupied peer bits. Joint-only
        # neighbors retain their blocks even when no contact bit is set.
        words = cute.ceil_div(body_mode_dim0, 32)
        peers = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Int32) + 1024, cute.make_layout(words)
        )
        result = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
        )
        if diagnostic.load((0, 0)) == 0:
            # _counts stores the sum of incidence lengths in the terminal
            # offset. Interior offsets are arena addresses, not a prefix sum.
            entries = cutlass.Int32(contact_offsets.load((0, contact_ends_dim1)))
            if entries > 0 and body_mode.load(body) == 0:
                for j in cutlass.range(thread, words, threads):
                    peers[j] = 0
                cute.arch.sync_threads()
                for vertex in cutlass.range(
                    soft + cutlass.Int32(body_ranges.load(body)) + thread // 32,
                    soft + cutlass.Int32(body_ranges.load(body + 1)),
                    threads // 32,
                ):
                    for at in cutlass.range(
                        cutlass.Int32(contact_offsets.load((0, vertex))) + thread % 32,
                        cutlass.Int32(contact_ends.load((0, vertex))),
                        32,
                    ):
                        slot = cutlass.Int32(contact_sources.load((0, at))) // 4
                        for corner in cutlass.range_constexpr(4):
                            u = cutlass.Int32(history_ids.load((0, corner, slot)))
                            if u >= 0:
                                peer = cutlass.Int32(
                                    integers.load(
                                        (
                                            0,
                                            cutlass.Int32(
                                                integers.load((0, Field.vertex_body))
                                            )
                                            + u,
                                        )
                                    )
                                )
                                if peer > body:
                                    cute.arch.atomic_or(
                                        peers.iterator + peer // 32,
                                        cutlass.Int32(1) << peer % 32,
                                    )
                cute.arch.sync_threads()
            for part in cutlass.range_constexpr(body_dofs // 3):
                node = soft + body * (body_dofs // 3) + part
                for j in cutlass.range(
                    thread,
                    (
                        cutlass.Int32(rows.load(4 * node + 1))
                        - cutlass.Int32(rows.load(4 * node))
                    )
                    * 9,
                    threads,
                ):
                    at = cutlass.Int32(rows.load(4 * node)) + j // 9
                    column = cutlass.Int32(metadata.load((at, 0)))
                    if column >= node:
                        row_dof, col_dof = (node * 3 + j % 9 // 3, column * 3 + j % 3)
                        if cutlass.const_expr(body_dofs == 12):
                            assert body_diagonal is not None
                            a = row_dof - soft * 3 - body * 12
                            peer = (col_dof - soft * 3) // 12
                            b = (col_dof - soft * 3) % 12
                            result[0] = 0.0
                            if body == peer:
                                result[0] = body_diagonal.load(
                                    (0, body, a // 3, b // 3, a % 3, b % 3)
                                )
                        else:
                            assert mass_matrix is not None and body_partial is not None
                            body_coefficient(
                                body_mode,
                                mass_matrix,
                                body_ranges,
                                body_partial,
                                joint_offsets,
                                joint_partial,
                                joint_entries,
                                joint_ids,
                                joint_cross,
                                body,
                                row_dof - soft * 3 - body * 6,
                                (col_dof - soft * 3) // 6,
                                (col_dof - soft * 3) % 6,
                                result,
                            )
                        coefficients.store(
                            result[0],
                            (cutlass.Int32(metadata.load((at, 1))) >> 2) + j % 9,
                        )
            cute.arch.sync_threads()
            if cutlass.const_expr(body_dofs == 12):
                assert body_basis is not None
                joint_affine_cross(
                    rows,
                    metadata,
                    coefficients,
                    soft,
                    body_mode,
                    body_basis,
                    joint_offsets,
                    joint_entries,
                    joint_ids,
                    joint_cross,
                    body,
                    thread,
                )
            records = SmemAllocator().allocate_tensor(
                cutlass.Float32, cute.make_ordered_layout((14, 32), order=(1, 0)), 16
            )
            valid = SmemAllocator().allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((32,), order=(0,)), 16
            )
            if entries > 0 and cutlass.Int32(body_mode.load(body)) == 0:
                for word in cutlass.range((body + 1) // 32, words):
                    mask = cutlass.Uint32(peers[word])
                    while mask != 0:
                        peer = 32 * word + cutlass.Int32(
                            cute.arch.clz(cute.arch.brev(mask))
                        )
                        mask &= mask - cutlass.Uint32(1)
                        body_cross_contacts(
                            rows,
                            metadata,
                            coefficients,
                            contact_ends,
                            contact_sources,
                            integers,
                            positions,
                            history_data,
                            history_ids,
                            history_weights,
                            contact_inputs,
                            contact_offsets,
                            body_ranges,
                            body_basis,
                            body_points,
                            body_trial,
                            body,
                            peer,
                            thread,
                            records,
                            valid,
                            analytic,
                            body_dofs,
                            body_points_dim0,
                            positions_dim1,
                        )
            if thread < body_dofs * body_dofs:
                row = soft * 3 + body * body_dofs + thread // body_dofs
                inverse.store(
                    body_inverse.load(
                        (body, thread // body_dofs, thread % body_dofs, 0)
                    ),
                    (row, thread % body_dofs),
                )
                if thread % body_dofs == 0:
                    if cutlass.const_expr(body_dofs == 12):
                        assert body_rhs is not None
                        rhs.store(
                            cutlass.Float32(
                                body_rhs.load((0, body, thread // body_dofs))
                            ),
                            row,
                        )
                    else:
                        rhs.store(
                            cutlass.Float32(residual.load((row // 3, row % 3, 0))), row
                        )


@aot_kernel("publish")
class PublishKernel(CuteKernel[RowSpec]):
    @classmethod
    def default_spec(cls) -> RowSpec:
        return RowSpec(128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="publish",
            tensors=(
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse_0"),
                        SymDim("inverse_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic_0"),
                        SymDim("diagnostic_1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "residual",
                    "float32",
                    (
                        SymDim("residual_0"),
                        SymDim("residual_1"),
                        SymDim("residual_2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers_0"),
                        SymDim("integers_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars_0"),
                        SymDim("scalars_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows_0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (
                        SymDim("metadata_0"),
                        SymDim("metadata_1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients_0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        inverse: Addressable,
        diagnostic: Addressable,
        residual: Addressable,
        rhs: Addressable,
        integers: Addressable,
        scalars: Addressable,
        rows: Addressable,
        metadata: Addressable,
        coefficients: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        inverse_view: GMemReadWrite[F32] = GMemReadWrite(inverse, alignment_bytes=4)
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        residual_view: GMemReadWrite[F32] = GMemReadWrite(residual, alignment_bytes=4)
        rhs_view: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        metadata_view: GMemRead[I32] = GMemRead(metadata, alignment_bytes=4)
        coefficients_view: GMemReadWrite[F32] = GMemReadWrite(
            coefficients, alignment_bytes=4
        )
        count = 8 * cute.size(residual, mode=[0])
        if count > 0:
            self.kernel(
                inverse_view,
                diagnostic_view,
                residual_view,
                rhs_view,
                integers_view,
                scalars_view,
                rows_view,
                metadata_view,
                coefficients_view,
                cutlass.Int32(cute.size(inverse, mode=[1])),
                cutlass.Int32(cute.size(residual, mode=[0])),
                RowAtomic(self.spec, diagnostic.iterator),
            ).launch(
                grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        inverse: GMemReadWrite[F32],
        diagnostic: GMemReadWrite[I32],
        residual: GMemReadWrite[F32],
        rhs: GMemReadWrite[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        rows: GMemRead[I32],
        metadata: GMemRead[I32],
        coefficients: GMemReadWrite[F32],
        inverse_dim1: Int32,
        residual_dim0: Int32,
        diagnostic_counter: RowAtomic[RowSpec],
    ) -> None:

        block, thread = (cute.arch.block_idx()[0], cute.arch.thread_idx()[0])
        vertex, lane = (block * 16 + thread // 8, thread % 8)
        row = vertex * 3 + lane
        soft = cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
        tails = SmemAllocator().allocate_tensor(
            cutlass.Uint32, cute.make_layout((1,)), 16
        )
        if thread == 0:
            tails[0] = cutlass.Uint32(0)
        cute.arch.sync_threads()
        if diagnostic.load((0, 0)) == 0 and vertex < residual_dim0:
            fixed = cutlass.Boolean(False)
            if vertex < soft:
                fixed = prescribed_vertex(integers, scalars, vertex)
            if fixed:
                begin = cutlass.Int32(rows.load(4 * vertex))
                end = cutlass.Int32(rows.load(4 * vertex + 1))
                if lane == 0 and end > begin + 16:
                    cute.arch.atomic_or(
                        tails.iterator, cutlass.Uint32(1) << thread // 8
                    )
                for at in cutlass.range(begin + lane, min(end, begin + 16), 8):
                    clear_prescribed_block(
                        vertex, at, integers, scalars, metadata, coefficients
                    )
            if lane < 3:
                result = cutlass.Float32(0)
                if fixed:
                    rhs.store(cutlass.Float32(0), row)
                    for j in cutlass.range(inverse_dim1):
                        inverse.store(cutlass.Float32(0), (row, j))
                else:
                    result = cutlass.Float32(rhs.load(row))
                    valid = cutlass.Boolean(cute.math.isfinite(result))
                    # Both 6- and 12-DOF layouts have these first six columns.
                    for j in cutlass.range_constexpr(6):
                        entry = cutlass.Float32(inverse.load((row, j)))
                        valid &= cute.math.isfinite(entry)
                        if j == lane and vertex < soft and (entry <= 0):
                            valid = False
                    for j in cutlass.range(6, inverse_dim1):
                        valid &= cute.math.isfinite(
                            cutlass.Float32(inverse.load((row, j)))
                        )
                    if not valid:
                        diagnostic_counter.increment()
                residual.store(result, (vertex, lane, 0))
        # Keep the short rows distributed, then share each exceptional tail
        # across the entire block. Even out-of-range threads join this barrier.
        cute.arch.sync_threads()
        mask = cutlass.Uint32(tails[0])
        while mask != 0:
            owner = block * 16 + cute.arch.clz(cute.arch.brev(mask))
            mask &= mask - cutlass.Uint32(1)
            start = cutlass.Int32(rows.load(4 * owner)) + 16
            stop = cutlass.Int32(rows.load(4 * owner + 1))
            for at in cutlass.range(start + thread, stop, 128):
                clear_prescribed_block(
                    owner, at, integers, scalars, metadata, coefficients
                )
