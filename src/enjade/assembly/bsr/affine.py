"""Warp-local affine inertia/rigidity assembly and full body preconditioning."""

from typing import Optional
import cuda.bindings.driver as cuda
from cutlass.runtime import make_fake_stream

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import variants
from enjade.common.fields import Field
from enjade.common.math import sym_index


@cute.jit
def contact_diagonal(accum, weight, material, force, tangent):
    """J=(weight I, material[0] I, ...) without forming a 3x12 matrix."""
    # Ten material-coordinate products, each multiplying the same symmetric K.
    # Keep only their six independent entries until the existing publication.
    for a in cutlass.range_constexpr(4):
        left = (weight if a == 0 else material[max(0, a - 1)])
        for i in cutlass.range_constexpr(3):
            accum[3 * a + i] += left * force[i]
        for b in cutlass.range_constexpr(a, 4):
            right = (weight if b == 0 else material[max(0, b - 1)])
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(i, 3):
                    accum[12 + 6 * sym_index(a, b, 4) + sym_index(i, j, 3)] += (
                        left * right * tangent[i, j]
                    )


@cute.jit
def _strain_entry(mode, row, column):
    value = cutlass.Float32(0.0)
    if mode < 3:
        value = cutlass.Float32(row == mode and column == mode)
    else:
        a = cutlass.Int32(0)
        b = cutlass.Int32(2)
        if mode == 5:
            a = 1
        if mode == 3:
            b = 1
        value = 0.7071067811865476 * cutlass.Float32((row == a and column == b) or (row == b and column == a))
    return value


@cute.jit
def _accumulate_partial(owner, world, channel, has_joints: cutlass.Constexpr,
                        contacts: cutlass.Constexpr, ranges: cute.Tensor, partial: cute.Tensor,
                        joint_offsets: Optional[cute.Tensor], joint_entries: Optional[cute.Tensor],
                        joint_partial: Optional[cute.Tensor]):
    value = cutlass.Float32(0.0)
    if cutlass.const_expr(contacts):
        for at in cutlass.range(cutlass.Int32(ranges[owner]), cutlass.Int32(ranges[owner + 1]), 1):
            value += cutlass.Float32(partial[world, at, channel])
    if cutlass.const_expr(has_joints):
        assert joint_offsets is not None and joint_entries is not None and joint_partial is not None
        for at in cutlass.range(cutlass.Int32(joint_offsets[owner]), cutlass.Int32(joint_offsets[owner + 1]), 1):
            value += cutlass.Float32(joint_partial[world, cutlass.Int32(joint_entries[at]), channel])
    return value


@cute.jit
def _invert_body(owner, world, warp, lane, factor, scratch, diagnostic: cute.Tensor, inverse: cute.Tensor):
    # Right-looking factorization: all trailing entries update in parallel.
    for k in cutlass.range(12):
        if lane == 0:
            pivot = factor[warp, k, k]
            if pivot <= 0 or not cute.math.isfinite(pivot):
                cute.arch.atomic_or(diagnostic.iterator + (0) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(1))
            factor[warp, k, k] = cute.math.sqrt(max(pivot, 1e-30))
        cute.arch.sync_warp()
        if lane > k and lane < 12:
            factor[warp, lane, k] /= factor[warp, k, k]
        cute.arch.sync_warp()
        for tile in cutlass.range(5):
            entry = 32 * tile + lane
            row, column = entry // 12, entry % 12
            if row < 12 and row >= column and column > k:
                factor[warp, row, column] -= (
                    factor[warp, row, k] * factor[warp, column, k]
                )
        cute.arch.sync_warp()
    if lane < 12:
        solution = cute.make_rmem_tensor(cute.make_ordered_layout((12,), order=(0,)), cutlass.Float32)
        for row in cutlass.range_constexpr(12):
            value = cutlass.Float32(cutlass.Float32(row == lane))
            for k in cutlass.range_constexpr(row):
                value -= factor[warp, row, k] * solution[k]
            solution[row] = value / factor[warp, row, row]
            scratch[warp, row, lane] = solution[row]
    cute.arch.sync_warp()
    for tile in cutlass.range(5):
        entry = 32 * tile + lane
        if entry < 144:
            row, column = entry // 12, entry % 12
            value = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(12):
                value += scratch[warp, k, row] * scratch[warp, k, column]
            inverse[owner, row, column, world] = value



@cute.kernel
def _assemble_system(has_joints: cutlass.Constexpr, bulk_only: cutlass.Constexpr, trial: cute.Tensor, parameters: cute.Tensor, inertia: cute.Tensor, mode_tensor: cute.Tensor, basis_out: cute.Tensor, rhs: cute.Tensor, diagonal: cute.Tensor, inverse: cute.Tensor, ranges: cute.Tensor, partial: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, diagnostic: cute.Tensor, displacement: cute.Tensor, joint_offsets: Optional[cute.Tensor], joint_entries: Optional[cute.Tensor], joint_partial: Optional[cute.Tensor], bulk_diagonal: Optional[cute.Tensor]):
    if cutlass.const_expr(has_joints):
        assert joint_offsets is not None and joint_entries is not None and joint_partial is not None
    if cutlass.const_expr(bulk_only):
        assert bulk_diagonal is not None
    worlds = cute.size(trial, mode=[0])
    model_bodies = cute.size(trial, mode=[1])
    solve_nodes = cute.size(displacement, mode=[0])
    bodies = worlds * model_bodies
    block = cute.arch.block_idx()[0]
    dt = cutlass.Float32(scalars[
        0, cutlass.Int32(integers[0, Field.dt])
    ])
    thread = cute.arch.thread_idx()[0]
    warp, lane = thread // 32, thread % 32
    body = 4 * block + warp
    A = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 3, 3), order=(2, 1, 0)))
    C = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 3, 3), order=(2, 1, 0)))
    inverse_affine = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 3, 3), order=(2, 1, 0)))
    basis = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 12, 12), order=(2, 1, 0)))
    product = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 12, 12), order=(2, 1, 0)))
    force = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 12), order=(1, 0)))
    external = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 12, 12), order=(2, 1, 0)))
    factor = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 12, 12), order=(2, 1, 0)))
    moment = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((4, 3, 3), order=(2, 1, 0)))
    if body < bodies:
        owner, world = body % model_bodies, body // model_bodies
        if cutlass.Int32(mode_tensor[owner]) == 0:
            for tile in cutlass.range(5):
                entry = 32 * tile + lane
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    channel = 12 + sym_index(row, column, 12)
                    external[warp, row, column] = _accumulate_partial(
                        owner, world, channel, has_joints, not bulk_only,
                        ranges, partial, joint_offsets, joint_entries, joint_partial
                    )
            if lane < 12:
                force[warp, lane] = _accumulate_partial(
                    owner, world, lane, has_joints, not bulk_only,
                    ranges, partial, joint_offsets, joint_entries, joint_partial
                )
            if lane < 9:
                i, j = lane // 3, lane % 3
                A[warp, i, j] = cutlass.Float32(trial[world, owner, 3 + 3 * j + i])
                trace = (
                    cutlass.Float32(parameters[world, owner, 1])
                    + cutlass.Float32(parameters[world, owner, 5])
                    + cutlass.Float32(parameters[world, owner, 9])
                )
                moment[warp, i, j] = (
                    0.5 * trace * cutlass.Float32(i == j)
                    - cutlass.Float32(parameters[world, owner, 1 + 3 * i + j])
                )
            cute.arch.sync_warp()
            stiffness = cutlass.Float32(parameters[world, owner, 10])
            if lane < 9:
                i, j = lane // 3, lane % 3
                cc = cutlass.Float32(-cutlass.Float32(i == j))
                determinant = cutlass.Float32(0.0)
                for k in cutlass.range_constexpr(3):
                    cc += A[warp, k, i] * A[warp, k, j]
                    u, v = (k + 1) % 3, (k + 2) % 3
                    determinant += A[warp, 0, k] * (
                        A[warp, 1, u] * A[warp, 2, v]
                        - A[warp, 1, v] * A[warp, 2, u]
                    )
                C[warp, i, j] = cc
                if lane == 0 and determinant <= 1e-12:
                    cute.arch.atomic_or(diagnostic.iterator + (0) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(2))
                a, b, c, d = (j + 1) % 3, (j + 2) % 3, (i + 1) % 3, (i + 2) % 3
                inverse_affine[warp, i, j] = (
                    A[warp, a, c] * A[warp, b, d]
                    - A[warp, a, d] * A[warp, b, c]
                ) / max(determinant, 1e-30)
            cute.arch.sync_warp()
            for tile in cutlass.range(5):
                entry = 32 * tile + lane
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    i, j = row % 3, row // 3 - 1
                    value = cutlass.Float32(0.0)
                    if row < 3:
                        value = cutlass.Float32(row == column)
                    elif column >= 3 and column < 6:
                        if column - 3 == (i + 1) % 3:
                            value = A[warp, (i + 2) % 3, j]
                        elif column - 3 == (i + 2) % 3:
                            value = -A[warp, (i + 1) % 3, j]
                    elif column >= 6:
                        for k in cutlass.range_constexpr(3):
                            value += inverse_affine[
                                warp, k, i
                            ] * _strain_entry(column - 6, k, j)
                    basis[warp, row, column] = value
                    basis_out[world, owner, row, column] = value
            cute.arch.sync_warp()
            if lane < 12:
                a, i = lane // 3, lane % 3
                gradient = cutlass.Float32(0.0)
                if a == 0:
                    gradient = (
                        cutlass.Float32(parameters[world, owner, 0])
                        * (
                            cutlass.Float32(trial[world, owner, i])
                            - cutlass.Float32(inertia[world, owner, i])
                        )
                        / (dt * dt)
                    )
                else:
                    for j in cutlass.range_constexpr(3):
                        gradient += (
                            moment[warp, a - 1, j]
                            * (
                                cutlass.Float32(trial[world, owner, 3 + 3 * j + i])
                                - cutlass.Float32(inertia[world, owner, 3 + 3 * j + i])
                            )
                            / (dt * dt)
                        )
                force[warp, lane] -= gradient
                # Transform only inertia and external tangents. Forming the large
                # orthogonality matrix first would already discard the weak modes.
            for tile in cutlass.range(5):
                entry = 32 * tile + lane
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    value = cutlass.Float32(0.0)
                    for k in cutlass.range_constexpr(12):
                        a, b = row // 3, k // 3
                        mass = cutlass.Float32(0.0)
                        if row % 3 == k % 3:
                            if a == 0 and b == 0:
                                mass = cutlass.Float32(parameters[world, owner, 0]) / (
                                    dt * dt
                                )
                            elif a > 0 and b > 0:
                                mass = moment[warp, a - 1, b - 1] / (dt * dt)
                        value += (mass + external[warp, row, k]) * basis[
                            warp, k, column
                        ]
                    product[warp, row, column] = value
            cute.arch.sync_warp()
            if lane < 12:
                value = cutlass.Float32(0.0)
                for k in cutlass.range_constexpr(12):
                    value += basis[warp, k, lane] * force[warp, k]
                if lane >= 6:
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            value -= (
                                4.0
                                * stiffness
                                * C[warp, i, j]
                                * _strain_entry(lane - 6, i, j)
                            )
                rhs[world, owner, lane] = value
            for tile in cutlass.range(5):
                entry = 32 * tile + lane
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    value = cutlass.Float32(0.0)
                    for k in cutlass.range_constexpr(12):
                        value += basis[warp, k, row] * product[warp, k, column]
                    if row == column and row >= 6:
                        value += 8.0 * stiffness
                    diagonal[
                        world, owner, row // 3, column // 3, row % 3, column % 3
                    ] = value
                    factor[warp, row, column] = value
            cute.arch.sync_warp()
            if cutlass.const_expr(bulk_only):
                assert bulk_diagonal is not None
                if lane < 12:
                    bulk_value = cutlass.Float32(factor[warp, lane, lane])
                    if bulk_value <= 0 or not cute.math.isfinite(bulk_value):
                        cute.arch.atomic_or(diagnostic.iterator + (world) * cutlass.Int32(cute.get(diagnostic.stride, mode=[0])) + (0) * 1, cutlass.Int32(1))
                    bulk_diagonal[world, 3 * (cutlass.Int32(solve_nodes) - 4 * cutlass.Int32(model_bodies)) + 12 * owner + lane] = bulk_value
            else:
                _invert_body(owner, world, warp, lane, factor, basis, diagnostic, inverse)
        else:
            if lane < 12:
                rhs[world, owner, lane] = 0.0
                if cutlass.const_expr(bulk_only):
                    assert bulk_diagonal is not None
                    bulk_diagonal[world, 3 * (cutlass.Int32(solve_nodes) - 4 * cutlass.Int32(model_bodies)) + 12 * owner + lane] = 0.0
            for tile in cutlass.range(5):
                entry = 32 * tile + lane
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    diagonal[
                        world, owner, row // 3, column // 3, row % 3, column % 3
                    ] = 0.0
                    inverse[owner, row, column, world] = 0.0
                    basis_out[world, owner, row, column] = cutlass.Float32(
                        row == column
                    )




@cute.kernel
def _complete(mode_tensor: cute.Tensor, basis_out: cute.Tensor, rhs: cute.Tensor, diagonal: cute.Tensor, inverse: cute.Tensor, ranges: cute.Tensor, partial: cute.Tensor, diagnostic: cute.Tensor):
    worlds = cute.size(basis_out, mode=[0])
    model_bodies = cute.size(basis_out, mode=[1])
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    # One CTA owns the body. Reuse one shared basis and factor across all channels.
    warp, lane = 0, thread % 32
    body = block
    basis = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((1, 12, 12), order=(2, 1, 0)))
    external = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((1, 12, 12), order=(2, 1, 0)))
    product = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((1, 12, 12), order=(2, 1, 0)))
    force = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((1, 12), order=(1, 0)))
    factor = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((1, 12, 12), order=(2, 1, 0)))
    if body < worlds * model_bodies:
        owner, world = body % model_bodies, body // model_bodies
        if cutlass.Int32(mode_tensor[owner]) == 0:
            for tile in cutlass.range_constexpr(1):
                entry = thread
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    external[warp, row, column] = _accumulate_partial(
                        owner, world, 12 + sym_index(row, column, 12), False, True,
                        ranges, partial, None, None, None
                    )
                    basis[warp, row, column] = cutlass.Float32(basis_out[world, owner, row, column])
            if thread < 12:
                force[warp, lane] = _accumulate_partial(owner, world, lane, False, True, ranges, partial, None, None, None)
            cute.arch.sync_threads()
            for tile in cutlass.range_constexpr(1):
                entry = thread
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    value = cutlass.Float32(0.0)
                    for k in cutlass.range_constexpr(12):
                        value += external[warp, row, k] * basis[warp, k, column]
                    product[warp, row, column] = value
            cute.arch.sync_threads()
            if thread < 12:
                value = cutlass.Float32(rhs[world, owner, lane])
                for k in cutlass.range_constexpr(12):
                    value += basis[warp, k, lane] * force[warp, k]
                rhs[world, owner, lane] = value
            for tile in cutlass.range_constexpr(1):
                entry = thread
                if entry < 144:
                    row, column = entry // 12, entry % 12
                    value = cutlass.Float32(diagonal[
                        world, owner, row // 3, column // 3, row % 3, column % 3
                    ])
                    for k in cutlass.range_constexpr(12):
                        value += basis[warp, k, row] * product[warp, k, column]
                    diagonal[
                        world, owner, row // 3, column // 3, row % 3, column % 3
                    ] = value
                    factor[warp, row, column] = value
            cute.arch.sync_threads()
            if thread < 32:
                _invert_body(owner, world, warp, lane, factor, basis, diagnostic, inverse)


@variants((False,), (True,))
@cute.jit
def assemble(
    has_joints: cutlass.Constexpr,
    trial: cute.Tensor,
    parameters: cute.Tensor,
    inertia: cute.Tensor,
    mode_tensor: cute.Tensor,
    basis_out: cute.Tensor,
    rhs: cute.Tensor,
    diagonal: cute.Tensor,
    inverse: cute.Tensor,
    ranges: cute.Tensor,
    partial: cute.Tensor,
    integers: cute.Tensor,
    scalars: cute.Tensor,
    diagnostic: cute.Tensor,
    displacement: cute.Tensor,
    joint_offsets: Optional[cute.Tensor],
    joint_entries: Optional[cute.Tensor],
    joint_partial: Optional[cute.Tensor],
    stream: cuda.CUstream,
):
    if cute.size(trial, mode=[0]) > 0 and cute.size(trial, mode=[1]) > 0:
        _assemble_system(has_joints, False, trial, parameters, inertia, mode_tensor, basis_out, rhs, diagonal, inverse, ranges, partial, integers, scalars, diagnostic, displacement, joint_offsets, joint_entries, joint_partial, None).launch(grid=[cute.ceil_div(cute.size(trial, mode=[0]) * cute.size(trial, mode=[1]), 4), 1, 1], block=[128, 1, 1], stream=stream)

@variants((False,), (True,))
@cute.jit
def bulk(
    has_joints: cutlass.Constexpr,
    trial: cute.Tensor,
    parameters: cute.Tensor,
    inertia: cute.Tensor,
    mode_tensor: cute.Tensor,
    basis_out: cute.Tensor,
    rhs: cute.Tensor,
    diagonal: cute.Tensor,
    inverse: cute.Tensor,
    ranges: cute.Tensor,
    partial: cute.Tensor,
    integers: cute.Tensor,
    scalars: cute.Tensor,
    diagnostic: cute.Tensor,
    displacement: cute.Tensor,
    joint_offsets: Optional[cute.Tensor],
    joint_entries: Optional[cute.Tensor],
    joint_partial: Optional[cute.Tensor],
    bulk_diagonal: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(trial, mode=[0]) > 0 and cute.size(trial, mode=[1]) > 0:
        _assemble_system(has_joints, True, trial, parameters, inertia, mode_tensor, basis_out, rhs, diagonal, inverse, ranges, partial, integers, scalars, diagnostic, displacement, joint_offsets, joint_entries, joint_partial, bulk_diagonal).launch(grid=[cute.ceil_div(cute.size(trial, mode=[0]) * cute.size(trial, mode=[1]), 4), 1, 1], block=[128, 1, 1], stream=stream)

@variants(())
@cute.jit
def complete(
    mode_tensor: cute.Tensor,
    basis_out: cute.Tensor,
    rhs: cute.Tensor,
    diagonal: cute.Tensor,
    inverse: cute.Tensor,
    ranges: cute.Tensor,
    partial: cute.Tensor,
    diagnostic: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(basis_out, mode=[0]) > 0 and cute.size(basis_out, mode=[1]) > 0:
        _complete(mode_tensor, basis_out, rhs, diagonal, inverse, ranges, partial, diagnostic).launch(grid=[cute.size(basis_out, mode=[0]) * cute.size(basis_out, mode=[1]), 1, 1], block=[160, 1, 1], stream=stream)

def aot_exports():
    for function in (assemble, bulk, complete):
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "assembly_bsr_affine_" + function.__name__ + ("_" + suffix if suffix else "")


def aot_arguments(function, choices):
    import inspect
    from typing import get_args
    int_names = {"mode_tensor", "ranges", "integers", "diagnostic", "joint_offsets", "joint_entries"}
    ranks = {'trial': 3, 'parameters': 3, 'inertia': 3, 'mode_tensor': 1, 'basis_out': 4, 'rhs': 3, 'diagonal': 6, 'inverse': 4, 'ranges': 1, 'partial': 3, 'integers': 2, 'scalars': 2, 'diagnostic': 2, 'displacement': 3, 'joint_offsets': 1, 'joint_entries': 1, 'joint_partial': 3, 'bulk_diagonal': 2}
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        annotation = parameter.annotation
        members = get_args(annotation)
        if type(None) in members:
            if not choices[0]:
                values.append(None)
                continue
            annotation, = (member for member in members if member is not type(None))
        if annotation is cute.Tensor:
            rank = ranks[name]
            values.append(cute.runtime.make_fake_tensor(
                cutlass.Int32 if name in int_names else cutlass.Float32,
                tuple(cute.sym_int32() for _ in range(rank)),
                (*[cute.sym_int64() for _ in range(rank - 1)], 1),
            ))
        elif annotation is cutlass.Int32:
            values.append(cutlass.Int32(0))
        elif annotation is cutlass.Int64:
            values.append(cutlass.Int64(0))
        elif annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            raise TypeError(f"Unsupported affine assembly argument: {function.__name__}.{name}")
    return tuple(values)
