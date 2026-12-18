"""One launch advances multiple physical frames without host iteration or reads."""

from __future__ import annotations


import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from cutlass.utils import SmemAllocator

from enjade.aot.backend import set_conditional
from enjade.aot.declarations import variants
from enjade.common.fields import Field




@cute.kernel
def _row_gate(status: cute.Tensor, other: cute.Tensor, width: cutlass.Int32, last: cutlass.Int32, handle: cutlass.Int64):
    rows = max(status[0], other[0])
    index = cutlass.Int32(0)
    for level in cutlass.range_constexpr(9):
        if rows > (width << level):
            index = level + 1
    set_conditional(cutlass.Uint64(handle), cutlass.Uint32(min(index, last)))


@variants(())
@cute.jit
def row_gate(status: cute.Pointer, other: cute.Pointer, width: cutlass.Int32, last: cutlass.Int32, handle: cutlass.Int64, stream: cuda.CUstream):
    state = cute.make_tensor(status, cute.make_layout((1,)))
    second = cute.make_tensor(other, cute.make_layout((1,)))
    _row_gate(state, second, width, last, handle).launch(grid=(1,1,1), block=(1,1,1), stream=stream)


@cute.kernel
def _begin(state: cute.Tensor, request: cute.Tensor, handle: cutlass.Int64, capacity: cutlass.Int32):
    if cute.arch.thread_idx()[0] == 0:
        state[0] = cutlass.Int32(request[0])
        # A refill window may leave this world idle. Set the loop condition to
        # false without touching its persistent clock, errors or simulation.
        if cutlass.Int32(state[0]) < 0 or (
            capacity > 0 and cutlass.Int32(state[0]) > capacity - cutlass.Int32(state[1])
        ):
            state[2] = cutlass.Int32(state[2]) | 64
            if cutlass.Int32(state[3]) == 0:
                state[3] = cutlass.Int32(state[1]) + 1
        active = cutlass.Uint32(cutlass.Int32(state[0]) > 0 and cutlass.Int32(state[2]) == 0)
        set_conditional(cutlass.Uint64(handle), active)


@cute.kernel
def _finish(state: cute.Tensor, handle: cutlass.Int64):
    if cute.arch.thread_idx()[0] == 0:
        state[0] = cutlass.Int32(state[0]) - 1
        if cutlass.Int32(state[2]) == 0:
            state[1] = cutlass.Int32(state[1]) + 1
        active = cutlass.Uint32(cutlass.Int32(state[0]) > 0 and cutlass.Int32(state[2]) == 0)
        set_conditional(cutlass.Uint64(handle), active)


@cute.kernel
def _fixed_sweeps(counter: cute.Tensor, count: cutlass.Int32, handle: cutlass.Int64, next_prepare: cutlass.Int64):
    remaining = count
    if count == 0:
        remaining = cutlass.Int32(counter[0]) - 1
    counter[0] = remaining
    active = cutlass.Uint32(remaining > 0)
    set_conditional(cutlass.Uint64(handle), active)
    if next_prepare != 0:
        set_conditional(cutlass.Uint64(next_prepare), active)


@variants(())
@cute.jit
def fixed_sweeps(counter: cute.Pointer, count: cutlass.Int32, handle: cutlass.Int64, next_prepare: cutlass.Int64,
                 stream: cuda.CUstream):
    state = cute.make_tensor(counter, cute.make_layout((1,)))
    _fixed_sweeps(state, count, handle, next_prepare).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@cute.kernel
def _latch(state: cute.Tensor, counts: cute.Tensor):
    for w in range(cute.arch.thread_idx()[0], cute.size(counts, mode=[0]), cute.arch.block_dim()[0]):
        if cutlass.Int32(counts[w, 2]) != 0:
            cute.arch.atomic_or(state.iterator + 2 * cutlass.Int64(cute.get(state.stride, mode=[0])), cutlass.Int32(counts[w, 2]))
            cute.arch.atomic_max(state.iterator + 3 * cutlass.Int64(cute.get(state.stride, mode=[0])), cutlass.Int32(state[1]) + 1)


@variants(())
@cute.jit
def begin(state: cute.Pointer, request: cute.Pointer, state_stride: cutlass.Int64,
          request_stride: cutlass.Int64, handle: cutlass.Int64, capacity: cutlass.Int32,
          stream: cuda.CUstream):
    S = cute.make_tensor(state, cute.make_layout((4,), stride=(state_stride,)))
    R = cute.make_tensor(request, cute.make_layout((1,), stride=(request_stride,)))
    _begin(S, R, handle, capacity).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@variants(())
@cute.jit
def finish(state: cute.Pointer, state_stride: cutlass.Int64, handle: cutlass.Int64,
           stream: cuda.CUstream):
    S = cute.make_tensor(state, cute.make_layout((4,), stride=(state_stride,)))
    _finish(S, handle).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@variants(())
@cute.jit
def latch(state: cute.Pointer, counts: cute.Pointer, worlds: cutlass.Int32,
          columns: cutlass.Int32, state_stride: cutlass.Int64, count_row: cutlass.Int64,
          count_col: cutlass.Int64, stream: cuda.CUstream):
    S = cute.make_tensor(state, cute.make_layout((4,), stride=(state_stride,)))
    C = cute.make_tensor(counts, cute.make_layout((worlds, columns), stride=(count_row, count_col)))
    if worlds > 0:
        _latch(S, C).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


@cute.jit
def record_row(source, target, frame, index):
    width = cute.size(source, mode=[2])
    if index < cute.size(source, mode=[1]) * width:
        target[frame, index // width, index % width] = source[0, index // width, index % width]


@cute.kernel
def _record(has_bodies: cutlass.Constexpr, has_joints: cutlass.Constexpr, positions: cute.Tensor, out_positions: cute.Tensor, pose: cute.Tensor, out_poses: cute.Tensor, joint_control: cute.Tensor, out_controls: cute.Tensor, joint_values: cute.Tensor, out_joint_states: cute.Tensor, joint_error: cute.Tensor, out_joint_errors: cute.Tensor, run_state: cute.Tensor, initial: cutlass.Int32):
    frames = cute.size(out_positions, mode=[0])
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + lane
        frame = cutlass.Int32(run_state[1]) + 1 - initial
        if frame < frames and cutlass.Int32(run_state[2]) == 0:
            record_row(positions, out_positions, frame, index)
            if has_bodies:
                record_row(pose, out_poses, frame, index)
            if has_joints:
                record_row(joint_control, out_controls, frame, index)
                record_row(joint_values, out_joint_states, frame, index)
                record_row(joint_error, out_joint_errors, frame, index)


@cute.kernel
def _summary(I: cute.Tensor, Ids: cute.Tensor, Weights: cute.Tensor, History: cute.Tensor, Rows: cute.Tensor, Control: cute.Tensor, PlaneValues: cute.Tensor, PlaneActive: cute.Tensor, PlaneTable: cute.Tensor, State: cute.Tensor, BodyLoads: cute.Tensor, BodyForces: cute.Tensor, BodyContacts: cute.Tensor, PlaneLoad: cute.Tensor, Reactions: cute.Tensor, initial: cutlass.Int32):
    cap = cute.size(History, mode=[1])
    bodies, frames = cute.size(BodyLoads, mode=[1]), cute.size(BodyLoads, mode=[0])
    plane_count = cute.size(PlaneValues, mode=[0])
    body = cute.arch.block_idx()[0]
    lane = cute.arch.thread_idx()[0]
    load = cutlass.Float32(0)
    contacts = cutlass.Int32(0)
    # Normal resultant, total resultant, cloth and plane vertical support.
    force = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
    for k in cutlass.range_constexpr(8):
        force[k] = 0.0
    if body < bodies and State[2] == 0:
        for block in range(cute.ceil_div(min(Control[0, 1], cap), 128)):
            for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
                row = block * 128 + lane
                if row < min(Control[0, 1], cap):
                    slot = cutlass.Int32(Rows[0, row])
                    if slot >= 0 and slot < cap:
                        soft = cutlass.Boolean(False)
                        cloth = cutlass.Boolean(False)
                        owned = cutlass.Boolean(False)
                        nonzero = cutlass.Int32(0)
                        weight = cutlass.Float32(0)
                        for h in cutlass.range_constexpr(4):
                            vertex = cutlass.Int32(Ids[0, h, slot])
                            if Weights[0, h, slot] != 0:
                                nonzero += 1
                            if vertex >= 0:
                                owner = cutlass.Int32(I[0, cutlass.Int32(I[0, Field.vertex_body]) + vertex])
                                soft = soft or owner < 0
                                cloth = cloth or (owner < 0 and Weights[0, h, slot] != 0)
                                owned = owned or owner == body
                                if owner == body:
                                    weight += Weights[0, h, slot]
                        if weight != 0:
                            for k in cutlass.range_constexpr(3):
                                force[3 + k] += weight * History[0, slot, k]
                        if soft and owned and nonzero > 1:
                            value = cutlass.Float32(0)
                            for k in cutlass.range_constexpr(3):
                                value += (
                                    cutlass.Float32(History[0, slot, k]) * cutlass.Float32(History[0, slot, 4 + k])
                                )
                            value = max(cutlass.Float32(0), value)
                            if cloth:
                                force[6] += weight * value * History[0, slot, 6]
                            load += value
                            contacts += cutlass.Int32(value > 1e-6)
                            for k in cutlass.range_constexpr(3):
                                force[k] += (
                                    weight * value * History[0, slot, 4 + k]
                                )
    if State[2] == 0:
        soft_count = I[0, Field.soft_vertex_count]
        start = 0 if body == bodies else soft_count
        end = soft_count if body == bodies else cute.size(PlaneValues, mode=[1])
        for p in range(plane_count):
            for v in cutlass.range(start + lane, end, 128):
                if PlaneActive[p, v, 0] != 0:
                    if body == bodies or I[0, I[0, Field.vertex_body] + v] == body:
                        value = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            f = PlaneValues[p, v, k, 0]
                            value += f * PlaneTable[0, p, k]
                            if body < bodies:
                                force[3 + k] += f
                        if body == bodies:
                            load += max(cutlass.Float32(0), value)
                        else:
                            force[7] += max(cutlass.Float32(0), value) * PlaneTable[0, p, 2]
    # Preserve the reduction tree (64, 32, ..., 1) with one CTA barrier.
    smem = SmemAllocator()
    sums = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((9, 96), order=(1, 0)))
    hits = smem.allocate_tensor(cutlass.Int32, cute.make_layout((96,)))
    if lane >= 32:
        for k in cutlass.range_constexpr(8):
            sums[k, lane - 32] = force[k]
        sums[8, lane - 32], hits[lane - 32] = load, contacts
    cute.arch.sync_threads()
    if lane < 32:
        for k in cutlass.range_constexpr(9):
            value = load
            if cutlass.const_expr(k < 8):
                value = force[k]
            value += sums[k, lane + 32]
            value += sums[k, lane] + sums[k, lane + 64]
            for level in cutlass.range_constexpr(5):
                value += cute.arch.shuffle_sync_down(value, 16 >> level)
            if cutlass.const_expr(k < 8):
                force[k] = value
            else:
                load = value
        contacts += hits[lane + 32] + hits[lane] + hits[lane + 64]
        for level in cutlass.range_constexpr(5):
            contacts += cute.arch.shuffle_sync_down(contacts, 16 >> level)
    frame = cutlass.Int32(State[1]) + 1 - initial
    if lane == 0 and State[2] == 0 and frame < frames:
        if body < bodies:
            BodyLoads[frame, body] = load
            BodyContacts[frame, body] = contacts
            for k in cutlass.range_constexpr(3):
                BodyForces[frame, body, k] = force[k]
            for k in cutlass.range_constexpr(5):
                Reactions[frame, body, k] = force[3 + k]
        else:
            PlaneLoad[frame, 0] = load


@variants((False, False), (True, False), (True, True))
@cute.jit
def record(
    has_bodies: cutlass.Constexpr,
    has_joints: cutlass.Constexpr,
    positions: cute.Tensor,
    out_positions: cute.Tensor,
    pose: cute.Tensor,
    out_poses: cute.Tensor,
    joint_control: cute.Tensor,
    out_controls: cute.Tensor,
    joint_values: cute.Tensor,
    out_joint_states: cute.Tensor,
    joint_error: cute.Tensor,
    out_joint_errors: cute.Tensor,
    run_state: cute.Tensor,
    initial: cutlass.Int32,
    stream: cuda.CUstream,
):
    total = cute.size(positions, mode=[1]) * cute.size(positions, mode=[2])
    if has_bodies:
        total = max(total, cute.size(pose, mode=[1]) * cute.size(pose, mode=[2]))
    if has_joints:
        total = max(total, cute.size(joint_error, mode=[1]) * cute.size(joint_error, mode=[2]))
    if total > 0:
        _record(has_bodies, has_joints, positions, out_positions, pose, out_poses, joint_control, out_controls, joint_values, out_joint_states, joint_error, out_joint_errors, run_state, initial).launch(
            grid=(cute.ceil_div(total, 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def summary(
    I: cute.Tensor,
    Ids: cute.Tensor,
    Weights: cute.Tensor,
    History: cute.Tensor,
    Rows: cute.Tensor,
    Control: cute.Tensor,
    PlaneValues: cute.Tensor,
    PlaneActive: cute.Tensor,
    PlaneTable: cute.Tensor,
    State: cute.Tensor,
    BodyLoads: cute.Tensor,
    BodyForces: cute.Tensor,
    BodyContacts: cute.Tensor,
    PlaneLoad: cute.Tensor,
    Reactions: cute.Tensor,
    initial: cutlass.Int32,
    stream: cuda.CUstream,
):
    _summary(I, Ids, Weights, History, Rows, Control, PlaneValues, PlaneActive, PlaneTable, State, BodyLoads, BodyForces, BodyContacts, PlaneLoad, Reactions, initial).launch(
        grid=(cute.size(BodyLoads, mode=[1]) + 1, 1, 1), block=(128, 1, 1), stream=stream)


def aot_exports():
    for function in (begin, finish, fixed_sweeps, row_gate, latch, record, summary):
        for choices in function.aot_choices:
            suffix = "_" + "_".join(str(choice).lower() for choice in choices) if choices else ""
            yield function, choices, "run_" + function.__name__ + suffix


def aot_arguments(function, choices):
    pointer = lambda dtype: cute.runtime.make_ptr(dtype, 0, cute.AddressSpace.gmem)
    i32, i64, stream = cutlass.Int32(0), cutlass.Int64(0), make_fake_stream()
    if function is begin:
        args = (pointer(cutlass.Int32), pointer(cutlass.Int32), i64, i64, i64, i32, stream)
    elif function is finish:
        args = (pointer(cutlass.Int32), i64, i64, stream)
    elif function is row_gate:
        args = (pointer(cutlass.Int32), pointer(cutlass.Int32), i32, i32, i64, stream)
    elif function is fixed_sweeps:
        args = (pointer(cutlass.Int32), i32, i64, i64, stream)
    elif function is latch:
        args = (pointer(cutlass.Int32), pointer(cutlass.Int32), i32, i32, i64, i64, i64, stream)
    else:
        layouts = ([(cutlass.Float32, 3)] * 10 + [(cutlass.Int32, 1)]
                   if function is record else [
                       (cutlass.Int32, 2), (cutlass.Int32, 3),
                       (cutlass.Float32, 3), (cutlass.Float32, 3),
                       (cutlass.Int32, 2), (cutlass.Int32, 2),
                       (cutlass.Float32, 4), (cutlass.Int32, 3),
                       (cutlass.Float32, 3), (cutlass.Int32, 1),
                       (cutlass.Float32, 2), (cutlass.Float32, 3),
                       (cutlass.Int32, 2), (cutlass.Float32, 2), (cutlass.Float32, 3)])
        tensors = tuple(cute.runtime.make_fake_tensor(
            dtype, tuple(cute.sym_int32() for _ in range(rank)),
            (*[cute.sym_int64() for _ in range(rank - 1)], 1),
        ) for dtype, rank in layouts)
        args = (*choices, *tensors, i32, stream)
    return args
