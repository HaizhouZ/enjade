"""One launch advances multiple physical frames without host iteration or reads."""

from __future__ import annotations


import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from cutlass.utils import SmemAllocator

from vertex_lab.aot.backend import set_conditional
from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field




@cute.kernel
def _begin(state: cute.Tensor, request: cute.Tensor, handle: cutlass.Int64, capacity: cutlass.Int32):
    if cute.arch.thread_idx()[0] == 0:
        state[0] = cutlass.Int32(request[0])
        if cutlass.Int32(state[0]) <= 0 or (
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
def _summary(I: cute.Tensor, Ids: cute.Tensor, Weights: cute.Tensor, History: cute.Tensor, Rows: cute.Tensor, Control: cute.Tensor, PlaneValues: cute.Tensor, PlaneActive: cute.Tensor, PlaneTable: cute.Tensor, State: cute.Tensor, BodyLoads: cute.Tensor, BodyForces: cute.Tensor, BodyContacts: cute.Tensor, PlaneLoad: cute.Tensor, initial: cutlass.Int32):
    cap = cute.size(History, mode=[1])
    bodies, frames = cute.size(BodyLoads, mode=[1]), cute.size(BodyLoads, mode=[0])
    plane_count = cute.size(PlaneValues, mode=[0])
    body = cute.arch.block_idx()[0]
    load = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((128,), order=(0,)))
    force = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    contacts = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((128,), order=(0,)))
    total = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((1,), order=(0,)))
    count = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    total_force = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    for _fill_index in range(cute.arch.thread_idx()[0], (128), cute.arch.block_dim()[0]):
        load[_fill_index] = cutlass.Float32(0)
    cute.arch.sync_threads()
    for _fill_index in range(cute.arch.thread_idx()[0], (3) * (128), cute.arch.block_dim()[0]):
        force[_fill_index // (128), _fill_index % (128)] = cutlass.Float32(0)
    cute.arch.sync_threads()
    for _fill_index in range(cute.arch.thread_idx()[0], (128), cute.arch.block_dim()[0]):
        contacts[_fill_index] = 0
    cute.arch.sync_threads()
    if body < bodies and State[2] == 0:
        for block in range(cute.ceil_div(min(Control[0, 1], cap), 128)):
            for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
                row = block * 128 + lane
                if row < min(Control[0, 1], cap):
                    slot = cutlass.Int32(Rows[0, row])
                    soft = cutlass.Boolean(False)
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
                            owned = owned or owner == body
                            if owner == body:
                                weight += Weights[0, h, slot]
                    if soft and owned and nonzero > 1:
                        value = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            value += (
                                cutlass.Float32(History[0, slot, k]) * cutlass.Float32(History[0, slot, 4 + k])
                            )
                        value = max(cutlass.Float32(0), value)
                        load[lane] += value
                        contacts[lane] += cutlass.Int32(value > 1e-6)
                        for k in cutlass.range_constexpr(3):
                            force[k, lane] += (
                                weight * value * History[0, slot, 4 + k]
                            )
    elif body == bodies and State[2] == 0:
        for p in range(plane_count):
            for block in range(
                cute.ceil_div(I[0, Field.soft_vertex_count], 128)
            ):
                for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
                    vertex = block * 128 + lane
                    if vertex < cutlass.Int32(I[0, Field.soft_vertex_count]):
                        if PlaneActive[p, vertex, 0] != 0:
                            value = cutlass.Float32(0)
                            for k in cutlass.range_constexpr(3):
                                value += (
                                    cutlass.Float32(PlaneValues[p, vertex, k, 0])
                                    * cutlass.Float32(PlaneTable[0, p, k])
                                )
                            load[lane] += max(cutlass.Float32(0), value)
    frame = cutlass.Int32(State[1]) + 1 - initial
    cute.arch.sync_threads()
    _reduce_stride = (128) // 2
    while _reduce_stride > 0:
        _reduce_lane = cute.arch.thread_idx()[0]
        if _reduce_lane < _reduce_stride:
            load[_reduce_lane] = load[_reduce_lane] + load[_reduce_lane + _reduce_stride]
        cute.arch.sync_threads()
        _reduce_stride //= 2
    if cute.arch.thread_idx()[0] == 0:
        total[0] = load[0]
    cute.arch.sync_threads()
    cute.arch.sync_threads()
    _reduce_stride = (128) // 2
    while _reduce_stride > 0:
        _reduce_lane = cute.arch.thread_idx()[0]
        if _reduce_lane < _reduce_stride:
            contacts[_reduce_lane] = contacts[_reduce_lane] + contacts[_reduce_lane + _reduce_stride]
        cute.arch.sync_threads()
        _reduce_stride //= 2
    if cute.arch.thread_idx()[0] == 0:
        count[0] = contacts[0]
    cute.arch.sync_threads()
    if State[2] == 0 and frame < frames:
        for once in range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
            if body < bodies:
                BodyLoads[frame, body] = total[0]
                BodyContacts[frame, body] = count[0]
            else:
                PlaneLoad[frame, 0] = total[0]
    cute.arch.sync_threads()
    _reduce_stride = (128) // 2
    while _reduce_stride > 0:
        _reduce_lane = cute.arch.thread_idx()[0]
        if _reduce_lane < _reduce_stride:
            for _reduce_row in cutlass.range_constexpr(3):
                force[_reduce_row, _reduce_lane] = force[_reduce_row, _reduce_lane] + force[_reduce_row, _reduce_lane + _reduce_stride]
        cute.arch.sync_threads()
        _reduce_stride //= 2
    if cute.arch.thread_idx()[0] == 0:
        for _reduce_row in cutlass.range_constexpr(3):
            total_force[_reduce_row] = force[_reduce_row, 0]
    cute.arch.sync_threads()
    for k in cutlass.range_constexpr(3):
        if State[2] == 0 and frame < frames:
            for once in range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
                if body < bodies:
                    BodyForces[frame, body, k] = total_force[k]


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
    initial: cutlass.Int32,
    stream: cuda.CUstream,
):
    _summary(I, Ids, Weights, History, Rows, Control, PlaneValues, PlaneActive, PlaneTable, State, BodyLoads, BodyForces, BodyContacts, PlaneLoad, initial).launch(
        grid=(cute.size(BodyLoads, mode=[1]) + 1, 1, 1), block=(128, 1, 1), stream=stream)


def aot_exports():
    for function in (begin, finish, fixed_sweeps, latch, record, summary):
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
                       (cutlass.Int32, 2), (cutlass.Float32, 2)])
        tensors = tuple(cute.runtime.make_fake_tensor(
            dtype, tuple(cute.sym_int32() for _ in range(rank)),
            (*[cute.sym_int64() for _ in range(rank - 1)], 1),
        ) for dtype, rank in layouts)
        args = (*choices, *tensors, i32, stream)
    return args
