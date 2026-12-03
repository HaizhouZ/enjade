"""Capture bounded row admission for a packed, nonnegative-objective spatial DAT LP."""

import ctypes as C
from enum import IntEnum

from vertex_lab.common import runtime as gpu


class Admission(IntEnum):
    WORKING_SET = 0
    FULL_BATCH = 1
    CERTIFIED = 2
    MEASURE_GROUPS = 3
    NATIVE_DIRECT = 4
    SCREEN_ROWS = 5


def capture_bounded_admission(device, factors, source_packed, solver_packed, row_capacity,
                              prepare_basis, working_set, native_solve=None):
    """Build a reusable graph. The producer updates source_packed before each replay.

    device.q is the ordinary full LP with its original row IDs and basis workspace.
    Both the full and working-set solvers must read the private solver_packed buffer.
    prepare_basis initializes the full solver's normal per-call basis bookkeeping.
    """
    lib = device.lib
    q = device.q
    n = q.points
    if (source_packed.data_ptr() == solver_packed.data_ptr()
            or q.caps != solver_packed.data_ptr()
            or source_packed.numel() != 2 * n + 9
            or solver_packed.numel() != source_packed.numel()):
        raise ValueError("Expected separate input and solver buffers for the packed bounds and objective")
    pointer, integer, handle = C.c_void_p, C.c_int, C.c_uint64
    lib.dat_dispatch_entry.argtypes = [type(q), pointer, pointer, pointer, pointer, integer, C.c_double, pointer, integer, handle, pointer]
    lib.dat_screen_and_certify_batch.argtypes = [type(q), pointer, pointer, pointer, pointer, integer, pointer, *([pointer] * 4), C.c_double, pointer]
    lib.dat_batch_gate.argtypes = [pointer, integer, handle, pointer]
    lib.dat_prepare_batch.argtypes = [type(q), *([pointer] * 7), integer, pointer, pointer]
    lib.dat_solve_prepared.argtypes = [type(q), *([pointer] * len(device.args)), C.c_double, pointer]
    state = gpu.zeros(5, dtype="int32")
    parent = gpu.empty(n, dtype="int32")
    counts = gpu.empty(n, dtype="int32")
    leaders = gpu.empty(2 * n if 0 < n <= 1024 else 1, dtype="int32")
    corner = gpu.empty(n if 0 < n <= 1024 else 1, dtype="float32")
    streams = [gpu.Stream() for _ in range(4)]
    graph = gpu.Graph()
    # The cached wide basis supports 256 variables. Prepared components may own a larger inverse.
    width_limit = 256

    def stream():
        return gpu.current_stream().cuda_stream

    def check(code):
        if code:
            raise RuntimeError(f"CUDA bounded admission failed ({code})")

    def enter(branch):
        check(lib.dat_dispatch_entry(q, factors.data_ptr(), device.args[-4], device.args[-2],
                                  source_packed.data_ptr(), row_capacity,
                                  device.tolerance, state.data_ptr(), int(native_solve is not None), branch, stream()))

    def branch(expected):
        return lambda h: check(lib.dat_batch_gate(state.data_ptr(), expected, h, stream()))

    def admit():
        solver_packed.copy_(source_packed)
        with gpu.conditional(gpu.ConditionalMode.IF, streams[0], branch(Admission.SCREEN_ROWS)):
            check(lib.dat_screen_and_certify_batch(q, source_packed.data_ptr(), solver_packed.data_ptr(),
                                       parent.data_ptr(), counts.data_ptr(), width_limit,
                                       state.data_ptr(), leaders.data_ptr(), corner.data_ptr(), factors.data_ptr(),
                                       device.args[-4], device.tolerance, stream()))
        with gpu.conditional(gpu.ConditionalMode.IF, streams[1], branch(Admission.MEASURE_GROUPS)):
            prepare_basis()
            check(lib.dat_prepare_batch(q, *device.args[:7], width_limit, state.data_ptr(), stream()))
        with gpu.conditional(gpu.ConditionalMode.IF, streams[2], branch(Admission.FULL_BATCH)):
            check(lib.dat_solve_prepared(q, *device.args, device.tolerance, stream()))
        with gpu.conditional(gpu.ConditionalMode.IF, streams[3], branch(Admission.WORKING_SET)):
            working_set()

    route_stream = gpu.Stream()

    def enqueue():
        with gpu.conditional(gpu.ConditionalMode.IF, route_stream, enter):
            admit()
        if native_solve is not None:
            with gpu.conditional(gpu.ConditionalMode.IF, route_stream, branch(Admission.NATIVE_DIRECT)):
                native_solve()

    with graph.capture():
        enqueue()
    graph.enqueue_admission = enqueue

    # Graph nodes hold raw device pointers and the caller's captured solver closures.
    graph.admission_state = state
    graph.admission_resources = (parent, counts, leaders, corner, streams, factors, source_packed, solver_packed,
                                 device, prepare_basis, working_set)
    return graph
