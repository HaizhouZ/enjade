"""Bind the final Franka LP to the bounded full-batch and PDHG working-set graph."""
import ctypes as C

import numpy as np

from franka_shared_simplex import DeviceSimplex, Input, P, SpatialInput, gpu
from .bounded_admission import capture_bounded_admission


class BoundedInput(SpatialInput):
    _fields_ = [(field, P) for field in ("precise", "cache", "pass_id", "ticks")]


class Selection(C.Structure):
    _fields_ = [(field, P) for field in
                "bases matrix rhs x best keys keep rows count missing out_bases out_matrix out_rhs".split()]
    _fields_ += [("m", C.c_int), ("n", C.c_int), ("pair_keys", P), ("component_limit", C.c_int)]


class Predictor(C.Structure):
    _fields_ = [(field, P) for field in
                "inverse_scale sigma dual degree grad x lookahead cost pattern scale endpoint subset_mask seed".split()]


class WorkingRows(C.Structure):
    _fields_ = [("selection", Selection)]
    _fields_ += [(field, P) for field in ("live", "step", "error", "temp_status", "stats")]
    _fields_ += [("maximum", C.c_int), ("tolerance", C.c_double), ("precise", P), ("predictor", Predictor)]


def bind_franka_admission(library, source_input, source_packed, coefficients, rows, unit, status, tolerance, native_library=None):
    n = source_input.points
    cap = min(100000, rows)
    small = 2 * n
    buffers = []

    def alloc(size, dtype="int32"):
        tensor = gpu.empty(size, dtype=dtype)
        buffers.append(tensor)
        return tensor

    packed = source_packed.clone()
    q = Input.from_buffer_copy(source_input)
    q.caps = packed.data_ptr()
    full = DeviceSimplex(library, q, rows, alloc(9, "float32"), unit, status, tolerance, coefficients)
    lib = full.lib
    def ptr(size, dtype="int32"):
        return alloc(size, dtype).data_ptr()

    selected, missing = alloc(1), alloc(1)
    owners, values, rhs = alloc(2 * small), alloc(14 * small, "float64"), alloc(small, "float64")
    keep, ids = alloc(cap, "uint8"), alloc(cap)
    step, error, temporary, stats = alloc(1), alloc(1), alloc(3), alloc(3)
    stats.zero_()
    precise = alloc(n + 9, "float64")
    selection = Selection(q.raw, q.soft, q.bound, unit.data_ptr(), ptr(2*n), ptr(2*cap),
                          keep.data_ptr(), ids.data_ptr(), selected.data_ptr(), missing.data_ptr(),
                          owners.data_ptr(), values.data_ptr(), rhs.data_ptr(), cap, n, ptr(2*cap), 64)
    pred = Predictor(*[ptr(k, "float32") for k in (cap, cap, cap, n, n, n, n)],
                     packed.data_ptr()+4*(n+9), ptr(cap), ptr(cap, "float64"), ptr(cap, "float64"),
                     ptr(small), ptr(n+10))
    work = WorkingRows(selection, q.rows, step.data_ptr(), error.data_ptr(), temporary.data_ptr()+8,
                       stats.data_ptr(), small, tolerance, precise.data_ptr(), pred)
    reduced = Input.from_buffer_copy(q)
    reduced.raw, reduced.soft, reduced.bound = owners.data_ptr(), values.data_ptr(), rhs.data_ptr()
    reduced.rows, reduced.ids, reduced.coeff = selected.data_ptr(), pred.subset_mask, pred.seed
    subset = DeviceSimplex(library, reduced, small, alloc(9, "float32"), unit, temporary, tolerance, values)

    nv = n + 9
    epoch, wide = alloc(nv), alloc(15*nv)
    positions = alloc(rows)
    positions.fill_(-1)
    identity = gpu.tensor(np.arange(rows, dtype="int32"))
    buffers.append(identity)
    slots = [epoch.data_ptr(), *[ptr(nv) for _ in range(4)], ptr(nv, "float64"), ptr(nv, "float64"),
             ptr(64*nv, "float64"), step.data_ptr(), ids.data_ptr(), ptr(6), wide.data_ptr(),
             ptr(256*nv, "float64"), positions.data_ptr()]
    for device, indices in ((subset, ids), (full, identity)):
        slots[9] = indices.data_ptr()
        table = gpu.tensor(np.asarray(slots, dtype="uint64"))
        buffers.append(table)
        extended = BoundedInput()
        C.memmove(C.byref(extended), C.byref(device.q), C.sizeof(device.q))
        extended.cache, extended.precise, extended.pass_id = table.data_ptr(), precise.data_ptr(), step.data_ptr()
        device.q = extended
        for fn in (device.lib.live, device.lib.spatial_subset_front, device.lib.spatial_subset_finish):
            fn.argtypes = [BoundedInput, *fn.argtypes[1:]]

    def stream():
        return gpu.current_stream().cuda_stream

    def check(code):
        if code:
            raise RuntimeError(f"Franka working-set CUDA error {code}")

    lib.live_gate.argtypes = [WorkingRows, C.c_uint64, C.c_int, P]
    lib.live_select.argtypes = [WorkingRows, P, C.POINTER(C.c_size_t), P]
    lib.predict_face.argtypes = [Selection, P, Predictor, C.c_int, P]
    size = C.c_size_t()
    check(lib.live_select(work, None, C.byref(size), stream()))
    scratch = alloc(max(1, (size.value+3)//4))
    streams = [gpu.Stream() for _ in range(3)]

    def prepare():
        step.fill_(1)
        epoch.zero_()
        wide.zero_()

    def gate(handle, op):
        check(lib.live_gate(work, handle, op, stream()))

    def select():
        check(lib.live_select(work, scratch.data_ptr(), C.byref(size), stream()))

    def restricted():
        with gpu.conditional(gpu.ConditionalMode.IF, streams[0], lambda h: gate(h, 0)):
            epoch.zero_()
            wide.zero_()
            keep.zero_()
            unit.copy_(packed[:n])
            temporary.zero_()
            check(lib.predict_face(selection, q.rows, pred, 16, stream()))
            select()
            with gpu.conditional(gpu.ConditionalMode.WHILE, streams[1], lambda h: gate(h, 1)) as handle:
                subset.solve()
                select()
                gate(handle, 1)
        with gpu.conditional(gpu.ConditionalMode.IF, streams[2], lambda h: gate(h, 2)):
            prepare()
            full.solve()

    native = None
    if native_library is not None:
        native = DeviceSimplex(native_library, source_input, rows, alloc(9, "float32"), unit, status,
                               tolerance, coefficients, workspace=full.buffers)
        # Both final routes publish to the counters returned by dat_report().
        native.stats = full.stats
        native.args[-1] = native.stats.data_ptr()
    graph = capture_bounded_admission(full, unit, source_packed, packed, rows, prepare, restricted,
                                      native.solve if native is not None else None)
    graph.working_buffers = (buffers, subset, packed)
    def solve():
        if gpu.is_current_stream_capturing():
            graph.enqueue_admission()
        else:
            graph.replay()
    return full, graph, solve
