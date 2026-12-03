"""Unvalidated device graph for the two-pass spatial subset front end."""
import cutlass

from vertex_lab.common import runtime as gpu
from .cute_library import hybrid_programs


class SubsetFrontLaunch:
    """Attempt a private subset solution; caller gates the full LP on failure.

    Input rows remain in source order. This component neither publishes motion
    nor replaces the caller's final full-row/box certificate. It must only be
    invoked from a CUDA graph capture and has not been device validated.
    """

    def __init__(self, live, bases, matrix, rhs, caps, cost, candidate, input_status, *, tolerance):
        n, capacity = caps.shape[0], rhs.shape[0]
        if n < 1 or n > 46340 or capacity < 1:
            raise ValueError("Subset dimensions exceed the component workspace")
        if (live.shape != (1,) or bases.shape != (capacity, 2) or matrix.shape != (14, capacity)
                or cost.shape != (n,) or candidate.shape != (n,)):
            raise ValueError("Expected complete packed rows and one value per column")
        row_capacity = min(capacity, 4096)
        row_blocks, col_blocks = (row_capacity+127)//128, (n+127)//128
        self.buffers = []

        def alloc(shape, dtype="int32"):
            value = gpu.empty(shape, dtype=dtype)
            self.buffers.append(value)
            return value

        def bind(fn, *args):
            return gpu.BoundLaunch(fn, *(v.as_cute(len(v.shape)-1) if isinstance(v, gpu.Tensor) else v for v in args))

        keep, movable, mapping, ids = alloc((row_capacity,)), alloc((n,)), alloc((n,)), alloc((n,))
        ranks, rows, order = alloc((row_capacity,)), alloc((row_capacity,)), alloc((row_capacity,))
        row_totals, row_offsets = alloc((row_blocks,)), alloc((row_blocks,))
        col_totals, col_offsets = alloc((col_blocks,)), alloc((col_blocks,))
        count, live_columns = alloc((1,)), alloc((1,))
        compact_cap, compact_cost = alloc((n,), "float64"), alloc((n,), "float64")
        row_count, row_columns = alloc((row_capacity,)), alloc((14, row_capacity))
        row_values = alloc((14, row_capacity), "float64")
        row_rhs, row_scale, raw = alloc((row_capacity,), "float64"), alloc((row_capacity,), "float64"), alloc((row_capacity,))
        source_count, source_columns = alloc((row_capacity,)), alloc((14, row_capacity))
        source_cap = alloc((n,), "float64")
        loss, basic, direction, pivot = [alloc((n,), "float64") for _ in range(4)]
        slot, original, basis = [alloc((n,)) for _ in range(3)]
        spill, precise = alloc((128*128,), "float64"), alloc((n+9,), "float64")
        status, failed, result = alloc((2,)), alloc((1,)), alloc((2,))
        self.status, self.failed, self.result, self.precise = status, failed, result, precise
        self.mapping, self.raw_loss = mapping, loss
        self.candidate, self.caps = candidate, caps
        kernels = hybrid_programs()
        b, c, s = kernels.batch_admission, kernels.component, kernels.subset_simplex
        i, d = cutlass.Int32, cutlass.Float64
        self.initial = bind(b.subset_initial_rows, live, bases, matrix, rhs, keep)
        self.mark = bind(b.subset_mark_movable, live, bases, matrix, keep, movable)
        self.columns = bind(b.compact_columns, movable, caps, cost, mapping, ids, compact_cap,
                            compact_cost, live_columns, col_totals, col_offsets)
        self.rows = bind(b.compact_subset_rows, keep, ranks, row_totals, row_offsets, rows, order, count)
        self.decode = bind(b.decode_component_rows, count, rows, bases, matrix, rhs, caps, mapping,
                           row_count, row_columns, row_values, row_rhs, row_scale, raw)
        self.expand = bind(c.expand_source, live, bases, matrix, caps, source_count, source_columns, source_cap)
        self.init_precise = bind(c.initialize_precise, caps, precise)
        self.simplex = bind(s.subset_simplex, row_count, row_columns, row_values, row_rhs, row_scale,
                            raw, order, source_count, source_columns, matrix, rhs, source_cap, mapping,
                            ids, compact_cap, compact_cost, live, live_columns, count, loss, basic,
                            direction, pivot, slot, original, basis, spill, status, d(1.e-10), d(1.e-9))
        self.publish = bind(b.subset_publish, live_columns, ids, compact_cap, loss, candidate, precise, status)
        self.check = bind(b.subset_check_missing, live, bases, matrix, rhs, candidate, mapping,
                          loss, keep, failed, d(tolerance))
        def gate(op):
            return bind(b.subset_route, live, input_status, status, failed, result,
                        i(row_capacity), i(op), cutlass.Uint64(0)).with_handle
        self.input_gate, self.verify_gate, self.retry_gate, self.fallback_gate, self.success_gate = (gate(op) for op in range(5))
        self.input_stream, self.verify_stream, self.retry_stream, self.retry_verify_stream = [gpu.Stream() for _ in range(4)]

    def attempt(self, verify_stream):
        self.failed.fill_(1)
        self.mark()
        self.columns()
        self.rows()
        self.decode()
        self.expand()
        self.candidate.copy_(self.caps)
        self.init_precise()
        self.raw_loss.zero_()
        self.simplex()
        with gpu.conditional(gpu.ConditionalMode.IF, verify_stream, self.verify_gate):
            self.publish()
            self.check()

    def enqueue(self):
        self.status.zero_()
        self.failed.fill_(1)
        with gpu.conditional(gpu.ConditionalMode.IF, self.input_stream, self.input_gate):
            self.initial()
            self.attempt(self.verify_stream)
            with gpu.conditional(gpu.ConditionalMode.IF, self.retry_stream, self.retry_gate):
                self.attempt(self.retry_verify_stream)
