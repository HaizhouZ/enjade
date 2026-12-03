"""Device-controlled spatial working set, pending integration and validation."""
import cutlass

from vertex_lab.common import runtime as gpu
from .component_runtime import GroupedLaunch
from .cute_library import hybrid_programs
from .subset_front_cute import SubsetFrontLaunch


class WorkingSetLaunch:
    """Predict, select and solve packed rows; expose a full-solve fallback gate.

    The caller supplies the original complete packed rows, a private propagated
    box and objective, and the private candidate. Every device-owned count is
    bounded by the allocated capacity before a subset solver can run. This
    experimental graph has not been launched or numerically validated.
    """

    def __init__(self, live, bases, matrix, rhs, caps, cost, candidate, *, tolerance,
                 inverse_words=2*768*768):
        n, capacity = caps.shape[0], rhs.shape[0]
        if n < 1 or n > 46340 or capacity < 1:
            raise ValueError("Working-set dimensions exceed the component workspace")
        if (live.shape != (1,) or bases.shape != (capacity, 2)
                or matrix.shape != (14, capacity) or cost.shape != (n,)
                or candidate.shape != (n,)):
            raise ValueError("Expected complete packed rows and one value per column")
        row_capacity, maximum = min(capacity, 100000), 2*n
        blocks = (row_capacity+127)//128
        self.buffers = []

        def alloc(shape, dtype="int32"):
            value = gpu.empty(shape, dtype=dtype)
            self.buffers.append(value)
            return value

        def bind(fn, *args):
            return gpu.BoundLaunch(fn, *(v.as_cute(len(v.shape)-1) if isinstance(v, gpu.Tensor) else v for v in args))

        inverse_scale, sigma, dual = [alloc((row_capacity,), "float32") for _ in range(3)]
        degree, grad, predicted, lookahead = [alloc((n,), "float32") for _ in range(4)]
        pattern = alloc((row_capacity,))
        scale, endpoint = [alloc((row_capacity,), "float64") for _ in range(2)]
        best, keys = alloc((n,), "uint64"), alloc((row_capacity,), "uint64")
        keep = alloc((row_capacity,), "uint8")
        ranks, rows = alloc((row_capacity,)), alloc((row_capacity,))
        totals, offsets = alloc((blocks,)), alloc((blocks,))
        count, missing, step, error = [alloc((1,)) for _ in range(4)]
        pairs, parent, sizes = alloc((row_capacity, 2)), alloc((n,)), alloc((n,))
        subset_bases = alloc((maximum, 2))
        subset_matrix, subset_rhs = alloc((14, maximum), "float64"), alloc((maximum,), "float64")
        subset_mask, seed = alloc((maximum,)), alloc((n+10,))
        stats = alloc((3,))
        stats.zero_()
        self.error, self.step, self.stats = error, step, stats
        self.candidate = candidate
        self.subset = GroupedLaunch(count, subset_bases, subset_matrix, subset_rhs, caps, cost,
                                    candidate, inverse_words=inverse_words, tolerance=tolerance)
        self.front_input_status = alloc((3,))
        self.front = SubsetFrontLaunch(count, subset_bases, subset_matrix, subset_rhs, caps, cost,
                                       candidate, self.front_input_status, tolerance=tolerance)
        self.temporary = self.subset.status
        kernels = hybrid_programs()
        s, b = kernels.screening, kernels.batch_admission
        i, d = cutlass.Int32, cutlass.Float64
        self.start = bind(s.predict_start, caps, predicted, lookahead, degree, grad)
        self.setup = bind(s.predict_setup, live, bases, matrix, rhs, caps, degree, pattern,
                          scale, endpoint, inverse_scale, sigma, dual)
        self.dual = bind(s.predict_dual, live, bases, matrix, rhs, inverse_scale, sigma,
                         dual, lookahead, grad)
        self.primal = bind(s.predict_primal, caps, cost, degree, grad, predicted, lookahead)
        self.price = bind(b.live_price, live, bases, matrix, rhs, candidate, self.subset.precise,
                          caps, pattern, scale, endpoint, dual, predicted, step, keep, keys,
                          best, missing, error, d(tolerance))
        self.nominate = bind(b.live_nominate, live, bases, pattern, keys, best, keep)
        self.compact = bind(b.compact_working_rows, live, keep, ranks, totals, offsets, rows, count)
        self.pairs = bind(b.live_pairs, rows, count, bases, pattern, pairs)
        self.restrict = bind(b.restrict_components, rows, count, keep, pairs, parent, sizes, i(64))
        self.pack = bind(b.live_pack, rows, count, bases, matrix, rhs, pattern, endpoint, scale,
                         caps, subset_bases, subset_matrix, subset_rhs, subset_mask, seed, i(maximum))
        def gate(op):
            return bind(b.live_gate, live, count, missing, step, error, self.temporary, stats,
                        i(row_capacity), i(maximum), i(op), cutlass.Uint64(0)).with_handle
        self.input_gate, self.next_gate, self.fallback_gate = (gate(op) for op in range(3))
        self._keep, self._best, self._missing, self._seed = keep, best, missing, seed
        self._caps = caps
        self.input_stream, self.loop_stream, self.subset_fallback_stream, self.subset_success_stream = [gpu.Stream() for _ in range(4)]

    def select(self):
        self._best.zero_()
        self._missing.zero_()
        self.price()
        self.nominate()
        self.compact()
        self.pairs()
        self.restrict()
        self._seed.zero_()
        self.pack()

    def enqueue(self):
        """Enqueue inside a captured graph; caller uses fallback_gate afterward."""
        self.temporary.zero_()
        self.front_input_status.zero_()
        with gpu.conditional(gpu.ConditionalMode.IF, self.input_stream, self.input_gate):
            self._keep.zero_()
            self.candidate.copy_(self._caps)
            self.start()
            self.setup()
            for _ in range(16):
                self.dual()
                self.primal()
            self.select()
            with gpu.conditional(gpu.ConditionalMode.WHILE, self.loop_stream, self.next_gate) as handle:
                self.front.enqueue()
                with gpu.conditional(gpu.ConditionalMode.IF, self.subset_fallback_stream, self.front.fallback_gate):
                    self.subset.enqueue()
                with gpu.conditional(gpu.ConditionalMode.IF, self.subset_success_stream, self.front.success_gate):
                    self.subset.precise.copy_(self.front.precise)
                    self.temporary.zero_()
                self.select()
                self.next_gate(handle)
