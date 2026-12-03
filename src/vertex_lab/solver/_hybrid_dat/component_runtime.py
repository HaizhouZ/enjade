"""Bindings for one prepared spatial DAT component; not a Simulation scheduler.

All tensors are owned by the caller except the per-component workspace. The
producer must supply the complete compacted component and original rows in
source order. Results land in a private candidate buffer and require the
full original-row certificate before they may be published to the simulation.
"""
from dataclasses import dataclass

import cutlass
from .cute_library import hybrid_programs
from vertex_lab.common import runtime as gpu


@dataclass(frozen=True, slots=True)
class ComponentRows:
    count: gpu.Tensor
    columns: gpu.Tensor
    values: gpu.Tensor
    rhs: gpu.Tensor
    scale: gpu.Tensor
    raw: gpu.Tensor
    order: gpu.Tensor
    source_count: gpu.Tensor
    source_columns: gpu.Tensor
    source_values: gpu.Tensor
    source_bound: gpu.Tensor
    source_cap: gpu.Tensor
    local_of_column: gpu.Tensor
    column_ids: gpu.Tensor
    variables: gpu.Tensor
    cap: gpu.Tensor
    cost: gpu.Tensor
    total_rows: int
    total_columns: int


class ComponentLaunch:
    """Bind one component to a fixed workspace and private FP32 candidate."""
    def __init__(self, rows: ComponentRows, candidate: gpu.Tensor, *, box_tolerance: float,
                 publish_tolerance: float):
        d = rows.cap.shape[0]
        m = rows.raw.shape[0]
        if d == 0 or rows.total_columns <= 0 or rows.total_rows < m:
            raise ValueError("A prepared component requires columns and valid original counts")
        if (rows.cost.shape != (d,) or rows.column_ids.shape != (d,) or rows.variables.shape != (d,)
                or rows.count.shape != (m,) or rows.rhs.shape != (m,) or rows.scale.shape != (m,)
                or rows.order.shape != (m,) or rows.columns.shape != rows.values.shape
                or len(rows.columns.shape) != 2 or rows.columns.shape[1] != m
                or rows.source_count.shape != (rows.total_rows,)
                or rows.source_bound.shape != (rows.total_rows,)
                or rows.source_columns.shape != rows.source_values.shape
                or len(rows.source_columns.shape) != 2 or rows.source_columns.shape[1] != rows.total_rows
                or rows.source_cap.shape != rows.local_of_column.shape):
            raise ValueError("Inconsistent prepared component or original-row dimensions")
        if len(candidate.shape) != 1 or candidate.shape != rows.source_cap.shape:
            raise ValueError("Candidate must cover every original variable")
        resident = d if d <= 64 else 0
        self.loss, self.basic, self.direction, self.pivot = [gpu.empty((d,), dtype="float64") for _ in range(4)]
        self.degree, self.owner, self.marked, self.slot, self.original, self.basis = [
            gpu.empty((d,), dtype="int32") for _ in range(6)]
        self.spill = gpu.empty((max(0, d - resident), d), dtype="float64")
        self.offsets = gpu.empty((d,), dtype="int32")
        self.arena = gpu.empty((1,), dtype="float64")
        self.arena_used = gpu.empty((1,), dtype="int32")
        self.status = gpu.empty((2,), dtype="int32")
        self.rows, self.candidate = rows, candidate
        kernel = hybrid_programs().component
        tensors = (rows.count, rows.columns, rows.values, rows.rhs, rows.scale, rows.raw,
                   rows.source_count, rows.source_columns, rows.source_values, rows.source_bound,
                   rows.source_cap, rows.local_of_column, self.degree, self.owner, self.marked,
                   rows.column_ids, rows.order, rows.cap, rows.cost, self.loss, self.basic,
                   self.direction, self.pivot, self.slot, self.original, self.basis, self.spill,
                   self.offsets, self.arena, self.arena_used, self.status)
        args = tuple(t.as_cute(len(t.shape) - 1) for t in tensors)
        self.solve = gpu.BoundLaunch(kernel.component_parallel, *args, cutlass.Int32(rows.total_rows),
                                     cutlass.Int32(rows.total_columns), cutlass.Int32(1), cutlass.Float64(box_tolerance),
                                     cutlass.Float64(publish_tolerance))
        self.publish_candidate = gpu.BoundLaunch(kernel.publish_component, rows.cap.as_cute(0),
            self.loss.as_cute(0), rows.variables.as_cute(0), candidate.as_cute(0), self.status.as_cute(0))

    def enqueue(self):
        self.solve()
        self.publish_candidate()


class GroupedLaunch:
    """Prepare and solve packed rows on-device into a private candidate.

    This is an incomplete, non-production path. Disjoint inverse allocation
    and shared sparse column allocation are supported. The caller must inspect status
    before consuming the candidate; other admission and fallback routes are
    not yet scheduled by this class.
    """
    def __init__(self, live, bases, matrix, bound, caps, objective, candidate, *,
                 inverse_words, tolerance, box_tolerance=1.e-10, publish_tolerance=1.e-9):
        n, capacity = caps.shape[0], bound.shape[0]
        # At most sum(width**2) words can be requested, bounded by n**2.
        # This keeps the Int32 device allocator from wrapping even after a
        # failed allocation in several concurrently running groups.
        if n < 1 or n > 46340 or capacity < 1 or not 0 <= inverse_words <= 2147483647:
            raise ValueError("Component capacities exceed the Int32 inverse allocator")
        if (live.shape != (1,) or bases.shape != (capacity, 2) or matrix.shape != (14, capacity)
                or objective.shape != (n,) or candidate.shape != (n,)):
            raise ValueError("Expected packed owner rows and one candidate entry per variable")
        col_blocks, row_blocks = (n + 127) // 128, (capacity + 127) // 128
        if capacity > 2147483647:
            raise ValueError("Component row capacity exceeds the CUDA indexing or grid limit")
        self.live, self.caps, self.candidate = live, caps, candidate
        self.buffers = []
        def alloc(shape, dtype="int32"):
            result = gpu.empty(shape, dtype=dtype)
            self.buffers.append(result)
            return result
        movable, mapping, ids, live_columns = alloc((n,)), alloc((n,)), alloc((n,)), alloc((1,))
        compact_cap, compact_cost = alloc((n,), "float64"), alloc((n,), "float64")
        flags, raw_ids, retained = alloc((capacity,)), alloc((capacity,)), alloc((1,))
        col_totals, col_offsets = alloc((col_blocks,)), alloc((col_blocks,))
        row_totals, row_offsets = alloc((row_blocks,)), alloc((row_blocks,))
        # Match the native 16-CTA, four-warps-per-CTA stable row partition.
        segments = alloc((n, 64))
        row_count, row_columns = alloc((capacity,)), alloc((14, capacity))
        row_values, rhs, scale, raw = alloc((14, capacity), "float64"), alloc((capacity,), "float64"), alloc((capacity,), "float64"), alloc((capacity,))
        parent, groups, local = alloc((n,)), alloc((n,)), alloc((n,))
        widths, counts, col_begin, row_begin = [alloc((n,)) for _ in range(4)]
        inverse_begin, header = alloc((n,), "int64"), alloc((4,))
        column_order, row_order, local_columns = alloc((n,)), alloc((capacity,)), alloc((14, capacity))
        variables, group_cap, group_cost, original_local = alloc((n,)), alloc((n,), "float64"), alloc((n,), "float64"), alloc((n,))
        source_count, source_columns, source_cap = alloc((capacity,)), alloc((14, capacity)), alloc((n,), "float64")
        degree, owner, marked, slot, original, basis = [alloc((n,)) for _ in range(6)]
        loss, basic, direction, pivot = [alloc((n,), "float64") for _ in range(4)]
        inverse = alloc((inverse_words,), "float64")
        global_inverse = alloc((2*768*768,), "float64")
        global_scores, global_ids, global_rows = alloc((16,), "float64"), alloc((16,)), alloc((16,))
        global_tail = alloc((capacity,), "float64")
        inverse_offsets, inverse_used = alloc((n,)), alloc((1,))
        self.inverse_used = inverse_used
        group_status, closure_state, corner_state, status = alloc((2*n,)), alloc((4,)), alloc((4,)), alloc((2,))
        self.status, self.header, self.live_columns, self.corner_state = status, header, live_columns, corner_state
        self.widths, self.counts, self.retained = widths, counts, retained
        self.mapping, self.raw_loss = mapping, alloc((n,), "float64")
        self.precise = alloc((n+9,), "float64")
        self.source_count, self.source_columns, self.source_cap = source_count, source_columns, source_cap
        kernels = hybrid_programs()
        b, c = kernels.batch_admission, kernels.component
        def bind(kernel, *args):
            return gpu.BoundLaunch(kernel, *(x.as_cute(len(x.shape)-1) if isinstance(x, gpu.Tensor) else x for x in args))
        self.decision = alloc((3,))
        self.classify = bind(b.classify_prepared, widths, counts, header, live_columns, retained,
                             corner_state, status, self.decision, cutlass.Int32(256),
                             cutlass.Int32(64), cutlass.Int32(5*16*128))
        self.prepare_calls = (
            bind(c.initialize_precise, caps, self.precise),
            bind(b.check_upper_corner, live, bases, matrix, bound, caps, corner_state),
            bind(b.close_movable_columns, live, bases, matrix, bound, caps, movable, closure_state),
            bind(b.compact_columns, movable, caps, objective, mapping, ids, compact_cap, compact_cost, live_columns, col_totals, col_offsets),
            bind(b.select_and_compact_rows, live, bases, matrix, bound, caps, mapping, flags, raw_ids, retained, row_totals, row_offsets),
            bind(b.decode_component_rows, retained, raw_ids, bases, matrix, bound, caps, mapping,
                 row_count, row_columns, row_values, rhs, scale, raw),
            bind(b.join_component_rows, parent, live_columns, row_count, row_columns, retained),
            bind(b.plan_component_groups, parent, live_columns, row_count, row_columns, retained,
                 groups, local, widths, counts, col_begin, row_begin, inverse_begin, header,
                 column_order, row_order, local_columns, segments, cutlass.Int64(inverse_words), cutlass.Int32(768)),
            bind(b.gather_component_columns, live_columns, column_order, ids, compact_cap, compact_cost,
                 mapping, local, variables, group_cap, group_cost, original_local),
            bind(c.expand_source, live, bases, matrix, caps, source_count, source_columns, source_cap),
        )
        self._grouped_args = (row_count, local_columns, row_values, rhs, scale, raw,
                              source_count, source_columns, matrix, bound, source_cap, original_local,
                              column_order, row_order, group_cap, group_cost, widths, counts, col_begin, row_begin,
                              inverse_begin, header, corner_state, live, live_columns, degree, owner, marked, loss, basic,
                              direction, pivot, slot, original, basis, inverse, inverse_offsets, inverse_used, group_status, status)
        self._grouped_tolerances = cutlass.Float64(box_tolerance), cutlass.Float64(publish_tolerance)
        self._cooperative_component = None
        self.solve_calls = (
            bind(c.grouped_components, *self._grouped_args, *self._grouped_tolerances),
            bind(kernels.global_simplex.global_simplex, row_count, row_columns, row_values, rhs, scale, raw,
                 source_count, source_columns, matrix, bound, source_cap, mapping, ids, compact_cap, compact_cost,
                 live, live_columns, retained, header, corner_state, candidate, self.precise, self.raw_loss, global_inverse,
                 global_scores, global_ids, global_rows, global_tail, status, cutlass.Float64(box_tolerance),
                 cutlass.Float64(publish_tolerance)),
            bind(c.publish_grouped, live_columns, corner_state, header, group_cap, loss, variables, column_order,
                 candidate, self.precise, self.raw_loss, status),
            bind(c.certify_live, live, source_count, source_columns, matrix, bound, candidate,
                 source_cap, status, cutlass.Float64(tolerance)),
        )

    def prepare(self):
        """Build one private set of device tables for subsequent routing."""
        self.status.zero_()
        self.corner_state.zero_()
        self.inverse_used.zero_()
        self.raw_loss.zero_()
        self.candidate.copy_(self.caps)
        for call in self.prepare_calls:
            call()

    def bind_cooperative_component(self):
        """Bind the unvalidated cooperative component without scheduling it."""
        if self._cooperative_component is None:
            loss = gpu.empty((16, 64), dtype="float64")
            scores = gpu.empty((16, 128), dtype="float64")
            owners = gpu.empty((16, 128), dtype="int32")
            requests = gpu.empty((16,), dtype="int32")
            completed = gpu.empty((16,), dtype="int32")
            work = (loss, scores, owners, requests, completed)
            args = (*self._grouped_args, *work)
            views = tuple(t.as_cute(len(t.shape) - 1) for t in args)
            binding = gpu.BoundLaunch(hybrid_programs().component.grouped_components_cooperative,
                                      *views, *self._grouped_tolerances)
            self.buffers.extend(work)
            self._cooperative_component = binding
        return self._cooperative_component

    def solve_prepared(self):
        """Solve exactly the tables from the latest preparation and certify."""
        for call in self.solve_calls:
            call()

    def enqueue(self):
        self.prepare()
        self.solve_prepared()
