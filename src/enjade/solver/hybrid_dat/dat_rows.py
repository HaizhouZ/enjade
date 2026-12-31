"""Bind packed simplex admission graphs to typed native DAT kernels."""

from __future__ import annotations

from collections.abc import Callable

import cutlass

from enjade.backend import runtime as gpu
from enjade.core.budget import MeshBudget
from enjade.solver.hybrid_dat.bounded_admission import Admission, AdmissionGraph

type PackedRows = (
    tuple[
        gpu.Tensor,
        gpu.Tensor,
        gpu.Tensor,
        gpu.Tensor,
        gpu.Tensor,
        cutlass.Int32,
        gpu.Tensor,
    ]
    | tuple[
        gpu.Tensor,
        gpu.Tensor,
        gpu.Tensor,
        gpu.Tensor,
        gpu.Tensor,
        cutlass.Int32,
        gpu.Tensor,
        gpu.Tensor,
    ]
)
type Solve = Callable[[], None]


from enjade.backend.aot.dispatch import solver_kernels
from enjade.solver.hybrid_dat.dat_joint import RowLaunch
from enjade.solver.hybrid_dat.selection.spec import COMPONENT_WIDTHS
from enjade.solver.hybrid_dat.simplex.spec import (
    TERMS,
    CompactColumns,
    Groups,
    N,
    SimplexSpec,
    Width,
)


def component_width(n: int) -> int:
    for capacity in COMPONENT_WIDTHS:
        if n <= capacity:
            return capacity
    return 0


def simplex_bank(points: int, capacity: int) -> gpu.Tensor:
    """The direct solver touches only a prefix of the worst-case LP workspace."""

    bound = max(capacity, 2 * points) if capacity >= 4096 else capacity
    return gpu.empty(
        SimplexSpec.workspace_words(points + 9, bound),
        dtype="float64",
        sparse=bound >= 1 << 18,
    )


def bind_admission(
    owners: gpu.Tensor,
    values: gpu.Tensor,
    rhs: gpu.Tensor,
    live: gpu.Tensor,
    source: gpu.Tensor,
    unit: gpu.Tensor,
    status: gpu.Tensor,
    tolerance: float,
    *,
    budget: MeshBudget | None = None,
    bank: gpu.Tensor | None = None,
    ordered_rigid: bool = False,
) -> tuple[AdmissionGraph, Solve]:
    """Bind full, restricted and direct solves to the same device-side admission graph."""
    import numpy as np

    i32, i64 = cutlass.Int32, cutlass.Int64
    n, capacity = unit.numel(), rhs.numel()
    if budget is None:
        budget = MeshBudget.device(gpu.device_properties(), 1)
    workers = i32(budget.workers(max(n + 10, capacity)))
    nv, cap, small = n + 9, min(100000, capacity), 2 * n
    tol = cutlass.Float64(tolerance)
    buffers: list[gpu.Tensor] = []

    def alloc(count: int, dtype: str = "int32") -> gpu.Tensor:
        tensor = gpu.empty(count, dtype=dtype)
        buffers.append(tensor)
        return tensor

    def fp(count: int) -> gpu.Tensor:
        return alloc(count, "float32")

    def dp(count: int) -> gpu.Tensor:
        return alloc(count, "float64")

    # The large-row screen and iterative working set cannot run below
    # 4096 rows. In that case the full solver reads the source directly.
    large = capacity >= 4096
    can_direct = n > 4096 or capacity > 1024
    # Below the large working-set threshold, enter() sends more than
    # 1024 live rows to Direct. The full branch therefore stays small
    # even if spare capacity makes both routes reachable in one graph.
    compact_rigid = ordered_rigid and nv <= CompactColumns and not large
    # enqueue_large refreshes the entire packed buffer before its first use.
    packed = gpu.empty_like(source) if large else source
    precise = dp(nv)
    state, stats = gpu.zeros(5, dtype="int32"), gpu.zeros(6, dtype="int32")
    pricing = (dp(16 * 64), dp(16 * 128), alloc(16 * 128), alloc(16), alloc(16))
    work = (alloc(5), alloc(N), alloc(32), dp(32), dp(32 * 20))
    mapping, x = alloc(nv), fp(nv)
    row_bound = max(capacity, small) if large else capacity
    words = (row_bound + 31) // 32
    compact, masks = (alloc(words), alloc(1)), alloc(words, "uint32")
    backing = simplex_bank(n, capacity) if bank is None else bank
    if backing.numel() < SimplexSpec.workspace_words(nv, row_bound):
        raise ValueError("Insufficient simplex workspace")
    buffers.append(backing)
    full = (owners, values, rhs, packed, live, i32(n), precise)
    direct = owners, values, rhs, source, live, i32(n), precise
    common = *work, mapping, x, *compact, masks, backing
    simplex = solver_kernels().hybrid_dat.simplex.kernel
    # Sibling conditionals close before the next capture begins.
    # Only nested bodies require distinct streams.
    outer, retry = gpu.conditional_stream(), gpu.conditional_stream()
    screening = solver_kernels().hybrid_dat.screening.kernel
    route = RowLaunch(
        screening.dat_dispatch_entry,
        owners,
        values,
        rhs,
        source,
        live,
        source[nv:],
        unit,
        status,
        state,
        i32(n),
        i32(capacity),
        tol,
        blocks=None,
    )

    def bind_gate(tag: Admission):
        return RowLaunch(
            solver_kernels().hybrid_dat.admission.kernel.state_gate,
            state,
            i32(int(tag)),
            blocks=1,
        )

    def bind_core(q: PackedRows, basis: tuple[gpu.Tensor, ...] | None):
        size = i64(q[1].numel())
        if basis is None:
            components = RowLaunch(
                simplex.direct_solve, *q, *common, size, *pricing, blocks=None
            )
        else:
            solve = simplex.subset_solve if basis else simplex.full_solve
            components = RowLaunch(
                solve,
                *q,
                *work,
                mapping,
                x,
                *compact,
                backing,
                size,
                *basis,
                *pricing,
                blocks=None,
            )
        price_args = (*q, *work, *compact, x, mapping, masks, backing)
        price_kernel = simplex.subset_price if basis else simplex.full_price

        def price(blocks: int):
            return RowLaunch(price_kernel, *price_args, blocks=blocks)

        if compact_rigid and basis is not None:
            # A single CTA can keep both inverse banks in shared memory.
            # Retain the cooperative solve for larger row sets.
            def rigid_price(blocks: int):
                if blocks == 1:
                    return RowLaunch(simplex.price_rigid, *price_args, blocks=None)
                return price(blocks)

            pricing_pass = gpu.by_contact_count(
                compact[1], rigid_price, 2, rows_per_block=2 * Width
            )
        else:
            maximum = Groups // 2 if basis is None else Groups
            pricing_pass = gpu.by_contact_count(compact[1], price, maximum)
        return components, pricing_pass

    def bind_solve(
        q: PackedRows,
        basis: tuple[gpu.Tensor, ...],
        result: gpu.Tensor | None,
        flags: gpu.Tensor,
        counters: gpu.Tensor,
        stream: gpu.Stream | None,
    ) -> tuple[Solve, Solve]:
        size = i64(q[1].numel())
        components, pricing_pass = bind_core(q, basis)
        finish = RowLaunch(
            simplex.subset_prepare if basis else simplex.full_prepare,
            *q,
            *common,
            size,
            *basis,
            *pricing,
            blocks=None,
        )
        publish = RowLaunch(
            solver_kernels().hybrid_dat.admission.kernel.certify_and_publish,
            *q[:5],
            work[0],
            x,
            unit,
            flags,
            counters,
            q[5],
            tol,
            workers,
            blocks=None,
        )

        def solve():
            components()
            pricing_pass()
            publish()

        if compact_rigid:
            # Coupled joint rows usually force the subset solver to restart.
            # Start from the full row set and retain the final certificate.
            initialize = RowLaunch(
                simplex.initialize_batch, work[0], mapping, i32(nv), blocks=None
            )

            def complete():
                initialize()
                finish()
                solve()

            return complete, solve

        seed_args = () if result is None else (result,)
        front = RowLaunch(
            simplex.subset_front if basis else simplex.full_front,
            *q,
            *common,
            unit,
            flags,
            counters,
            tol,
            *seed_args,
            *basis,
            *pricing,
            blocks=None,
        )

        def run():
            with gpu.conditional(gpu.ConditionalMode.IF, stream, front):
                finish()
                solve()

        return run, solve

    full_solve, prepared = bind_solve(full, (), None, status, stats, retry)

    def bind_large():
        phase, gate, nested = (gpu.conditional_stream() for _ in range(3))
        screen_rows = bind_gate(Admission.SCREEN_ROWS)
        measure_groups = bind_gate(Admission.MEASURE_GROUPS)
        full_batch = bind_gate(Admission.FULL_BATCH)
        working_set = bind_gate(Admission.WORKING_SET)
        temporary = gpu.zeros(3, dtype="int32")
        screen = RowLaunch(
            screening.dat_screen_and_certify_batch(0 < n <= 1024),
            live,
            owners,
            values,
            rhs,
            source,
            source[nv:],
            packed,
            alloc(n),
            alloc(n),
            alloc(n, "uint64"),
            fp(n),
            unit,
            state,
            i32(n),
            i32(256),
            tol,
            workers,
            blocks=None,
        )
        prepare = RowLaunch(
            simplex.measure_batch,
            *full,
            *common,
            i64(values.numel()),
            *pricing,
            i32(256),
            state,
            workers,
            blocks=None,
        )
        # input_gate admits the iterative working set only up to cap rows.
        # Beyond that prefix its scratch can borrow coefficient storage. The
        # full and direct solves never access these tensors, even on fallback.
        # Keep the common workspace and all gate operands independent.
        offset = TERMS * cap

        def scratch(count: int, dtype: str = "int32") -> gpu.Tensor:
            nonlocal offset
            # Round to a whole number of FP64 words and preserve alignment.
            words = (count * np.dtype(dtype).itemsize + 255) // 256 * 32
            if offset + words > values.numel():
                return alloc(count, dtype)
            start = offset
            offset += words
            return values[start:offset].view(dtype)[:count]

        selected, missing, step, error, gate_stats = (alloc(k) for k in (1, 1, 1, 1, 3))
        gate_stats.zero_()
        keep, ids = scratch(cap, "uint8"), scratch(cap)
        subset_owners = scratch((16 if owners.numel() > 2 * capacity else 2) * small)
        subset_values, subset_rhs = (
            scratch(TERMS * small, "float64"),
            scratch(small, "float64"),
        )
        pattern, subset_mask = scratch(cap, "uint32"), scratch(small, "uint32")
        seed, epoch, wide = scratch(n + 10), scratch(nv), scratch(15 * nv)
        position = alloc(cap)
        position.fill_(-1)
        cache = (
            epoch,
            *(scratch(nv) for _ in range(4)),
            *(scratch(k * nv, "float64") for k in (1, 1, 64)),
            step,
            ids,
            gpu.zeros(6, dtype="int32"),
            wide,
            scratch(256 * nv, "float64"),
            position,
        )
        subset = (
            subset_owners,
            subset_values,
            subset_rhs,
            packed,
            selected,
            i32(n),
            precise,
            subset_mask,
        )
        subset_solve, _ = bind_solve(
            subset, cache, seed, temporary, gpu.zeros(6, dtype="int32"), nested
        )
        # The PDHG weights die before nomination, which consumes the keys
        # before pair construction. All three phases share two words per row.
        keys = scratch(cap, "uint64")
        pairs = keys.view("int32")
        weights = keys.view("float32")
        inverse, sigma = weights[:cap], weights[cap:]
        dual, degree, grad, prediction, lookahead = (
            scratch(k, "float32") for k in (cap, n, n, n, n)
        )
        scale, endpoint = scratch(cap, "float64"), scratch(cap, "float64")
        predict = RowLaunch(
            solver_kernels().hybrid_dat.admission.kernel.predict_face,
            owners,
            values,
            rhs,
            live,
            packed,
            packed[nv:],
            degree,
            grad,
            prediction,
            lookahead,
            pattern,
            scale,
            endpoint,
            inverse,
            sigma,
            dual,
            i32(n),
            blocks=workers,
        )
        select = RowLaunch(
            solver_kernels().hybrid_dat.selection.kernel.live_select(
                component_width(n)
            ),
            owners,
            values,
            rhs,
            unit,
            packed,
            precise,
            live,
            step,
            keep,
            pattern,
            scale,
            endpoint,
            dual,
            prediction,
            scratch(n, "uint64"),
            keys,
            missing,
            ids,
            selected,
            pairs,
            subset_owners,
            subset_values,
            subset_rhs,
            subset_mask,
            seed,
            scratch(512),
            error,
            i32(n),
            i32(small),
            i32(64),
            tol,
            workers,
            blocks=None,
        )
        gates = solver_kernels().hybrid_dat.admission.kernel
        admit = RowLaunch(gates.input_gate, live, i32(cap), error, step, blocks=None)
        repeat = RowLaunch(
            gates.next_subset,
            missing,
            temporary[2:],
            error,
            selected,
            i32(small),
            step,
            blocks=None,
        )
        fallback = RowLaunch(gates.fallback_gate, error, step, gate_stats, blocks=None)

        def enqueue_large():
            branch = gpu.ConditionalMode.IF
            packed.copy_(source)
            with gpu.conditional(branch, phase, screen_rows):
                screen()
            with gpu.conditional(branch, phase, measure_groups):
                prepare()
            with gpu.conditional(branch, phase, full_batch):
                prepared()
            with gpu.conditional(branch, phase, working_set):
                with gpu.conditional(branch, gate, admit):
                    epoch.zero_()
                    wide.zero_()
                    keep.zero_()
                    unit.copy_(packed[:n])
                    temporary.zero_()
                    predict()
                    select()
                    with gpu.conditional(
                        gpu.ConditionalMode.WHILE, retry, repeat
                    ) as handle:
                        subset_solve()
                        select()
                        repeat(handle)
                with gpu.conditional(branch, gate, fallback):
                    full_solve()

        return enqueue_large

    after_screen = bind_large() if large else full_solve
    direct_counts = gpu.zeros(5, dtype="int32")

    def bind_direct() -> Solve:
        native_direct = bind_gate(Admission.NATIVE_DIRECT)
        direct_components, direct_price = bind_core(direct, None)
        direct_args = (*direct, *work, mapping, x, masks)
        direct_prepare = RowLaunch(
            simplex.direct_prepare, *direct_args, state, blocks=None
        )
        direct_finish = RowLaunch(
            simplex.direct_finish,
            *direct_args,
            unit,
            status,
            stats,
            tol,
            state,
            direct_counts,
            blocks=None,
        )

        def run_direct() -> None:
            with gpu.conditional(
                gpu.ConditionalMode.WHILE, outer, native_direct
            ) as handle:
                direct_prepare()
                direct_components()
                direct_price()
                direct_finish(handle)

        return run_direct

    direct_solve = bind_direct() if can_direct else None

    def enqueue() -> None:
        with gpu.conditional(gpu.ConditionalMode.IF, outer, route):
            after_screen()
        if direct_solve is not None:
            direct_solve()

    graph = AdmissionGraph(enqueue, state, stats, direct_counts, buffers)
    return graph, graph.solve
