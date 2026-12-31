"""Typed borrowed PCG operands and their atomic destinations."""

from cutlass.cute import Float32, Int32, Pointer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32

from enjade.core.operators.pcg_vectors.spec import ResidentVectorSpec


class ResidentState(KernelComponent[ResidentVectorSpec]):
    def __init__(
        self,
        spec: ResidentVectorSpec,
        layout: GMemRead[I32],
        diagnostic: GMemReadWrite[I32],
        rows: GMemRead[I32],
        meta: GMemRead[I32],
        coeff: GMemRead[F32],
        inv: GMemReadWrite[F32],
        rhs: GMemReadWrite[F32],
        solution: GMemReadWrite[F32],
        r: GMemReadWrite[F32],
        p: GMemReadWrite[F32],
        ap: GMemReadWrite[F32],
        z: GMemReadWrite[F32],
        sum: GMemReadWrite[F32],
        stats: GMemReadWrite[F32],
        history: GMemReadWrite[F32],
        image: GMemReadWrite[F32],
        counters: GMemReadWrite[I32],
        soft_result: GMemWrite[F32] | None,
        basis: GMemRead[F32] | None,
        body_direction: GMemWrite[F32] | None,
        matrix: GMemReadWrite[F64] | None,
        work: GMemReadWrite[F32 | F64] | None,
        lever: GMemRead[F64] | None,
        rod_status: GMemWrite[I32] | None,
        cells: GMemRead[I32] | None,
        tangent: GMemRead[F32] | None,
        ints: GMemRead[I32] | None,
        status: GMemRead[I32] | None,
        scalars: GMemRead[F32] | None,
        pressure: GMemRead[F32] | None,
        pressure_count: GMemRead[I32] | None,
        sections: Int32,
        k: Int32,
        cached: Int32,
        longest: Int32,
        split: Int32,
        cap: Int32,
        embedded: Int32,
        grid_only: Int32,
        sparse: Int32,
        shell_rows: Int32,
        inner: Int32,
        forward: Int32,
        record: Int32,
        workers: Int32,
        dt: Float32,
        tolerance2: Float32,
        tangent_count: Int32,
        pressure_size: Int32,
        pressure_count_size: Int32,
        diagnostic_ptr: Pointer,
        sum_ptr: Pointer,
        stats_ptr: Pointer,
        ap_ptr: Pointer,
        rod_status_ptr: Pointer | None,
    ) -> None:
        super().__init__(
            spec,
            layout,
            diagnostic,
            rows,
            meta,
            coeff,
            inv,
            rhs,
            solution,
            r,
            p,
            ap,
            z,
            sum,
            stats,
            history,
            image,
            counters,
            *((soft_result,) if soft_result is not None else ()),
            *((basis,) if basis is not None else ()),
            *((body_direction,) if body_direction is not None else ()),
            *((matrix,) if matrix is not None else ()),
            *((work,) if work is not None else ()),
            *((lever,) if lever is not None else ()),
            *((rod_status,) if rod_status is not None else ()),
            *((cells,) if cells is not None else ()),
            *((tangent,) if tangent is not None else ()),
            *((ints,) if ints is not None else ()),
            *((status,) if status is not None else ()),
            *((scalars,) if scalars is not None else ()),
            *((pressure,) if pressure is not None else ()),
            *((pressure_count,) if pressure_count is not None else ()),
            sections,
            k,
            cached,
            longest,
            split,
            cap,
            embedded,
            grid_only,
            sparse,
            shell_rows,
            inner,
            forward,
            record,
            workers,
            dt,
            tolerance2,
            tangent_count,
            pressure_size,
            pressure_count_size,
            diagnostic_ptr,
            sum_ptr,
            stats_ptr,
            ap_ptr,
            *((rod_status_ptr,) if rod_status_ptr is not None else ()),
        )
        self.layout = layout
        self.diagnostic = diagnostic
        self.rows = rows
        self.meta = meta
        self.coeff = coeff
        self.inv = inv
        self.rhs = rhs
        self.solution = solution
        self.r = r
        self.p = p
        self.ap = ap
        self.z = z
        self.sum = sum
        self.stats = stats
        self.history = history
        self.image = image
        self.counters = counters
        self.soft_result = soft_result
        self.basis = basis
        self.body_direction = body_direction
        self.matrix = matrix
        self.work = work
        self.lever = lever
        self.rod_status = rod_status
        self.cells = cells
        self.tangent = tangent
        self.ints = ints
        self.status = status
        self.scalars = scalars
        self.pressure = pressure
        self.pressure_count = pressure_count
        self.sections = sections
        self.k = k
        self.cached = cached
        self.longest = longest
        self.split = split
        self.cap = cap
        self.embedded = embedded
        self.grid_only = grid_only
        self.sparse = sparse
        self.shell_rows = shell_rows
        self.inner = inner
        self.forward = forward
        self.record = record
        self.workers = workers
        self.dt = dt
        self.tolerance2 = tolerance2
        self.tangent_count = tangent_count
        self.pressure_size = pressure_size
        self.pressure_count_size = pressure_count_size
        self._diagnostic_ptr = diagnostic_ptr
        self._sum_ptr = sum_ptr
        self._stats_ptr = stats_ptr
        self._ap_ptr = ap_ptr
        self.rod_status_ptr = rod_status_ptr

    @cute.jit
    def flag_error(self) -> None:
        cute.arch.atomic_or(self._diagnostic_ptr, cutlass.Int32(1))

    @cute.jit
    def add_ap(self, index: Int32, value: Float32) -> None:
        cute.arch.atomic_add(self._ap_ptr + index, value)

    @cute.jit
    def add_sum(self, index: Int32, value: Float32) -> None:
        cute.arch.atomic_add(self._sum_ptr + index, value)

    @cute.jit
    def add_stats(self, index: Int32, value: Float32) -> None:
        cute.arch.atomic_add(self._stats_ptr + index, value)
