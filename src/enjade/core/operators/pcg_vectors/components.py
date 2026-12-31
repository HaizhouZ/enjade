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
        self._layout = layout
        self._diagnostic = diagnostic
        self._rows = rows
        self._meta = meta
        self._coeff = coeff
        self._inv = inv
        self._rhs = rhs
        self._solution = solution
        self._r = r
        self._p = p
        self._ap = ap
        self._z = z
        self._sum = sum
        self._stats = stats
        self._history = history
        self._image = image
        self._counters = counters
        self._soft_result = soft_result
        self._basis = basis
        self._body_direction = body_direction
        self._matrix = matrix
        self._work = work
        self._lever = lever
        self._rod_status = rod_status
        self._cells = cells
        self._tangent = tangent
        self._ints = ints
        self._status = status
        self._scalars = scalars
        self._pressure = pressure
        self._pressure_count = pressure_count
        self._sections = sections
        self._k = k
        self._cached = cached
        self._longest = longest
        self._split = split
        self._cap = cap
        self._embedded = embedded
        self._grid_only = grid_only
        self._sparse = sparse
        self._shell_rows = shell_rows
        self._inner = inner
        self._forward = forward
        self._record = record
        self._workers = workers
        self._dt = dt
        self._tolerance2 = tolerance2
        self._tangent_count = tangent_count
        self._pressure_size = pressure_size
        self._pressure_count_size = pressure_count_size
        self._diagnostic_ptr = diagnostic_ptr
        self._sum_ptr = sum_ptr
        self._stats_ptr = stats_ptr
        self._ap_ptr = ap_ptr
        self._rod_status_ptr = rod_status_ptr

    @property
    def layout(self) -> GMemRead[I32]:
        return self._layout

    @property
    def diagnostic(self) -> GMemReadWrite[I32]:
        return self._diagnostic

    @property
    def rows(self) -> GMemRead[I32]:
        return self._rows

    @property
    def meta(self) -> GMemRead[I32]:
        return self._meta

    @property
    def coeff(self) -> GMemRead[F32]:
        return self._coeff

    @property
    def inv(self) -> GMemReadWrite[F32]:
        return self._inv

    @property
    def rhs(self) -> GMemReadWrite[F32]:
        return self._rhs

    @property
    def solution(self) -> GMemReadWrite[F32]:
        return self._solution

    @property
    def r(self) -> GMemReadWrite[F32]:
        return self._r

    @property
    def p(self) -> GMemReadWrite[F32]:
        return self._p

    @property
    def ap(self) -> GMemReadWrite[F32]:
        return self._ap

    @property
    def z(self) -> GMemReadWrite[F32]:
        return self._z

    @property
    def sum(self) -> GMemReadWrite[F32]:
        return self._sum

    @property
    def stats(self) -> GMemReadWrite[F32]:
        return self._stats

    @property
    def history(self) -> GMemReadWrite[F32]:
        return self._history

    @property
    def image(self) -> GMemReadWrite[F32]:
        return self._image

    @property
    def counters(self) -> GMemReadWrite[I32]:
        return self._counters

    @property
    def soft_result(self) -> GMemWrite[F32] | None:
        return self._soft_result

    @property
    def basis(self) -> GMemRead[F32] | None:
        return self._basis

    @property
    def body_direction(self) -> GMemWrite[F32] | None:
        return self._body_direction

    @property
    def matrix(self) -> GMemReadWrite[F64] | None:
        return self._matrix

    @property
    def work(self) -> GMemReadWrite[F32 | F64] | None:
        return self._work

    @property
    def lever(self) -> GMemRead[F64] | None:
        return self._lever

    @property
    def rod_status(self) -> GMemWrite[I32] | None:
        return self._rod_status

    @property
    def cells(self) -> GMemRead[I32] | None:
        return self._cells

    @property
    def tangent(self) -> GMemRead[F32] | None:
        return self._tangent

    @property
    def ints(self) -> GMemRead[I32] | None:
        return self._ints

    @property
    def status(self) -> GMemRead[I32] | None:
        return self._status

    @property
    def scalars(self) -> GMemRead[F32] | None:
        return self._scalars

    @property
    def pressure(self) -> GMemRead[F32] | None:
        return self._pressure

    @property
    def pressure_count(self) -> GMemRead[I32] | None:
        return self._pressure_count

    @property
    def sections(self) -> Int32:
        return self._sections

    @property
    def k(self) -> Int32:
        return self._k

    @property
    def cached(self) -> Int32:
        return self._cached

    @property
    def longest(self) -> Int32:
        return self._longest

    @property
    def split(self) -> Int32:
        return self._split

    @property
    def cap(self) -> Int32:
        return self._cap

    @property
    def embedded(self) -> Int32:
        return self._embedded

    @property
    def grid_only(self) -> Int32:
        return self._grid_only

    @property
    def sparse(self) -> Int32:
        return self._sparse

    @property
    def shell_rows(self) -> Int32:
        return self._shell_rows

    @property
    def inner(self) -> Int32:
        return self._inner

    @property
    def forward(self) -> Int32:
        return self._forward

    @property
    def record(self) -> Int32:
        return self._record

    @property
    def workers(self) -> Int32:
        return self._workers

    @property
    def dt(self) -> Float32:
        return self._dt

    @property
    def tolerance2(self) -> Float32:
        return self._tolerance2

    @property
    def tangent_count(self) -> Int32:
        return self._tangent_count

    @property
    def pressure_size(self) -> Int32:
        return self._pressure_size

    @property
    def pressure_count_size(self) -> Int32:
        return self._pressure_count_size

    @property
    def rod_status_ptr(self) -> Pointer | None:
        return self._rod_status_ptr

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
