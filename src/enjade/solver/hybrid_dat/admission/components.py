"""Atomic publication of ties and infeasibility across admission rows."""

from cutlass.cute import Float, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import view
from enjade.solver.hybrid_dat.admission.spec import AdmissionSpec, SwitchSpec


class BitUnion(KernelComponent[AdmissionSpec]):
    def __init__(self, spec: AdmissionSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Integer) -> None:
        cute.arch.atomic_or(self._address + index, value)


class GateCounters(KernelComponent[SwitchSpec]):
    """Count all attempts, failures and iterations across concurrent solves."""

    def __init__(self, spec: SwitchSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int, value: Integer) -> None:
        cute.arch.atomic_add(self._address + index, value)


class ScatterSum(KernelComponent[AdmissionSpec]):
    """One atomic contribution per active coefficient to its endpoint."""

    def __init__(self, spec: AdmissionSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float) -> None:
        cute.arch.atomic_add(self._address + index, value)


class BoundMinimum(KernelComponent[AdmissionSpec]):
    """Reduce unsigned FP32 bound bits or packed 64-bit leader keys."""

    def __init__(self, spec: AdmissionSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Integer) -> None:
        self.store(value, index)

    @cute.jit
    def store(self, value: Integer, index: int | Integer) -> None:
        cute.arch.atomic_min(self._address + index, value)


class RowReservation(KernelComponent[AdmissionSpec]):
    def __init__(self, spec: AdmissionSpec, pointer: Pointer) -> None:
        super().__init__(spec, pointer)
        self._pointer = pointer

    @cute.jit
    def reserve(self) -> Integer:
        return cute.arch.atomic_add(self._pointer, cutlass.Int32(1))


class EndpointScratch(KernelComponent[AdmissionSpec]):
    """After terminal assembly the Jacobi scratch buffers can be borrowed as integer keys."""

    def __init__(
        self,
        spec: AdmissionSpec,
        local: Addressable,
        raw: Addressable,
        scale: Addressable,
        budget: Addressable,
    ) -> None:
        super().__init__(spec, local, raw, scale, budget)
        self.local = local
        self.raw = raw
        self.scale = scale
        self.budget = budget

    @cute.jit
    def keys(
        self, stride: Integer
    ) -> tuple[Addressable, Addressable, Addressable, Addressable, Addressable]:
        left = view(self.local, (2 * stride,), dtype=cutlass.Int32)
        right = view(self.raw, (2 * stride,), dtype=cutlass.Int32)
        order = view(self.scale, (2 * stride,), dtype=cutlass.Int32)
        temp = view(self.budget, (stride,), dtype=cutlass.Int32)
        limits = view(order, (stride,), offset=stride)
        return left, right, order, temp, limits


class Certificate(KernelComponent[AdmissionSpec]):
    """The first infeasible row or out-of-range coordinate owns the failure code."""

    def __init__(self, spec: AdmissionSpec, header: Pointer) -> None:
        super().__init__(spec, header)
        self._header = header

    @cute.jit
    def fail(self, code: int) -> None:
        cute.arch.atomic_cas(
            self._header + 3, cmp=cutlass.Int32(0), val=cutlass.Int32(code)
        )


class Publication(KernelComponent[AdmissionSpec]):
    """Shared diagnostics are updated by lane zero after a completed solve."""

    def __init__(self, spec: AdmissionSpec, status: Pointer, stats: Pointer) -> None:
        super().__init__(spec, status, stats)
        self._status = status
        self._stats = stats

    @cute.jit
    def record(self, rows: Integer, steps: Integer) -> None:
        cute.arch.atomic_max(self._stats + 1, rows)
        cute.arch.atomic_max(self._stats + 2, steps)
        cute.arch.atomic_add(self._stats + 3, cutlass.Int32(1))

    @cute.jit
    def fail(self) -> None:
        cute.arch.atomic_or(self._status + 2, cutlass.Int32(32))
