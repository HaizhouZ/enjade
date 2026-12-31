"""Borrowed reset views and optional cached route control."""

from cutlass.cute import Boolean, Int32, Int64, Pointer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.core.operators.contact_owner.common import clear_contact_slot
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.vertex.refresh.spec import RefreshSpec


class ResetInputs(KernelComponent[RefreshSpec]):
    """Writable reset fields alongside the diagnostic read view."""

    def __init__(
        self,
        spec: RefreshSpec,
        ends: GMemWrite[I32],
        history: GMemReadWrite[I32],
        counts: GMemRead[I32],
        integers: GMemReadWrite[I32],
        integer_source: CuteTensorLike,
        status: CuteTensorLike,
        diagnostic: CuteTensorLike,
        status_pointer: Pointer,
        status_stride: Int64,
    ) -> None:
        integer_read: GMemRead[I32] = GMemRead(integer_source, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(status, alignment_bytes=4)
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        flags = StatusFlags(OwnerSpec(), status_pointer, status_stride)
        super().__init__(
            spec,
            ends,
            history,
            counts,
            integers,
            integer_read,
            status_view,
            diagnostic_view,
            flags,
        )
        self.ends = ends
        self.history = history
        self.counts = counts
        self.integers = integers
        self.integer_read = integer_read
        self.status = status_view
        self.diagnostic = diagnostic_view
        self.flags = flags

    @cute.jit
    def clear(self, world: Int32, vertex: Int32, count: Int32, capacity: Int32) -> None:
        clear_contact_slot(
            world,
            vertex,
            self.ends,
            self.history,
            self.integers,
            self.status,
            self.counts,
            count,
            capacity,
            self.flags,
        )


class CachedRoute(KernelComponent[RefreshSpec]):
    def __init__(self, spec: RefreshSpec, control: GMemRead[I32] | None) -> None:
        super().__init__(spec, *((control,) if control is not None else ()))
        self.control = control

    @cute.jit
    def route(self, world: Int32, full: Boolean) -> Int32:
        value = cutlass.Int32(0)
        if cutlass.const_expr(self.spec.cached):
            assert self.control is not None
            value = cutlass.Int32(full) * (1 + self.control.load((world, 6)))
        return value
