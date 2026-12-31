"""Atomic completion diagnostics and analytic pose views."""

from cutlass.cute import Int32, Int64, Pointer
from kCuteDSL.core import GMemRead, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteTensorLike

from enjade.solver.vertex.complete.spec import CompleteSpec


class CompletionCounters(KernelComponent[CompleteSpec]):
    def __init__(
        self, spec: CompleteSpec, error: Pointer, counts: Pointer, stride: Int64
    ) -> None:
        super().__init__(spec, error, counts, stride)
        self.error, self.counts, self.stride = error, counts, stride

    @cute.jit
    def fail(self) -> None:
        cute.arch.atomic_max(self.error, cutlass.Int32(1))

    @cute.jit
    def add(self, world: Int32, value: Int32) -> None:
        cute.arch.atomic_add(self.counts + world * self.stride, value)


class CompletionScalars(KernelComponent[CompleteSpec]):
    def __init__(self, spec: CompleteSpec, values: CuteTensorLike) -> None:
        view: GMemRead[F32] = GMemRead(values, alignment_bytes=4)
        super().__init__(spec, view)
        self.view = view


class AnalyticPose(KernelComponent[CompleteSpec]):
    def __init__(
        self,
        spec: CompleteSpec,
        pose: CuteTensorLike | None,
        prior: CuteTensorLike | None,
    ) -> None:
        pose_view: GMemRead[F32] | None = None
        prior_view: GMemRead[F32] | None = None
        if cutlass.const_expr(spec.analytic):
            assert pose is not None and prior is not None
            pose_view = GMemRead(pose, alignment_bytes=4)
            prior_view = GMemRead(prior, alignment_bytes=4)
        super().__init__(
            spec,
            *((pose_view,) if pose_view is not None else ()),
            *((prior_view,) if prior_view is not None else ()),
        )
        self.pose, self.prior = pose_view, prior_view
