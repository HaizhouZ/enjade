"""Atomic diagnostic publication for affine body factorization."""

from cutlass.cute import Float32, Int32, Pointer
from kCuteDSL.core import GMemRead, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.solver.assembly.affine_system.spec import AffineSpec


class AffineDiagnostic(KernelComponent[AffineSpec]):
    def __init__(self, spec: AffineSpec, address: Pointer, world_stride: Int32) -> None:
        super().__init__(spec, address, world_stride)
        self._address = address
        self._world_stride = world_stride

    @cute.jit
    def mark(self, world: Int32, bits: Int32) -> None:
        cute.arch.atomic_or(self._address + world * self._world_stride, bits)


class JointPartials(KernelComponent[AffineSpec]):
    """Optional per-body joint sums for affine bulk assembly."""

    def __init__(
        self,
        spec: AffineSpec,
        offsets: GMemRead[I32] | None,
        entries: GMemRead[I32] | None,
        partial: GMemRead[F32] | None,
    ) -> None:
        super().__init__(
            spec,
            *((offsets,) if offsets is not None else ()),
            *((entries,) if entries is not None else ()),
            *((partial,) if partial is not None else ()),
        )
        self._offsets = offsets
        self._entries = entries
        self._partial = partial

    @cute.jit
    def sum(self, owner: Int32, world: Int32, channel: Int32) -> Float32:
        value = cutlass.Float32(0)
        if cutlass.const_expr(self.spec.has_joints):
            assert self._offsets is not None
            assert self._entries is not None
            assert self._partial is not None
            for at in cutlass.range(
                self._offsets.load(owner), self._offsets.load(owner + 1)
            ):
                value += self._partial.load((world, self._entries.load(at), channel))
        return value
