"""Atomic publication at a single pre-bound device address."""

from cutlass.cute import Int32, Pointer
from kCuteDSL.core import KernelComponent, KernelSpec
from kCuteDSL.dsl import cute, cutlass

from enjade.backend.math.spec import LocalTensor
from enjade.solver.assembly.bsr.numeric.spec import BodySpec


class RowAtomic[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    @cute.jit
    def increment(self) -> Int32:
        return cute.arch.atomic_add(self._address, cutlass.Int32(1))

    @cute.jit
    def flag(self) -> None:
        cute.arch.atomic_or(self._address, cutlass.Int32(1))


class ContactLeverData(KernelComponent[BodySpec]):
    def __init__(
        self,
        spec: BodySpec,
        first: LocalTensor,
        present: LocalTensor,
        weight: LocalTensor,
        lever: LocalTensor,
    ) -> None:
        super().__init__(spec, first, present, weight, lever)
        self.first = first
        self.present = present
        self.weight = weight
        self.lever = lever

    @classmethod
    def local(cls, spec: BodySpec) -> "ContactLeverData":
        return cls(
            spec,
            first=cute.make_rmem_tensor(
                cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32
            ),
            present=cute.make_rmem_tensor(
                cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32
            ),
            weight=cute.make_rmem_tensor(
                cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
            ),
            lever=cute.make_rmem_tensor(
                cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
            ),
        )


class ContactTileData(KernelComponent[BodySpec]):
    def __init__(
        self,
        spec: BodySpec,
        ids: LocalTensor,
        weights: LocalTensor,
        response: LocalTensor,
        stiffness: LocalTensor,
        wa: LocalTensor,
        slots: LocalTensor,
        masks: LocalTensor,
    ) -> None:
        super().__init__(spec, ids, weights, response, stiffness, wa, slots, masks)
        self.ids = ids
        self.weights = weights
        self.response = response
        self.stiffness = stiffness
        self.wa = wa
        self.slots = slots
        self.masks = masks
