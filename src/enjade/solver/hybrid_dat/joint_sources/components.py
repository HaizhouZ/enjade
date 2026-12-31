"""Atomic reporting for hybrid joint source generation."""

from dataclasses import dataclass

from cutlass.cute import Boolean, Float, Integer, Pointer
from kCuteDSL.contracts import ContractBase
from kCuteDSL.core import GMemRead, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32

from enjade.solver.hybrid_dat.joint_sources.spec import JointSourceSpec


class SourceStatus(KernelComponent[JointSourceSpec]):
    def __init__(self, spec: JointSourceSpec, pointer: Pointer) -> None:
        super().__init__(spec, pointer)
        self._pointer = pointer

    @cute.jit
    def overflow(self) -> None:
        cute.arch.atomic_or(self._pointer + 2, cutlass.Int32(32))


@dataclass(frozen=True)
class SourceRows(ContractBase):
    box: GMemRead[I32]
    owner: GMemRead[I32]
    joint_cols: GMemRead[I32]
    mesh_ids: GMemRead[I32]
    mesh_count: GMemRead[I32]
    pairs: GMemRead[I32]
    points: GMemRead[F64]
    modes: GMemRead[F64]
    joint_values: GMemRead[F64]
    joint_bounds: GMemRead[F64]
    caps: GMemRead[F64]
    anchor: GMemRead[F32]
    trial: GMemRead[F32]
    geometry: GMemRead[F32]
    coeff: GMemRead[F32]
    soft: GMemRead[F32]
    xyz: GMemRead[F32]
    thickness: GMemRead[F32]
    plane_mask: GMemRead[I32]
    status: SourceStatus
    boxes: int | Integer
    joints: int | Integer
    capacity: int | Integer
    ns: int | Integer
    stride: int | Integer
    gamma: float | Float
    allowance: float | Float
    push: float | Float
    has_plane_mask: bool | Boolean
    scalar_cloth: GMemRead[I32]
