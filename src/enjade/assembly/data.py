"AssemblyAlgo input layouts shared with the contact and model components."

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar

from enjade.common.state import Lifetime, StateRecord
from enjade.common.runtime import Tensor

from cutlass import cute

TensorT = TypeVar("TensorT", Tensor, cute.Tensor)


@dataclass
class PlaneHistoryData(StateRecord, Generic[TensorT], lifetime=Lifetime.WORLD):
    state: TensorT = field(init=False)
    active: TensorT = field(init=False)
    depth: TensorT = field(init=False)
    previous_normals: TensorT = field(init=False)

    @classmethod
    def bind(cls, storage, n, normals):
        """The channel starts stay fixed while the active per-plane stride changes."""
        width, planes, _ = storage.shape
        width -= 2
        result = cls()
        result.active = storage[0].view(-1)[:planes*n].view("int32").view(planes, n)
        result.depth = storage[1].view(-1)[:planes*n].view(planes, n)
        result.state = storage[2:].view(-1)[:planes*n*width].view(planes, n, width)
        result.previous_normals = normals
        return result


@dataclass
class PlaneStateData(PlaneHistoryData[TensorT], lifetime=Lifetime.SOLVER):
    recovered: TensorT = field(init=False)
    compliance: TensorT | None = None
    tangent_compliance: TensorT | None = None
    table: TensorT = field(init=False)
    counts: TensorT = field(init=False)
