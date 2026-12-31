"AssemblyAlgo input layouts shared with the contact and model components."

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeVar

from cutlass import cute

from enjade.backend.runtime import Tensor
from enjade.core.state import Lifetime, StateRecord

TensorT = TypeVar("TensorT", Tensor, cute.Tensor)


@dataclass
class PlaneHistoryData[TensorT: (Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.WORLD
):
    state: TensorT = field(init=False)
    active: TensorT = field(init=False)
    previous_normals: TensorT = field(init=False)


@dataclass
class PlaneStateData(PlaneHistoryData[TensorT], lifetime=Lifetime.SOLVER):
    recovered: TensorT = field(init=False)
    compliance: TensorT | None = None
    tangent_compliance: TensorT | None = None
    table: TensorT = field(init=False)
    counts: TensorT = field(init=False)
