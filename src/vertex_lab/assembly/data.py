"AssemblyAlgo input layouts shared with the contact and model components."

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar

from vertex_lab.common.runtime import Tensor

from cutlass import cute

TensorT = TypeVar("TensorT", Tensor, cute.Tensor)


@dataclass
class PlaneHistoryData(Generic[TensorT]):
    state: TensorT = field(init=False)
    active: TensorT = field(init=False)
    depth: TensorT = field(init=False)
    previous_normals: TensorT = field(init=False)



@dataclass
class PlaneStateData(PlaneHistoryData[TensorT]):
    recovered: TensorT = field(init=False)
    compliance: TensorT | None = None
    tangent_compliance: TensorT | None = None
    table: TensorT = field(init=False)
    counts: TensorT = field(init=False)
