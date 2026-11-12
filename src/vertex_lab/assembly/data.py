"AssemblyAlgo input layouts shared with the contact and model components."

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vertex_lab.common.runtime import Tensor

if TYPE_CHECKING:
    from tvm.tirx import Buffer


@dataclass
class PlaneHistoryData:
    state: Tensor | Buffer | None = None
    active: Tensor | Buffer | None = None
    depth: Tensor | Buffer | None = None
    previous_normals: Tensor | Buffer | None = None



@dataclass
class PlaneStateData(PlaneHistoryData):
    recovered: Tensor | Buffer | None = None
    compliance: Tensor | Buffer | None = None
    tangent_compliance: Tensor | Buffer | None = None
    table: Tensor | Buffer | None = None
    counts: Tensor | Buffer | None = None

    @classmethod
    def native(
        cls, worlds, vertices, planes, analytic=False, *, previous=True, fields=None
    ):
        import tilelang.language as T

        width = fields if fields is not None else 8 if analytic else 4
        return cls(
            recovered=T.Tensor((planes, vertices, 3, worlds), "float32"),
            compliance=T.Tensor((planes, vertices, worlds), "float32"),
            tangent_compliance=T.Tensor((planes, vertices, 2, worlds), "float32"),
            state=T.Tensor((planes, vertices, width, worlds), "float32"),
            active=T.Tensor((planes, vertices, worlds), "int32"),
            depth=T.Tensor((planes, vertices, worlds), "float32"),
            previous_normals=T.Tensor((worlds, planes, 3), "float32")
            if previous
            else None,
            table=T.Tensor((worlds, planes, 22), "float32"),
        )
