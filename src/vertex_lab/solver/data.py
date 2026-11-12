"""Solver-owned vector and state layouts; no runtime compiler dependency."""

from __future__ import annotations

from dataclasses import dataclass

from typing import TYPE_CHECKING, Generic, TypeVar

from vertex_lab.common.runtime import Tensor

if TYPE_CHECKING:
    from tvm.tirx import Buffer

    IntegrationValue = Tensor | Buffer
else:
    IntegrationValue = Tensor
@dataclass
class AssemblyData:
    normal_form: int = 0
    solver_soft: int = 0
    row_pool: int = 0
    contact_pool: int = 0
    rhs: Tensor | Buffer | None = None
    diagnostic: Tensor | Buffer | None = None
    residual: Tensor | Buffer | None = None
    solution: Tensor | Buffer | None = None
    displacement: Tensor | Buffer | None = None
    body_basis: Tensor | Buffer | None = None
    body_direction: Tensor | Buffer | None = None
    rows: Tensor | Buffer | None = None
    metadata: Tensor | Buffer | None = None
    coefficients: Tensor | Buffer | None = None
    bounds: Tensor | Buffer | None = None
    inverse: Tensor | Buffer | None = None
    bulk_diagonal: Tensor | Buffer | None = None
    unit_start: Tensor | Buffer | None = None
    unit_size: Tensor | Buffer | None = None
    cache_control: Tensor | Buffer | None = None

    @classmethod
    def native(
        cls,
        *,
        nodes=None,
        capacity=None,
        coefficients=None,
        dofs=None,
        blocks=None,
        work=False,
        inverse_width=None,
        cache=False,
    ):
        import tilelang.language as T

        return cls(
            rows=T.Tensor((4 * nodes + 1,), "int32") if nodes is not None else None,
            metadata=T.Tensor((capacity, 2), "int32") if capacity is not None else None,
            coefficients=T.Tensor((coefficients,), "float32")
            if coefficients is not None
            else None,
            bounds=T.Tensor((blocks + 1,), "int32") if blocks is not None else None,
            inverse=T.Tensor((dofs, inverse_width or 6), "float32")
            if dofs is not None and (not work or inverse_width is not None)
            else None,
            unit_start=T.Tensor((dofs,), "int32") if work else None,
            unit_size=T.Tensor((dofs,), "int32") if work else None,
            cache_control=T.Tensor((1,), "int32") if cache else None,
        )

    factors: Tensor | Buffer | None = None
    forces: Tensor | Buffer | None = None
    active: Tensor | Buffer | None = None
    destinations: Tensor | Buffer | None = None
    contact_ends: Tensor | Buffer | None = None
    contact_sources: Tensor | Buffer | None = None
    reserve: Tensor | Buffer | None = None
    arena: Tensor | Buffer | None = None
    row_arena: Tensor | Buffer | None = None
    bits: Tensor | Buffer | None = None
    degrees: Tensor | Buffer | None = None
    partition_prefix: Tensor | Buffer | None = None
    soft: int = 0
    nt: int = 0
    tasks: int = 0
    bodies: int = 0
    body_dofs: int = 6
    capacity: int = 0
    static_work: int = 0
    support_bound: int = 0
    geometry_n: int = 0
    cap: int = 0
    is_mpm: bool = False
    blocks: int = 0
    cache_blocks: int = 0
    soft_result: Tensor | Buffer | None = None


@dataclass
class PcgWorkspaceData:
    exchange: Tensor | Buffer
    work: Tensor | Buffer
    residual: Tensor | Buffer


StateTensor = TypeVar("StateTensor")


@dataclass(eq=False)
class DualStateData(Generic[StateTensor]):
    trial: StateTensor | None = None
    anchor: StateTensor | None = None
    target: StateTensor | None = None
    velocity: StateTensor | None = None


@dataclass(kw_only=True)
class IntegrationData(DualStateData[IntegrationValue]):
    integers: Tensor | Buffer | None = None
    scalars: Tensor | Buffer | None = None
    positions: Tensor | Buffer | None = None
    displacement: Tensor | Buffer | None = None
    factors: Tensor | Buffer | None = None
    aligned: Tensor | Buffer | None = None
    status: Tensor | Buffer | None = None
    force: Tensor | Buffer | None = None
    gravity: Tensor | Buffer | None = None
    keys: Tensor | Buffer | None = None
    settings: Tensor | Buffer | None = None

    @classmethod
    def native(
        cls, worlds, vertices, nf, *, ni=None, status=False, scalars=False,
        positions=False, displacement=False, factors=False, anchor=False,
    ):
        import tilelang.language as T

        return cls(
            integers=T.Tensor((worlds, ni), "int32") if ni is not None else None,
            scalars=T.Tensor((worlds, nf), "float32") if scalars else None,
            status=T.Tensor((worlds, 3), "int32") if status else None,
            positions=T.Tensor((worlds, vertices, 3), "float32") if positions else None,
            displacement=T.Tensor((worlds, vertices, 3), "float32") if displacement else None,
            factors=T.Tensor((worlds, vertices), "float32") if factors else None,
            anchor=T.Tensor((worlds, vertices, 3), "float32") if anchor else None,
        )
