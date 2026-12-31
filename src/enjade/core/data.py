"""Solver-owned vector and state layouts; no runtime compiler dependency."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeVar

from cutlass import cute

from enjade.backend.runtime import Tensor
from enjade.core.state import Lifetime, StateRecord

StateTensor = TypeVar("StateTensor", Tensor, cute.Tensor)


@dataclass
class MPMGridData[StateTensor: (Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.SOLVER
):
    grid_ids: StateTensor
    grid_map: StateTensor
    mapped: StateTensor
    bits: StateTensor
    degrees: StateTensor
    layout: StateTensor


@dataclass
class AssemblyData[StateTensor: (Tensor, cute.Tensor)](
    StateRecord,
    lifetime=Lifetime.SOLVER,
    conditional=(
        "mpm_grid mpm_weights body_basis body_direction active bits degrees partition_prefix "
        "row_arena soft_result bounds unit_start unit_size cache_control"
    ),
):
    mpm_grid: MPMGridData[StateTensor] = field(init=False, repr=False)
    mpm_weights: StateTensor = field(init=False, repr=False)
    solver_soft: int = 0
    row_pool: int = 0
    contact_pool: int = 0
    rhs: StateTensor = field(init=False)
    diagnostic: StateTensor = field(init=False)
    residual: StateTensor = field(init=False)
    solution: StateTensor = field(init=False)
    displacement: StateTensor = field(init=False)
    body_basis: StateTensor = field(init=False)
    body_direction: StateTensor = field(init=False)
    rows: StateTensor = field(init=False)
    metadata: StateTensor = field(init=False)
    coefficients: StateTensor = field(init=False)
    bounds: StateTensor = field(init=False)
    inverse: StateTensor = field(init=False)
    bulk_diagonal: StateTensor = field(init=False)
    unit_start: StateTensor = field(init=False)
    unit_size: StateTensor = field(init=False)
    cache_control: StateTensor = field(init=False)

    factors: StateTensor = field(init=False)
    forces: StateTensor = field(init=False)
    active: StateTensor = field(init=False)
    contact_ends: StateTensor = field(init=False)
    contact_sources: StateTensor = field(init=False)
    reserve: StateTensor = field(init=False)
    arena: StateTensor = field(init=False)
    row_arena: StateTensor = field(init=False)
    bits: StateTensor = field(init=False)
    degrees: StateTensor = field(init=False)
    partition_prefix: StateTensor = field(init=False)
    soft: int = 0
    nt: int = 0
    tasks: int = 0
    bodies: int = 0
    body_dofs: int = 6
    capacity: int = 0
    tetrahedral: bool = False
    static_work: int = 0
    support_bound: int = 0
    geometry_n: int = 0
    cap: int = 0
    is_mpm: bool = False
    soft_result: StateTensor = field(init=False)


@dataclass
class PcgWorkspaceData[StateTensor: (Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.SOLVER
):
    exchange: StateTensor
    work: StateTensor
    residual: StateTensor


@dataclass
class MatrixFreeWorkspace[StateTensor: (Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.SOLVER
):
    residual: StateTensor
    direction: StateTensor
    product: StateTensor
    preconditioned: StateTensor
    sums: StateTensor


@dataclass(eq=False)
class DualStateData[StateTensor: (Tensor, cute.Tensor)](
    StateRecord, lifetime=Lifetime.SOLVER
):
    trial: StateTensor = field(init=False)
    anchor: StateTensor = field(init=False)
    target: StateTensor = field(init=False)
    velocity: StateTensor = field(init=False)


@dataclass(kw_only=True)
class IntegrationData[StateTensor: (Tensor, cute.Tensor)](
    DualStateData[StateTensor], lifetime=Lifetime.SOLVER
):
    integers: StateTensor = field(init=False)
    scalars: StateTensor = field(init=False)
    positions: StateTensor = field(init=False)
    displacement: StateTensor = field(init=False)
    factors: StateTensor = field(init=False)
    aligned: StateTensor = field(init=False)
    status: StateTensor = field(init=False)
    force: StateTensor = field(init=False)
    gravity: StateTensor = field(init=False)
    settings: StateTensor = field(init=False)
