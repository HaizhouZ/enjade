"""Structural requirements at the host scheduler boundary, checked by mypy before AOT."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from enjade.common.state import Bindings, ManagedState

if TYPE_CHECKING:
    from enjade.common import runtime as gpu
    from enjade.solver.data import AssemblyData, MatrixFreeWorkspace, PcgWorkspaceData
    from enjade.solver.galerkin_step import ClothGalerkin
    from enjade.solver.pcg_step import ResidentOperands


class LinearSolve(ManagedState[Bindings], Protocol):
    """Only the public solve path is visible to the outer iteration."""

    assembly: AssemblyData[gpu.Tensor]
    workspace: PcgWorkspaceData[gpu.Tensor] | MatrixFreeWorkspace[gpu.Tensor]
    history: gpu.Tensor | None
    coarse: ClothGalerkin | None
    correction: ClothGalerkin | None
    inner: int

    def initialize(self) -> None: ...
    def solve(self) -> None: ...
    def bind_resident(self, operands: ResidentOperands, /) -> None: ...
    def set_inner(self, inner: int, /) -> None: ...
    def configure_exit(self, rtol: float, counters, /) -> None: ...


class SolidFrame(Protocol):
    """Material coupling may advance a whole frame only."""

    def advance(self, sweeps: int, /) -> None: ...


class GridTransfer(Protocol):
    @property
    def transfer_in(self) -> tuple[Callable[[], object], ...]: ...
    @property
    def transfer_out(self) -> tuple[Callable[[], object], ...]: ...
    def finish_solve(self) -> None: ...


class RodMotion(Protocol):
    def assemble(self) -> None: ...
    def feedback(self, force: gpu.Tensor, /) -> None: ...
    def _check_bindings(self) -> None: ...


class FluidMotion(Protocol):
    def sync_boundary(self) -> None: ...
    def _record(self) -> None: ...
    def _feedback(self, force: gpu.Tensor, /) -> None: ...
    def _reset_fields(self) -> None: ...
    def _acquire(self, *, resetting: bool = False) -> None: ...
