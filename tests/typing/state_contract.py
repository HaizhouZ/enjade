"""Static contract tests. Each expected error becomes a failure if mypy stops rejecting it."""
from collections.abc import Callable
from typing import assert_type

from mypy_extensions import Arg

from enjade.common import runtime as gpu
from enjade.common.state import Lifetime, StateRecord, binding_change, validate_layout
from enjade.model.cohesion import BondedSheets
from enjade.solver._schedule.contracts import (
    FluidMotion,
    GridTransfer,
    RodMotion,
    SolidFrame,
)
from enjade.solver.dual_state_step import DualStateSolve
from enjade.solver.pcg_step import PCGAlgo, ResidentOperands
from enjade.solver.rod import RodState
from enjade.solver.runtime import Simulation
from enjade.solver.stflip import FlowState
from enjade.solver.world import World


class MaterialSolver(RodState, PCGAlgo):  # type: ignore[misc]
    pass


class MaterialController(FlowState, Simulation):  # type: ignore[misc]
    pass


def check_managed_access(sim: Simulation) -> None:
    if sim.rod is not None:
        _ = sim.rod.simulation  # type: ignore[attr-defined]
        _ = sim.rod.pcg  # type: ignore[attr-defined]
    if sim.flow is not None:
        _ = sim.flow.simulation  # type: ignore[attr-defined]
        _ = sim.flow.pcg  # type: ignore[attr-defined]


class Counter:
    """Independent implementation with no base class and a typed snapshot."""

    def save_bindings(self) -> int:
        return 1

    def restore_bindings(self, saved: int) -> None:
        pass

    def validate_bindings(self) -> None:
        pass


class MissingRestore:
    def save_bindings(self) -> int:
        return 0

    def validate_bindings(self) -> None:
        pass


class WrongSnapshot(MissingRestore):
    def restore_bindings(self, saved: str) -> None:
        pass


class WrongSignature(MissingRestore):
    def restore_bindings(self, saved: int, extra: int) -> None:
        pass


class NoSnapshotArgument(MissingRestore):
    def restore_bindings(self) -> None:
        pass


class ValidLayout(StateRecord, lifetime=Lifetime.SOLVER):
    value: int


def check() -> None:
    with binding_change(Counter()):
        pass
    validate_layout(ValidLayout(), Lifetime.SOLVER)
    binding_change(NoSnapshotArgument())  # type: ignore[arg-type]
    binding_change(MissingRestore())  # type: ignore[arg-type]
    binding_change(WrongSnapshot())  # type: ignore[misc]
    binding_change(WrongSignature())  # type: ignore[arg-type]
    validate_layout(Counter(), Lifetime.SOLVER)  # type: ignore[arg-type]


def check_bound_materials(world: World, solver: DualStateSolve) -> None:
    # Check actual slot types, including replacements, without constructing a GPU world.
    _rod: RodMotion | None = world.rod
    _flow: FluidMotion | None = world.flow
    _grid: GridTransfer | None = solver._mpm


def check_pcg_boundary(solver: DualStateSolve) -> None:
    frame: SolidFrame = solver
    frame.advance(1)
    frame.pcg.solve()  # type: ignore[attr-defined]
    solver.pcg.solve()
    solver.pcg._solve()  # type: ignore[attr-defined]
    solver.pcg._submit_solve()  # type: ignore[attr-defined]


def check_slots(world: World, rod: RodState, flow: FlowState, bond: BondedSheets) -> None:
    assert_type(world.rod, RodState | None)
    assert_type(world.flow, FlowState | None)
    assert_type(world.bonds, BondedSheets | None)
    assert_type(rod.world, World[gpu.Tensor] | None)
    assert_type(flow.world, World[gpu.Tensor] | None)
    assert_type(flow.rod, RodState | None)
    assert_type(bond.bound, World[gpu.Tensor] | None)
    assert_type(PCGAlgo.bind_resident, Callable[[Arg(PCGAlgo, "self"), Arg(ResidentOperands, "operands")], None])
