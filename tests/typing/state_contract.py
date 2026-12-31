"""Static contract tests. Each expected error becomes a failure if mypy stops rejecting it."""

from typing import Protocol, assert_type

from enjade.api.simulation import Simulation
from enjade.api.world import World
from enjade.backend import runtime as gpu
from enjade.core.capabilities import (
    ContactStages,
    FluidBoundary,
    FluidMotion,
    GridTransfer,
    JointStages,
    RigidStages,
    RodMotion,
    SearchLayout,
    SolidFrame,
)
from enjade.core.state import Lifetime, StateRecord, binding_change, validate_layout
from enjade.domains.fem.rod import RodState
from enjade.domains.fluid.stflip import FlowState
from enjade.domains.rigid.rigid import RigidBodySystemAlgo
from enjade.execution.dual_state_step import DualStateSolve
from enjade.interactions.contact.runtime import ContactAlgo
from enjade.interactions.joint.joint_state import JointAlgo
from enjade.solver.pcg.pcg_step import PCGAlgo, ResidentOperands


class BindResident(Protocol):
    def __call__(self, operands: ResidentOperands) -> None: ...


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


def check_bound_materials(world: World[gpu.Tensor], solver: DualStateSolve) -> None:
    # Check actual slot types, including replacements, without constructing a GPU world.
    _rod: RodMotion | None = world.rod
    _flow: FluidMotion | None = world.flow
    _grid: GridTransfer | None = solver.mpm_assembly


def check_pcg_boundary(solver: DualStateSolve) -> None:
    frame: SolidFrame = solver
    frame.advance(1)
    frame.pcg.solve()  # type: ignore[attr-defined]
    solver.pcg.solve()
    solver.pcg._solve()  # type: ignore[attr-defined]
    solver.pcg._submit_solve()  # type: ignore[attr-defined]


def check_slots(
    world: World[gpu.Tensor], rod: RodState, flow: FlowState, rod_solver: PCGAlgo
) -> None:
    assert_type(world.rod, RodState | None)
    assert_type(world.flow, FlowState | None)
    from enjade.core.contracts import SampleProvider

    _rod_samples: SampleProvider = rod
    _fluid_samples: SampleProvider = flow
    _ = rod.world  # type: ignore[attr-defined]
    _ = flow.world  # type: ignore[attr-defined]
    _binder: BindResident = rod_solver.bind_resident


def check_owners(
    world: World[gpu.Tensor],
    body: RigidBodySystemAlgo,
    contact: ContactAlgo,
    joint: JointAlgo,
) -> None:
    _boundary: FluidBoundary = world
    _search: SearchLayout = world
    _body: RigidStages = body
    _contact: ContactStages = contact
    _joint: JointStages = joint
