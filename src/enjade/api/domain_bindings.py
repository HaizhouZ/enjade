"""Schedule material work around the shared solid sweep and frame clock."""

from __future__ import annotations

from copy import copy, deepcopy
from typing import TYPE_CHECKING

import numpy as np

from enjade.backend import runtime as gpu
from enjade.core.contracts import Interaction
from enjade.core.fields.spec import Field
from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo

if TYPE_CHECKING:
    from enjade.api.fluid import STFLIP
    from enjade.api.simulation import Simulation
    from enjade.api.world import World
    from enjade.backend.runtime import Tensor
    from enjade.domains.fem.rod import RodState
    from enjade.domains.fluid.stflip import FlowState
    from enjade.execution.dual_state_step import DualStateSolve


def bind_resident(solver: DualStateSolve, w: World[Tensor]):
    """Resolve domain data once, after the active grid and rod sections exist."""
    from dataclasses import replace

    from enjade.solver.pcg.pcg_step import ResidentOperands

    op = solver.assembly
    rod = w.rod
    solver.section = rod
    if rod is None and not op.data.is_mpm:
        return
    operands = ResidentOperands()
    if rod is not None:
        operands = replace(
            operands,
            chain=(rod.matrix, rod.work, rod.lever, rod.status),
            sections=(rod.n, rod.k, rod.chain.cached, rod.chain.longest),
            precision=32 if rod.chain.mixed else 64,
        )
    if op.data.is_mpm:
        assert isinstance(op, MPMAssemblyAlgo)
        grid = op.solid_grid
        m = op.mpm
        operands = replace(
            operands,
            fields=(
                grid.cells,
                grid.tangent,
                w.integers,
                m.status,
                w.scalars,
                grid.pressure,
                grid.pressure_count,
            ),
            settings=(m.nodes, m.surface, grid.grid_only, grid.sparse, grid.shell_rows),
            dt=m.settings.dt,
        )
    solver.pcg.bind_resident(operands)


def bind_rod(sim: Simulation, index: int, rod: RodState):
    solver = sim.execution.solvers[index]
    op = solver.assembly

    w = sim.worlds[index]
    start = rod.offset
    triangles = w.model.data.tri_indices
    assert isinstance(triangles, gpu.Tensor)
    rod.bind(
        generation=w.domain_generation,
        budget=w.mesh_budget,
        access=w.stream_order,
        status=w.count,
        triangles=triangles,
        q=w.position_data[start:],
        vel=w.velocity[start:],
        gravity=w.gravity,
        inertia=w.scalars[int(w.header[Field.inertia]) + 3 * start :],
        rhs=op.data.rhs,
        layout=op.grid.layout if isinstance(op, MPMAssemblyAlgo) else None,
    )
    w.rod = rod
    bind_resident(solver, w)


def bind_checkpoint(sim: Simulation | None, index: int, flow: STFLIP | FlowState):
    if flow.guess is not None:
        from enjade.execution.episode import StepCheckpoint

        assert sim is not None
        flow.checkpoint = StepCheckpoint(
            sim,
            flow.x,
            flow.v,
            flow.lag,
            flow.stats,
            flow.solid.state if flow.solid is not None else None,
            flow.warm,
            flow.air,
            index=index,
        )


def bind_world(sim: Simulation, index: int):
    """Bind material storage to an already prepared solid world."""
    w = sim.worlds[index]
    from enjade.core.domain import Generation

    w.domain_generation = Generation()
    model = w.model
    if w.rod is not None:
        rod = copy(w.rod)
        rod.chain = copy(rod.chain)
        bind_rod(sim, index, rod)
    elif model.strands:
        from enjade.domains.fem.rod import RodState

        rod = RodState(deepcopy(model.strands), sim.dt, _packed=model)
        bind_rod(sim, index, rod)
        rod.set_load(gravity=sim.gravity)
    if w.flow is not None:
        w.flow = w.flow.rebind(w)
    elif model.fluid is not None:
        from enjade.domains.fluid.stflip import FlowState

        f = model.fluid
        v = np.zeros_like(f.positions) if f.velocities is None else f.velocities
        if w.has_solid and abs(sim.dt - f.settings.dt) > 1e-8:
            raise ValueError("Use one world with the same time step")
        w.flow = FlowState(f.positions, v, f.settings, w)
    if w.flow is not None:
        bind_checkpoint(sim, index, w.flow)
    w.bind_domains()
    if w.has_solid:
        owner = sim.execution.solvers[index]
        assert isinstance(owner.contact, Interaction)
        interactions: list[Interaction] = [owner.contact]
        if owner.joint is not None:
            assert isinstance(owner.joint, Interaction)
            interactions.append(owner.joint)
        if w.flow is not None and w.flow.solid_positions is not None:
            from enjade.interactions.fluid_solid import FluidCoupling

            assert w.mesh_budget is not None
            interactions.append(FluidCoupling(w, w.flow, w.mesh_budget))
        w.interactions = tuple(interactions)
