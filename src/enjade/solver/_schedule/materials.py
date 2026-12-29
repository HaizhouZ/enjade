"""Schedule material work around the shared solid sweep and frame clock."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from enjade.common import runtime as gpu

if TYPE_CHECKING:
    from .contracts import SolidFrame


def bind_solid(sim, rod, editable, controller):
    """Only fixed walls without section state can use the device frame loop."""
    if rod is not None:
        return None
    if not editable:
        return sim.capture_run(controller=controller)
    if sim.graph is None:
        sim.enable_graph()
    return None


def bind_resident(solver):
    """Resolve domain data once, after the active grid and rod sections exist."""
    from dataclasses import replace

    from ..pcg_step import ResidentOperands

    op = solver.assembly
    w = op.world
    rod = w.rod
    if rod is None and not op.data.is_mpm:
        return
    operands = ResidentOperands()
    if rod is not None:
        operands = replace(
            operands, chain=(rod.matrix, rod.work, rod.lever, rod.status),
            sections=(rod.n, rod.k, rod.chain.cached, rod.chain.longest),
            precision=32 if rod.chain.mixed else 64,
        )
    if op.data.is_mpm:
        grid = op.solid_grid
        a = grid.args
        operands = replace(
            operands,
            fields=(grid.cells, grid.tangent, w.integers, op.mpm.status, w.scalars,
                    op.contact_history.control, op.contact_history.rows, op.grid.mapped,
                    op.contact_inputs, op.data.mpm_weights),
            settings=(a.cap, a.embedded, a.grid_only, a.surface, a.sparse,
                      a.contact_cap, a.stride),
            dt=a.dt,
        )
    solver.pcg.bind_resident(operands)


def bind_rod(sim, index, rod):
    solver = sim._solvers[index]
    op = solver.assembly
    rod._bind(sim.worlds[index], op.data.rhs, op.grid.layout if op.data.is_mpm else None)
    bind_resident(solver)


def bind_checkpoint(sim, index, flow):
    if flow.guess is not None:
        from ..episode import StepCheckpoint

        flow.checkpoint = StepCheckpoint(
            sim, flow.x, flow.v, flow.lag, flow.stats,
            flow.solid.state if flow.solid is not None else None, flow.warm, flow.air,
            index=index,
        )


def bind_world(sim, index):
    """Bind material storage to an already prepared solid world."""
    w = sim.worlds[index]
    model = w.model
    if model.strands:
        from ..rod import RodState

        rod = RodState(
            model.strands,
            sim.dt,
            contact=True,
            mesh=model.fem_source,
            obstacles=model.bodies,
            joints=model.joints,
            mesh_gravity=sim.gravity,
            _packed=model,
            _planes=model.planes,
            _contact=model.contact,
        )
        bind_rod(sim, index, rod)
        rod.set_load(gravity=sim.gravity)
    if model.bonded is not None:
        layer = model.bonded
        layer.rebind(w)
        layer._peak = layer._device.peak
        w.bonds = layer
    if model.fluid is not None:
        from ..stflip import FlowState

        f = model.fluid
        v = np.zeros_like(f.positions) if f.velocities is None else f.velocities
        if w.has_solid and abs(sim.dt - f.settings.dt) > 1e-8:
            raise ValueError("Use one world with the same time step")
        w.flow = FlowState(f.positions, v, f.settings, w)
        bind_checkpoint(sim, index, w.flow)


def advance_frame(sim, world, solver: SolidFrame | None) -> None:
    """One world clock, shared by eager stepping and both graph recorders."""
    if solver is None:
        world.flow._record()
    elif world.flow is None:
        solver.advance(sim.sweeps)
    else:
        advance_coupled(sim, world.rod, world.flow, solve=lambda: solver.advance(sim.sweeps))


def _solid(sim, rod, run=None, trial=False):
    if rod is not None:
        rod.graph.replay()
        rod._set_frame(rod.frames + 1)
    elif run is not None:
        run.launch(1)
    elif trial:
        sim.graph.replay()
    else:
        return sim.step()


def reset(sim, *, rod=None, flow=None, bonds=None):
    if flow is not None:
        flow._acquire(resetting=True)
    if rod is not None and sim is not None and sim.device_run is not None:
        raise RuntimeError("Device graph owns the rod contact simulation")
    if flow is not None and flow.solid is not None:
        flow.solid.reset()
    elif sim is not None and sim.worlds:
        sim.reset()
        if flow is not None and not flow._current():
            flow._bind_solid(sim.world)
            flow._allocate_grid(sim.world)
            flow._bind_step(sim)
    if rod is not None and sim is None:
        rod._commands.zero_()
        rod.load.copy_(rod._gravity_load)
        rod.nodes.copy_(rod.initial)
        rod.rest.copy_(rod.original)
        rod.status.zero_()
        rod._set_frame(0)
    if flow is not None:
        if rod is not None:
            flow._rod_frame = rod.frames
        flow._reset_fields()
    if bonds is not None:
        bonds._peak = bonds._device.peak.zero_().clone()


def advance(sim, *, rod=None, flow=None, bonds=None, external=0.0):
    if bonds is not None:
        # Evaluate trial tractions without committing damage on a rejected step.
        world = bonds.bound
        span = world.model.material_slice("fem")
        x, force = world.position_data[span], world.force[span]
        saved = bonds._previous
        device = bonds._device
        if not isinstance(bonds._peak, gpu.Tensor):
            bonds._peak = gpu.tensor(bonds._peak, dtype="float64")
        device.peak.copy_(bonds._peak)
        saved.copy_(force)
        try:
            device.evaluate(bonds.law, x, force, external)
            advance_coupled(sim, rod, flow)
            if rod is not None and flow is None:
                rod.check()
        except gpu.CudaExecutionError as error:
            world._access.record_failure("FEM load assembly", error)
            raise
        finally:
            if not world._access.failure:
                force.copy_(saved)
        device.evaluate(bonds.law, x)
        bonds._peak.copy_(device.peak)
        return
    return advance_coupled(sim, rod, flow)


def advance_coupled(sim, rod, flow, *, solve=None):
    if flow is None:
        return _solid(sim, rod)

    if solve is None:
        flow._acquire()
    if flow.world is None:
        flow.handle.replay()
        return
    flow.sync_boundary()
    flow.prev.copy_(flow.now)
    if flow.checkpoint:
        flow.checkpoint.save()
        flow.guess.zero_()
    if flow.iteration is not None:
        flow.iteration.zero_()

    def iteration(retry, trial=False):
        if retry:
            flow.checkpoint.restore()
            flow._feedback(flow.guess)
        if solve is None:
            _solid(sim, rod, flow.solid, trial)
            if rod is not None:
                flow._rod_frame = rod.frames
            flow.handle.replay()
        else:
            solve()
            flow._record()

    if (
        flow.iteration is not None
        and solve is not None
        and gpu.is_current_stream_capturing()
    ):
        iteration(False)
        with gpu.conditional(
            gpu.ConditionalMode.WHILE, flow.iter_stream, flow._residual
        ) as handle:
            iteration(True)
            flow._residual(handle)
    else:
        final = False
        for k in range(flow.settings.coupling_iterations):
            trial = not final and k + 1 < flow.settings.coupling_iterations
            iteration(k > 0, trial)
            if solve is None:
                flow._iterations = k + 1
            if flow.iteration is not None:
                flow._residual(0)
                if not trial:
                    break
                if flow.last_relative_residual <= flow.settings.coupling_tolerance:
                    if flow.solid or solve is not None:
                        break
                    final = True
    # The predictor already consumed the previous guess. Only the
    # unconsumed residual remains to balance total momentum.
    flow._feedback(flow.residual if flow.checkpoint else flow.impulse)
