"""Query material topology. TODO: redesign damage after defining the local failure law."""


class Topology:
    """Read topology sizes for a simulation or a standalone rod."""

    def __init__(self, system):
        from enjade.solver.runtime import Simulation

        if isinstance(system, Simulation):
            self.sim, self.rod = system, None
        else:
            from enjade.solver.rod import CudaRod

            if not isinstance(system, CudaRod):
                raise TypeError("Expected a Simulation or CudaRod")
            self.sim, self.rod = system.simulation, system

    def counts(self, index=0):
        """Return current topology sizes for an environment."""
        if self.sim is None:
            if index != 0:
                raise IndexError(index)
            return {"rod": len(self.rod.rods)}
        return self.sim.worlds[index].topology


def rebind_geometry(sim, index, model=None, state=None, *, undo=None):
    """Rebind a changed storage layout, preserving the registered domains."""
    from copy import copy
    from dataclasses import replace
    from enjade.solver._schedule.materials import bind_checkpoint, bind_rod

    w = sim.worlds[index]
    if model is None:
        model = w.model
    # Stage host bindings privately until the solver and graph both succeed.
    rod, flow, bonds = copy(w.rod), w.flow, copy(w.bonds)
    if rod is not None:
        rod.chain = copy(rod.chain)

    def bind(current):
        if state is not None:
            current.target.copy_(state[2])
            current.force.copy_(state[3])
        if rod is not None:
            rod.offset = current.model.material_slice("rod").start
            bind_rod(sim, index, rod)
        if bonds is not None:
            bonds.rebind(current, undo=undo)
            current.bonds = current.model.bonded = bonds
            bonds._peak = bonds._device.peak
        if flow is not None:
            current.flow = flow._rebind(current, undo)
        if model.fem_spares:
            from enjade.model.fem_topology import FEMTopology

            current.fem_topology = FEMTopology(current, sim._solvers[index])
        sim._execution.bind_frames(sim, sim._solvers, edited=index)
        if flow is not None:
            bind_checkpoint(sim, index, current.flow)

    with sim._solver_update(index, migrate=bind, undo=undo,
                            recapture=state is not None and sim.graph is not None) as undo:
        w.cache_capacity = sim.cache_capacity
        initial = w.initial if state is None else (None, None)
        w._bind_geometry(model, *initial, sim.dt, sim.gravity, undo=undo)
        if state is not None:
            w.position_data.copy_(state[0])
            w.velocity.copy_(state[1])
            w.trial.copy_(state[0])
            w.anchor.copy_(state[0])
        sim.pcg_options = sim._effective_settings(replace(sim.requested_pcg_options))
