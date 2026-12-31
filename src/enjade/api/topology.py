"""Read-only material topology."""

from __future__ import annotations

from typing import TYPE_CHECKING

from enjade.core.contracts import matches

if TYPE_CHECKING:
    from enjade.api.rod import CudaRod
    from enjade.api.simulation import Simulation


class Topology:
    """Read topology sizes for a simulation or a standalone rod."""

    def __init__(self, system: Simulation | CudaRod):
        from enjade.api.simulation import Simulation

        if isinstance(system, Simulation):
            self.sim, self.rod = system, None
        else:
            from enjade.api.rod import CudaRod

            if not matches(system, CudaRod):
                raise TypeError("Expected a Simulation or CudaRod")
            self.sim, self.rod = system.simulation, system

    def counts(self, index: int = 0):
        """Return current topology sizes for an environment."""
        if self.sim is None:
            if index != 0:
                raise IndexError(index)
            assert self.rod is not None
            return {"rod": len(self.rod.state.rods)}
        return self.sim.worlds[index].topology
