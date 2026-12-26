"""Route topology edits and record events only after successful publication."""

from dataclasses import dataclass

import numpy as np

from enjade.model.topology_change import commit
from enjade.solver.lifecycle import ordered


@dataclass(frozen=True)
class TopologyEvent:
    operation: str
    index: int
    before: int
    after: int
    material: str = "fem"
    env_id: int = 0


class Topology:
    """Edit a Simulation or CudaRod between steps, recording committed edits.

    env_id addresses a world, strand selects a rod within that world.
    The legacy index selects a strand for rod edits and a world otherwise.
    """

    def __init__(self, system, *, _dependent=None):
        from enjade.solver.runtime import Simulation

        self._dependent = _dependent
        if isinstance(system, Simulation):
            self.sim, self.rod = system, None
        else:
            from enjade.solver.rod import CudaRod

            if not isinstance(system, CudaRod):
                raise TypeError("Expected a Simulation or CudaRod")
            self.sim, self.rod = system.simulation, system
        self.events = self.sim._topology_events if self.sim is not None else []

    def counts(self, index=0):
        """Return current topology sizes for an environment."""
        if self.sim is None:
            if index != 0:
                raise IndexError(index)
            return {"rod": len(self.rod.rods)}
        return self.sim.worlds[index].topology

    @property
    def _access(self):
        return (self.sim or self.rod)._access

    @ordered
    def _apply(self, op, index, material, *args, env_id=None, strand=None, recapture=True, **kwargs):
        sim = self.sim
        if material is None:
            counts = self.counts(0 if env_id is None else env_id)
            material = "rod" if "rod" in counts else "fem" if "fem" in counts else "mpm"
        if strand is not None and material != "rod":
            raise ValueError("strand requires a rod edit")
        if env_id is None:
            env_id = 0 if material == "rod" else index
        if not isinstance(env_id, (int, np.integer)) or not 0 <= env_id < (sim.num_envs if sim else 1):
            raise IndexError(env_id)
        if self.rod is not None and env_id != 0:
            raise IndexError(env_id)
        world = sim.worlds[env_id] if sim is not None else None
        rod = self.rod or (world.rod if world is not None else None)
        index = (strand if strand is not None else index) if material == "rod" else env_id
        counts = self.counts(env_id)
        if material not in ("mpm", "fem", "rod") or material not in counts:
            raise ValueError("Select an existing rod, mpm or fem component")
        if sim is not None:
            if world.flow is not None:
                if not world.flow.settings.dynamic_topology:
                    raise RuntimeError("Enable dynamic_topology when binding the wall")
                world.flow.check()
            if sim.device_run is not None:
                raise RuntimeError("Finish the captured run before changing topology")
            if sim.failed:
                raise RuntimeError("Reset a failed simulation before cutting")
            if self.rod is None and world.model.rod_sections is not None and not world.model.strands:
                raise ValueError("Edit a rod bundle through Topology(rod)")
        if material == "rod":
            if index is not None and not 0 <= index < len(rod.rods):
                raise IndexError(index)
            if op == "fracture" and args[0] is None:
                raise ValueError("A rod requires a tensile strain threshold")
        if rod and not recapture:
            raise ValueError("CUDA rod edits require graph recapture")
        if rod:
            rod.download()
        before = counts[material]
        if material == "rod":
            plan = {
                "cut": rod._plan_blade,
                "split": rod._plan_cut,
                "fracture": rod._plan_fracture,
            }[op]
            change = plan(*args, strand=index, **kwargs)
            if op == "fracture":
                index, change = change
        else:
            change = world._plan_topology(op, material, *args, **kwargs)
        if change is None:
            return None
        if change.material != material:
            raise ValueError("Topology change targets a different material")
        result = commit(
            sim,
            env_id,
            change,
            strand=index,
            rod=rod,
            dependent=self._dependent,
            recapture=recapture,
        )
        self.events.append(TopologyEvent(op, index, before, self.counts(env_id)[material], material, env_id))
        return result

    def cut(self, point, normal, *, index=0, radius=np.inf, end=None, material=None, **kwargs):
        """Cut with a plane or disk. Pass end to sweep a disk in its plane."""
        return self._apply(
            "cut",
            index,
            material,
            point,
            normal,
            radius=radius,
            end=end,
            **kwargs,
        )

    def fracture(self, critical_strain=None, *, index=0, material=None, **kwargs):
        """Select the most overloaded feasible crack in the accepted state."""
        return self._apply("fracture", index, material, critical_strain, **kwargs)

    def tear(self, critical_strain=None, *, index=0, material="fem", **kwargs):
        """Advance a shell crack by fiber strain or fracture energy."""
        if material != "fem":
            raise ValueError("Tear requires an FEM shell. Use fracture for rods or MPM.")
        return self._apply("tear", index, material, critical_strain, **kwargs)
