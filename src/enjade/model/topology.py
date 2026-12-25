"""Route topology edits and record events only after successful publication."""

from dataclasses import dataclass

import numpy as np

from enjade.model import fem_cut, mpm_cut
from enjade.model.topology_change import commit
from enjade.solver.lifecycle import ordered


@dataclass(frozen=True)
class TopologyEvent:
    operation: str
    index: int
    before: int
    after: int
    material: str = "fem"


class Topology:
    """Edit a Simulation or CudaRod between steps, recording committed edits.

    A rod blade cuts the first intersection along its stroke, breaking
    ties by distance to the center. Each call edits one strand. The index selects the simulation world or the rod strand.
    """

    def __init__(self, system, *, _dependent=None):
        from enjade.solver.runtime import Simulation
        from enjade.solver.solids import SolidSystem

        self._dependent = _dependent
        if isinstance(system, SolidSystem):
            self._dependent = system.bonds
            system = system.owner
        self.system = system
        self.rod = not isinstance(system, Simulation)
        if self.rod:
            from enjade.solver.rod import CudaRod

            if not isinstance(system, CudaRod):
                raise TypeError("Expected a Simulation, CudaRod or SolidSystem")
        self.events = []

    def _route(self, index, material):
        if not self.rod:
            if material not in (None, "mpm", "fem"):
                raise ValueError("Select an existing mpm or fem component")
            m = self.system.worlds[index].model.mpm
            if material == "mpm" and m is None:
                raise ValueError("Select an existing mpm or fem component")
            return material or ("mpm" if m is not None and not m.fem_count else "fem")
        if self.system.simulation is not None and self.system.simulation.device_run is not None:
            raise RuntimeError("Finish the captured run before changing topology")
        if material in (None, "rod"):
            if not 0 <= index < len(self.system.rods):
                raise IndexError(index)
            return "rod"
        if index != 0:
            raise IndexError("A rod bundle has one coupled world at index 0")
        key = {"mpm": "mpm_skin", "fem": "mesh"}.get(material)
        if key is None or self.system._options[key] is None:
            raise ValueError("Select an existing rod, fem or mpm component")
        return material

    def _count(self, index, material):
        if material == "rod":
            return len(self.system.rods)
        sim = self.system.simulation if self.rod else self.system
        model = sim.worlds[index].model
        m = model.mpm
        if material == "mpm":
            if m is None:
                raise ValueError("No MPM component")
            return m.fragment_count
        span = model.material_slice("fem")
        return span.stop - span.start

    @property
    def _access(self):
        return self.system._access

    @ordered
    def _apply(self, op, index, material, *args, recapture=True, **kwargs):
        rod = self.system if self.rod else None
        sim = rod.simulation if self.rod else self.system
        if sim is not None:
            # A strand split builds a separate owner. Captures on the old
            # simulation stay intact and detect the owner change on use.
            if sim.device_run is not None and material != "rod":
                raise RuntimeError("Finish the captured run before changing topology")
            if sim.failed:
                raise RuntimeError("Reset a failed simulation before cutting")
            if not self.rod and getattr(sim.worlds[index].model, "rod_sections", None) is not None:
                raise ValueError("Edit a rod bundle through Topology(rod)")
        if self.rod and not recapture:
            raise ValueError("CUDA rod edits require graph recapture")
        if self.rod:
            rod.download()
        before = self._count(index, material)
        if material == "rod":
            plan = {
                "cut": rod._plan_blade,
                "split": rod._plan_cut,
                "fracture": rod._plan_fracture,
            }[op]
            change = plan(*args, strand=index, **kwargs)
        elif material == "mpm":
            plan = {"cut": mpm_cut.plan_cut, "fracture": mpm_cut.plan_fracture}[op]
            change = plan(sim.worlds[index], *args, **kwargs)
        else:
            world = sim.worlds[index]
            plan = {
                "cut": fem_cut.plan_cut,
                "fracture": fem_cut.plan_fracture,
                "tear": fem_cut.plan_tear,
            }[op]
            change = plan(world, fem_cut.mesh_region(world, rod), *args, **kwargs)
        if change is None:
            return None
        if change.material != material:
            raise ValueError("Topology change targets a different material")
        result = commit(
            sim,
            0 if self.rod else index,
            change,
            rod=rod,
            dependent=self._dependent,
            recapture=recapture,
        )
        self.events.append(TopologyEvent(op, index, before, self._count(index, material), material))
        return result

    def cut(self, point, normal, *, index=0, radius=np.inf, end=None, material=None, **kwargs):
        """Cut with a plane or disk. Pass end to sweep a disk in its plane."""
        return self._apply(
            "cut",
            index,
            self._route(index, material),
            point,
            normal,
            radius=radius,
            end=end,
            **kwargs,
        )

    def fracture(self, critical_strain=None, *, index=0, material=None, **kwargs):
        """Select the most overloaded feasible crack in the accepted state."""
        material = self._route(index, material)
        if material == "rod" and critical_strain is None:
            raise ValueError("A rod requires a tensile strain threshold")
        return self._apply("fracture", index, material, critical_strain, **kwargs)

    def tear(self, critical_strain=None, *, index=0, material="fem", **kwargs):
        """Advance a shell crack by fiber strain or fracture energy."""
        if material != "fem":
            raise ValueError("Tear requires an FEM shell. Use fracture for rods or MPM.")
        return self._apply("tear", index, self._route(index, material), critical_strain, **kwargs)
