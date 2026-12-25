"""One host-stepped owner for a deformable mesh, Cosserat rods and MPM."""

import numpy as np

from enjade.model.cohesion import BondedSheets
from enjade.model.scene import Model
from enjade.model.topology import Topology
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


class SolidSystem:
    """One SI solid world. Advance, reset and edit through this object.

    FEM accepts a Model or BondedSheets. Supply unbound MPM particles and
    optionally (vertices, triangles) for a closed collision surface. A rod
    may be a strand or a sequence of strands with the same section material.
    """

    def __init__(
        self,
        *,
        fem=None,
        rod=None,
        mpm=None,
        mpm_surface=None,
        dt=None,
        gravity=None,
        sweeps=None,
        inner=5,
        obstacles=(),
        joints=(),
        ground=False,
    ):
        if fem is None and rod is None and mpm is None:
            raise ValueError("Supply at least one solid component")
        self.bonds = fem if isinstance(fem, BondedSheets) else None
        mesh = self.bonds.model if self.bonds is not None else fem
        if mesh is not None:
            if not isinstance(mesh, Model) or mesh.length_unit != "m":
                raise ValueError("Supply an SI Model or BondedSheets")
            if mesh.surface_pairs is not None and self.bonds is None:
                raise ValueError(
                    "Pass BondedSheets directly to retain the interface law"
                )
            if mesh.mpm is not None:
                raise ValueError("Pass unbound particles as mpm, separately from fem")
        if mpm_surface is not None and (mpm is None or len(mpm_surface) != 2):
            raise ValueError("Supply MPM particles and a (vertices, triangles) surface")
        surface = (None, None) if mpm_surface is None else mpm_surface
        defaults = mpm.settings if mpm is not None else SimulationCfg()
        dt = defaults.dt if dt is None else dt
        sweeps = defaults.sweeps if sweeps is None else sweeps
        if gravity is None:
            gravity = (
                defaults.gravity if defaults.gravity is not None else (0, 0, -9.81)
            )
        gravity = np.asarray(gravity, dtype=float)
        if gravity.shape != (3,) or not np.isfinite(gravity).all():
            raise ValueError("Gravity requires three finite components")
        if mpm is not None and (
            dt != defaults.dt
            or not np.allclose(gravity, defaults.gravity, rtol=0, atol=1.0e-9)
        ):
            raise ValueError("Solid system and MPM require the same dt and gravity")
        if joints and not obstacles:
            raise ValueError("Provide obstacles for the joints")
        if ground and mesh is not None and len(mesh.planes):
            raise ValueError("Use ground or mesh planes, not both")
        self.rod = None
        if rod is not None:
            from enjade.solver.rod import CudaRod

            self.rod = CudaRod(
                rod,
                dt,
                contact=True,
                mesh=mesh,
                mpm_skin=None if mpm is None else (mpm, *surface),
                mesh_gravity=gravity,
                sweeps=sweeps,
                inner=inner,
                obstacles=obstacles,
                joints=joints,
                ground=ground,
            )
            self.rod.set_load(gravity=gravity)
            self.owner = self.rod
        else:
            if mesh is None:
                mesh = Model.mesh(
                    [],
                    bodies=obstacles,
                    joints=joints or None,
                    planes=[[0, 0, 1, 0]] if ground else (),
                    mpm=mpm,
                    mpm_surface_vertices=surface[0],
                    mpm_surface_triangles=surface[1],
                )
            else:
                if obstacles:
                    mesh = mesh.with_bodies(obstacles, joints=joints)
                elif mpm is not None or ground:
                    mesh = mesh.clone()
                if ground:
                    from enjade.common import runtime as gpu

                    mesh.planes = gpu.tensor([[0, 0, 1, 0]], dtype="float32")
                if mpm is not None:
                    mesh.add_mpm(mpm, *surface)
            solver = (
                SolverSettings.mesh_hybrid(inner=inner)
                if mesh.joints
                else SolverSettings(inner=inner)
            )
            cfg = SimulationCfg(
                dt=dt, gravity=tuple(gravity), sweeps=sweeps, solver=solver
            )
            self.owner = Simulation(mesh, cfg=cfg)
            self.owner.enable_graph()
        if self.bonds is not None:
            self.bonds.rebind(self.owner)
        self.topology = Topology(self)
        self._origin = self.simulation.time

    @property
    def simulation(self):
        """Current native simulation. Topology edits can replace it."""
        return self.rod.simulation if self.rod is not None else self.owner

    @property
    def world(self):
        return self.simulation.world

    @property
    def mpm(self):
        return self.world.model.mpm

    @property
    def time(self):
        """Elapsed seconds since this system's last reset."""
        return self.simulation.time - self._origin

    def _state(self, material, velocity):
        if material == "rod" and self.rod is not None:
            self.rod.check()
            cols = slice(12, 15) if velocity else slice(0, 3)
            return self.rod.nodes[:, cols].numpy()
        w = self.world
        w._access.acquire()
        if material == "mpm" and self.mpm is not None:
            return (self.mpm.v if velocity else self.mpm.x).numpy()
        if material == "fem":
            data = w.velocity if velocity else w.position_data
            return data[w._command_span(material)].numpy()
        raise ValueError(f"No {material!r} component")

    def positions(self, material):
        """Return material nodes or particles, excluding the grid and contact proxies."""
        return self._state(material, False)

    def velocities(self, material):
        """Return linear velocities in the same order as positions."""
        return self._state(material, True)

    def set_forces(self, forces, *, material):
        """Replace material point loads without changing torques or gravity."""
        if material == "rod" and self.rod is not None:
            self.rod.set_load(
                forces=forces, torques=self.rod.torques, gravity=self.rod.gravity
            )
        elif material == "fem":
            self.world.set_forces(forces, material=material)
        else:
            raise ValueError(
                "Point loads require independent FEM nodes or rod sections"
            )

    def step(self, *, interface_backend=None):
        """Advance all components once and check the accepted state."""
        if self.bonds is not None:
            self.bonds.step(self.owner, backend=interface_backend)
        else:
            if interface_backend is not None:
                raise ValueError("An interface backend requires BondedSheets")
            self.owner.step()
            if self.rod is not None:
                self.rod.check()
        if self.mpm is not None:
            self.mpm.check()

    def reset(self):
        """Reset on the current topology, keeping the editor's event log."""
        if self.bonds is not None:
            self.bonds.reset(self.owner)
        elif self.rod is not None:
            self.rod.reset()
        else:
            self.owner.reset([0])
        self._origin = self.simulation.time
