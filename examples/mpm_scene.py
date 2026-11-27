"""Shared scene setup for the MPM examples."""
from types import SimpleNamespace
import numpy as np
from vertex_lab.model.scene import Model
from vertex_lab.solver.runtime import Simulation, SolverSettings


def make_mpm_scene(mpm, *, fem=None, bodies=(), joints=(), contact=None, inner=5):
    if fem is None:
        model = Model.mesh([], bodies=bodies, joints=joints, contact=contact, mpm=mpm)
    else:
        model = fem.with_bodies(bodies, joints=joints) if bodies else fem.clone()
        if contact is not None:
            model.contact = contact
        model.add_mpm(mpm)
    cfg = mpm.settings
    simulation = Simulation([model], dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps,
                            solver_options=SolverSettings(inner=inner))
    world = simulation.worlds[0]
    return SimpleNamespace(
        simulation=simulation, world=world, surface=mpm.surface,
        surface_positions=mpm.embedding_state.positions,
        fem_positions=world.position_data[mpm.fem_offset:mpm.fem_offset + mpm.fem_count],
        surface_triangles=np.empty((0, 3), dtype=np.int32),
    )
