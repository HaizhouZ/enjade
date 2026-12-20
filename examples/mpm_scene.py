"""Shared scene setup for the MPM examples."""
import json
from types import SimpleNamespace
import numpy as np
from enjade.model.scene import Model
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg


def make_mpm_scene(mpm, *, fem=None, bodies=(), joints=(), contact=None, inner=5):
    if fem is None:
        model = Model.mesh([], bodies=bodies, joints=joints, contact=contact, mpm=mpm)
    else:
        model = fem.with_bodies(bodies, joints=joints) if bodies else fem.clone()
        if contact is not None:
            model.contact = contact
        model.add_mpm(mpm)
    cfg = mpm.settings
    simulation = Simulation(model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps, solver=SolverSettings(inner=inner)))
    world = simulation.worlds[0]
    return SimpleNamespace(
        simulation=simulation, world=world, surface=mpm.surface,
        surface_positions=mpm.embedding_state.positions,
        fem_positions=world.position_data[mpm.fem_offset:mpm.fem_offset + mpm.fem_count],
        surface_triangles=np.empty((0, 3), dtype=np.int32),
    )


def save_scene_inputs(output, meta, bodies):
    (output / "run.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        output / "geometry.npz",
        **{f"vertices_{i}": b.points for i, b in enumerate(bodies)},
        **{f"faces_{i}": b.triangles for i, b in enumerate(bodies)},
    )
