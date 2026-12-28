"""Shared scene setup for the MPM examples."""

import json
from types import SimpleNamespace
import numpy as np

from enjade.model.particles import MPMSettings
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg


def fill_sack(mesh, q, fill, shell, contact):
    import trimesh

    q = q[mesh.contains(q)]
    _, distance, _ = trimesh.proximity.closest_point(mesh, q)
    # Preserve the fill volume. Removing wall samples increases each remaining
    # particle's rest volume, so its DAT radius must be recomputed as well.
    while len(q):
        radius = MPMSettings.particle_radius_ratio * np.cbrt(fill / len(q))
        inside = distance > radius + 0.5 * shell.thickness + contact.radius
        if inside.all():
            break
        q, distance = q[inside], distance[inside]
    else:
        raise ValueError("No sand samples fit inside the sack with contact clearance")
    volumes = np.full(len(q), fill / len(q))
    return q, volumes


def make_mpm_scene(mpm, *, fem, bodies, contact, inner, joints=None):
    model = fem.with_bodies(bodies, joints=joints)
    model.contact = contact
    model.add_mpm(mpm)
    cfg = mpm.settings
    simulation = Simulation(
        model,
        cfg=SimulationCfg(
            dt=cfg.dt,
            gravity=cfg.gravity,
            sweeps=cfg.sweeps,
            solver=SolverSettings(inner=inner),
        ),
    )
    world = simulation.worlds[0]
    return SimpleNamespace(
        simulation=simulation,
        world=world,
        fem_positions=world.position_data[
            mpm.fem_offset : mpm.fem_offset + mpm.fem_count
        ],
    )


def save_scene_inputs(output, meta, bodies):
    (output / "run.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        output / "geometry.npz",
        **{f"vertices_{i}": b.points for i, b in enumerate(bodies)},
        **{f"faces_{i}": b.triangles for i, b in enumerate(bodies)},
    )
