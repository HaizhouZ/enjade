"""Plane response on an embedded liquid sample for FB and minmap."""
import numpy as np
from enjade.model.particles import MPMAlgo, MPMLiquid, MPMSettings
from enjade.model.scene import Model, ContactSettings
from enjade.solver.runtime import Simulation, SimulationCfg


def run(form, plane):
    settings = MPMSettings(nodes=8, spacing=.1, boundary=1, dt=1/240,
                           gravity=(0,0,0), sweeps=8)
    mpm = MPMAlgo([[.35,.35,.301]], [0.001], [[0,0,-.5]],
                  material=MPMLiquid(), settings=settings)
    model = Model.mesh([], planes=[(0,0,1,.3)] if plane else [],
                       contact=ContactSettings(normal_form=form, radius=0,
                                               margin=.02, friction=0), mpm=mpm)
    sim = Simulation(model, cfg=SimulationCfg(dt=settings.dt, gravity=settings.gravity, sweeps=settings.sweeps))
    sim.step()
    forces = sim.worlds[0].contact_snapshot()["lam"]
    return mpm.snapshot()["x"][0].copy(), forces


def test_plane_complementarity():
    for form in ("fb", "minmap"):
        (free, _), (constrained, forces) = run(form, False), run(form, True)
        assert np.isfinite(constrained).all()
        assert len(forces) and np.max(forces[:, 2]) > 0, (form, forces)
        assert constrained[2] > free[2] + 1e-5, (form, free, constrained)
        assert constrained[2] >= .3 - 1e-5, (form, constrained)
        print(f"PASS {form}: free z={free[2]:.8f}, plane z={constrained[2]:.8f}")
