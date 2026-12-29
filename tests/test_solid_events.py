from dataclasses import replace

import numpy as np
import pytest
from solver_helpers import grid_sim

from enjade import CosseratMaterial
from enjade.model.particles import MPMAlgo, MPMSettings, MPMSnow
from enjade.solver.rod import CudaRod

GRID = MPMSettings(nodes=17, spacing=.04, dt=.002, gravity=(0, 0, 0))


def test_sorted_stencils(force_transfer):
    rng = np.random.default_rng(712)
    x = rng.uniform(0.2, 0.32, (1207, 3))
    v = (x - 0.26) * [-1.25, 0.2, 0.41]

    def solve(sort):
        force_transfer(sort)
        cfg = replace(GRID, nodes=33, spacing=0.016, boundary=1, active_node_capacity=2700)
        m = MPMAlgo(x, 0.008**3, v, settings=cfg, material=MPMSnow(hardening=5.0))
        s = grid_sim(m)
        s.enable_graph()
        for _ in range(14):
            s.step()
        m.check()
        return m.x.numpy(), m.F.numpy(), m.plastic_volume.numpy()

    direct = solve(False)
    sorted_result = solve(True)
    for a, b, tol in zip(direct, sorted_result, [2e-5, 6e-4, 6e-4]):
        np.testing.assert_allclose(a, b, atol=tol)


def test_rod_plane_storage():
    q = np.linspace([0, 0, 0.04], [0.2, 0, 0.04], 21)
    r = CosseratMaterial().create_rod(q)
    s = CudaRod(r, 0.002, ground=True)
    ph = s.simulation.world.plane_history
    for _ in range(62):
        s.step()
    s.download()
    assert np.any(ph.state.numpy())
    current = s.simulation.worlds[0].plane_history
    for key in ("active", "state", "depth", "previous_normals"):
        assert getattr(current, key).data_ptr() == getattr(ph, key).data_ptr()
    s.step()
    s.download()


@pytest.mark.parametrize("size", [16, 23, 32])
def test_rod_precision(size):
    rng = np.random.default_rng(1085)
    q = np.linspace([0.0, 0.0, 0.1], [0.15, 0.0, 0.1], size)
    f = rng.normal(size=(3 * size, 3)) * 0.003
    torque = rng.normal(size=f.shape) * 0.00008
    states = []
    for mixed in (False, True):
        rods = [CosseratMaterial().create_rod(q + [0, 0.04 * i, 0], pinned=[0]) for i in range(3)]
        system = CudaRod(rods, 0.002, iterations=8, mixed_precision=mixed)
        system.set_load(forces=f, torques=torque)
        for _ in range(25):
            system.step()
        system.download()
        states.append(system.nodes.numpy())
    np.testing.assert_allclose(*states, atol=2e-6, rtol=2e-5)
