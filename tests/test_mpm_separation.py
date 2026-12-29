"""A shared MPM grid exchanges momentum only over the current stencil."""

import numpy as np
import pytest
from solver_helpers import grid_sim

from enjade.model.particles import MPMAlgo, MPMClay, MPMSettings, MPMSnow


@pytest.mark.parametrize("law", [MPMClay(), MPMSnow()])
def test_shared_grid_separation(law):
    cfg = MPMSettings(nodes=17, spacing=.02, dt=.001, gravity=(0, 0, 0))
    velocity = np.array([[-1., 0, 0], [1., 0, 0]])
    for gap in (.01, .1):
        x = .16 + velocity * (gap / 2)
        m = MPMAlgo(x, .008**3, velocity, material=law, settings=cfg)
        sim = grid_sim(m)
        sim.enable_graph()
        sim.step()
        v = m.v.numpy()
        np.testing.assert_allclose(v.sum(axis=0), 0., atol=2e-5)
        if gap < cfg.spacing:
            assert 0 < v[1, 0] < 1
        else:
            np.testing.assert_allclose(v, velocity, atol=2e-5)

    # Let an initially overlapping pair leave one another's support in a
    # single graph replay sequence. No label assignment or topology edit.
    m = MPMAlgo(.16 + velocity * .019, .008**3, velocity * 6, material=law, settings=cfg)
    sim = grid_sim(m)
    sim.enable_graph()
    for _ in range(5):
        sim.step()
    left, right = m.x.numpy()[:, 0]
    assert right - left > 3 * cfg.spacing
    np.testing.assert_allclose(m.v.numpy().sum(axis=0), 0., atol=1e-4)
    assert sim.topology.counts()["mpm"] == 1
