"""Independent constitutive references and closed-system impulse balances."""
import numpy as np
import pytest
from hypothesis import example, given, settings, strategies as st

import enjade
from enjade import MPMAlgo, MPMCfg, MPMClay, MPMMaterial, MPMSnow, SceneCfg, Simulation, STFLIPCfg
from enjade.solver.stflip import STFLIP
from .scenes import fluid_settings, plate, solid, water


def grid_laws():
    # Discover the public constitutive family. Exercise non-default history parameters too.
    overrides = {MPMClay: dict(yield_strain=.015), MPMSnow: dict(hardening=5)}
    for name in enjade.__all__:
        cls = getattr(enjade, name)
        if isinstance(cls, type) and issubclass(cls, MPMMaterial):
            yield cls(**overrides.get(cls, {}))


@settings(max_examples=4, deadline=None)
@given(angle=st.floats(-np.pi, np.pi), reverse=st.booleans())
@example(angle=0., reverse=False)
def test_grid_constitutive_independence(angle, reverse):
    laws = list(grid_laws())
    assert len(laws) >= 2
    x = np.array([[.20, .2, .2], [.21, .2, .2]])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    history = np.stack([np.diag([1.2, .85, .92]), np.diag([.9, .85, .93])])
    specs = {type(law).__name__: MPMCfg(positions=x + [.025*i, 0, 0], rest_volumes=1e-6, material=law)
             for i, law in enumerate(laws)}
    if reverse:
        specs = dict(reversed(specs.items()))
    m = SceneCfg(mpm=specs).to_model().mpm
    m.F.copy_(np.tile((rotation @ history).reshape(2, 9).astype("f"), (len(laws), 1)))
    m.relax()
    for i, spec in enumerate(specs.values()):
        ref = MPMAlgo(x, 1e-6, material=spec.material)
        ref.F.copy_(history.reshape(2, 9).astype("f"))
        ref.relax()
        for field in ref._reset_fields()[2:]:
            actual = getattr(m, field).numpy()[2*i:2*i+2]
            expected = getattr(ref, field).numpy()
            if field == "F":
                expected = (rotation @ expected.reshape(-1, 3, 3)).reshape(2, 9)
            np.testing.assert_allclose(actual, expected, atol=1e-6, err_msg=type(spec.material).__name__)


@pytest.mark.parametrize("captured", [False, True])
@settings(max_examples=3, deadline=None)
@given(dx=st.floats(-.02, .02), vx=st.floats(-.4, .4))
@example(dx=.02, vx=.4)
def test_oblique_impulse_and_torque(captured, dx, vx):
    x = water() + [dx, .01, 0]
    v = x * 0 + [vx, 0, -4]
    if captured:
        spec = fluid_settings(.008, conservative=True, coupling_iterations=4, coupling_tolerance=1e-6)
        sim = Simulation(SceneCfg(fem=plate(), fluids={"water": STFLIPCfg(
            positions=x, velocities=v, settings=spec)}), num_envs=2)
        run = sim.capture_run(record=2)
        assert run.launch([1, 2]).result()["error"] == 0
        f = sim.worlds[0].flow
        assert 1 < f.last_iterations <= 4 and np.isfinite(f.last_relative_residual)
        assert [w.flow.check()[3] for w in sim.worlds] == [1, 2]
    else:
        f = STFLIP(x, v, fluid_settings(.008, conservative=True), simulation=solid(plate(), .008))
        f.step()
        f.check()
    p, u, j, q = f.x.numpy(), f.v.numpy(), f.impulse.numpy(), f.now.numpy()
    m = .004**3 * 1000
    assert j[:, 2].sum() < -.01
    np.testing.assert_allclose(m * (u - v).sum(0) + j.sum(0), 0, atol=1e-6)
    np.testing.assert_allclose(
        m * (np.cross(p, u) - np.cross(x, v)).sum(0) + np.cross(q, j).sum(0), 0, atol=1e-6)
    if captured:
        run.reset([0])
        assert f.last_iterations == 0 and f.last_relative_residual is None
