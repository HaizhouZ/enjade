"""A shared MPM grid exchanges momentum only over the current stencil."""

import mpm_scenes
import numpy as np
import pytest
from solver_helpers import gap_target, grid_sim

from enjade.domains.mpm.particles import MPMAlgo, MPMClay, MPMSettings, MPMSnow


@pytest.mark.parametrize("law", [MPMClay(), MPMSnow()])
def test_shared_grid_separation(law: MPMClay | MPMSnow):
    cfg = MPMSettings(nodes=17, spacing=0.02, dt=0.001, gravity=(0, 0, 0))
    velocity = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
    for gap in (0.01, 0.1):
        x = 0.16 + velocity * (gap / 2)
        m = MPMAlgo(x, 0.008**3, velocity, material=law, settings=cfg)
        m, sim = grid_sim(m)
        sim.enable_graph()
        sim.step()
        v = m.v.numpy(expected=np.float32)
        np.testing.assert_allclose(v.sum(axis=0), 0.0, atol=2e-5)
        if gap < cfg.spacing:
            assert 0 < v[1, 0] < 1
        else:
            np.testing.assert_allclose(v, velocity, atol=2e-5)

    # Let an initially overlapping pair leave one another's support in a
    # single graph replay sequence. No label assignment or topology edit.
    m = MPMAlgo(
        0.16 + velocity * 0.019, 0.008**3, velocity * 6, material=law, settings=cfg
    )
    m, sim = grid_sim(m)
    sim.enable_graph()
    for _ in range(5):
        sim.step()
    left, right = m.x.numpy(expected=np.float32)[:, 0]
    assert right - left > 3 * cfg.spacing
    np.testing.assert_allclose(
        m.v.numpy(expected=np.float32).sum(axis=0), 0.0, atol=1e-4
    )
    assert sim.topology.counts()["mpm"] == 1


def test_remote_entity_preserves_mpm_fields():
    """A distant entity must not change either field membership or velocity transfer."""
    import enjade as e

    h = 0.003
    grid = MPMSettings(nodes=48, spacing=h, dt=0.001, sweeps=5, gravity=(0, 0, 0))
    cfg = e.SimulationCfg(
        dt=grid.dt,
        sweeps=grid.sweeps,
        gravity=grid.gravity,
        solver=e.SolverSettings(inner=10),
    )
    x = np.mgrid[:4, :4, :4].reshape(3, -1).T * h / 2 + [0.0601, 0.06023, 0.06017]
    v = np.zeros_like(x)
    v[:, 1] = np.where(x[:, 0] > 0.063, -0.5, 0.5)

    def advance(remote: bool):
        objects = {
            "block": e.MPMCfg(
                positions=x, rest_volumes=(h / 2) ** 3, velocities=v, settings=grid
            )
        }
        if remote:
            objects["far"] = e.MPMCfg(
                positions=np.array([[0.105] * 3]), rest_volumes=h**3
            )
        sim = e.Simulation(e.SceneCfg(mpm=objects), cfg=cfg)
        assert sim.world.mpm is not None
        assert sim.world.mpm.field_sizes == ((len(x), 1) if remote else (len(x),))
        sim.step()
        return sim.velocities("block")

    np.testing.assert_allclose(advance(True), advance(False), atol=4.0e-5)


@pytest.mark.parametrize("implicit", [None, False])
def test_bulk_grid_contact(implicit: bool | None):
    """Two blocks with identical laws must still have separate momentum fields."""
    import enjade as e

    h = 0.003
    grid = MPMSettings(
        nodes=48,
        spacing=h,
        dt=0.001,
        sweeps=5,
        gravity=(0, 0, 0),
        implicit_boundary=implicit,
    )
    cfg = e.SimulationCfg(
        dt=grid.dt,
        sweeps=grid.sweeps,
        gravity=grid.gravity,
        solver=e.SolverSettings(inner=10),
    )
    x = np.mgrid[-4:5, -3:4, -3:1].reshape(3, -1).T * h

    def slide(speed: float, friction: float):
        velocity = np.tile([0.2, 0.0, speed], (len(x), 1))
        regions: dict[str, e.MPMCfg] = {}
        for name, sign in (("lower", 1), ("upper", -1)):
            q = 0.072 + x * [1, 1, sign] + [0.0, 0.0, h if sign < 0 else 0.0]
            regions[name] = e.MPMCfg(
                positions=q,
                velocities=sign * velocity,
                rest_volumes=h**3,
                settings=grid,
                material=e.MPMMaterial(young=1e5),
            )
        sim = e.Simulation(
            e.SceneCfg(mpm=regions, contact=e.ContactSettings(friction=friction)),
            cfg=cfg,
        )
        run = sim.capture_run()
        m = sim.world.mpm
        assert m is not None
        assert not run.launch(1).result()["error"]
        first = m.v.numpy(expected=np.float32).reshape(2, -1, 3).mean(axis=1)
        np.testing.assert_allclose(first.sum(0), 0.0, atol=0.002)
        assert not run.launch(11).result()["error"]
        z = m.x.numpy(expected=np.float32).reshape(2, -1, 3)[:, :, 2]
        assert z[0].max() < z[1].min()
        if speed == 0:
            np.testing.assert_allclose(
                m.v.numpy(expected=np.float32)[: len(x)].mean(0),
                velocity[0],
                atol=0.003,
            )
        run.reset()
        np.testing.assert_allclose(
            m.v.numpy(expected=np.float32), np.vstack((velocity, -velocity)), atol=1e-6
        )
        return first[0]

    slide(0.0, 0.5)
    free, loaded = slide(0.1, 0.0), slide(0.1, 0.5)
    assert abs(free[0] - 0.2) < 0.001
    assert 0.0 < loaded[0] < free[0] - 0.01
    assert abs(loaded[2]) < 0.05


def test_mixed_field_impact():
    """One moving sheet hits a line and a bulk patch in the same step."""
    import enjade as e

    h = 0.003
    grid = MPMSettings(nodes=48, spacing=h, dt=0.001, sweeps=5, gravity=(0, 0, 0))
    paper = e.MPMPaper(young=1.0e6)
    line = e.MPMRod(radius=h / 2, young=1.0e5)
    x = np.array(
        [[0.03 + i * h, 0.06 + j * h, 0.06] for i in range(15) for j in range(3)]
    )
    top = x + [0, 0, (h + paper.thickness) / 2]
    specs = {
        "sheet": e.MPMCfg(
            positions=x,
            rest_volumes=h * h * paper.thickness,
            material=paper,
            velocities=np.tile([0.0, 0.0, 0.1], (len(x), 1)),
            settings=grid,
        ),
        "line": line.sample(top[1:16:3]),
        "block": e.MPMCfg(positions=top[-15:], rest_volumes=h**3),
    }
    sim = e.Simulation(
        e.SceneCfg(mpm=specs),
        cfg=e.SimulationCfg(
            dt=grid.dt,
            sweeps=5,
            gravity=grid.gravity,
            solver=e.SolverSettings(inner=10),
        ),
    )
    m = sim.world.mpm
    assert m is not None
    assert sim.world.contact_models == {e.ContactModel.MPM_IMPLICIT, e.ContactModel.PP}
    mass = m.mass.numpy(expected=np.float32)
    initial = mass @ m.v.numpy(expected=np.float32)
    assert not sim.capture_run().launch(1).result()["error"]
    v = m.v.numpy(expected=np.float32)
    assert v[:45, 2].mean() < 0.1 and v[45:50, 2].mean() > 0 and v[50:, 2].mean() > 0
    np.testing.assert_allclose(mass @ v, initial, atol=0.02 * initial[2])


@pytest.mark.parametrize("remote_load", [False, True])
def test_folded_line_self_contact(remote_load: bool):
    """The two ends are far apart along the strand but close in space."""
    import enjade as e

    grid = MPMSettings(nodes=48, spacing=0.003, dt=0.001, sweeps=5, gravity=(0, 0, 0))
    line = e.MPMRod(radius=0.001, young=1.0e5)
    left = np.linspace([0.03, 0.06, 0.06], [0.09, 0.06, 0.06], 21)
    x = np.vstack((left, left[::-1] + [0.0, 2 * line.radius, 0.0]))
    v = np.zeros_like(x)
    axis = 0 if remote_load else 1
    v[:8, axis], v[-8:, axis] = 0.1, -0.1
    objects = {"fold": line.sample(x, settings=grid, velocities=v)}
    if remote_load:
        objects["probe"] = e.MPMCfg(
            positions=np.array([[0.09, 0.06, 0.062]]),
            rest_volumes=0.002**3,
            velocities=np.array([[0.0, 0.0, -0.1]]),
        )
    sim = e.Simulation(
        e.SceneCfg(mpm=objects),
        cfg=e.SimulationCfg(
            dt=grid.dt,
            sweeps=5,
            gravity=grid.gravity,
            solver=e.SolverSettings(inner=10),
        ),
    )
    assert not sim.capture_run().launch(1).result()["error"]
    m = sim.world.mpm
    assert m is not None
    y = m.x.numpy(expected=np.float32)[: len(x)]
    if remote_load:
        mass, speed = (
            m.mass.numpy(expected=np.float32),
            m.v.numpy(expected=np.float32)[:, 0],
        )
        assert speed[0] > 0 > speed[len(x) - 1]
        assert abs(mass @ speed) < 1e-5 * mass.sum()
    assert y[-1, 1] - y[0, 1] >= 2 * line.radius - 1.0e-5
    assert int(mpm_scenes.grid_assembly(sim).solid_grid.pressure_count.item()) > 0


def test_particle_fields_and_contact_models():
    """Non-contiguous snow and sand ranges share momentum, not constitutive state."""
    import enjade as e

    cfg = MPMSettings(nodes=24, spacing=0.004, dt=0.001, gravity=(0, 0, 0))
    laws = (e.MPMSnow(), e.MPMClay(), e.MPMSand(), e.MPMMaterial())
    specs = {
        str(i): e.MPMCfg(
            positions=np.array([[0.03 + i * 0.008, 0.04, 0.04]]),
            rest_volumes=0.003**3,
            material=law,
            settings=cfg,
        )
        for i, law in enumerate(laws)
    }
    model = e.SceneCfg(mpm=specs).to_model()
    m = model.mpm
    assert m is not None
    assert m.field_count == 3
    np.testing.assert_array_equal(
        m.offsets.numpy(expected=np.int32) // cfg.nodes**3, [0, 1, 0, 2]
    )
    assert m.internal_contact


@pytest.mark.parametrize("capacity", [0, 2])
def test_three_way_point_sweep(capacity: int):
    """All three swept pairs hit; each particle needs two distinct neighbours."""
    import enjade as e

    h = 0.004
    cfg = MPMSettings(nodes=24, spacing=h, dt=0.001, sweeps=5, gravity=(0, 0, 0))
    x = np.array([[0.2, 0.2, 0.5], [0.6, 0.2, 0.5], [0.3, 0.6, 0.5]]) * h + 0.04
    v = (x.mean(0) - x) * (0.5 / cfg.dt)
    specs = {
        str(i): e.MPMCfg(
            positions=x[i : i + 1],
            velocities=v[i : i + 1],
            rest_volumes=(0.3 * h) ** 3,
            settings=cfg,
        )
        for i in range(3)
    }
    sim = e.Simulation(
        e.SceneCfg(mpm=specs, contact=e.ContactSettings(capacity=capacity)),
        cfg=e.SimulationCfg(
            dt=cfg.dt,
            sweeps=cfg.sweeps,
            gravity=cfg.gravity,
            solver=e.SolverSettings(inner=10),
        ),
    )
    assert e.ContactModel.PP in sim.world.contact_models
    result = sim.capture_run().launch(1).result()
    assert sim.world.mpm is not None
    if capacity == 2:
        assert (
            result["error"]
            and sim.world.mpm.status.numpy(expected=np.int32).item() & 8192
        )
        with pytest.raises(RuntimeError, match="point pair capacity"):
            sim.world.mpm.check()
        return
    assert not result["error"]
    grid = mpm_scenes.grid_assembly(sim).solid_grid
    assert grid.pair_count.item() == 3
    packed = grid.pairs.numpy(expected=np.float32)
    endpoints = np.frombuffer(packed.tobytes(), dtype=np.int32).reshape(packed.shape)[
        :3, :2
    ]
    assert {tuple(sorted(row)) for row in endpoints} == {(0, 1), (0, 2), (1, 2)}
    pos = sim.world.mpm.x.numpy(expected=np.float32)
    assert (
        min(
            sum(
                float(pos[int(endpoints[k, 0]), axis] - pos[int(endpoints[k, 1]), axis])
                ** 2
                for axis in range(3)
            )
            ** 0.5
            for k in range(len(endpoints))
        )
        >= 0.3 * h - 1e-7
    )


@pytest.mark.parametrize("target", ["bulk", "sheet", "rod"])
def test_grid_gap_without_point_impact(target: str):
    """An incoming particle fits between the exposed points of the other field."""
    import enjade as e

    h = 0.004
    receiver, depth = gap_target(target, h)

    def impact(enabled: bool | None, remote: bool = False):
        cfg = MPMSettings(
            nodes=25,
            spacing=h,
            dt=0.0005,
            sweeps=5,
            gravity=(0, 0, 0),
            implicit_boundary=enabled,
        )
        probe = e.MPMCfg(
            positions=np.array([[0.04, 0.04, 0.05 - depth - 0.0004]]),
            rest_volumes=0.001**3,
            velocities=np.array([[0.0, 0.0, 0.3]]),
            settings=cfg,
        )
        objects = {"probe": probe, "target": receiver}
        if remote:
            q = (np.indices((4, 4, 4)).reshape(3, -1).T - 1.5) * 0.002 + 0.076
            objects["remote"] = e.MPMCfg(positions=q, rest_volumes=0.002**3)
        sim = e.Simulation(
            e.SceneCfg(mpm=objects),
            cfg=e.SimulationCfg(
                dt=cfg.dt,
                sweeps=5,
                gravity=cfg.gravity,
                solver=e.SolverSettings(inner=10),
            ),
        )
        assert not sim.capture_run().launch(1).result()["error"]
        m = sim.world.mpm
        assert m is not None
        mass, v = (
            m.mass.numpy(expected=np.float32),
            m.v.numpy(expected=np.float32)[:, 2],
        )
        target_span = slice(1, 1 + len(np.asarray(receiver.positions)))
        transfer = mass[target_span] @ v[target_span]
        return v[0], transfer / mass[0]

    assert impact(False)[0] == pytest.approx(0.3, abs=2.0e-5)
    left, gain = impact(True)
    np.testing.assert_allclose(impact(None, remote=True), (left, gain), atol=2e-5)
    assert left < 0.29 and gain > 0
    assert gain == pytest.approx(0.3 - left, abs=0.035)


@pytest.mark.parametrize(
    "distance,speeds", [(0.012, (24.0, -24.0)), (0.002, (0.2, 0.2))]
)
def test_point_motion(distance: float, speeds: tuple[float, float]):
    """Swept impact between samples and uniform motion at touching distance."""
    import enjade as e

    grid = MPMSettings(nodes=32, spacing=0.004, dt=0.001, sweeps=5, gravity=(0, 0, 0))
    specs = {
        str(i): e.MPMCfg(
            positions=np.array([[0.05 + i * distance, 0.05, 0.05]]),
            velocities=np.array([[v, 0.0, 0.0]]),
            rest_volumes=0.002**3,
            settings=grid,
        )
        for i, v in enumerate(speeds)
    }
    sim = e.Simulation(
        e.SceneCfg(mpm=specs),
        cfg=e.SimulationCfg(
            dt=grid.dt,
            sweeps=grid.sweeps,
            gravity=grid.gravity,
            solver=e.SolverSettings(inner=10),
        ),
    )
    m = sim.world.mpm
    assert m is not None
    assert not sim.capture_run().launch(1).result()["error"]
    assert mpm_scenes.grid_assembly(sim).solid_grid.pair_count.item() == 1
    x = m.x.numpy(expected=np.float32)[:, 0]
    assert x[1] - x[0] >= 0.002 - 1.0e-7
    np.testing.assert_allclose(
        x.mean(), 0.05 + 0.5 * distance + grid.dt * np.mean(speeds), atol=1.0e-6
    )


@pytest.mark.parametrize(
    "enabled,speed,sweeps", [(False, 0.5, 5), (True, 96.0, 5), (True, 48.0, 1)]
)
def test_folded_line_swept_contact(enabled: bool, speed: float, sweeps: int):
    import enjade as e

    grid = MPMSettings(
        nodes=48, spacing=0.003, dt=0.001, sweeps=sweeps, gravity=(0, 0, 0)
    )
    line = e.MPMRod(radius=0.001, young=1.0e5)
    left = np.linspace([0.03, 0.06, 0.06], [0.09, 0.06, 0.06], 41)
    x = np.vstack((left, left[::-1] + [0.0, 0.0022, 0.0]))
    v = np.zeros_like(x)
    v[:8, 1], v[-8:, 1] = speed, -speed
    scene = e.SceneCfg(
        mpm={"fold": line.sample(x, settings=grid, velocities=v)},
        contact=e.ContactSettings(self_contact=enabled),
    )
    sim = e.Simulation(
        scene,
        cfg=e.SimulationCfg(
            dt=grid.dt,
            sweeps=sweeps,
            gravity=grid.gravity,
            solver=e.SolverSettings(inner=10),
        ),
    )
    if not enabled:
        assert not sim.world.contact_models
        assert not mpm_scenes.grid_assembly(sim).solid_grid.sweep
        return
    sim.step()
    y = sim.positions("fold")[0]
    # A separating plane for both entire arms also rules out crossings
    # between samples. Exclude the local bend within the transfer stencil.
    assert y[-35:, 1].min() > y[:35, 1].max()
    delta = y[:35, None] - y[None, -35:]
    distance = np.sqrt(np.sum(delta**2, axis=-1))
    assert distance.min() >= 2 * line.radius - 1.0e-7
    assert e.ContactModel.PP in sim.world.contact_models
