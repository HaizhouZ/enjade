"""Public composition, material indexing and cross-material stepping."""

import numpy as np
import pytest

from enjade import (
    BondedSheets,
    CohesiveLaw,
    CosseratMaterial,
    MPMAlgo,
    MPMClay,
    MPMSettings,
    ShellMaterial,
    SolidSystem,
    Topology,
)


def sheets():
    return BondedSheets(
        ShellMaterial(thickness=0.0003),
        [[0.2, 0.2, 0.22], [0.28, 0.2, 0.22], [0.2, 0.28, 0.22], [0.28, 0.28, 0.22]],
        [[0, 1, 2], [1, 3, 2]],
        gap=0.003,
        law=CohesiveLaw(stiffness=1.0e5, strength=200, toughness=0.75),
    )


def strand():
    return CosseratMaterial().create_rod(
        np.linspace([0.16, 0.31, 0.4], [0.36, 0.31, 0.4], 13)
    )


def particles(gravity=(0, 0, -9.81)):
    cfg = MPMSettings(
        nodes=17, spacing=0.04, dt=0.001, sweeps=5, gravity=gravity
    )
    x = (np.indices((4, 2, 2)).reshape(3, -1).T - [1.5, 0.5, 0.5]) * 0.009 + 0.31
    return MPMAlgo(x, 0.008**3, material=MPMClay(), settings=cfg)


def test_gravity_applied_once_and_clock_tracks_edits():
    s = SolidSystem(fem=sheets(), rod=strand(), mpm=particles())
    start = {k: s.positions(k) for k in ("rod", "fem", "mpm")}
    for _ in range(6):
        s.step()
    for name, q in start.items():
        delta = (s.positions(name) - q).mean(0)
        np.testing.assert_allclose(delta, [0, 0, -9.81e-6 * 21], atol=2.0e-6)
    assert s.mpm.steps == s.rod.frames == 6
    assert s.simulation.time == 0.006
    assert s.topology.cut([0.31, 0.31, 0.3], [1, 0, 0], material="mpm", gap=0)
    assert s.simulation.time == s.mpm.snapshot()["time"] == 0.006
    s.step()
    assert s.rod.frames == s.mpm.steps == 7
    s.reset()
    assert s.rod.frames == s.mpm.steps == s.simulation.time == 0
    assert s.mpm.fragment_count == 2


@pytest.mark.parametrize("mixed", [True, False])
def test_interface_commands_and_immediate_history(mixed):
    b = sheets()
    s = SolidSystem(
        fem=b,
        rod=strand() if mixed else None,
        mpm=particles((0, 0, 0)) if mixed else None,
        dt=0.001,
        gravity=(0, 0, 0),
    )
    w = s.world
    span = w.model.material_slice("fem")
    q = s.positions("fem")
    q[4:, 2] += 0.004
    w.set_kinematics(q, np.zeros_like(q), material="fem")
    expected = np.arange(24).reshape(-1, 3).astype("f4") * 1.0e-5
    w.set_forces(expected, material="fem")
    s.step()
    assert np.min(b.peak) > 0.003
    np.testing.assert_array_equal(w.force[span].numpy(), expected)
    with pytest.raises(ValueError, match="Invalid targets"):
        w.set_targets(q[:-1], material="fem")
    assert s.topology.cut([0.237, 0.24, 0.22], [1, 0, 0.4], gap=0.0015, material="fem")
    assert len(b.peak) > 2 and np.min(b.peak) > 0.003
    if mixed:
        for name, px, gap in (("mpm", 0.31, 0), ("rod", 0.25, 0.004)):
            assert s.topology.cut([px, 0.31, 0.3], [1, 0, 0], gap=gap, material=name)
        assert [e.material for e in s.topology.events] == ["fem", "mpm", "rod"]
    w = s.world
    span = w.model.material_slice("fem")
    prefix = w.target[: span.start].numpy()
    q = s.positions("fem")
    w.set_targets(q, material="fem")
    np.testing.assert_array_equal(w.target[: span.start].numpy(), prefix)
    np.testing.assert_array_equal(w.target[span].numpy(), q)
    s.step()
    s.reset()
    assert not b.peak.any()


def test_unbound_inputs_and_particle_only():
    m = particles()
    with pytest.raises(ValueError, match="gravity"):
        SolidSystem(rod=strand(), mpm=m, gravity=(0, 0, 0))
    assert not m.attached
    with pytest.raises(ValueError, match="directly"):
        SolidSystem(fem=sheets().model)
    s = SolidSystem(mpm=m)
    assert s.positions("mpm").shape == (16, 3)
    s.step()
    assert Topology(s).cut([0.31, 0.31, 0.31], [1, 0, 0], gap=0)
    assert s.mpm.fragment_count == 2


def test_local_rod_forces_keep_gravity_and_torques():
    system = SolidSystem(rod=strand(), gravity=(0, 0, -3), dt=0.001)
    torques = np.full((13, 3), 1.0e-8)
    system.rod.set_load(torques=torques, gravity=(0, 0, -3))
    system.set_forces(np.zeros((13, 3)), material="rod")
    np.testing.assert_array_equal(system.rod.gravity, [0, 0, -3])
    np.testing.assert_array_equal(system.rod.torques, torques)
    system.step()
    np.testing.assert_array_equal(system.velocities("rod"), system.rod.download()[0].v)
    assert system.time == 0.001
    system.reset()
    assert system.time == 0


def test_fem_world_preserves_input_and_rejects_invalid_local_commands():
    b = sheets()
    gravity = (0, 0, 0)
    s = SolidSystem(fem=b, mpm=particles(gravity), ground=True)
    assert b.model.mpm is None and not len(b.model.planes)
    assert len(s.world.model.planes) == 1
    m = s.mpm
    s.set_forces(np.zeros((8, 3)), material="fem")
    with pytest.raises(ValueError, match="Point loads"):
        s.set_forces(np.zeros_like(m.x.numpy()), material="mpm")
    s.step()
    assert s.time == 0.001
    np.testing.assert_array_equal(s.velocities("mpm"), s.mpm.v.numpy())
    assert s.topology.cut([0.31, 0.31, 0.31], [1, 0, 0], gap=0, material="mpm")
    assert s.time == 0.001
    s.reset()
    assert s.time == 0
    assert s.positions("fem").shape == (8, 3)


@pytest.mark.parametrize("mixed", [False, True])
def test_failed_interface_migration_keeps_live_owner(mixed, monkeypatch):
    bonds = sheets()
    s = SolidSystem(fem=bonds, rod=strand() if mixed else None,
                    mpm=particles() if mixed else None, dt=0.001)
    s.step()
    old, peak, layout = s.world, bonds.peak, bonds._layout
    graph = s.owner.graph
    bind = BondedSheets.rebind

    def reject(candidate, owner):
        bind(candidate, owner)
        assert candidate.bound is not old
        assert candidate._layout is not layout
        raise ValueError("rejected interface")

    def cut():
        return s.topology.cut([0.237, 0.24, 0.22], [1, 0, 0.4], gap=0.0015, material="fem")

    with monkeypatch.context() as patch:
        patch.setattr(BondedSheets, "rebind", reject)
        with pytest.raises(ValueError, match="rejected interface"):
            cut()
    assert s.world is old is bonds.bound
    assert s.owner.graph is graph and not s.topology.events
    assert bonds.peak is peak and bonds._layout is layout
    s.step()
    assert cut()
    assert s.world is bonds.bound and len(s.topology.events) == 1
    s.step()
