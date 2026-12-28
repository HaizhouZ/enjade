"""Cohesive forces on folded and changing material surfaces."""

import numpy as np
import pytest
from contracts.scenes import INTERFACE_LAW as LAW
from contracts.scenes import clay_cfg, strand
from contracts.scenes import sheets as pair
from scipy.spatial.transform import Rotation
from solver_helpers import seed_crack, seed_section

from enjade import BondedSheets, FibericFEM, ShellMaterial, Simulation, SimulationCfg, Topology
from enjade.common import runtime as gpu
from enjade.solver._schedule.policy import RigidSchedule
from enjade.solver.rod import CudaRod


def paired_simulation(cut, cfg, *, capture=False):
    layer = pair()
    sim = Simulation(layer.model, cfg=cfg)
    if capture:
        sim.enable_graph()
    if cut:
        assert seed_crack(sim.topology, [.237, .24, .22], [1, 0, .4], gap=.0015)
    layer.rebind(sim)
    return layer, sim


def interface_energy(layer, x):
    vertices = x[layer._pairs]
    if layer._layout.shape is not None:
        vertices = layer._layout.shape @ vertices
    a, b = vertices.transpose(1, 0, 2, 3)
    edges, normal, _ = layer._geometry(.5 * (a + b))
    r = b - a - layer._tangent @ edges - layer._height[:, :, None] * normal[:, None]
    return LAW.stiffness * np.sum(layer.area[:, None, None] * r * r) / 6


@pytest.mark.parametrize("cut", [False, True], ids=["nested", "remeshed"])
def test_interface_virtual_work(cut):
    if cut:
        layer, sim = paired_simulation(cut, SimulationCfg(dt=.00025))
        x = sim.world.model.fem_reference.copy()
    else:
        paper = FibericFEM(thickness=.0003)
        meshes = [
            paper.box(np.array([.1, .09, .08]) + 2*h, origin=np.full(3, .2-h), divisions=2, closed=True)
            for h in (0., .002, .004)
        ]
        layer = BondedSheets.from_layers(meshes, law=LAW)
        x = layer.model.rest.numpy().astype(float)
    R = Rotation.from_rotvec([0.51, -1.3, 0.78]).as_matrix()
    shift = np.array([1.0, -1.0, 0.7])
    f, peak = layer.response(x @ R.T + shift)
    np.testing.assert_allclose(peak, 0, atol=2e-15)
    np.testing.assert_allclose(f, 0, atol=1e-13)
    rng = np.random.default_rng(264 if cut else 155)
    x += rng.normal(0, 3e-5 if cut else 8e-5, x.shape)
    f, peak = layer.response(x)
    assert peak.max() < LAW.strength / LAW.stiffness
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-13)
    np.testing.assert_allclose(np.cross(x, f).sum(0), 0, atol=1e-13)
    g, y = layer.response(x @ R.T + shift)
    np.testing.assert_allclose(g, f @ R.T, atol=1.0e-13)
    np.testing.assert_allclose(y, peak, atol=1.0e-14)

    d = rng.normal(size=x.shape)
    eps = 1.0e-8
    work = (interface_energy(layer, x + eps * d) - interface_energy(layer, x - eps * d)) / (2 * eps)
    assert work == pytest.approx(-np.sum(f * d), rel=2e-6 if cut else 2e-7)
    assert not layer.peak.any()


def test_ordinary_shell_external_force_and_damage_commit():
    separation = np.linspace(0, .009, 1000)
    traction = LAW.stiffness * separation * (1 - LAW.damage(separation))
    assert np.trapezoid(traction, separation) == pytest.approx(LAW.toughness, rel=2e-5)
    layer = pair()
    sim = Simulation(layer.model, cfg=SimulationCfg(gravity=(0, 0, 0), dt=0.00025))
    sim.enable_graph()
    w = sim.world
    forces = np.arange(24, dtype=np.float32).reshape(-1, 3) * 0.0001
    w.set_forces(forces)
    v = np.zeros_like(forces)
    v[4:, 2] = 12.0
    w.set_kinematics(w.positions(), v)
    layer.step(sim)
    np.testing.assert_array_equal(w.force.numpy(), forces)
    assert np.min(layer.peak) > 0.002
    old = layer.peak.copy()
    w.set_kinematics(layer.model.rest.numpy(), v * 0)
    layer.step(sim)
    assert np.all(layer.peak >= old)
    with pytest.raises(ValueError, match="Nonfinite"):
        layer.step(sim, np.inf)
    np.testing.assert_array_equal(w.force.numpy(), forces)
    x = layer.model.rest.numpy()
    x[4:, 2] += .01
    w.set_kinematics(x, np.zeros_like(x))
    layer.step(sim)
    np.testing.assert_allclose(LAW.damage(layer.peak), 1)
    np.testing.assert_allclose(layer.response(layer.model.rest.numpy())[0], 0, atol=1e-9)
    layer.reset(sim)
    assert not layer.peak.any()


def test_layered_shell_edge_tear_keeps_face_history():
    layer = pair(FibericFEM(thickness=0.0003))
    sim = Simulation(layer.model, cfg=SimulationCfg(gravity=(0, 0, 0), dt=0.00025))
    sim.enable_graph()
    q = sim.world.positions()
    q[4:, 0] += (q[4:, 0] - 0.24) * 0.10
    sim.world.set_kinematics(q, sim.world.velocities())
    layer.step(sim)
    saved = layer.peak.copy()
    assert saved.max() > 0.002
    change = Topology(sim).tear(fracture_energy=(1e-6, 1e-6), gap=0.0015)
    assert change is not None and sim.world.n > len(q)
    layer.step(sim)
    assert np.all(layer.peak >= saved)
    q = sim.world.positions()
    f, _ = layer.response(q)
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-13)
    np.testing.assert_allclose(np.cross(q, f).sum(0), 0, atol=1e-13)


def test_layered_shell_rebind_with_rod_and_grid():
    layer = pair()
    m = clay_cfg((0, 0, 0), dt=.00025, sweeps=10).build(None)
    r = CudaRod(strand(), m.settings.dt, mesh=layer.model, mpm_skin=(m, None, None))
    editor = Topology(r)
    w = r.simulation.world
    q = w.positions()
    q[-4:, 2] += 0.004
    w.set_kinematics(q, w.velocities())
    layer.step(r)
    assert np.min(layer.peak) > 0.003
    assert seed_crack(editor, [0.237, 0.24, 0.22], [1, 0, 0.4], gap=0.0015, material="fem")
    layer.step(r)
    assert len(layer.peak) > 2 and np.min(layer.peak) > 0.003
    for name in ("mpm", "rod"):
        before = layer.peak.copy()
        if name == "rod":
            assert seed_section(editor, 5, gap=.004)
        else:
            assert seed_crack(editor, [.31, .31, .3], [1, 0, 0], gap=0, material=name)
        w = r.simulation.world
        previous = w.force.numpy()
        layer.step(r)
        np.testing.assert_array_equal(w.force.numpy(), previous)
        assert np.all(layer.peak >= before)
        r.download()
        w.model.mpm.check()
    layer.reset(r)
    assert not layer.peak.any()


def test_detached_faces_can_turn_over_and_match_native():
    layer = pair()
    rest = layer.model.rest.numpy().astype(float)
    separated = rest.copy()
    separated[4:, 2] += 0.012
    force, layer.peak = layer.response(separated)
    np.testing.assert_array_equal(force, 0)
    # Rotate one sheet by pi about the y axis. The two triangles are
    # healthy, even though their midpoint has no normal.
    separated[4:, 0] = rest[[1, 0, 3, 2], 0]
    force, peak = layer.response(separated)
    np.testing.assert_array_equal(peak, layer.peak)
    np.testing.assert_array_equal(force, 0)

    cfg = SimulationCfg(gravity=(0, 0, 0), dt=0.00025)
    sim = Simulation(layer.model, cfg=cfg)
    native = Simulation(pair().model, cfg=cfg)
    v = np.zeros_like(rest)
    v[4:, 2] = -0.3
    force = np.arange(24, dtype=np.float32).reshape(-1, 3) * 0.001
    for system in (sim, native):
        system.enable_graph()
        system.world.set_kinematics(rest, v)
        system.world.set_forces(force)
    for _ in range(4):
        layer.step(sim)
        native.step()
        np.testing.assert_allclose(
            sim.world.positions(), native.world.positions(), rtol=0, atol=5e-8
        )
        np.testing.assert_allclose(
            sim.world.velocities(), native.world.velocities(), rtol=0, atol=5e-6
        )
        np.testing.assert_array_equal(sim.world.force.numpy(), force)


def test_layers_reject_incompatible_pairings():
    m = pair().model
    with pytest.raises(ValueError, match="at least two"):
        BondedSheets.from_layers([m], law=LAW)
    with pytest.raises(ValueError, match="unbound"):
        BondedSheets.from_layers([m, m], law=LAW)
    m = ShellMaterial(thickness=0.0003).create_model(m.rest.numpy()[:4], [[0, 1, 2], [1, 3, 2]])
    with pytest.raises(ValueError, match="normal"):
        BondedSheets.from_layers([m, m], law=LAW)


@pytest.mark.parametrize("material", [ShellMaterial, FibericFEM])
def test_two_oblique_cuts_conserve_paired_face_fields(material):
    layer = pair(material(thickness=0.0003))
    sim = Simulation(layer.model, cfg=SimulationCfg(gravity=(0, 0, 0), dt=0.000125))
    sim.enable_graph()
    editor = Topology(sim)
    layer.peak[:] = [[0, 0.004, 0.010], [0.004, 0.005, 0.010]]

    def integrated():
        return np.array([layer.area.sum(), layer.area @ LAW.damage(layer.peak).mean(1)])

    original = integrated()
    for point, normal in (([0.237, 0.24, 0.22], [1, 0, 0.4]), ([0.24, 0.251, 0.22], [0, 1, -0.3])):
        assert seed_crack(editor, point, normal, gap=0.0015) is not None
    layer.rebind(sim)
    assert len(layer.area) > len(sim.world.model.data.tri_indices) // 2
    np.testing.assert_allclose(integrated(), original, rtol=1e-11)
    x = sim.world.positions().astype(float)
    f, peak = layer.response(x)
    assert np.linalg.norm(f) > 0
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(x, f).sum(0), 0, atol=1e-12)
    layer.step(sim)
    assert (layer.peak >= peak).all()
    assert np.isfinite(sim.world.positions()).all()


@pytest.mark.parametrize("cut", [False, True])
def test_cuda_assembly_matches_double_query_and_repeats(cut):
    from enjade.solver.cohesion import Interface

    layer, sim = paired_simulation(cut, SimulationCfg(dt=.00025))
    w = sim.world
    rng = np.random.default_rng(64)
    x = w.positions()
    x += rng.normal(0, 0.0008, x.shape)
    w.set_kinematics(x, w.velocities())
    layer.peak[:] = rng.uniform(0, 0.009, layer.peak.shape)
    external = rng.normal(0, 0.02, x.shape)
    initial = rng.normal(0, 0.01, x.shape).astype("f4")
    f, peak = layer.response(x)
    assert np.linalg.norm(f) > 0
    device = Interface(layer)
    values = []
    for _ in range(3):
        device.peak.copy_(layer.peak)
        w.set_forces(initial)
        device.evaluate(layer.law, w.position_data, w.force, external)
        values.append(w.force.numpy())
        np.testing.assert_allclose(device.peak.numpy(), peak, rtol=1.0e-12, atol=1.0e-14)
        np.testing.assert_allclose(values[-1], initial + f + external, rtol=1.0e-6, atol=1.0e-9)
        np.testing.assert_array_equal(values[0], values[-1])


def test_rejected_interface_step_restores_load_and_history(monkeypatch):
    layer = pair()
    sim = Simulation(layer.model, cfg=SimulationCfg(gravity=(0, 0, 0), dt=0.000125))
    w = sim.world
    x = w.positions()
    x[4:, 2] += 0.003
    w.set_kinematics(x, w.velocities())
    initial = np.full_like(x, 0.01)
    w.set_forces(initial)

    def reject():
        assert not np.array_equal(w.force.numpy(), initial)
        raise RuntimeError("rejected trial")

    monkeypatch.setattr(sim, "step", reject)
    with pytest.raises(RuntimeError, match="rejected trial"):
        layer.step(sim)
    np.testing.assert_array_equal(w.force.numpy(), initial)
    assert not layer.peak.any()


@pytest.mark.parametrize("cut", [False, True])
def test_cuda_captured_step_agreement(cut, monkeypatch):
    def trajectory(capture):
        cfg = SimulationCfg(gravity=(0, 0, 0), dt=.000125)
        layer, sim = paired_simulation(cut, cfg, capture=capture)
        w = sim.world
        v = np.zeros_like(w.positions())
        v[4:, 2] = 6
        w.set_kinematics(w.positions(), v)
        frames = []
        for _ in range(5):
            layer.step(sim, external=[.002, .001, 0])
            assert (sim.graph is not None) == capture
            frames.append((w.positions(), w.velocities(), layer.peak.copy(),
                           sim._status.numpy(), w.model.data.particle_flags.numpy()))
        return frames

    reference = trajectory(False)
    for mode in ("native", "inline", "serial"):
        with monkeypatch.context() as patch:
            if mode == "inline":
                patch.setattr(RigidSchedule, "inline", lambda self, count, adaptive: not adaptive)
            elif mode == "serial":
                patch.setattr(gpu, "independent", lambda left, right: (left(), right()))
            for expected, actual in zip(reference, trajectory(True), strict=True):
                for x, y in zip(expected[:3], actual[:3], strict=True):
                    np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6, err_msg=mode)
                np.testing.assert_equal(expected[3:], actual[3:], err_msg=mode)
