"""Independent constitutive references and closed-system impulse balances."""

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from solver_helpers import grid_masses

import enjade
from enjade import (
    MPMCfg,
    MPMClay,
    MPMMaterial,
    MPMSnow,
    SceneCfg,
    Simulation,
    STFLIPCfg,
)
from enjade.api import _compile
from enjade.api.fluid import STFLIP
from enjade.backend.runtime import Tensor
from enjade.domains.mpm.particles import MPMAlgo

from .scenes import fluid_scene, fluid_settings, plate, plate_cfg, solid, water


@pytest.mark.parametrize("dt", [0.004, 0.010])
def test_paper_reference_and_coupled_impulse(tmp_path: Path, dt: float):
    law = enjade.MPMPaper()
    cfg = enjade.MPMSettings(
        nodes=60,
        spacing=0.0027,
        dt=dt,
        sweeps=5,
        gravity=(0, 0, 0),
        particle_radius_ratio=0.5
        * law.thickness
        / (0.002**2 * law.thickness) ** (1 / 3),
    )
    x = np.array(
        [
            [0.083 + i * 0.002, 0.083 + j * 0.002, 0.0915]
            for i in range(8)
            for j in range(8)
        ]
    )
    volume = 0.002**2 * law.thickness
    sheet = MPMCfg(
        positions=x,
        rest_volumes=volume,
        velocities=np.tile([0.0, 0.0, -0.1], (len(x), 1)),
        material=law,
        settings=cfg,
    )
    q = np.array(
        [[0.05, 0.05, 0.09], [0.13, 0.05, 0.09], [0.05, 0.13, 0.09], [0.13, 0.13, 0.09]]
    )
    mesh = enjade.MeshCfg(
        positions=q,
        triangles=[[0, 1, 2], [2, 1, 3]],
        mass=0.00005,
        membrane=(6000, 6000, 0),
        collision_thickness=0.0003,
    )
    scene = SceneCfg(
        fem=mesh,
        mpm={"sheet": sheet},
        contact=enjade.ContactSettings(margin=0.001, friction=0.0, capacity=2048),
    )
    path = tmp_path / "sheet.npz"
    scene.to_model().save(path)
    sim = Simulation(
        enjade.Model.load(path),
        cfg=enjade.SimulationCfg(
            dt=dt,
            sweeps=5,
            gravity=cfg.gravity,
            solver=enjade.SolverSettings.mesh_hybrid(inner=10),
        ),
    )
    m = sim.mpm
    assert m is not None
    assert m.material == law
    run = sim.capture_run()
    assert not run.launch(5).result()["error"]
    dv = m.v.numpy(expected=np.float32)[:, 2].mean() + 0.1
    reaction = sim.world.velocities()[-4:, 2].mean()
    assert dv > 0.05 and reaction < -0.01
    assert (
        m.x.numpy(expected=np.float32)[:, 2].min() > sim.world.positions()[-4:, 2].max()
    )
    np.testing.assert_allclose(
        dv * volume * law.density * len(x), -reaction * 4 * 0.00005, rtol=0.01
    )
    run.reset()
    for live, initial in m.reset_pairs():
        np.testing.assert_array_equal(live.numpy(), initial.numpy())


@pytest.mark.parametrize("dt", [0.004, 0.010])
def test_paper_disjoint_support(dt: float):
    law = enjade.MPMPaper()
    h = 0.002
    cfg = enjade.MPMSettings(nodes=46, spacing=h, dt=dt, sweeps=5, gravity=(0, 0, 0))
    x = np.array(
        [
            [0.02 + i * h, 0.02 + j * h, 0.045]
            for i in range(14)
            if i not in (6, 7)
            for j in range(6)
        ]
    )
    scene = SceneCfg(
        mpm={
            "sheet": MPMCfg(
                positions=x,
                rest_volumes=h * h * law.thickness,
                material=law,
                settings=cfg,
            )
        }
    )
    sim = Simulation(
        scene,
        cfg=enjade.SimulationCfg(
            dt=dt, sweeps=5, gravity=cfg.gravity, solver=enjade.SolverSettings(inner=10)
        ),
    )
    m = sim.mpm
    assert m is not None
    run = sim.capture_run()
    load = np.zeros_like(x, dtype="f")
    load[:36, 2] = law.density * h * h * law.thickness * 0.02 / dt
    m.sections[0].load.copy_(load)
    assert not run.launch(1).result()["error"]
    # All eight corners receive each occupied APIC cell's mass, including
    # nodes outside the four-node contact interpolation.
    r = x.astype("f") / np.float32(h) - 0.5
    base = r.astype(int)
    frac = r - base
    expected = np.zeros((cfg.nodes,) * 3)
    corners = np.indices((2,) * 3).reshape(3, -1).T
    particle_mass = m.mass.numpy(expected=np.float32)
    for cell in corners:
        mass = particle_mass * np.prod(np.where(cell, frac, 1 - frac), axis=1)
        for node in corners:
            np.add.at(expected, tuple((base + cell + node).T), mass / 8)
    actual = np.zeros_like(expected).ravel()
    mass = grid_masses(sim)
    np.add.at(actual, m.grid_ids.numpy(expected=np.int32)[: len(mass)], mass)
    np.testing.assert_allclose(actual, expected.ravel(), atol=2.0e-12)
    v = m.v.numpy(expected=np.float32)
    np.testing.assert_allclose(v[:36, 2], 0.02, atol=2.0e-4)
    np.testing.assert_allclose(v[36:], 0.0, atol=2.0e-4)


def test_paper_director_torque():
    law = enjade.MPMPaper(yield_stress=None)
    h, dt = 0.002, 0.01
    cfg = enjade.MPMSettings(nodes=46, spacing=h, dt=dt, sweeps=5, gravity=(0, 0, 0))
    x = np.array(
        [
            [0.045 + i * h, 0.045 + j * h, 0.045]
            for i in range(-3, 4)
            for j in range(-3, 4)
        ]
    )
    scene = SceneCfg(
        mpm={
            "sheet": MPMCfg(
                positions=x,
                rest_volumes=h * h * law.thickness,
                material=law,
                settings=cfg,
            )
        }
    )
    sim = Simulation(
        scene,
        cfg=enjade.SimulationCfg(
            dt=dt, sweeps=5, gravity=cfg.gravity, solver=enjade.SolverSettings(inner=10)
        ),
    )
    m = sim.mpm
    assert m is not None
    run = sim.capture_run()
    d0 = m.F.numpy(expected=np.float32).reshape(-1, 3, 3)[:, :, 2]
    for sign in (-1, 1):
        torque = np.zeros_like(d0)
        torque[:, 0] = sign * 1.0e-4
        m.sections[0].torque.copy_(torque)
        assert not run.launch(1).result()["error"]
        state = m.snapshot()
        assert "director" in state and "omega" in state
        d, w, f = state["director"], state["omega"], state["F"]
        assert sign * w[:, 0].mean() > 0
        angle = dt * np.linalg.norm(w, axis=1, keepdims=True)
        expected = np.cos(angle) * d0 + dt * np.asarray(
            np.sinc(angle / np.pi), dtype=np.float32
        ) * np.asarray(np.cross(w, d0), dtype=np.float32)
        np.testing.assert_allclose(d, expected, atol=3.0e-6)
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=2.0e-6)
        n = np.cross(f[:, :, 0], f[:, :, 1])
        assert np.linalg.norm(np.cross(d, n), axis=1).max() > 1.0e-5
        g = m.G.numpy(expected=np.float32).reshape(-1, 3, 3)
        np.testing.assert_allclose(
            np.einsum("ijk,ik->ij", g, d), np.cross(w, d), atol=1.0e-5
        )
        run.reset()
        for live, initial in m.reset_pairs():
            np.testing.assert_array_equal(live.numpy(), initial.numpy())


def grid_laws() -> Iterator[MPMMaterial]:
    # Discover the public constitutive family. Exercise non-default history parameters too.
    overrides: dict[type[MPMMaterial], dict[str, float]] = {
        MPMClay: {"yield_strain": 0.015},
        MPMSnow: {"hardening": 5},
    }
    for name in enjade.__all__:
        cls = getattr(enjade, name)
        if isinstance(cls, type) and issubclass(cls, MPMMaterial):
            yield cls(**overrides.get(cls, {}))


@settings(max_examples=10, deadline=None)
@given(angle=st.floats(-np.pi, np.pi), reverse=st.booleans())
@example(angle=0.0, reverse=False)
def test_grid_constitutive_independence(angle: float, reverse: bool):
    laws = [
        law
        for law in grid_laws()
        if not isinstance(law, (enjade.MPMPaper, enjade.MPMRod))
    ]
    assert len(laws) >= 2
    x = np.array([[0.20, 0.2, 0.2], [0.21, 0.2, 0.2]])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    history = np.stack([np.diag([1.2, 0.85, 0.92]), np.diag([0.9, 0.85, 0.93])])
    specs = {
        type(law).__name__: MPMCfg(
            positions=x + [0.025 * i, 0, 0], rest_volumes=1e-6, material=law
        )
        for i, law in enumerate(laws)
    }
    if reverse:
        specs = dict(reversed(specs.items()))
    m = SceneCfg(mpm=specs).to_model().mpm
    assert m is not None
    m.F.copy_(np.tile((rotation @ history).reshape(2, 9).astype("f"), (len(laws), 1)))
    assert m.bulk is not None
    for apply in m.bulk.bind(m.budget, prepare=False):
        apply()
    for i, spec in enumerate(specs.values()):
        ref = MPMAlgo(x, 1e-6, material=spec.material)
        ref.F.copy_(history.reshape(2, 9).astype("f"))
        assert ref.bulk is not None
        for apply in ref.bulk.bind(ref.budget, prepare=False):
            apply()
        for field in ref.reset_fields()[2:]:
            actual = getattr(m, field).numpy()[2 * i : 2 * i + 2]
            expected = getattr(ref, field).numpy()
            if field == "F":
                expected = (rotation @ expected.reshape(-1, 3, 3)).reshape(2, 9)
            np.testing.assert_allclose(
                actual, expected, atol=1e-6, err_msg=type(spec.material).__name__
            )


@pytest.mark.parametrize("reverse", [False, True])
def test_grid_contact_material_ownership(reverse: bool):
    clay = fluid_scene("mixed").mpm["clay"]
    clay_positions = np.asarray(clay.positions, dtype=np.float64)
    assert isinstance(clay.positions, np.ndarray)
    other = replace(clay, positions=clay_positions - 0.05)
    specs = {"clay": clay, "elastic": replace(other, material=MPMMaterial())}
    if reverse:
        specs = dict(reversed(specs.items()))
    model = SceneCfg(mpm=specs).to_model()
    assert model.mpm is not None
    other_positions = np.asarray(other.positions, dtype=np.float64)
    assert isinstance(other.positions, np.ndarray)
    assert model.mpm.surface == len(other_positions) * 2
    assert model.mpm_point_pairs and model.mpm.implicit_boundary


def test_grid_contact_rejection_preserves_mesh():
    from solver_helpers import cloth

    shell = fluid_scene("mixed").mpm["clay"]
    shell_positions = np.asarray(shell.positions, dtype=np.float64)
    assert isinstance(shell.positions, np.ndarray) and shell.settings is not None
    specs = {
        "shell": shell,
        "points": replace(shell, positions=shell_positions - 0.05),
    }
    args = _compile.shared_mpm(specs, enjade.SimulationCfg(), shell.settings)
    mesh = cloth(3)
    rest, thickness = mesh.rest, mesh.data.collision_thickness
    radius = mesh.contact.radius
    mesh.contact.radius = -1
    with pytest.raises(ValueError, match="radius"):
        _compile.attach_mpm(mesh, args)
    mesh.contact.radius = radius
    assert mesh.rest is rest and mesh.data.collision_thickness is thickness
    assert mesh.mpm is None and not args.attached
    mesh.validate()
    _compile.attach_mpm(mesh, args)
    assert mesh.mpm is args


def test_grid_contact_snapshot_ownership(tmp_path: Path):
    shell = fluid_scene("mixed").mpm["clay"]
    shell_positions = np.asarray(shell.positions, dtype=np.float64)
    assert isinstance(shell.positions, np.ndarray)
    points = replace(shell, positions=shell_positions - 0.05)
    points_positions = np.asarray(points.positions, dtype=np.float64)
    assert isinstance(points.positions, np.ndarray)
    scene = SceneCfg(
        mpm={"clay": replace(shell, material=MPMMaterial()), "points": points}
    )
    path = tmp_path / "mixed.npz"
    scene.to_model().save(path)
    restored = enjade.Model.load(path)
    with np.load(path) as f:
        arrays = dict(f)
    assert restored.mpm is not None
    assert restored.mpm.field_sizes == (
        len(shell_positions),
        len(points_positions),
    )
    assert restored.mpm_point_pairs and restored.mpm.implicit_boundary
    meta = json.loads(str(arrays["metadata"]))
    spec = meta["materials"]["mpm"]
    for key in ("mpm_F", "mpm_G", "mpm_plastic_volume", "mpm_accumulated"):
        np.savez(path, **{**arrays, key: np.full_like(arrays[key], np.nan)})
        with pytest.raises(ValueError, match=key):
            enjade.Model.load(path)
    capacity = spec.pop("grid_nodes")
    for layout in ({}, {"grid_nodes": capacity + 1}):
        spec.update(layout)
        np.savez(
            path,
            metadata=json.dumps(meta),
            **{key: value for key, value in arrays.items() if key != "metadata"},
        )
        with pytest.raises(ValueError, match="MPM grid layout"):
            enjade.Model.load(path)


@pytest.mark.parametrize("captured", [False, True])
@settings(max_examples=10, deadline=None)
@given(dx=st.floats(-0.02, 0.02), vx=st.floats(-0.4, 0.4))
@example(dx=0.02, vx=0.4)
def test_oblique_impulse_and_torque(captured: bool, dx: float, vx: float):
    x = water() + [dx, 0.01, 0]
    v = x * 0 + [vx, 0, -4]
    run = None
    if captured:
        spec = fluid_settings(
            0.008, conservative=True, coupling_iterations=4, coupling_tolerance=1e-6
        )
        sim = Simulation(
            SceneCfg(
                fem=plate_cfg(),
                fluids={"water": STFLIPCfg(positions=x, velocities=v, settings=spec)},
            ),
            num_envs=2,
        )
        run = sim.capture_run(record=2)
        assert run.launch([1, 2]).result()["error"] == 0
        f = sim.worlds[0].flow
        assert f is not None and f.last_relative_residual is not None
        assert 1 < f.last_iterations <= 4 and np.isfinite(f.last_relative_residual)
        assert all(w.flow is not None for w in sim.worlds)
        assert [w.flow.check()[3] for w in sim.worlds if w.flow is not None] == [1, 2]
    else:
        f = STFLIP(
            x,
            v,
            fluid_settings(0.008, conservative=True),
            simulation=solid(plate(), 0.008),
        )
        f.step()
        f.check()
    assert f.impulse is not None and f.now is not None
    p = f.x.numpy(expected=np.float32)
    u = f.v.numpy(expected=np.float32)
    j = f.impulse.numpy(expected=np.float32)
    q = f.now.numpy(expected=np.float32)
    m = 0.004**3 * 1000
    assert j[:, 2].sum() < -0.01
    np.testing.assert_allclose(m * (u - v).sum(0) + j.sum(0), 0, atol=1e-6)
    np.testing.assert_allclose(
        m * (np.cross(p, u) - np.cross(x, v)).sum(0) + np.cross(q, j).sum(0),
        0,
        atol=1e-6,
    )
    if captured:
        assert run is not None
        run.reset([0])
        assert f.last_iterations == 0 and f.last_relative_residual is None


@pytest.mark.parametrize("order", [("points",), ("clay", "points"), ("points", "clay")])
def test_particle_contact_layout(order: tuple[str, ...]):
    clay = fluid_scene("mixed").mpm["clay"]
    clay_positions = np.asarray(clay.positions, dtype=np.float64)
    assert isinstance(clay.positions, np.ndarray)
    points = replace(clay, positions=clay_positions - 0.055)
    objects = {"clay": clay, "points": points}
    sim = Simulation(SceneCfg(mpm={key: objects[key] for key in order}))
    sim.enable_graph()
    sim.step()
    sim.reset([0])
    for key in order:
        np.testing.assert_allclose(
            sim.positions(key)[0],
            np.asarray(objects[key].positions, dtype=np.float64),
            atol=1e-7,
        )


@pytest.mark.parametrize("kind", ["rod", "scene_rod", "rigid", "affine"])
def test_interface_wrench(kind: str):
    """Recover a nodal or body impulse independently from its generalized rate."""
    from solver_helpers import box

    from enjade.api.rod import CudaRod

    from .scenes import pinned_strand, pinned_strand_cfg

    p = water()
    rod = None
    body = None
    if kind == "rod":
        rod = CudaRod(pinned_strand(), 0.002, contact=True)
        f = STFLIP(p, p * 0, fluid_settings(0.002), rod=rod)
        sample = rod.k + 1
    elif kind == "scene_rod":
        sim = Simulation(
            SceneCfg(rods={"rope": pinned_strand_cfg()}),
            cfg=enjade.SimulationCfg(dt=0.002),
        )
        rod = sim.world.rod
        assert rod is not None
        f = STFLIP(p, p * 0, fluid_settings(0.002), simulation=sim)
        sample = rod.offset + rod.k + 1
    else:
        body = box(center=(0.14, 0.14, 0.12))
        solver = enjade.SolverSettings
        options = solver.mesh_hybrid() if kind == "affine" else solver(point_dat=False)
        sim = solid(_compile.attach_bodies(plate(height=0.04), [body]), 0.002, options)
        f = STFLIP(p, p * 0, fluid_settings(0.002), simulation=sim)
        sample = np.flatnonzero(f.owner.numpy() == 0)[1]
    assert f.impulse is not None
    j = np.zeros(f.impulse.shape, np.float32)
    j[sample] = [0.0001, -0.0002, 0.0003]
    f.impulse.copy_(j)
    f.apply_feedback(f.impulse)
    if kind in ("rod", "scene_rod"):
        assert rod is not None
        node, props = rod.nodes.numpy()[1], rod.props.numpy()[1]
        center = node[:3]
        rotation = node[3:12].reshape(3, 3)
        linear = props[0] * node[12:15]
        angular = rotation @ (props[1:4] * (rotation.T @ node[15:]))
    else:
        assert body is not None
        center = body.translation
        assert f.world is not None
        velocity = f.world.body_velocity.numpy(expected=np.float32)[0]
        linear = body.mass * velocity[:3]
        rate = (
            velocity[3:].reshape(3, 3).T
            if kind == "affine"
            else f.world.body_rotation_rate.numpy(expected=np.float32)[0]
        )
        moment = rate @ (0.5 * np.trace(body.inertia) * np.eye(3) - body.inertia)
        angular = (moment - moment.T)[[2, 0, 1], [1, 2, 0]]
    assert f.now is not None
    np.testing.assert_allclose(linear, j[sample], atol=1e-10)
    np.testing.assert_allclose(
        angular,
        np.cross(f.now.numpy(expected=np.float32)[sample] - center, j[sample]),
        atol=1e-11,
    )


def test_water_impact_on_detached_fragment():
    # Start with two independent plates so the impulse test does not require
    # a prescribed topology edit. The incident jet only overlaps the first.
    q = np.array(
        [
            [x, y, 0.12]
            for left, right in ((0.11, 0.151), (0.152, 0.17))
            for y in (0.11, 0.17)
            for x in (left, right)
        ]
    )
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    mesh = SceneCfg(
        fem=enjade.MeshCfg(
            positions=q,
            triangles=np.vstack((faces, faces + 4)),
            mass=0.002,
            collision_thickness=0.0001,
        )
    ).to_model()
    sim = solid(mesh, 0.008)
    x = water(4)
    v = x * 0 + [0.35, 0, -4]
    flow = STFLIP(
        x,
        v,
        fluid_settings(0.008, conservative=True),
        simulation=sim,
    )
    w = sim.world
    flow.step()
    flow.check()
    assert flow.impulse is not None and flow.now is not None
    p, u, j, r = (
        flow.x.numpy(expected=np.float32),
        flow.v.numpy(expected=np.float32),
        flow.impulse.numpy(expected=np.float32),
        flow.now.numpy(expected=np.float32),
    )
    dp = 0.004**3 * 1000 * (u - v).sum(0)
    dl = 0.004**3 * 1000 * (np.cross(p, u) - np.cross(x, v)).sum(0)
    assert isinstance(w.model.data.particle_mass, Tensor)
    mv = w.velocities() * w.model.data.particle_mass.numpy(expected=np.float32)[:, None]
    np.testing.assert_allclose(dp + j.sum(0), 0, atol=1e-6)
    np.testing.assert_allclose(dl + np.cross(r, j).sum(0), 0, atol=1e-6)
    assert isinstance(w.model.data.tri_indices, Tensor)
    pieces = w.model.data.tri_indices.numpy(expected=np.int32)
    a, b = map(np.unique, np.split(pieces, 2))
    assert not np.intersect1d(a, b).size
    assert j[a, 2].sum() < -0.001
    np.testing.assert_allclose(dp + mv.sum(0), 0, atol=1e-6)
    np.testing.assert_allclose(dl + np.cross(w.positions(), mv).sum(0), 0, atol=1e-6)


def test_mpm_resident_wall():
    scene = fluid_scene("mixed")
    sim = Simulation(scene)
    sim.enable_graph()
    for _ in range(3):
        sim.step()
    assert sim.world.flow is not None and sim.world.mpm is not None
    assert sim.world.flow.shell_count == len(sim.world.mpm.x) > 0
    sim.world.flow.check()


@pytest.mark.parametrize("mode", ["slide", "close", "twist", "separate"])
def test_material_line_transfer(mode: str):
    h, dt = 0.003, 0.001
    grid = enjade.MPMSettings(nodes=52, spacing=h, dt=dt, sweeps=5, gravity=(0, 0, 0))
    law = enjade.MPMRod(radius=0.001, young=3.0e4 if mode == "separate" else 3.0e5)
    x = np.linspace([0.045, 0.06, 0.06], [0.105, 0.06, 0.06], 21)
    v = np.zeros_like(x)
    if mode == "separate":
        v[:, 0] = np.where(np.arange(len(x)) < 11, -3.0, 3.0)
    elif mode in ("slide", "close"):
        v[:, int(mode == "close")] = 0.2
    specs = {"first": law.sample(x, settings=grid, velocities=v)}
    if mode in ("slide", "close"):
        specs["second"] = law.sample(x + [0, 0.8 * h, 0], velocities=-v)
    sim = Simulation(
        SceneCfg(mpm=specs),
        cfg=enjade.SimulationCfg(
            dt=dt,
            sweeps=5,
            gravity=grid.gravity,
            solver=enjade.SolverSettings(inner=10),
        ),
    )
    m = sim.world.mpm
    assert m is not None
    run = sim.capture_run()
    if mode == "twist":
        torque = np.zeros_like(x, "f")
        torque[:4, 0], torque[-4:, 0] = 1.0e-6, -1.0e-6
        m.sections[0].torque.copy_(torque)
    assert not run.launch(5).result()["error"]
    y, u = m.x.numpy(expected=np.float32), m.v.numpy(expected=np.float32)
    if mode == "slide":
        np.testing.assert_allclose(u, np.vstack((v, -v)), atol=2.0e-4)
    elif mode == "close":
        assert (y[len(x) :, 1] - y[: len(x), 1]).min() > law.radius
        assert abs(u[:, 1].mean()) < 2.0e-3
    elif mode == "twist":
        frame = m.F.numpy(expected=np.float32).reshape(-1, 3, 3)
        np.testing.assert_allclose(
            np.linalg.norm(frame[:, :, 0], axis=1), 1.0, atol=1.0e-5
        )
        assert frame[0, 2, 0] * frame[-1, 2, 0] < -0.001
        assert abs(m.sections[0].strain.numpy(expected=np.float32)[:, 5]).max() > 1.0
        np.testing.assert_allclose(y, x, atol=1.0e-5)
    else:
        assert y[11, 0] - y[10, 0] > 3 * h
        assert np.linalg.norm(m.mass.numpy(expected=np.float32) @ (u - v)) < 1.0e-6
    run.reset()
    for live, initial in m.reset_pairs():
        np.testing.assert_array_equal(live.numpy(), initial.numpy())


def test_mixed_material_lines(tmp_path: Path):
    from solver_helpers import box

    scene = fluid_scene("mixed")
    scene.obstacles = (box(center=(0.06, 0.19, 0.20)),)
    cfg = scene.mpm["clay"].settings
    assert cfg is not None
    particles = dict(scene.mpm)
    scene.mpm = particles
    x = np.linspace([0.075, 0.09, 0.18], [0.195, 0.09, 0.18], 13)
    particles["line"] = enjade.MPMRod(radius=0.002).sample(x, settings=cfg)
    particles["sheet"] = MPMCfg(
        positions=np.array(
            [
                [0.10 + i * 0.012, 0.17 + j * 0.012, 0.10]
                for i in range(5)
                for j in range(4)
            ]
        ),
        rest_volumes=0.012**2 * 0.00045,
        material=enjade.MPMPaper(),
        settings=cfg,
    )
    path = tmp_path / "mixed.npz"
    scene.to_model().save(path)
    sim = Simulation(
        enjade.Model.load(path),
        num_envs=2,
        cfg=enjade.SimulationCfg(
            dt=cfg.dt,
            sweeps=5,
            gravity=cfg.gravity,
            solver=enjade.SolverSettings.mesh_hybrid(inner=10),
        ),
    )
    run = sim.capture_run()
    for _ in range(2):
        assert not run.launch(4).result()["error"]
        for w in sim.worlds:
            assert w.mpm is not None
            assert w.flow and w.rod and w.model.bodies and w.mpm.surface
            assert [s.rod for s in w.mpm.sections] == [True, False]
            np.testing.assert_allclose(
                w.velocities("line")[:, 2], -9.81 * 4 * cfg.dt, atol=0.002
            )
        run.reset()


def test_crossing_sheet_directors():
    h = 0.003
    grid = enjade.MPMSettings(
        nodes=32, spacing=h, dt=0.001, sweeps=5, gravity=(0, 0, 0)
    )
    x = np.array([[i, j, 0] for i in range(-2, 3) for j in range(-2, 3)]) * h
    law = enjade.MPMPaper(young=1.0e6)
    sheets = {
        name: MPMCfg(
            positions=points + 0.045,
            rest_volumes=h * h * law.thickness,
            material=law,
            settings=grid,
        )
        for name, points in (("flat", x), ("upright", x[:, [2, 0, 1]]))
    }
    sim = Simulation(
        SceneCfg(mpm=sheets),
        cfg=enjade.SimulationCfg(
            dt=grid.dt,
            sweeps=5,
            gravity=grid.gravity,
            solver=enjade.SolverSettings(inner=10),
        ),
    )
    assert not sim.capture_run().launch(1).result()["error"]
    assert sim.world.mpm is not None
    for section in sim.world.mpm.sections:
        np.testing.assert_allclose(
            section.strain.numpy(expected=np.float32), 0.0, atol=0.001
        )


@pytest.mark.parametrize(
    "gap, closing, friction",
    [(0.0024, 0.0, 0.5), (0.019, 5.0, 0.0), (0.00045, 0.1, 0.5), (0.00045, 0.1, 3.0)],
)
def test_sheet_grid_impulse(gap: float, closing: float, friction: float):
    h, dt = 0.003, 0.001
    grid = enjade.MPMSettings(nodes=40, spacing=h, dt=dt, gravity=(0, 0, 0), sweeps=5)
    law = enjade.MPMPaper()
    x = np.array(
        [[0.03 + i * h, 0.03 + j * h, 0.06] for i in range(9) for j in range(7)]
    )
    speed = 0.2 if gap <= law.thickness or not closing else 0.0
    v = np.tile([speed, 0.0, closing], (len(x), 1))
    sheets = {
        name: MPMCfg(
            positions=points,
            rest_volumes=h * h * law.thickness,
            material=law,
            settings=grid,
            velocities=u,
        )
        for name, points, u in (("lower", x, v), ("upper", x + [0, 0, gap], -v))
    }
    sim = Simulation(
        SceneCfg(mpm=sheets, contact=enjade.ContactSettings(friction=friction)),
        cfg=enjade.SimulationCfg(
            dt=dt,
            sweeps=5,
            gravity=grid.gravity,
            solver=enjade.SolverSettings(inner=10),
        ),
    )
    run = sim.capture_run()
    steps = 5 if not closing else 1 if gap <= law.thickness else 2
    assert not run.launch(steps).result()["error"]
    m = sim.world.mpm
    assert m is not None
    y = m.x.numpy(expected=np.float32).reshape(2, -1, 3)
    u = m.v.numpy(expected=np.float32).reshape(2, -1, 3)
    np.testing.assert_allclose(
        y[1, :, 2] - y[0, :, 2], law.thickness if closing else gap, atol=3.0e-6
    )
    np.testing.assert_allclose(u.mean((0, 1)), 0.0, atol=2.0e-4)
    if gap <= law.thickness or not closing:
        np.testing.assert_allclose(
            u[0, :, 0].mean(), max(0.0, speed - friction * closing), atol=2.0e-4
        )


def test_mpm_contact_matrix():
    """Every material pair, including two named objects with the same law."""
    from itertools import combinations_with_replacement

    from enjade import ContactModel, MPMPaper, MPMRod, MPMSand

    h = 0.004
    grid = enjade.MPMSettings(
        nodes=24, spacing=h, dt=0.0005, sweeps=5, gravity=(0.0, 0.0, 0.0)
    )
    cfg = enjade.SimulationCfg(
        dt=grid.dt,
        sweeps=grid.sweeps,
        gravity=grid.gravity,
        solver=enjade.SolverSettings(inner=10),
    )

    def spec(law: MPMMaterial, sign: int) -> MPMCfg:
        x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]) * h
        radius, volume = h / 2, h**3
        if isinstance(law, MPMRod):
            radius, x = law.radius, x[:2]
        elif isinstance(law, MPMPaper):
            radius, volume = law.thickness / 2, h * h * law.thickness
        x += [0.04, 0.04, 0.04 - sign * (radius + 0.00002)]
        v = np.tile([0.0, 0.0, sign * 0.1], (len(x), 1))
        if isinstance(law, MPMRod):
            return law.sample(x, velocities=v, settings=grid)
        return MPMCfg(
            positions=x, velocities=v, material=law, rest_volumes=volume, settings=grid
        )

    for a, b in combinations_with_replacement(grid_laws(), 2):
        shared = all(isinstance(law, (MPMSnow, MPMSand)) for law in (a, b))
        scene = SceneCfg(mpm={"a": spec(a, 1), "b": spec(b, -1)})
        sim = Simulation(scene, cfg=cfg)
        m = sim.world.mpm
        assert m is not None
        assert m.field_count == (1 if shared else 2), (a, b)
        assert sim.world.contact_models == (
            set() if shared else {ContactModel.PP, ContactModel.MPM_IMPLICIT}
        )
        assert not sim.capture_run().launch(1).result()["error"], (a, b)
        if not shared:
            assembly = sim.execution.solvers[0].mpm_assembly
            assert assembly is not None
            op = assembly.solid_grid
            assert op.pair_count.item() and op.pressure_count.item(), (a, b)
            assert sim.execution.solvers[0].grid_limits is not None
            assert sim.execution.solvers[0].grid_limits.pair_limits
            v = m.v.numpy(expected=np.float32)[:, 2]
            n = len(np.asarray(scene.mpm["a"].positions, dtype=np.float64))
            assert v[:n].mean() < 0.1 and v[n:].mean() > -0.1, (a, b)
