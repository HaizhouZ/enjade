"""Independent constitutive references and closed-system impulse balances."""
import json
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from solver_helpers import apic_spin, rejected_edit, seed_crack

import enjade
from enjade import (
    MPMAlgo,
    MPMCfg,
    MPMClay,
    MPMMaterial,
    MPMSnow,
    SceneCfg,
    Simulation,
    STFLIPCfg,
)
from enjade.solver.stflip import STFLIP

from .scenes import fluid_scene, fluid_settings, plate, solid, water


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
    from stflip_suite import shell

    elastic = specs["MPMMaterial"]
    vertices, faces = shell(np.full(3, .018), elastic.positions.mean(axis=0) - .009, 1, True)
    elastic.surface = enjade.TriangleMeshCfg(vertices=vertices, faces=faces)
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


@pytest.mark.parametrize("skin", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_grid_contact_material_ownership(skin, reverse):
    clay = fluid_scene("mixed").mpm["clay"]
    other = replace(clay, positions=clay.positions - .05, surface=None)
    if not skin:
        clay = replace(clay, surface=None)
    specs = {"clay": clay, "elastic": replace(other, material=MPMMaterial())}
    if reverse:
        specs = dict(reversed(specs.items()))
    m = SceneCfg(mpm=specs).to_model().mpm
    assert m.point_count == len(other.positions) * (1 if skin else 2)
    assert bool(m.skin_count) == skin
    if skin:
        specs["elastic"] = replace(clay, material=MPMMaterial())
        specs["clay"] = other
        assert SceneCfg(mpm=specs).to_model().mpm.attached


@pytest.mark.parametrize("late", [False, True])
def test_grid_contact_rejection_preserves_mesh(late):
    from enjade.model.scene import cloth

    shell = fluid_scene("mixed").mpm["clay"]
    if not late:
        shell = replace(shell, settings=replace(shell.settings, continuous_embedding=False))
    specs = {"shell": shell, "points": replace(shell, surface=None, positions=shell.positions - .05)}
    args = SceneCfg(mpm=specs)._shared_mpm(enjade.SimulationCfg(), shell.settings)
    mesh = cloth(3)
    rest, thickness = mesh.rest, mesh.data.collision_thickness
    radius = mesh.contact.radius
    if late:
        mesh.contact.radius = -1
    with pytest.raises(ValueError, match="radius" if late else "continuous"):
        mesh.add_mpm(*args)
    mesh.contact.radius = radius
    assert mesh.rest is rest and mesh.data.collision_thickness is thickness
    assert mesh.mpm is None and not args[0].attached
    mesh.validate()
    if late:
        mesh.add_mpm(*args)
        assert mesh.mpm is args[0]


def test_grid_contact_snapshot_ownership(tmp_path):
    shell = fluid_scene("mixed").mpm["clay"]
    points = replace(shell, surface=None, positions=shell.positions - .05)
    scene = SceneCfg(mpm={"skin": replace(shell, material=MPMMaterial()), "points": points})
    path = tmp_path / "mixed.npz"
    scene.to_model().save(path)
    restored = enjade.Model.load(path)
    sim = Simulation(restored)
    sim.topology.enable_fracture("mpm", fracture_energy=1.)
    # Reserved particle slots are masked only in this world's live buffers.
    with pytest.raises(ValueError, match="MPM fracture"):
        sim.world.model.save(path)
    with pytest.raises(ValueError, match="MPM fracture"):
        Simulation(sim.world.model)
    with np.load(path) as f:
        arrays = dict(f)
    ids = arrays["mpm_point_ids"]
    np.testing.assert_array_equal(restored.mpm.point_ids, ids)
    for invalid in (ids[::-1], ids - len(shell.positions), ids + len(points.positions)):
        np.savez(path, **{**arrays, "mpm_point_ids": invalid})
        with pytest.raises(ValueError, match="MPM"):
            enjade.Model.load(path)
    meta = json.loads(str(arrays["metadata"]))
    spec = meta["materials"]["mpm"]
    capacity = spec.pop("grid_nodes")
    for layout in ({}, {"grid_nodes": capacity + 1}):
        spec.update(layout)
        np.savez(path, **{**arrays, "metadata": json.dumps(meta)})
        with pytest.raises(ValueError, match="MPM grid layout"):
            enjade.Model.load(path)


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


def check_skin_wrench(sim, impulses, center=None):
    w = sim.world
    m, flow = w.mpm, w.flow
    i = w.model.material_slice("skin").start
    force = np.zeros(flow.impulse.shape, np.float32)
    force[i:i+len(impulses)] = impulses
    flow.impulse.copy_(force)
    flow._feedback(flow.impulse)
    flow.check()
    mass = m.mass.numpy().astype(float)
    momentum = m.v.numpy() * mass[:, None]
    x = m.x.numpy().astype(float)
    spin = apic_spin(x, m.G.numpy().reshape(-1, 3, 3), mass, m.settings.spacing)
    origin = flow.now.numpy()[i] if center is None else center
    np.testing.assert_allclose(momentum.sum(0), force.sum(0), atol=2e-11)
    np.testing.assert_allclose(
        (np.cross(x - origin, momentum) + spin).sum(0),
        np.cross(flow.now.numpy() - origin, force).sum(0),
        atol=2e-12 if center is None else 2e-11,
    )
    return i, momentum, spin


@given(st.integers(1, 6), st.booleans())
@settings(max_examples=12, deadline=None)
def test_skin_couple(count, volume):
    scene = fluid_scene("mixed")
    center = np.array([.20, .18, .14])
    x = center + np.arange(count)[:, None] * [0., 0., .002]
    if volume:
        x[:, :2] += .002 * np.column_stack((np.arange(count) % 2, np.arange(count) % 3))
    skin = replace(scene.mpm["clay"], positions=x)
    sim = Simulation(SceneCfg(fluids=scene.fluids, mpm={"skin": skin}))
    check_skin_wrench(sim, [[1e-5, 0, 0], [-1e-5, 0, 0]], center)


@pytest.mark.parametrize("continuous", [False, True])
def test_skin_local_support(continuous):
    from stflip_suite import shell

    scene = fluid_scene("none")
    cfg = enjade.MPMSettings(nodes=24, spacing=.012, dt=.002, sweeps=5, continuous_embedding=continuous)
    for name, cx in zip(("a", "b"), (.065, .205), strict=True):
        c = np.array([cx, .18, .14])
        x = (np.indices((2, 2, 2)).reshape(3, -1).T - .5) * .006 + c
        vertices, faces = shell(np.full(3, .012), c - .006, 1, True)
        scene.mpm[name] = MPMCfg(positions=x, rest_volumes=.006**3, settings=cfg,
                                  surface=enjade.TriangleMeshCfg(vertices=vertices, faces=faces))
    sim = Simulation(scene)
    start, impulse, spin = check_skin_wrench(sim, [[1e-5, -2e-5, 3e-5]])
    np.testing.assert_array_equal(impulse[8:], 0)
    np.testing.assert_array_equal(spin[8:], 0)
    # A stale stencil would kick the original block after the sample left both supports.
    sim.world.position_data[start:start + 1].copy_(np.array([[.135, .18, .14]], np.float32))
    before = sim.mpm.v.numpy()
    sim.flow._feedback(sim.flow.impulse)
    with pytest.raises(RuntimeError, match="code 8 "):
        sim.flow.check()
    np.testing.assert_array_equal(sim.mpm.v.numpy(), before)


@pytest.mark.parametrize("separate", [False, True])
def test_skin_support_transaction(separate):
    from enjade.model.opening import OpeningConflict

    s = fluid_scene("mixed").mpm["clay"]
    s = replace(s, settings=replace(s.settings, separate_fragments=separate))
    scene = SceneCfg(
        planes={"floor": enjade.PlaneCfg(normal=(0, 0, 1), offset=0.126),
                "lid": enjade.PlaneCfg(normal=(0, 0, -1), offset=-0.154)},
        mpm={"skin": s},
    )
    sim = Simulation(scene)
    with rejected_edit(sim, None, OpeningConflict):
        seed_crack(enjade.Topology(sim), [0, 0, 0.14], [0, 0, 1], gap=0.008, material="mpm")


@pytest.mark.parametrize("gap", [None, 0.0, 0.002])
@pytest.mark.parametrize(
    "blade", [{}, {"radius": 0.03}, {"radius": 0.03, "end": [0.1, 0.11, 0.1]}]
)
def test_local_particle_opening(gap, blade):
    skin = fluid_scene("mixed").mpm["clay"]
    points = replace(
        skin,
        surface=None,
        positions=np.array([[0.08, 0.1, 0.1], [0.12, 0.1, 0.1]]),
        fragments=np.ones(2, np.int32),
    )
    for objects in (
        {"points": points},
        {"skin": skin, "points": points},
        {"points": points, "skin": skin},
    ):
        sim = Simulation(SceneCfg(mpm=objects))
        before = sim.positions("points").copy()
        if "skin" in objects:
            remote = sim.positions("skin").copy()
        event = seed_crack(enjade.Topology(sim),
            [0.1, 0.1, 0.1], [1, 0, 0], gap=gap, material="mpm", **blade
        )
        assert event.opening == (gap or 0)
        before[..., 0] += np.array([-1, 1]) * (gap or 0) / 2
        np.testing.assert_allclose(
            before, sim.positions("points"), atol=1.0e-8 if gap else 0, rtol=0
        )
        if "skin" in objects:
            np.testing.assert_array_equal(remote, sim.positions("skin"))
        sim.step()


@pytest.mark.parametrize("kind", ["rod", "rigid", "affine"])
def test_interface_wrench(kind):
    """Recover a nodal or body impulse independently from its generalized rate."""
    from solver_helpers import box

    from enjade.solver.rod import CudaRod

    from .scenes import pinned_strand

    p = water()
    if kind == "rod":
        rod = CudaRod(pinned_strand(), 0.002, contact=True)
        f = STFLIP(p, p * 0, fluid_settings(0.002), rod=rod)
        sample = rod.k + 1
    else:
        body = box(center=(0.14, 0.14, 0.12))
        solver = enjade.SolverSettings
        options = solver.mesh_hybrid() if kind == "affine" else solver(point_dat=False)
        sim = solid(plate(height=0.04).with_bodies([body]), 0.002, options)
        f = STFLIP(p, p * 0, fluid_settings(0.002), simulation=sim)
        sample = np.flatnonzero(f.owner.numpy() == 0)[1]
    j = np.zeros(f.impulse.shape, np.float32)
    j[sample] = [0.0001, -0.0002, 0.0003]
    f.impulse.copy_(j)
    f._feedback(f.impulse)
    if kind == "rod":
        node, props = rod.nodes.numpy()[1], rod.props.numpy()[1]
        center = node[:3]
        rotation = node[3:12].reshape(3, 3)
        linear = props[0] * node[12:15]
        angular = rotation @ (props[1:4] * (rotation.T @ node[15:]))
    else:
        center = body.translation
        velocity = f.world.body_velocity.numpy()[0]
        linear = body.mass * velocity[:3]
        rate = (
            velocity[3:].reshape(3, 3).T
            if kind == "affine"
            else f.world.body_rotation_rate.numpy()[0]
        )
        moment = rate @ (0.5 * np.trace(body.inertia) * np.eye(3) - body.inertia)
        angular = (moment - moment.T)[[2, 0, 1], [1, 2, 0]]
    np.testing.assert_allclose(linear, j[sample], atol=1e-10)
    np.testing.assert_allclose(
        angular, np.cross(f.now.numpy()[sample] - center, j[sample]), atol=1e-11
    )


def test_water_impact_on_detached_fragment():
    q = np.array(
        [[0.11, 0.11, 0.12], [0.17, 0.11, 0.12], [0.11, 0.17, 0.12], [0.17, 0.17, 0.12]]
    )
    mesh = enjade.Model.mesh(
        q, triangles=[[0, 1, 2], [2, 1, 3]], mass=0.004, collision_thickness=0.0001
    )
    sim = solid(mesh, 0.008)
    x = water(4)
    v = x * 0 + [0.35, 0, -4]
    flow = STFLIP(
        x,
        v,
        fluid_settings(0.008, conservative=True, dynamic_topology=True),
        simulation=sim,
    )
    event = seed_crack(flow._editor(), [0.151, 0, 0], [1, 0, 0])
    assert event
    w = sim.world
    flow.step()
    flow.check()
    p, u, j, r = flow.x.numpy(), flow.v.numpy(), flow.impulse.numpy(), flow.now.numpy()
    dp = 0.004**3 * 1000 * (u - v).sum(0)
    dl = 0.004**3 * 1000 * (np.cross(p, u) - np.cross(x, v)).sum(0)
    mv = w.velocities() * w.model.data.particle_mass.numpy()[:, None]
    np.testing.assert_allclose(dp + j.sum(0), 0, atol=1e-6)
    np.testing.assert_allclose(dl + np.cross(r, j).sum(0), 0, atol=1e-6)
    pieces = w.model.data.tri_indices.numpy()
    a, b = [np.unique(pieces[event.side == sign]) for sign in (-1, 1)]
    assert not np.intersect1d(a, b).size
    assert j[a, 2].sum() < -0.001
    np.testing.assert_allclose(dp + mv.sum(0), 0, atol=1e-6)
    np.testing.assert_allclose(dl + np.cross(w.positions(), mv).sum(0), 0, atol=1e-6)


def test_component_fracture_keeps_other_proxy():
    """One strain event may cross multiple assets on the same field."""
    right = fluid_scene("mixed").mpm["clay"]
    shift = np.array([0., .07, 0.])
    left = replace(right, positions=right.positions - shift, surface=replace(
        right.surface, vertices=right.surface.vertices - shift))
    sim = Simulation(SceneCfg(mpm={"left": left, "right": right}))
    n = len(left.positions)
    before = sim.world.mpm.x.numpy()
    for index in (0, 1):
        m = sim.world.mpm
        f = np.tile(np.eye(3, dtype="f"), (2*n, 1, 1))
        f[index*n+n//2, 0, 0] = 1.35
        m.F.copy_(f.reshape(-1, 9))
        event = sim.topology.fracture(.1, material="mpm")
        assert event is not None
        m = sim.world.mpm
        np.testing.assert_array_equal(m.x.numpy(), before)
        assert m.point_count == (index+1)*n
        assert bool(m.skin_count) == (index == 0)
        if not index:
            np.testing.assert_array_equal(m.point_ids, np.arange(n))
            assert np.unique(m.labels.numpy()[n:]).size == 1
    sim.step()
    m.check()


def test_mpm_resident_wall():
    scene = fluid_scene("mixed")
    sim = Simulation(scene)
    state = sim.topology.enable_fracture("mpm", fracture_energy=1.)
    sim.enable_graph()
    for _ in range(3):
        sim.step()
    assert state.work == state.spent == 0
    assert len(sim.world.flow.skin_ids) == sim.world.mpm.skin_count > 0
    sim.world.flow.check()
