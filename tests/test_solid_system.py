"""Public composition, material indexing and cross-material stepping."""

from dataclasses import replace

import numpy as np
import pytest
from contracts.scenes import clay_cfg, fluid_scene, particles, sheets, solids, strand
from solver_helpers import seed_crack, seed_section

from enjade import (
    BondedSheets,
    CosseratMaterial,
    Model,
    MPMClay,
    MPMSettings,
    PlaneCfg,
    SceneCfg,
    Simulation,
    SimulationCfg,
    Topology,
)


@pytest.mark.parametrize("mixed", [True, False])
def test_interface_commands_and_immediate_history(mixed):
    scene = solids(mixed, gravity=(0, 0, 0))
    b = scene.fem
    s = Simulation(scene, cfg=SimulationCfg(dt=0.001, gravity=(0, 0, 0)))
    w = s.world
    span = w.model.material_slice("fem")
    q = s.positions("fem")[0]
    q[4:, 2] += 0.004
    w.set_kinematics(q, np.zeros_like(q), material="fem")
    expected = np.arange(24).reshape(-1, 3).astype("f4") * 1.0e-5
    w.set_forces(expected, material="fem")
    s.step()
    assert np.min(b.peak) > 0.003
    np.testing.assert_array_equal(w.force[span].numpy(), expected)
    with pytest.raises(ValueError, match="Invalid targets"):
        w.set_targets(q[:-1], material="fem")
    assert seed_crack(s.topology, [0.237, 0.24, 0.22], [1, 0, 0.4], gap=0.0015, material="fem")
    assert len(b.peak) > 2 and np.min(b.peak) > 0.003
    if mixed:
        assert seed_crack(s.topology, [.31, .31, .3], [1, 0, 0], gap=0, material="mpm")
        assert seed_section(s.topology, 5, gap=.004)
        assert [e.material for e in s.topology.events] == ["fem", "mpm", "rod"]
    w = s.world
    span = w.model.material_slice("fem")
    prefix = w.target[: span.start].numpy()
    q = s.positions("fem")[0]
    w.set_targets(q, material="fem")
    np.testing.assert_array_equal(w.target[: span.start].numpy(), prefix)
    np.testing.assert_array_equal(w.target[span].numpy(), q)
    s.step()
    s.reset()
    assert not b.peak.any()


def test_unbound_inputs_and_particle_only():
    m = particles()
    with pytest.raises(ValueError, match="gravity"):
        Simulation(
            SceneCfg(rods={"rod": strand()}, mpm={"mpm": m}),
            cfg=SimulationCfg(dt=0.001, gravity=(0, 0, 0)),
        )
    assert not m.attached
    with pytest.raises(ValueError, match="directly"):
        Simulation(SceneCfg(fem=sheets().model))
    s = Simulation(SceneCfg(mpm={"mpm": m}))
    assert s.positions("mpm")[0].shape == (16, 3)
    s.step()
    assert seed_crack(Topology(s), [0.31, 0.31, 0.31], [1, 0, 0], gap=0)
    assert s.mpm.fragment_count == 2


def test_local_rod_forces_keep_gravity_and_torques():
    system = Simulation(
        SceneCfg(rods={"rod": strand()}),
        cfg=SimulationCfg(gravity=(0, 0, -3), dt=0.001),
    )
    torques = np.full((13, 3), 1.0e-8)
    system.rod.set_load(torques=torques, gravity=(0, 0, -3))
    system.set_forces(np.zeros((13, 3)), material="rod")
    np.testing.assert_array_equal(system.rod.gravity, [0, 0, -3])
    np.testing.assert_array_equal(system.rod.torques, torques)
    system.step()
    np.testing.assert_array_equal(
        system.velocities("rod")[0], system.rod.download()[0].v
    )
    assert system.time == 0.001
    system.reset()
    assert system.time == 0


def test_fem_world_preserves_input_and_rejects_invalid_local_commands():
    b = sheets()
    gravity = (0, 0, 0)
    s = Simulation(
        SceneCfg(fem=b, mpm={"mpm": particles(gravity)}, planes={"floor": PlaneCfg()})
    )
    assert b.model.mpm is None and not len(b.model.planes)
    assert len(s.world.model.planes) == 1
    m = s.mpm
    s.set_forces(np.zeros((8, 3)), material="fem")
    with pytest.raises(ValueError, match="Point loads"):
        s.set_forces(np.zeros_like(m.x.numpy()), material="mpm")
    s.step()
    assert s.time == 0.001
    np.testing.assert_array_equal(s.velocities("mpm")[0], s.mpm.v.numpy())
    assert seed_crack(s.topology, [0.31, 0.31, 0.31], [1, 0, 0], gap=0, material="mpm")
    assert s.time == s.mpm.snapshot()["time"] == 0.001
    s.step()
    assert s.mpm.steps == 2
    s.reset()
    assert s.mpm.fragment_count == 2
    assert s.time == 0
    assert s.positions("fem")[0].shape == (8, 3)


@pytest.mark.parametrize("case", ["fem", "mixed", "fluid"])
def test_failed_interface_migration_keeps_live_owner(case, monkeypatch):
    from enjade import STFLIPCfg, STFLIPSettings

    scene = solids(case == "mixed")
    bonds = scene.fem
    if case == "fluid":
        settings = STFLIPSettings((.4, .4, .4), .001, .01, .005, .001, dynamic_topology=True)
        scene.fluids["water"] = STFLIPCfg(positions=[[.24, .24, .26]], settings=settings)
    sim = Simulation(scene, cfg=SimulationCfg(dt=.001))
    sim.step()
    old, peak, layout, graph = sim.world, bonds.peak, bonds._layout, sim.graph
    bind = BondedSheets.rebind

    def reject(candidate, owner=None):
        if case != "fluid":
            bind(candidate, owner)
            assert candidate.bound is not old and candidate._layout is not layout
        raise RuntimeError("migration rejected")

    def cut():
        return seed_crack(sim.topology, [.237, .24, .22], [1, 0, .4], gap=.0015, material="fem")

    with monkeypatch.context() as patch:
        if case == "fluid":
            patch.setattr(type(sim.flow), "_restore_flow", reject)
        else:
            patch.setattr(BondedSheets, "rebind", reject)
        with pytest.raises(RuntimeError, match="migration rejected"):
            cut()
    assert sim.world is old is bonds.bound
    assert sim.graph is graph and not sim.topology.events
    assert bonds.peak is peak and bonds._layout is layout
    if case == "fluid":
        assert sim.flow.world is old
    sim.step()
    assert cut()
    assert old is not sim.world is bonds.bound and len(sim.topology.events) == 1
    sim.step()
    if case == "fluid":
        assert sim.flow.world is sim.world and sim.flow.check()[3] == 3
        sim.reset()
        assert not bonds.peak.any() and sim.flow.check()[3] == 0


def test_named_scene_materials_and_strand_split():
    from enjade import ClothCfg, ClothGridCfg, RodCfg

    scene = SceneCfg(
        cloth={
            "sheet": ClothCfg(
                geometry=ClothGridCfg(size=0.06, vertices_per_side=4),
                position=(0.2, 0.2, 0.22),
            )
        },
        rods={
            "rope": RodCfg(centerline=strand().x),
            "other": RodCfg(centerline=strand().x + [0, 0.08, 0]),
        },
        mpm={"clay": clay_cfg()},
    )
    sim = Simulation(scene)
    assert sim.positions("sheet").shape == (1, 16, 3)
    assert sim.positions("clay").shape == (1, 16, 3)
    assert sim.positions("rope").shape == (1, 13, 3)
    sim.step()
    before = sim.positions("rope")
    assert seed_section(sim.topology, 5, strand=1, gap=.004)
    assert sim.rod.world is sim.world
    np.testing.assert_array_equal(sim.positions("rope"), before)
    assert sim.positions("other").shape[1] > 13
    sim.step()
    assert sim.time == 2 * sim.dt
    sim.reset()
    assert sim.time == 0
    assert Simulation(scene).positions("other").shape == (1, 13, 3)


def cut_mixed(sim, env):
    assert seed_section(sim.topology, 4, gap=.004, env_id=env)
    for material, point in (("mpm", [.2, .18, .14]), ("fem", [.133, 0, 0])):
        assert seed_crack(sim.topology, point, [1, 0, 0], material=material, env_id=env, gap=.002)
    topology = sim.worlds[env].topology
    assert topology["rod"] == topology["mpm"] == 2 and topology["fem"] > 9
    assert [(e.env_id, e.material) for e in sim.topology.events] == [(env, k) for k in ("rod", "mpm", "fem")]


def test_mixed_flow_migration(monkeypatch):
    sim = Simulation(fluid_scene("mixed"))
    sim.step()
    water = sim.positions("water")
    graph, world, handle = sim.graph, sim.world, sim.flow.handle
    assert sim.world.topology == {"rod": 1, "fem": 9, "mpm": 1, "fluid": 27}

    def reject(flow):
        assert flow.world is not world
        raise RuntimeError("migration rejected")

    with monkeypatch.context() as patch:
        patch.setattr(type(sim.flow), "_restore_flow", reject)
        with pytest.raises(RuntimeError, match="migration rejected"):
            cut_mixed(sim, 0)
    assert sim.world is world and sim.graph is graph and sim.flow.handle is handle
    assert not sim.topology.events
    cut_mixed(sim, 0)
    assert sim.flow.rod is sim.rod and sim.flow.world is sim.world
    assert sim.rod.world is sim.world
    np.testing.assert_array_equal(sim.positions("water"), water)
    sim.step()
    assert sim.time == 2 * sim.dt
    assert sim.rod.frames == sim.mpm.steps == sim.flow.check()[3] == 2
    assert sim.graph is not graph and sim.graph.key.current(sim)
    for component in (sim.flow, sim.rod):
        assert not hasattr(component, "step") and not hasattr(component, "reset")
    sim.reset()
    sim.step()
    assert sim.rod.frames == sim.mpm.steps == sim.flow.check()[3] == 1


def test_incompatible_mpm_layout_rejected_at_load(tmp_path):
    import json

    path = tmp_path / "mpm.npz"
    SceneCfg(mpm={"clay": clay_cfg()}).to_model().save(path)
    with np.load(path) as saved:
        arrays = dict(saved)
    meta = json.loads(str(arrays["metadata"]))
    spec = meta["materials"]["mpm"]
    for capacity in (None, 64 * len(arrays["mpm_x"])):
        if capacity is None:
            del spec["grid_nodes"]
        else:
            spec["grid_nodes"] = capacity
        arrays["metadata"] = json.dumps(meta)
        np.savez(path, **arrays)
        with pytest.raises(ValueError, match="MPM grid layout"):
            Model.load(path)


def reload_pair(scene, tmp_path):
    path = tmp_path / "scene.npz"
    model = scene.to_model()
    model.save(path)
    return model, Simulation(Model.load(path), num_envs=2)


@pytest.mark.parametrize("wall", ["none", "mixed", "bonded", "iterative"])
def test_world_material_clocks_and_recording(wall, tmp_path):
    scene = fluid_scene("cloth" if wall == "iterative" else wall)
    water = scene.fluids["water"]
    if wall == "bonded":
        scene.fem = sheets()
        water.settings = replace(
            water.settings, dynamic_topology=True, box=(0.4, 0.4, 0.4)
        )
    if wall in ("iterative", "bonded", "mixed"):
        water.settings = replace(water.settings, coupling_iterations=2)
    model, sim = reload_pair(scene, tmp_path)
    left, right = sim.worlds
    reports = sim.execution_report()
    assert all(r["fluid"]["concurrent"] == 2 for r in reports)
    if wall == "bonded":
        for world, report in zip(sim.worlds, reports, strict=True):
            fem = report["fem"]
            assert fem["interfaces"] == len(world.bonds.peak)
            assert fem["patch_workers"] == world.mesh_budget.workers(fem["interfaces"])
            assert fem["gather_workers"] == world.mesh_budget.workers(fem["vertices"])
        assert left.bonds is not right.bonds
    if wall == "mixed":
        sim.set_forces(np.ones((11, 3)) * 1e-4, material="rod", env_ids=[1])
        assert not left.rod.forces.any() and right.rod.forces.any()
    sim.step()
    assert sim.positions("water", device="cuda").shape == (2, 27, 3)
    before = {name: left.positions(name) for name in model.assets}
    sim.reset([1])
    assert [w.frames for w in sim.worlds] == [1, 0]
    assert sim.time == sim.dt
    if wall == "mixed":
        graph, peer = sim.graph, sim._solvers[0]
        cut_mixed(sim, 1)
        assert sim.worlds[0] is left and sim._solvers[0] is peer
        assert sim.graph is not graph
        with pytest.raises(RuntimeError, match="invalidated"):
            graph.replay()
        assert left.topology == model.topology
        prior = left.rod.forces.copy()
        with pytest.raises(ValueError):
            sim.set_forces(np.ones((11, 3)), material="rod")
        np.testing.assert_array_equal(left.rod.forces, prior)
        with pytest.raises(ValueError, match="matching shapes"):
            sim.positions("rope")
        values, offsets = sim.velocities("rope", packed=True)
        np.testing.assert_array_equal(offsets, [0, 11, len(values)])
        sim.set_forces(values * 1e-4, material="rod", packed=True)
        np.testing.assert_array_equal(sim.worlds[1].rod.forces, values[11:] * 1e-4)
    for name, values in before.items():
        np.testing.assert_array_equal(values, left.positions(name))
    sim.reset()
    run = sim.capture_run(record=5)
    assert run.launch([2, 3]).result()["error"] == 0
    run.reset_mask.copy_(np.array([False, True]))
    run.reset(mask=run.reset_mask)
    assert run.launch([2, 1]).result()["error"] == 0
    for w, record, frame in zip(sim.worlds, run.records, [4, 1], strict=True):
        assert w.frames == w.flow.check()[3] == frame
        if wall == "mixed":
            assert w.rod.frames == w.mpm.steps == frame
        for name in model.assets:
            np.testing.assert_allclose(
                record.samples[name][frame].numpy(), w.positions(name), atol=1e-6
            )
    sim.reset()
    sim.step()
    assert all(w.frames == w.flow.check()[3] == 1 for w in sim.worlds)


def test_reuse_compiled_material_model():
    model = solids().to_model()
    first, second = Simulation(model), Simulation(model)
    assert first.world.bonds.bound is first.world
    assert second.world.bonds.bound is second.world
    assert model.bonded.bound is None
    assert first.mpm.x.data_ptr() != second.mpm.x.data_ptr()
    before = {name: second.positions(name) for name in model.assets}
    first.world.set_forces([0, 0, 0.001], material="rod")
    first.step()
    for name in model.assets:
        np.testing.assert_array_equal(second.positions(name), before[name])


def test_shared_material_domains(tmp_path):
    from enjade import MPMSnow

    scene = fluid_scene("mixed")
    water = scene.fluids["water"]
    scene.fluids["drop"] = replace(water, positions=water.positions[:8] + [0.04, 0, 0])
    clay = scene.mpm["clay"]
    delta = [-0.09, 0.04, 0]
    snow = MPMSnow(young=7e4, density=300, poisson=0.32)
    scene.mpm["snow"] = replace(
        clay,
        material=snow,
        positions=clay.positions + delta,
        surface=replace(clay.surface, vertices=clay.surface.vertices + delta),
    )
    rope = scene.rods["rope"]
    scene.rods["wire"] = replace(
        rope,
        centerline=rope.centerline + [0, 0.04, 0],
        material=CosseratMaterial(radius=0.002, young=5e6, yield_curvature=3),
    )
    wall = scene.cloth["wall"]
    scene.cloth["other"] = replace(wall, position=(0.14, 0.14, 0.24))
    model, sim = reload_pair(scene, tmp_path)
    w = sim.worlds[1]
    assert w.mpm.fields == 1 and len(w.mpm.regions) == 2
    np.testing.assert_allclose(w.mpm.mass.numpy()[64:], 0.006**3 * snow.density)
    assert len(w.flow.x) == 35
    assert w.rod.rods[1].material.radius == 0.002
    sim.step()
    other = w.positions("other")
    assert seed_crack(sim.topology,
        [0.133, 0, 0], [1, 0, 0], material="fem", name="wall", env_id=1, gap=0.002
    )
    np.testing.assert_allclose(other, sim.worlds[1].positions("other"), atol=1e-6)
    sim.step()
    packed, offsets = sim.positions("wall", packed=True, device="cuda")
    np.testing.assert_array_equal(offsets.numpy(), [0, 9, len(packed)])
    np.testing.assert_array_equal(packed.numpy()[9:], sim.worlds[1].positions("wall"))
    sim.reset()
    run = sim.capture_run(record=2)
    assert run.launch([1, 2]).result()["error"] == 0
    for name in model.assets:
        np.testing.assert_allclose(
            run.records[1].samples[name][2].numpy(),
            sim.worlds[1].positions(name),
            atol=1e-6,
        )


@pytest.mark.usefixtures("both_transfers")
@pytest.mark.parametrize("with_skin", [False, True])
def test_shared_grid_material_order(with_skin):
    from enjade import MPMCfg, MPMSnow

    settings = MPMSettings(
        nodes=17,
        spacing=0.04,
        dt=0.001,
        sweeps=5,
        gravity=(0, 0, 0),
    )
    x = (np.indices((2, 2, 2)).reshape(3, -1).T - 0.5) * 0.009 + 0.31
    clay = MPMCfg(
        positions=x,
        velocities=x * 0 + [0.1, 0, 0],
        rest_volumes=0.008**3,
        material=MPMClay(),
        settings=settings,
    )
    snow = MPMCfg(
        positions=x + [0.018, 0, 0],
        velocities=x * 0 - [0.1, 0, 0],
        rest_volumes=0.008**3,
        material=MPMSnow(young=70000, poisson=0.32, density=300),
    )
    if with_skin:
        from stflip_suite import shell

        from enjade import TriangleMeshCfg

        vertices, faces = shell(np.full(3, .017), x.min(axis=0) - .004, 1, True)
        clay.surface = TriangleMeshCfg(vertices=vertices, faces=faces)
    results = []
    for objects in ({"clay": clay, "snow": snow}, {"snow": snow, "clay": clay}):
        sim = Simulation(SceneCfg(mpm=objects))
        assert sim.mpm.fields == 1 and sim.mpm.labels is None
        for _ in range(4):
            sim.step()
        assert sim.velocities("clay")[0, :, 0].mean() < 0.09
        if with_skin:
            assert not sim.world.tree_specs
            np.testing.assert_allclose(sim.mpm.embedding_state.positions.numpy()[:len(x)],
                                       sim.positions("snow")[0], atol=1e-6)
        results.append(np.vstack([sim.velocities(k)[0] for k in ("clay", "snow")]))
    np.testing.assert_allclose(*results, atol=5e-5)


def test_named_fluid_objects_share_projection():
    scene = fluid_scene("none")
    water = scene.fluids["water"]
    p = water.positions
    v = (p.mean(axis=0) - p) * 4
    scene.fluids["water"] = replace(water, velocities=v)
    single = Simulation(scene)
    single.step()
    scene.fluids = {
        "left": replace(water, positions=p[:9], velocities=v[:9]),
        "right": replace(water, positions=p[9:], velocities=v[9:]),
    }
    sim = Simulation(scene)
    run = sim.capture_run(record=1)
    assert run.launch(1).result()["error"] == 0
    np.testing.assert_allclose(
        run.records[0].positions[1].numpy(), single.positions()[0], atol=1e-6
    )
    np.testing.assert_allclose(
        sim.positions("right")[0], single.positions()[0, 9:], atol=1e-6
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_section_tangent_in_shared_pcg(mixed):
    rod = strand()
    sim = Simulation(SceneCfg(rods={"rope": rod}, mpm={"clay": particles()} if mixed else {}))
    sim.step()
    a = sim.rod.matrix.numpy()[:, :114].reshape(-1, 6, 19)
    np.testing.assert_allclose(a[0, :, 12:18], a[1, :, 6:12].T, atol=1e-10)
    assert a[0, 0, 12] == pytest.approx(-rod.stiffness[2] / rod.length[0], rel=2e-6)


def test_whole_world_rod_write_is_rigid_and_atomic():
    sim = Simulation(SceneCfg(rods={"rope": strand()}), cfg=SimulationCfg(dt=.001, gravity=(0, 0, 0)))
    w = sim.world
    q = w.positions()
    q[:, 2] += .01
    v = np.zeros_like(q)
    v[:, 0] = .2
    w.set_kinematics(q, v)
    bad = q.copy()
    bad[0, 1] += .002
    with pytest.raises(ValueError, match="rigid section"):
        w.set_kinematics(bad, v)
    np.testing.assert_allclose(w.positions(), q, atol=1e-7)
    sim.step()
    np.testing.assert_allclose(w.positions(), q + .001 * v, atol=2e-6)


def test_bound_peak_write_survives_device_step():
    b = sheets()
    sim = Simulation(SceneCfg(fem=b))
    with pytest.raises(ValueError):
        b.peak[:] = .02
    peak = np.full_like(b.peak, .02)
    b.peak = peak
    with pytest.raises(ValueError):
        b.peak = -peak
    sim.step()
    np.testing.assert_allclose(b.peak, peak)
    sim.reset()
    assert not b.peak.any()


@pytest.mark.parametrize("forward", [False, True])
def test_grid_adaptive_exit_and_history(forward):
    from enjade import SolverSettings

    m = particles((0, 0, 0))
    m.F.copy_(np.tile(np.diag([1.1, 1, 1]).reshape(1, 9).astype("f"), (16, 1)))
    settings = SolverSettings(inner=5, inner_rtol=1e-4, residual_forwarding=forward)
    sim = Simulation(SceneCfg(mpm={"clay": m}),
                     cfg=SimulationCfg(dt=.001, sweeps=5, gravity=(0, 0, 0), solver=settings))
    sim.enable_graph()
    sim.step()
    report = sim.execution_report()[0]["inner"]
    assert report["calls"] == 5
    assert report["early"] > 0
    assert 0 < report["updates"] < (5 - int(forward)) * report["calls"]
    history = sim._solvers[0].pcg.history
    if forward:
        assert np.linalg.norm(history.numpy()) > 0
        sim.reset()
        assert not history.numpy().any()
    else:
        assert history is None


@pytest.mark.parametrize("grid", [False, True])
def test_live_budget_keeps_section_preconditioner(grid, monkeypatch):
    from enjade import SolverSettings

    scene = SceneCfg(rods={"rope": strand()}, mpm={"clay": particles()} if grid else {})
    sim = Simulation(scene, cfg=SimulationCfg(dt=.001, solver=SolverSettings(inner_rtol=1e-5)))
    pcg = sim._solvers[0].pcg
    assert not hasattr(pcg.assembly, "unit_start")
    direction = pcg.workspace.direction.data_ptr()
    run = sim.capture_run()
    for inner in (1, 7):
        run.set_iteration_budget(outer=4, inner=inner)
        assert run.launch(1).result()["error"] == 0
        pcg = sim._solvers[0].pcg
        assert any(t is pcg.history.cute_flat for t in pcg._submit_solve._arguments) == (inner > 1)
        assert len(pcg.workspace.sums) == 2 * inner + 1
        assert pcg.workspace.direction.data_ptr() == direction
        assert sim.execution_report()[0]["pcg"]["inner"] == inner
    old = pcg.workspace
    with monkeypatch.context() as patch:
        def fail():
            raise RuntimeError("injected capture failure")
        patch.setattr(run, "_capture_frames", fail)
        with pytest.raises(RuntimeError, match="injected capture"):
            run.set_iteration_budget(outer=3, inner=2)
    assert pcg.inner == 7 and pcg.workspace is old
    assert any(t is old.sums.cute_flat for t in pcg._submit_solve._arguments)
    assert run.launch(1).result()["error"] == 0


@pytest.mark.parametrize("wall", ["none", "rod", "mixed"])
def test_one_worker_keeps_full_domain_coverage(wall, monkeypatch):
    from enjade.solver._schedule.policy import MeshBudget

    scene = fluid_scene(wall, size=7)
    if wall == "rod":
        scene.cloth.update(fluid_scene("cloth", size=7).cloth)
    if wall != "none":
        scene.rods["rope"].centerline = np.linspace([.04, .04, .1], [.2, .04, .1], 21)
    model = scene.to_model()
    ref = Simulation(model)
    monkeypatch.setattr(MeshBudget, "share", property(lambda self: 1))
    if wall == "rod":
        monkeypatch.setattr(MeshBudget, "resident_rows", lambda self, nodes, grid_nodes, static_work: (32, 1))
    sim = Simulation(model)
    report, = sim.execution_report()
    assert report["fluid"]["grid_workers"] == report["fluid"]["pressure_workers"] == 1
    if wall != "none":
        assert report["rod"]["workers"] == report["rod"]["assembly_workers"] == report["pcg"]["workers"] == 1
    if wall == "mixed":
        assert report["mpm"]["numeric_grid"] == report["mpm"]["product_grid"] == report["mpm"]["support_grid"] == 1
        assert report["fem"]["vertices"] == 9 and report["fem"]["overlap"]
    for _ in range(3):
        ref.step()
        sim.step()
    for name in model.assets:
        np.testing.assert_allclose(sim.positions(name), ref.positions(name), atol=2e-6)


@pytest.mark.parametrize("sections, forward", [(11, False), (129, True)])
def test_pcr_and_jacobi_share_residual_step(monkeypatch, sections, forward):
    from enjade import RodCfg, SolverSettings
    from enjade.solver._schedule.policy import MeshBudget

    x = np.linspace([.04, .04, .1], [.04 + .01 * (sections - 1), .04, .1], sections)
    scene = SceneCfg(rods={"rope": RodCfg(centerline=x, pinned=(0,))}, mpm={"clay": particles()})
    cfg = SimulationCfg(dt=.001, sweeps=5, solver=SolverSettings(
        inner=5, inner_rtol=1e-5, residual_forwarding=forward,
    ))
    model = scene.to_model(cfg)
    # Keep the dense ring search identical across the two PCG schedules.
    capacity = 262144 if sections > 128 else 0
    parallel = Simulation(model, cfg=cfg, cache_capacity=capacity)
    monkeypatch.setattr(MeshBudget, "parallel_jacobi", lambda *_: 0)
    serial = Simulation(model, cfg=cfg, cache_capacity=capacity)
    for sim in (parallel, serial):
        plan = sim.execution_report()[0]["pcg"]
        assert plan["preconditioners"] == ("block_jacobi", "pcr")
        assert plan["parallel_preconditioning"] == (sim is parallel)
        assert sim.graph is not None
        for _ in range(4):
            sim.step()
    for name in ("rope", "clay"):
        np.testing.assert_allclose(parallel.positions(name), serial.positions(name), atol=2e-6)
        np.testing.assert_allclose(parallel.velocities(name), serial.velocities(name), atol=2e-5)


def test_named_shell_survives_grid_prefix():
    model = SceneCfg(cloth=fluid_scene("cloth").cloth).to_model()
    expected = model.rest.numpy()
    model.add_mpm(particles())
    sim = Simulation(model, cfg=SimulationCfg(dt=.001))
    np.testing.assert_array_equal(sim.world.positions("wall"), expected)
    run = sim.capture_run(record=1)
    run.launch(1).result()
    np.testing.assert_allclose(run.records[0].samples["wall"][1].numpy(), sim.world.positions("wall"))


@pytest.mark.parametrize("material", ["fem", "rod", "mpm", "skin", "mixed"])
@pytest.mark.parametrize("shape", ["sphere", "capsule", "box", "cylinder", "convex", "mesh"])
def test_analytic_opening(material, shape):
    from solver_helpers import dat_pair

    body = dat_pair(shape, "mesh")[0]
    if material in ("skin", "mixed"):
        clay = fluid_scene("mixed").mpm["clay"]
        scene = SceneCfg(mpm={"skin": clay}, obstacles=(body,))
        if material == "mixed":
            scene.mpm["points"] = replace(clay, surface=None, positions=clay.positions - [.0, .06, 0])
        sim = Simulation(scene, cfg=SimulationCfg(dt=.002))
        material, point, gap = "mpm", [.2, .18, .14], .003
    else:
        sim = Simulation(replace(solids(), obstacles=(body,)), cfg=SimulationCfg(dt=.001))
        point, gap = {"fem": ([.237, .24, .22], .0015), "rod": ([.25, .31, .4], .004),
                      "mpm": ([.31, .31, .31], .003)}[material]
    before = sim.world.body_pose.numpy()
    if material == "rod":
        assert seed_section(sim.topology, 5, gap=gap)
    else:
        assert seed_crack(sim.topology, point, [1, 0, 0], gap=gap, material=material)
    np.testing.assert_array_equal(sim.world.body_pose.numpy(), before)
    sim.step()

def test_particle_opening_crosses_sphere():
    from enjade.model.body_model import BodyModel
    from enjade.model.opening import OpeningConflict
    from enjade.model.primitive import Primitive

    # The outer sample moves from x=.3235 to .3385. Both endpoints clear the sphere.
    body = BodyModel([], [], 1., np.eye(3), primitives=(Primitive.sphere(.001),),
                     translation=(.331, .3055, .3055))
    sim = Simulation(replace(solids(), obstacles=(body,)), cfg=SimulationCfg(dt=.001))
    world = sim.world
    before = sim.positions("mpm").copy()
    with pytest.raises(OpeningConflict, match="body"):
        seed_crack(sim.topology, [.31]*3, [1, 0, 0], material="mpm", gap=.03)
    assert sim.world is world and not sim.topology.events
    np.testing.assert_array_equal(sim.positions("mpm"), before)
