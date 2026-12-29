"""Public composition, material indexing and cross-material stepping."""

from dataclasses import replace

import numpy as np
import pytest
from contracts.scenes import fluid_scene, particles, sheets, solids, strand

from enjade import (
    CosseratMaterial,
    Model,
    MPMCfg,
    MPMClay,
    MPMSettings,
    MPMSnow,
    PlaneCfg,
    RodCfg,
    SceneCfg,
    Simulation,
    SimulationCfg,
    SolidCfg,
    SolverSettings,
)


@pytest.mark.parametrize("mixed", [False, True])
def test_interface_commands_and_immediate_history(mixed):
    scene = solids(mixed, gravity=(0, 0, 0))
    b = scene.fem
    sim = Simulation(scene, cfg=SimulationCfg(dt=.001, gravity=(0, 0, 0)))
    w = sim.world
    span = w.model.material_slice("fem")
    q = sim.positions("fem")[0]
    q[4:, 2] += .004
    w.set_kinematics(q, np.zeros_like(q), material="fem")
    expected = np.arange(24).reshape(-1, 3).astype("f4") * 1e-5
    w.set_forces(expected, material="fem")
    sim.step()
    assert np.min(b.peak) > .003
    np.testing.assert_array_equal(w.force[span].numpy(), expected)
    with pytest.raises(ValueError, match="Invalid targets"):
        w.set_targets(q[:-1], material="fem")
    prefix = w.target[:span.start].numpy()
    q = w.positions("fem")
    w.set_targets(q, material="fem")
    np.testing.assert_array_equal(w.target[:span.start].numpy(), prefix)
    np.testing.assert_array_equal(w.target[span].numpy(), q)
    sim.step()
    sim.reset()
    assert not b.peak.any()


def test_unbound_inputs():
    m = particles()
    with pytest.raises(ValueError, match="gravity"):
        Simulation(SceneCfg(rods={"rod": strand()}, mpm={"mpm": m}), cfg=SimulationCfg(dt=.001, gravity=(0, 0, 0)))
    assert not m.attached
    with pytest.raises(ValueError, match="directly"):
        Simulation(SceneCfg(fem=sheets().model))


@pytest.mark.parametrize("with_fem", [False, True])
def test_particle_commands_and_reset(with_fem):
    b = sheets() if with_fem else None
    scene = SceneCfg(fem=b, mpm={"mpm": particles((0, 0, 0))}, planes={"floor": PlaneCfg()} if b else {})
    sim = Simulation(scene)
    assert sim.positions("mpm").shape == (1, 16, 3)
    if b:
        assert b.model.mpm is None and not len(b.model.planes) and len(sim.world.model.planes) == 1
        sim.set_forces(np.zeros((8, 3)), material="fem")
    with pytest.raises(ValueError, match="Point loads"):
        sim.set_forces(np.zeros_like(sim.mpm.x.numpy()), material="mpm")
    sim.step()
    np.testing.assert_array_equal(sim.velocities("mpm")[0], sim.mpm.v.numpy())
    assert sim.time == sim.mpm.snapshot()["time"] == .001
    sim.step()
    assert sim.mpm.steps == 2
    sim.reset()
    assert sim.time == 0 and sim.topology.counts()["mpm"] == 1
    if b:
        assert sim.positions("fem").shape == (1, 8, 3)


def test_local_rod_forces_keep_gravity_and_torques(monkeypatch):
    from enjade.common import runtime as gpu

    system = Simulation(
        SceneCfg(rods={"rod": strand()}), cfg=SimulationCfg(gravity=(0, 0, -3), dt=0.001)
    )
    torques = np.full((13, 3), 1.0e-8)
    with gpu.stream(gpu.Stream()):
        system.rod.set_load(torques=torques, gravity=(0, 0, -3))
    np.testing.assert_array_equal(system.rod.torques, torques)
    with monkeypatch.context() as patch:
        read = gpu.Tensor.numpy
        def scalar(t):
            assert t.numel() == 1, t.shape
            return read(t)

        patch.setattr(gpu.Tensor, "numpy", scalar)
        system.set_forces(gpu.tensor([0., 0., 1.e-5], dtype="float32"), material="rod")
    np.testing.assert_array_equal(system.rod.forces, np.broadcast_to(np.float32([0, 0, 1.e-5]), (13, 3)))
    np.testing.assert_array_equal(system.rod.gravity, [0, 0, -3])
    np.testing.assert_array_equal(system.rod.torques, torques)
    system.step()
    np.testing.assert_array_equal(system.velocities("rod")[0], system.rod.download()[0].v)
    assert system.time == 0.001
    system.reset()
    assert system.time == 0
    assert not system.rod.forces.any() and not system.rod.torques.any()
    np.testing.assert_allclose(system.rod.load.numpy()[:, :3], system.rod.mass[:, None] * [0, 0, -3])


def reload_pair(scene, tmp_path):
    path = tmp_path / "scene.npz"
    model = scene.to_model()
    model.save(path)
    return model, Simulation(Model.load(path), num_envs=2)


@pytest.mark.parametrize("wall", ["none", "mixed", "bonded", "iterative"])
def test_world_material_clocks_and_recording(wall, tmp_path, monkeypatch):
    from enjade.solver.world import RuntimeBatch

    builds = []
    init = RuntimeBatch.__init__

    def track(batch, worlds):
        builds.extend(worlds)
        init(batch, worlds)

    monkeypatch.setattr(RuntimeBatch, "__init__", track)
    scene = fluid_scene("cloth" if wall == "iterative" else wall)
    water = scene.fluids["water"]
    if wall == "bonded":
        scene.fem = sheets()
        water.settings = replace(water.settings, dynamic_topology=True, box=(0.4, 0.4, 0.4))
    if wall in ("iterative", "bonded", "mixed"):
        water.settings = replace(water.settings, coupling_iterations=2)
    model, sim = reload_pair(scene, tmp_path)
    left, right = sim.worlds
    expected = [w for w in sim.worlds if w.has_solid]
    batches = tuple(sim.runtime_batches)
    assert builds == expected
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
        assert left.topology == {"rod": 1, "fem": 9, "mpm": 1, "fluid": 27}
        for component in (left.rod, left.flow):
            assert not hasattr(component, "step") and not hasattr(component, "reset")
    sim.step()
    assert sim.positions("water", device="cuda").shape == (2, 27, 3)
    before = {name: left.positions(name) for name in model.assets}
    sim.reset([1])
    assert [w.frames for w in sim.worlds] == [1, 0]
    assert sim.time == sim.dt
    if wall == "mixed":
        assert not right.rod.forces.any()
        graph, peer = sim.graph, sim._solvers[0]
        water_before = right.positions("water")
        from enjade.model.fem_topology import reserve_fem
        reserve_fem(sim, 1)
        expected.append(right)
        assert sim.runtime_batches[0] is batches[0] and sim.runtime_batches[1] is not batches[1]
        batches = tuple(sim.runtime_batches)
        assert right.flow.rod is right.rod and right.flow.world is right.rod.world is right
        np.testing.assert_array_equal(right.positions("water"), water_before)
        assert left.topology == right.topology
        assert sim.worlds[0] is left and sim._solvers[0] is peer
        assert sim.graph is not graph and sim.graph.key.current(sim)
        with pytest.raises(RuntimeError, match="invalidated"):
            graph.replay()
        assert left.topology == model.topology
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
    check_recording(sim, run, [4, 1])
    sim.reset()
    sim.step()
    assert all(w.frames == w.flow.check()[3] == 1 for w in sim.worlds)
    assert builds == expected and tuple(sim.runtime_batches) == batches


def test_shared_material_domains(tmp_path):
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
    assert w.topology["mpm"] == 1 and len(w.mpm.regions) == 2
    np.testing.assert_allclose(w.mpm.mass.numpy()[64:], 0.006**3 * snow.density)
    assert len(w.flow.x) == 35
    assert w.rod.rods[1].material.radius == 0.002
    sim.step()
    assert w.rod.world is w and len(w.positions("wire")) == len(rope.centerline)
    assert not np.array_equal(w.positions("other"), w.positions("wall"))
    sim.step()
    packed, offsets = sim.positions("wall", packed=True, device="cuda")
    np.testing.assert_array_equal(offsets.numpy(), [0, 9, len(packed)])
    np.testing.assert_array_equal(packed.numpy()[9:], sim.worlds[1].positions("wall"))
    sim.reset()
    assert len(Simulation(scene).positions("wire")[0]) == len(rope.centerline)
    run = sim.capture_run(record=2)
    assert run.launch([1, 2]).result()["error"] == 0
    check_recording(sim, run, [1, 2])


def check_recording(sim, run, frames):
    for w, record, frame in zip(sim.worlds, run.records, frames, strict=True):
        assert w.frames == w.flow.check()[3] == frame
        if w.rod:
            assert w.rod.frames == w.mpm.steps == frame
        for name in w.model.assets:
            np.testing.assert_allclose(record.samples[name][frame].numpy(), w.positions(name), atol=1e-6)


@pytest.mark.usefixtures("both_transfers")
@pytest.mark.parametrize("with_skin", [False, True])
def test_shared_grid_material_order(with_skin):
    settings = MPMSettings(nodes=17, spacing=0.04, dt=0.001, sweeps=5, gravity=(0, 0, 0))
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
        assert sim.topology.counts()["mpm"] == 1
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
    np.testing.assert_allclose(sim.positions("right")[0], single.positions()[0, 9:], atol=1e-6)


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
    rod = strand()
    scene = SceneCfg(rods={"rope": rod}, mpm={"clay": particles()} if grid else {})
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
    a = sim.rod.matrix.numpy()[:, :114].reshape(-1, 6, 19)
    np.testing.assert_allclose(a[0, :, 12:18], a[1, :, 6:12].T, atol=1e-10)
    assert a[0, 0, 12] == pytest.approx(-rod.stiffness[2] / rod.length[0], rel=2e-6)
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


@pytest.mark.parametrize("solid", [False, True])
def test_named_fem_survives_grid_prefix(solid):
    if solid:
        expected = .1 + .04 * np.vstack((np.zeros(3), np.eye(3)))
        wall = SolidCfg(vertices=expected, tets=[[0, 1, 2, 3]])
        model = SceneCfg(solids={"wall": wall}, mpm={"clay": particles()}).to_model()
        expected = expected.astype(np.float32)
    else:
        model = SceneCfg(cloth=fluid_scene("cloth").cloth).to_model()
        expected = model.rest.numpy()
        model.add_mpm(particles())
    sim = Simulation(model, cfg=SimulationCfg(dt=.001))
    np.testing.assert_array_equal(sim.world.positions("wall"), expected)
    run = sim.capture_run(record=1)
    run.launch(1).result()
    np.testing.assert_allclose(run.records[0].samples["wall"][1].numpy(), sim.world.positions("wall"))
