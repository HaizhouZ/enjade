"""Public composition, material indexing and cross-material stepping."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from contracts.scenes import clay_cfg, fluid_scene, sheets, solids, strand

import enjade as ej
from enjade import (
    ClothCfg,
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
    TriangleMeshCfg,
)
from enjade.backend import runtime as gpu

if TYPE_CHECKING:
    from enjade.api.device_run import DeviceRunAlgo
    from enjade.api.world import RuntimeBatch, World
    from enjade.backend.runtime import Tensor


@pytest.mark.parametrize("mixed", [False, True])
def test_fem_commands_and_reset(mixed: bool):
    scene = solids(mixed, gravity=(0, 0, 0))
    sim = Simulation(scene, cfg=SimulationCfg(dt=0.001, gravity=(0, 0, 0)))
    w = sim.world
    span = w.model.material_slice("fem")
    q = sim.positions("fem")[0]
    q[4:, 2] += 0.004
    w.set_kinematics(q, np.zeros_like(q), material="fem")
    expected = np.arange(24).reshape(-1, 3).astype("f4") * 1e-5
    w.set_forces(expected, material="fem")
    sim.step()
    np.testing.assert_array_equal(w.force[span].numpy(), expected)
    with pytest.raises(ValueError, match="Invalid targets"):
        w.set_targets(q[:-1], material="fem")
    prefix = w.target[: span.start].numpy()
    q = w.positions("fem")
    w.set_targets(q, material="fem")
    np.testing.assert_array_equal(w.target[: span.start].numpy(), prefix)
    np.testing.assert_array_equal(w.target[span].numpy(), q)
    sim.step()
    sim.reset()
    assert isinstance(scene.fem, ClothCfg)
    assert isinstance(scene.fem.geometry, TriangleMeshCfg)
    np.testing.assert_array_equal(
        w.positions("fem"), np.asarray(scene.fem.geometry.vertices, dtype=np.float32)
    )


def test_unbound_inputs():
    m = clay_cfg()
    with pytest.raises(ValueError, match="gravity"):
        Simulation(
            SceneCfg(rods={"rod": strand()}, mpm={"mpm": m}),
            cfg=SimulationCfg(dt=0.001, gravity=(0, 0, 0)),
        )
    Simulation(SceneCfg(mpm={"mpm": m}))


@pytest.mark.parametrize("with_fem", [False, True])
def test_particle_commands_and_reset(with_fem: bool):
    b = sheets() if with_fem else None
    scene = SceneCfg(
        fem=b,
        mpm={"mpm": clay_cfg((0, 0, 0))},
        planes={"floor": PlaneCfg()} if b else {},
    )
    sim = Simulation(scene)
    assert sim.mpm is not None
    assert sim.positions("mpm").shape == (1, 16, 3)
    if b:
        assert len(sim.world.model.planes) == 1
        sim.set_forces(np.zeros((8, 3)), material="fem")
    with pytest.raises(ValueError, match="Point loads"):
        sim.set_forces(np.zeros_like(sim.mpm.x.numpy()), material="mpm")
    sim.step()
    np.testing.assert_array_equal(sim.velocities("mpm")[0], sim.mpm.v.numpy())
    assert sim.time == sim.mpm.snapshot()["time"] == 0.001
    sim.step()
    assert sim.mpm.steps == 2
    sim.reset()
    assert sim.time == 0 and sim.topology.counts()["mpm"] == 1
    if b:
        assert sim.positions("fem").shape == (1, 8, 3)


def test_local_rod_forces_keep_gravity_and_torques(monkeypatch: pytest.MonkeyPatch):
    from enjade.backend import runtime as gpu

    system = Simulation(
        SceneCfg(rods={"rod": strand()}),
        cfg=SimulationCfg(gravity=(0, 0, -3), dt=0.001),
    )
    assert system.rod is not None
    torques = np.full((13, 3), 1.0e-8)
    with gpu.stream(gpu.Stream()):
        system.rod.set_load(torques=torques, gravity=(0, 0, -3))
    np.testing.assert_array_equal(system.rod.torques, torques)
    with monkeypatch.context() as patch:
        read = gpu.Tensor.numpy

        def scalar(t: Tensor):
            assert t.numel() == 1, t.shape
            return read(t)

        patch.setattr(gpu.Tensor, "numpy", scalar)
        system.set_forces(
            gpu.tensor([0.0, 0.0, 1.0e-5], dtype="float32"), material="rod"
        )
    np.testing.assert_array_equal(
        system.rod.forces, np.broadcast_to(np.float32([0, 0, 1.0e-5]), (13, 3))
    )
    np.testing.assert_array_equal(system.rod.gravity, [0, 0, -3])
    np.testing.assert_array_equal(system.rod.torques, torques)
    system.step()
    np.testing.assert_array_equal(
        system.velocities("rod")[0], system.rod.download()[0].v
    )
    assert system.time == 0.001
    system.reset()
    assert system.time == 0
    assert not system.rod.forces.any() and not system.rod.torques.any()
    np.testing.assert_allclose(
        system.rod.load.numpy(expected=np.float64)[:, :3],
        system.rod.mass[:, None] * [0, 0, -3],
    )


def reload_pair(scene: SceneCfg, tmp_path: Path) -> tuple[Model, Simulation]:
    path = tmp_path / "scene.npz"
    model = scene.to_model()
    model.save(path)
    return model, Simulation(Model.load(path), num_envs=2)


@pytest.mark.parametrize("wall", ["none", "mixed", "iterative"])
def test_world_material_clocks_and_recording(
    wall: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from enjade.api.world import RuntimeBatch

    builds: list[World[Tensor]] = []
    init = RuntimeBatch.__init__

    def track(batch: RuntimeBatch, worlds: list[World[Tensor]]) -> None:
        builds.extend(worlds)
        init(batch, worlds)

    monkeypatch.setattr(RuntimeBatch, "__init__", track)
    scene = fluid_scene("cloth" if wall == "iterative" else wall)
    water = scene.fluids["water"]
    if wall in ("iterative", "mixed"):
        water.settings = replace(water.settings, coupling_iterations=2)
    model, sim = reload_pair(scene, tmp_path)
    left, right = sim.worlds
    expected = [w for w in sim.worlds if w.has_solid]
    batches = tuple(sim.runtime_batches)
    assert builds == expected
    reports = sim.execution_report()
    for report in reports:
        assert "fluid" in report
        assert report["fluid"]["concurrent"] == 2
    if wall == "mixed":
        assert left.rod is not None and right.rod is not None
        assert left.flow is not None and right.flow is not None
        sim.set_forces(np.ones((11, 3)) * 1e-4, material="rod", env_ids=[1])
        assert not left.rod.forces.any() and right.rod.forces.any()
        assert left.topology == {"rod": 1, "fem": 9, "mpm": 1, "fluid": 27}
        for component in (left.rod, left.flow):
            assert not hasattr(component, "step") and not hasattr(component, "reset")
    sim.step()
    assert sim.positions("water", device="cuda").shape == (2, 27, 3)
    assert model.assets is not None
    before = {name: left.positions(name) for name in model.assets}
    sim.reset([1])
    assert [w.frames for w in sim.worlds] == [1, 0]
    assert sim.time == sim.dt
    if wall == "mixed":
        assert right.rod is not None and right.flow is not None
        assert not right.rod.forces.any()
        assert right.flow.is_current() and right.rod.bound_to(right.domain_generation)
        assert left.topology == model.topology
        values, offsets = sim.velocities("rope", packed=True)
        np.testing.assert_array_equal(offsets, [0, 11, len(values)])
        sim.set_forces(values * 1e-4, material="rod", packed=True)
        np.testing.assert_array_equal(right.rod.forces, values[11:] * 1e-4)
    for name, values in before.items():
        np.testing.assert_array_equal(values, left.positions(name))
    sim.reset()
    run = sim.capture_run(record=5)
    check_recording(sim, run, [0, 0])
    assert run.launch([2, 3]).result()["error"] == 0
    run.reset_mask.copy_(np.array([False, True]))
    run.reset(mask=run.reset_mask)
    assert run.launch([2, 1]).result()["error"] == 0
    check_recording(sim, run, [4, 1])
    sim.reset()
    sim.step()
    for w in sim.worlds:
        assert w.flow is not None
        assert w.frames == w.flow.check()[3] == 1
    assert builds == expected and tuple(sim.runtime_batches) == batches
    if wall == "mixed":

        def geometry(w: World[Tensor]):
            assert w.rod is not None and w.flow is not None
            return (
                w.model,
                w.position_data,
                w.rod.nodes,
                w.flow.tri,
                w.flow.impulse,
                w.flow.prev,
            )

        original = geometry(right)
        right.model.contact.capacity = 2 * right.cap
        original_cache = right.candidate_capacity
        sim.cache_capacity = 2 * original_cache
        sim.reset([1])
        assert left.candidate_capacity == original_cache
        assert right.candidate_capacity == sim.cache_capacity
        assert all(a is b for a, b in zip(original, geometry(right), strict=True))
        sim.step()
        assert right.flow is not None
        assert right.flow.check()[3] == 1 and right.flow.is_current()


def test_shared_material_domains(tmp_path: Path):
    scene = fluid_scene("mixed")
    assert isinstance(scene.fluids, dict) and isinstance(scene.mpm, dict)
    assert isinstance(scene.rods, dict) and isinstance(scene.cloth, dict)
    water = scene.fluids["water"]
    scene.fluids["drop"] = replace(
        water,
        positions=np.asarray(water.positions, dtype=np.float64)[:8] + [0.04, 0, 0],
    )
    clay = scene.mpm["clay"]
    delta = [-0.09, 0.04, 0]
    snow = MPMSnow(young=7e4, density=300, poisson=0.32)
    scene.mpm["snow"] = replace(
        clay,
        material=snow,
        positions=np.asarray(clay.positions, dtype=np.float64) + delta,
    )
    rope = scene.rods["rope"]
    scene.rods["wire"] = replace(
        rope,
        centerline=np.asarray(rope.centerline, dtype=np.float64) + [0, 0.04, 0],
        material=CosseratMaterial(radius=0.002, young=5e6, yield_curvature=3),
    )
    wall = scene.cloth["wall"]
    scene.cloth["other"] = replace(wall, position=(0.14, 0.14, 0.24))
    _, sim = reload_pair(scene, tmp_path)
    w = sim.worlds[1]
    assert w.mpm is not None and w.flow is not None and w.rod is not None
    assert w.topology["mpm"] == 1 and len(w.mpm.regions) == 2
    np.testing.assert_allclose(
        w.mpm.mass.numpy(expected=np.float32)[64:], 0.006**3 * snow.density
    )
    assert len(w.flow.x) == 35
    assert w.rod.rods[1].material.radius == 0.002
    sim.step()
    assert len(w.positions("wire")) == len(
        np.asarray(rope.centerline, dtype=np.float64)
    )
    assert not np.array_equal(w.positions("other"), w.positions("wall"))
    sim.step()
    packed, offsets = sim.positions("wall", packed=True, device="cuda")
    np.testing.assert_array_equal(offsets.numpy(), [0, 9, len(packed)])
    np.testing.assert_array_equal(packed.numpy()[9:], sim.worlds[1].positions("wall"))
    sim.reset()
    assert len(Simulation(scene).positions("wire")[0]) == len(
        np.asarray(rope.centerline, dtype=np.float64)
    )
    run = sim.capture_run(record=2)
    assert run.launch([1, 2]).result()["error"] == 0
    check_recording(sim, run, [1, 2])


def check_recording(sim: Simulation, run: DeviceRunAlgo, frames: list[int]) -> None:
    for w, record, frame in zip(sim.worlds, run.records, frames, strict=True):
        assert w.flow is not None
        assert w.frames == w.flow.check()[3] == frame
        if w.rod:
            assert w.mpm is not None
            assert w.rod.frames == w.mpm.steps == frame
        assert w.model.assets is not None
        for name in w.model.assets:
            np.testing.assert_allclose(
                np.asarray(record.samples[name][frame].numpy(), dtype=np.float64),
                w.positions(name),
                atol=1e-6,
            )


@pytest.mark.usefixtures("both_transfers")
@pytest.mark.parametrize(
    "solver, impact_tol", [(SolverSettings(), 0.001), (SolverSettings(inner=48), 5e-5)]
)
def test_shared_grid_material_order(solver: SolverSettings, impact_tol: float):
    settings = MPMSettings(
        nodes=17, spacing=0.04, dt=0.001, sweeps=5, gravity=(0, 0, 0)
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
    # Check both the default iteration budget and a converged impact solve.
    cfg = SimulationCfg(
        dt=settings.dt, sweeps=settings.sweeps, gravity=settings.gravity, solver=solver
    )
    results: list[
        tuple[
            npt.NDArray[np.float32 | np.float64], npt.NDArray[np.float32 | np.float64]
        ]
    ] = []
    for objects in ({"clay": clay, "snow": snow}, {"snow": snow, "clay": clay}):
        sim = Simulation(SceneCfg(mpm=objects), cfg=cfg)
        assert sim.topology.counts()["mpm"] == 1
        for _ in range(4):
            sim.step()
        # Four steps close 0.8 mm of a 1 mm gap. Sharing grid support
        # alone must not transfer any impulse between named fields.
        for name, speed in (("clay", 0.1), ("snow", -0.1)):
            np.testing.assert_allclose(sim.velocities(name)[0, :, 0], speed, atol=5e-5)
        before = np.vstack([sim.velocities(k)[0] for k in ("clay", "snow")])
        # First step strictly beyond contact at 5 ms.
        for _ in range(2):
            sim.step()
        assert sim.velocities("clay")[0, :, 0].mean() < 0.09
        assert sim.velocities("snow")[0, :, 0].mean() > -0.09
        assert not sim.world.tree_specs
        assert sim.mpm is not None
        np.testing.assert_allclose(
            sim.mpm.embedding_state.positions.numpy(expected=np.float32),
            sim.mpm.x.numpy(expected=np.float32),
            atol=1e-6,
        )
        after = np.vstack([sim.velocities("clay")[0], sim.velocities("snow")[0]])
        assert clay.material is not None and snow.material is not None
        masses = np.repeat([clay.material.density, snow.material.density], len(x))
        np.testing.assert_allclose(
            masses @ (after - before) / masses.sum(), 0.0, atol=impact_tol
        )
        results.append((before, after))
    np.testing.assert_allclose(results[0][0], results[1][0], atol=5e-5)
    np.testing.assert_allclose(results[0][1], results[1][1], atol=impact_tol)


def test_named_fluid_objects_share_projection():
    scene = fluid_scene("none")
    assert isinstance(scene.fluids, dict)
    water = scene.fluids["water"]
    p = np.asarray(water.positions, dtype=np.float64)
    v = (p.mean(axis=0) - p) * 4
    scene.fluids["water"] = replace(water, velocities=v)
    single = Simulation(
        ej.SceneCfg(fluids={"water": scene.fluids["water"]}).to_model(),
        cfg=SimulationCfg(dt=water.settings.dt, gravity=water.settings.gravity),
    )
    assert single.world.flow is not None
    recorded = single.capture_run(record=1)
    assert not recorded.launch(1).result()["error"]
    np.testing.assert_allclose(
        recorded.records[0].positions[1].numpy(expected=np.float32),
        single.world.flow.render.numpy(expected=np.float32),
    )
    scene.fluids = {
        "left": replace(water, positions=p[:9], velocities=v[:9]),
        "right": replace(water, positions=p[9:], velocities=v[9:]),
    }
    sim = Simulation(scene)
    run = sim.capture_run(record=1)
    assert run.launch(1).result()["error"] == 0
    np.testing.assert_allclose(
        run.records[0].positions[1].numpy(expected=np.float32),
        single.positions()[0],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        sim.positions("right")[0], single.positions()[0, 9:], atol=1e-6
    )


def test_whole_world_rod_write_is_rigid_and_atomic():
    sim = Simulation(
        SceneCfg(rods={"rope": strand()}),
        cfg=SimulationCfg(dt=0.001, gravity=(0, 0, 0)),
    )
    w = sim.world
    q = w.positions()
    q[:, 2] += 0.01
    v = np.zeros_like(q)
    v[:, 0] = 0.2
    w.set_kinematics(q, v)
    bad = q.copy()
    bad[0, 1] += 0.002
    with pytest.raises(ValueError, match="rigid section"):
        w.set_kinematics(bad, v)
    np.testing.assert_allclose(w.positions(), q, atol=1e-7)
    sim.step()
    np.testing.assert_allclose(w.positions(), q + 0.001 * v, atol=2e-6)


@pytest.mark.parametrize("forward", [False, True])
def test_grid_adaptive_exit_and_history(forward: bool):
    m = clay_cfg((0, 0, 0))
    settings = SolverSettings(inner=5, inner_rtol=1e-4, residual_forwarding=forward)
    sim = Simulation(
        SceneCfg(mpm={"clay": m}),
        cfg=SimulationCfg(dt=0.001, sweeps=5, gravity=(0, 0, 0), solver=settings),
    )
    assert sim.mpm is not None
    sim.mpm.F.copy_(np.tile(np.diag([1.1, 1, 1]).reshape(1, 9).astype("f"), (16, 1)))
    sim.enable_graph()
    sim.step()
    execution = sim.execution_report()[0]
    assert "inner" in execution
    report = execution["inner"]
    assert report["calls"] == 5
    assert report["early"] > 0
    assert 0 < report["updates"] < (5 - int(forward)) * report["calls"]
    history = sim.execution.solvers[0].pcg.history
    if forward:
        assert history is not None
        assert np.linalg.norm(history.numpy()) > 0
        sim.reset()
        assert not history.numpy().any()
    else:
        assert history is None


@pytest.mark.parametrize("grid", [False, True])
def test_live_budget_keeps_section_preconditioner(
    grid: bool, monkeypatch: pytest.MonkeyPatch
):
    from enjade.core.data import MatrixFreeWorkspace
    from enjade.solver.pcg.pcg_step import PCGAlgo

    rod = strand()
    scene = SceneCfg(rods={"rope": rod}, mpm={"clay": clay_cfg()} if grid else {})
    sim = Simulation(
        scene, cfg=SimulationCfg(dt=0.001, solver=SolverSettings(inner_rtol=1e-5))
    )
    pcg = sim.execution.solvers[0].pcg
    assert isinstance(pcg, PCGAlgo)
    assert isinstance(pcg.workspace, MatrixFreeWorkspace)
    assert not hasattr(pcg.assembly, "unit_start")
    direction = pcg.workspace.direction.data_ptr()
    run = sim.capture_run()
    for inner in (1, 7):
        run.set_iteration_budget(outer=4, inner=inner)
        assert run.launch(1).result()["error"] == 0
        pcg = sim.execution.solvers[0].pcg
        assert isinstance(pcg, PCGAlgo)
        assert isinstance(pcg.workspace, MatrixFreeWorkspace)
        assert pcg.history is not None
        assert pcg.bound_argument(pcg.history.cute_flat) == (inner > 1)
        assert len(pcg.workspace.sums) == 2 * inner + 1
        assert pcg.workspace.direction.data_ptr() == direction
        report = sim.execution_report()[0]
        assert "pcg" in report
        assert report["pcg"]["inner"] == inner
    assert sim.rod is not None
    a = sim.rod.matrix.numpy(expected=np.float64)[:, :114].reshape(-1, 6, 19)
    np.testing.assert_allclose(a[0, :, 12:18], a[1, :, 6:12].T, atol=1e-10)
    rod = sim.rod.rods[0]
    assert a[0, 0, 12] == pytest.approx(-rod.stiffness[2] / rod.length[0], rel=2e-6)
    old = pcg.workspace
    with monkeypatch.context() as patch:

        def fail():
            raise RuntimeError("injected capture failure")

        patch.setattr(run, "capture_frames", fail)
        with pytest.raises(RuntimeError, match="injected capture"):
            run.set_iteration_budget(outer=3, inner=2)
    assert pcg.inner == 7 and pcg.workspace is old
    assert pcg.bound_argument(old.sums.cute_flat)
    assert run.launch(1).result()["error"] == 0


@pytest.mark.parametrize("wall", ["none", "rod", "mixed"])
def test_one_worker_keeps_full_domain_coverage(
    wall: str, monkeypatch: pytest.MonkeyPatch
):
    from enjade.core.budget import MeshBudget

    scene = fluid_scene(wall, size=7)
    if wall == "rod":
        assert isinstance(scene.cloth, dict)
        scene.cloth.update(fluid_scene("cloth", size=7).cloth)
    if wall != "none":
        scene.rods["rope"].centerline = np.linspace(
            [0.04, 0.04, 0.1], [0.2, 0.04, 0.1], 21
        )
    model = scene.to_model()
    ref = Simulation(model)
    monkeypatch.setattr(MeshBudget, "share", property(lambda self: 1))
    if wall == "rod":

        def resident_rows(
            budget: MeshBudget, nodes: int, grid_nodes: int, static_work: int
        ) -> tuple[int, int]:
            return 32, 1

        monkeypatch.setattr(MeshBudget, "resident_rows", resident_rows)
    sim = Simulation(model)
    (report,) = sim.execution_report()
    assert "fluid" in report
    assert report["fluid"]["grid_workers"] == report["fluid"]["pressure_workers"] == 1
    if wall != "none":
        assert "rod" in report and "pcg" in report
        assert (
            report["rod"]["workers"]
            == report["rod"]["assembly_workers"]
            == report["pcg"]["workers"]
            == 1
        )
    if wall == "mixed":
        assert "mpm" in report and "fem" in report
        assert (
            report["mpm"]["numeric_grid"]
            == report["mpm"]["product_grid"]
            == report["mpm"]["support_grid"]
            == 1
        )
        assert report["fem"]["vertices"] == 9 and report["fem"]["overlap"]
    for _ in range(3):
        ref.step()
        sim.step()
    assert model.assets is not None
    for name in model.assets:
        np.testing.assert_allclose(sim.positions(name), ref.positions(name), atol=2e-6)


@pytest.mark.parametrize("sections, forward", [(11, False), (129, True)])
def test_pcr_and_jacobi_share_residual_step(
    monkeypatch: pytest.MonkeyPatch, sections: int, forward: bool
):
    from enjade.core.budget import MeshBudget

    x = np.linspace(
        [0.04, 0.04, 0.1], [0.04 + 0.01 * (sections - 1), 0.04, 0.1], sections
    )
    scene = SceneCfg(
        rods={"rope": RodCfg(centerline=x, pinned=(0,))}, mpm={"clay": clay_cfg()}
    )
    cfg = SimulationCfg(
        dt=0.001,
        sweeps=5,
        solver=SolverSettings(
            inner=5,
            inner_rtol=1e-5,
            residual_forwarding=forward,
        ),
    )
    model = scene.to_model(cfg)
    # Keep the dense ring search identical across the two PCG schedules.
    capacity = 262144 if sections > 128 else 0
    parallel = Simulation(model, cfg=cfg, cache_capacity=capacity)

    def serial_jacobi(budget: MeshBudget, pcr_workers: int) -> int:
        return 0

    monkeypatch.setattr(MeshBudget, "parallel_jacobi", serial_jacobi)
    serial = Simulation(model, cfg=cfg, cache_capacity=capacity)
    for sim in (parallel, serial):
        report = sim.execution_report()[0]
        assert "pcg" in report
        plan = report["pcg"]
        assert plan["preconditioners"] == ("block_jacobi", "pcr")
        assert plan["parallel_preconditioning"] == (sim is parallel)
        assert sim.graph is not None
        for _ in range(4):
            sim.step()
    for name in ("rope", "clay"):
        np.testing.assert_allclose(
            parallel.positions(name), serial.positions(name), atol=2e-6
        )
        np.testing.assert_allclose(
            parallel.velocities(name), serial.velocities(name), atol=2e-5
        )


@pytest.mark.parametrize("solid", [False, True])
def test_named_fem_survives_grid_prefix(solid: bool):
    if solid:
        expected = 0.1 + 0.04 * np.vstack((np.zeros(3), np.eye(3)))
        wall = SolidCfg(vertices=expected, tets=[[0, 1, 2, 3]])
        model = SceneCfg(solids={"wall": wall}, mpm={"clay": clay_cfg()}).to_model()
        expected = expected.astype(np.float32)
    else:
        model = SceneCfg(cloth=fluid_scene("cloth").cloth).to_model()
        assert isinstance(model.rest, gpu.Tensor)
        expected = model.rest.numpy(expected=np.float32)
        model = SceneCfg(
            cloth=fluid_scene("cloth").cloth, mpm={"clay": clay_cfg()}
        ).to_model()
    sim = Simulation(model, cfg=SimulationCfg(dt=0.001))
    np.testing.assert_array_equal(sim.world.positions("wall"), expected)
    np.testing.assert_array_equal(
        sim.positions()[0, model.vertex_slice("wall")], expected
    )
    run = sim.capture_run(record=1)
    run.launch(1).result()
    np.testing.assert_allclose(
        run.records[0].samples["wall"][1].numpy(expected=np.float32),
        sim.world.positions("wall"),
    )


@pytest.mark.parametrize("domain", ["fluid", "rod", "mpm"])
def test_si_domain_units(domain: str):
    if domain == "rod":
        scene = SceneCfg(rods={"r": strand()})
    elif domain == "mpm":
        scene = SceneCfg(mpm={"m": clay_cfg()})
    else:
        scene = fluid_scene("none")
    model = scene.to_model()
    with pytest.raises(ValueError, match="metre"):
        model.to_length_unit("cm")


def test_shared_mpm_live_state():
    block = clay_cfg((0, 0, 0))
    positions = np.asarray(block.positions, dtype=np.float64)
    scene = SceneCfg(
        mpm={"other": replace(block, positions=positions + 0.12), "m": block}
    )
    sim = Simulation(scene, cfg=SimulationCfg(dt=0.001, gravity=(0, 0, 0)))
    m = sim.mpm
    assert m is not None
    span = slice(len(positions), None)
    m.F[span, 0].fill_(0.97)
    m.plastic_volume[span].fill_(0.9)
    sim.step()
    assert m.steps == 1
    np.testing.assert_allclose(
        sim.positions("m")[0], m.x.numpy(expected=np.float32)[span]
    )
    sim.reset()
    assert m.steps == 0
    np.testing.assert_allclose(m.F.numpy(expected=np.float32)[:, 0], 1)
    np.testing.assert_allclose(m.plastic_volume.numpy(expected=np.float32), 1)


def test_shared_sheet_snapshot():
    from enjade import MPMPaper

    h = 0.003
    grid = MPMSettings(nodes=48, spacing=h, dt=0.001, gravity=(0, 0, 0))
    paper = MPMPaper(young=1.0e6)
    x = np.array(
        [[0.03 + i * h, 0.06 + j * h, 0.06] for i in range(5) for j in range(3)]
    )
    sheets = {
        name: MPMCfg(
            positions=x + [0, 0, dz],
            rest_volumes=h * h * paper.thickness,
            material=paper,
            settings=grid,
        )
        for name, dz in (("front", 0.0), ("back", 0.027))
    }
    sim = Simulation(
        SceneCfg(mpm=sheets), cfg=SimulationCfg(dt=grid.dt, gravity=grid.gravity)
    )
    sim.step()
    assert sim.mpm is not None
    state = sim.mpm.snapshot()
    assert "sections" in state and "F" in state
    assert len(state["sections"]) == len(sheets)
    for i, section in enumerate(state["sections"]):
        assert "director" in section
        np.testing.assert_array_equal(
            section["director"], state["F"][i * len(x) : (i + 1) * len(x), :, 2]
        )


def test_full_kinematics_mpm():
    cfg = MPMSettings(nodes=24, spacing=0.004, dt=0.001, gravity=(0, 0, 0))
    particle = MPMCfg(
        positions=np.array([[0.04] * 3]), rest_volumes=0.003**3, settings=cfg
    )
    model = SceneCfg(mpm={"a": particle}).to_model()
    sim = Simulation(model)
    other = Simulation(model)
    initial = other.positions("a")
    q = sim.world.positions()
    q[-1, 0] += 0.0004
    sim.world.set_kinematics(q, np.zeros_like(q))
    np.testing.assert_array_equal(sim.positions("a")[0], q[-1:])
    sim.step()
    np.testing.assert_allclose(sim.velocities("a"), 0.0, atol=1e-5)
    np.testing.assert_array_equal(other.positions("a"), initial)
    other.reset()
    np.testing.assert_allclose(sim.positions("a")[0], q[-1:], atol=1e-7)


def test_particle_pair_capacity_reset():
    x = np.indices((4, 5, 1)).reshape(3, -1).T * 0.001 + 0.15
    a = MPMCfg(
        positions=x, rest_volumes=0.001**3, settings=MPMSettings(spacing=0.02, dt=0.001)
    )
    scene = SceneCfg(mpm={"a": a, "b": replace(a, positions=x + [0, 0, 0.005])})
    sim = Simulation(scene)
    # 400 candidates exceed the automatic 320 pairs, even though the
    # requested capacity below equals the already bound mesh capacity.
    with pytest.raises(RuntimeError, match="capacity"):
        sim.step()
    sim.world.model.contact.capacity = sim.world.cap
    sim.reset()
    solver = sim.execution.solvers[0]
    sim.step()
    sim.reset()
    assert sim.execution.solvers[0] is solver
    sim.world.model.contact.capacity = 0
    sim.reset()
    with pytest.raises(RuntimeError, match="capacity"):
        sim.step()


def test_particle_vertex_load():
    spec = MPMCfg(
        positions=[[0.15] * 3],
        rest_volumes=0.01**3,
        settings=MPMSettings(spacing=0.02, dt=0.001, gravity=(0.0, 0.0, 0.0)),
    )
    sim = Simulation(SceneCfg(mpm={"a": spec}))
    w = sim.world
    forces = np.zeros_like(w.positions())
    forces[(w.positions() == w.positions("a")[0]).all(axis=1), 0] = 0.001
    w.set_forces(forces)
    for step in (1, 2):
        sim.step()
        np.testing.assert_allclose(
            w.velocities("a"), [[0.002 * step, 0.0, 0.0]], atol=2.0e-5
        )
    sim.reset()
    sim.step()
    np.testing.assert_allclose(w.velocities("a"), 0.0, atol=2.0e-5)


def test_fem_solver_configuration(tmp_path: Path):
    path = tmp_path / "fem.npz"
    for scene in (SceneCfg(fem=sheets()), SceneCfg(cloth={"fem": sheets()})):
        scene.to_model().save(path)
        for source in (scene, Model.load(path)):
            sim = Simulation(source)
            sim.solver_options.inner = 11
            assert sim.effective_pcg_options[0].inner == 11
            np.testing.assert_array_equal(
                sim.positions("fem")[0], sim.world.positions()
            )


def test_flow_numpy_settings():
    scene = fluid_scene(None)
    water = scene.fluids["water"]
    water.settings = replace(
        water.settings,
        **{
            key: np.float32(getattr(water.settings, key))
            for key in ("spacing", "particle_spacing", "radius", "dt", "flip")
        },
    )
    sim = Simulation(scene)
    sim.step()
    assert np.isfinite(sim.positions("water")).all()
