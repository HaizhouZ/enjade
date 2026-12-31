"""Fixed-topology episode resets under step(), graph replay and device clocks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from solver_helpers import cloth, joint_scene

import enjade as ej
from enjade import SceneCfg, Simulation, SimulationCfg, SolverSettings, URDFCfg
from enjade.api import _compile
from enjade.backend import runtime as gpu

if TYPE_CHECKING:
    from enjade.api.device_run import DeviceRunAlgo
    from enjade.execution.dual_state_step import DualStateSolve


def batch(n: int = 3, *, reference_area: float = 0.0) -> Simulation:
    sheet = cloth(7, height=0.006, pinned=False)
    sheet.contact.capacity = 512
    sheet.contact.reference_area = reference_area
    return Simulation(
        sheet,
        num_envs=n,
        cfg=SimulationCfg(
            dt=1 / 300, sweeps=4, solver=SolverSettings(inner=12, linesearch=True)
        ),
    )


def clocks(run: DeviceRunAlgo):
    result = run.result()
    assert result["error"] == 0 and "worlds" in result
    return [w["completed"] for w in result["worlds"]]


@pytest.mark.parametrize("graph", [True, False])
def test_host_subset_matches_fresh_and_continuing_world(graph: bool):
    sim, ref = batch(), batch()
    if graph:
        sim.enable_graph()
        ref.enable_graph()
    old_graph, solvers = sim.graph, tuple(sim.execution.solvers)
    for _ in range(14):
        sim.step()
        ref.step()
    assert sim.worlds[0].plane_history is not None
    assert sim.worlds[0].plane_history.active.numpy().any()
    sim.worlds[2].force.fill_(1)
    sim.reset(env_ids=[2, 0, 2])
    assert sim.graph is old_graph and tuple(sim.execution.solvers) == solvers
    assert sim.time == ref.time
    assert not sim.worlds[0].plane_history.active.numpy().any()
    assert not sim.worlds[2].force.numpy().any()
    fresh = batch()
    if graph:
        fresh.enable_graph()
    for _ in range(16):
        for instance in sim, fresh, ref:
            instance.step()
        for i, expected in enumerate((fresh, ref, fresh)):
            np.testing.assert_array_equal(
                sim.worlds[i].positions(), expected.worlds[i].positions()
            )
            np.testing.assert_array_equal(
                sim.worlds[i].velocities(), expected.worlds[i].velocities()
            )


def test_device_reset_selective_error_and_recording():
    sim = batch()
    run = sim.capture_run(record=8)
    graph = run.graph
    control = batch().capture_run(record=8)
    control.launch(8)
    run.launch([2, 3, 4])
    report = run.launch([0, 6, 0]).result()
    assert "worlds" in report
    assert report["worlds"][1]["error"] == 64
    run.reset([False, False, True])
    report = run.result()
    assert "worlds" in report
    assert report["worlds"][1]["error"] == 64
    with gpu.stream(gpu.Stream()):
        sim.reset(mask=gpu.tensor([0, 1, 0], dtype=gpu.int32))
        assert clocks(run) == [2, 0, 0]
        assert clocks(run.launch([6, 8, 8])) == [8, 8, 8]
    assert clocks(control) == [8, 8, 8]
    for expected, actual in zip(control.records, run.records, strict=True):
        np.testing.assert_array_equal(
            actual.positions.numpy(), expected.positions.numpy()
        )
        np.testing.assert_array_equal(
            actual.plane_load.numpy(), expected.plane_load.numpy()
        )
    assert run.graph is graph and not sim.failed
    assert clocks(run.reset()) == [0, 0, 0]


def test_affine_articulated_restarts_match_motion_and_controls():
    sim, _ = joint_scene(worlds=2)
    ref, _ = joint_scene(worlds=2)
    run, control = sim.capture_run(record=16), ref.capture_run(record=16)
    w = sim.worlds[0]
    w.joint_control[0, 2] = 0.01
    w.body_force[1, 2] = 0.01
    run.launch(8)
    run.reset([0])
    assert clocks(run.launch(8)) == [8, 16]
    assert clocks(control.launch(16)) == [16, 16]
    for i, end in enumerate((9, 17)):
        for name in ("positions", "poses", "controls", "joint_states", "joint_errors"):
            data = getattr(run.records[i], name)[:end].numpy()
            expected = getattr(control.records[i], name)[:end].numpy()
            np.testing.assert_allclose(data, expected, atol=1e-6, err_msg=name)


def test_robot_controls_and_poses_reset_only_for_requested_ids():
    path = Path(__file__).resolve().parents[1] / "experiments/robot/fixtures/arm.urdf"
    sim = Simulation(SceneCfg(robot=URDFCfg(path=path)), num_envs=2)
    initial = sim.worlds[0].joint_snapshot()
    poses = sim.worlds[0].body_snapshot()
    sim.set_joint_control("shoulder", target=[-0.3, 0.3], kp=20, kd=1)
    sim.enable_graph()
    sim.step()
    other = sim.worlds[1].joint_snapshot()
    sim.reset(mask=[True, False])
    for world, expected in zip(sim.worlds, (initial, other), strict=True):
        for name in ("state", "control", "multiplier", "error"):
            np.testing.assert_array_equal(world.joint_snapshot()[name], expected[name])
    for name, value in poses.items():
        np.testing.assert_array_equal(sim.worlds[0].body_snapshot()[name], value)
    sim.step()


def test_reset_validation_and_invalidation():
    sim = batch()
    run = sim.capture_run()
    run.launch(3)
    for invalid in ([1, -1], [0, 3], [1.0], [True, 0], [True], [[1]]):
        with pytest.raises((ValueError, IndexError)):
            sim.reset(invalid)
    with pytest.raises(ValueError):
        run.reset([0], mask=[1, 0, 0])
    for bad in (
        gpu.zeros(3),
        gpu.zeros(2, dtype=gpu.int32),
        gpu.zeros(6, dtype=gpu.int32)[::2],
    ):
        with pytest.raises(ValueError):
            run.reset(mask=bad)
    sim.reset([])
    assert clocks(run) == [3, 3, 3]
    run.reset([0, 1, 2])
    owners = tuple(sim.worlds)
    pointers = [w.position_data.data_ptr() for w in owners]
    sim.reset()
    assert tuple(sim.worlds) == owners
    assert [w.position_data.data_ptr() for w in owners] == pointers
    with pytest.raises(RuntimeError, match="invalidated"):
        run.reset([0])
    current = sim.capture_run()
    assert clocks(current.launch(2).reset([0])) == [0, 2, 2]


def test_reset_warning_clock(monkeypatch: pytest.MonkeyPatch):
    from enjade.interactions.contact.confinement import ConfinementMonitor

    checks: list[int] = []

    def record(monitor: ConfinementMonitor, i: int, *_: object) -> None:
        checks.append(i)

    monkeypatch.setattr(ConfinementMonitor, "check", record)
    sim = Simulation(cloth(6), cfg=SimulationCfg(contact_warning_interval=2))
    run = sim.capture_run()
    run.launch(2).result()
    run.reset(mask=gpu.tensor([1], dtype=gpu.int32)).launch(2).result()
    assert checks == [0, 0]


def test_rejected_subset_keeps_original_layout():
    sim = batch(n=2)
    sim.enable_graph()
    sim.step()
    left, right = sim.worlds
    graph, solver = sim.graph, sim.execution.solvers[1]
    right.model.contact.capacity = 2 * right.cap
    left.update_material(
        tri_materials=left.model.data.tri_materials, stiffness_scale=1.2
    )
    with pytest.raises(RuntimeError, match="material"):
        sim.reset([1])
    assert right.cap == 512 and right.frames == 1
    assert sim.graph is graph and sim.execution.solvers[1] is solver


def test_particle_reset():
    from enjade.domains.mpm.particles import MPMAlgo, MPMClay, MPMSettings

    cfg = MPMSettings(nodes=8, spacing=0.1, gravity=(0, 0, 0), sweeps=2, boundary=1)
    part = MPMAlgo(
        [[0.35, 0.35, 0.35]],
        [0.001],
        velocities=[[0.2, 0, 0]],
        material=MPMClay(density=1000),
        settings=cfg,
    )
    sim = Simulation(
        _compile.mesh([], mpm=part),
        num_envs=2,
        cfg=SimulationCfg(
            dt=cfg.dt,
            gravity=cfg.gravity,
            sweeps=cfg.sweeps,
            solver=SolverSettings(residual_forwarding=False),
        ),
    )
    run = sim.capture_run()
    a, b = (w.model.mpm for w in sim.worlds)
    run.launch(3)
    assert clocks(run) == [3, 3]
    assert a is not None and b is not None
    prev = b.x.numpy()
    assert clocks(run.reset([0])) == [0, 3]
    np.testing.assert_array_equal(a.x.numpy(), a.initial_x.numpy())
    np.testing.assert_array_equal(b.x.numpy(), prev)
    assert clocks(run.launch([3, 0])) == [3, 3]
    np.testing.assert_array_equal(a.x.numpy(), prev)


def test_warm_gpu_reset_and_replay_need_no_copy_or_sync(
    monkeypatch: pytest.MonkeyPatch,
):
    run = batch().capture_run()
    done = run.reset_mask
    done.copy_([False, True, False])
    run.launch(4)
    rt, submit = gpu.cudart, gpu.cuda_call

    def trace[*Args](fn: Callable[[*Args], tuple[int]], *args: *Args) -> object:
        assert fn not in (
            rt.cudaMemcpy,
            rt.cudaMemcpyAsync,
            rt.cudaStreamSynchronize,
            rt.cudaDeviceSynchronize,
        )
        return submit(fn, *args)

    with monkeypatch.context() as patch:
        patch.setattr(gpu, "cuda_call", trace)
        run.reset(mask=done).launch(2)
        run.reset(mask=done).launch(1)
    assert clocks(run) == [7, 1, 7]
    run.reset([0])
    assert run.reset_mask is done
    np.testing.assert_array_equal(done.numpy(), [False, True, False])


def test_sync_reset_must_include_all_failed_worlds(monkeypatch: pytest.MonkeyPatch):
    sim = batch()
    sim.enable_graph()
    with monkeypatch.context() as patch:
        patch.setattr(sim.graph, "replay", lambda: sim.worlds[1].count[2:].fill_(16))
        with pytest.raises(RuntimeError, match="diagnostic"):
            sim.step()
    with pytest.raises(RuntimeError, match="failed worlds"):
        sim.reset([0])
    assert sim.failed
    sim.reset(mask=gpu.tensor([0, 1, 0], dtype=gpu.uint8))
    assert not sim.failed
    sim.step()


@pytest.mark.parametrize("mode,column", [("position", 0), ("effort", 2)])
def test_joint_buffers_match_aos_and_survive_mask_reset(mode: str, column: int):
    path = Path(__file__).resolve().parents[1] / "experiments/robot/fixtures/arm.urdf"
    scene = SceneCfg(robot=URDFCfg(path=path))
    a, c = (Simulation(scene, num_envs=2) for _ in range(2))
    for sim in (a, c):
        sim.set_joint_control(
            "shoulder", kp=20 if column == 0 else 0, kd=1 if column == 0 else 0
        )
    ref = a.capture_run()
    run = c.capture_run(joint_io=mode)
    buf = run.joint_io
    assert buf is not None
    outputs = (buf.qpos, buf.qvel, buf.action)
    pointers = [t.data_ptr() for t in outputs]
    assert all(t.is_contiguous() and t.shape == (2, 2) for t in outputs)
    before = buf.planes.numpy()
    for scale in (1.0, -1.0, 0.5):
        commands = np.array([[-0.1, 0.02], [0.1, -0.02]], np.float32) * scale
        buf.action.copy_(commands)
        for i, w in enumerate(a.worlds):
            w.joint_control[:, column].copy_(gpu.tensor(commands[i]))
        assert ref.launch(4).result()["error"] == run.launch(4).result()["error"] == 0
        for i, (wa, wc) in enumerate(zip(a.worlds, c.worlds, strict=True)):
            np.testing.assert_array_equal(
                wa.joint_state.numpy(), wc.joint_state.numpy()
            )
            np.testing.assert_array_equal(wa.body_pose.numpy(), wc.body_pose.numpy())
            np.testing.assert_array_equal(
                wa.joint_control.numpy(), wc.joint_control.numpy()
            )
            np.testing.assert_array_equal(
                buf.qpos[i].numpy(), wa.joint_state.numpy()[:, 0]
            )
            np.testing.assert_array_equal(
                buf.qvel[i].numpy(), wa.joint_state.numpy()[:, 2]
            )
    after = buf.planes.numpy()
    run.reset_mask.copy_(np.array([True, False]))
    assert clocks(run.reset(mask=run.reset_mask)) == [0, 12]
    assert pointers == [t.data_ptr() for t in outputs]
    np.testing.assert_array_equal(buf.planes.numpy()[:, 0], before[:, 0])
    np.testing.assert_array_equal(buf.planes.numpy()[:, 1], after[:, 1])
    assert run.launch(1).result()["error"] == 0


def test_recorded_controller_publishes_action_and_resets_capture_defaults():
    from enjade.execution.trajectory import (
        IndependentJointTrajectories,
        RecordedJointTrajectory,
    )

    path = Path(__file__).resolve().parents[1] / "experiments/robot/fixtures/arm.urdf"
    sim = Simulation(SceneCfg(robot=URDFCfg(path=path)), num_envs=2)
    sim.set_joint_control("shoulder", target=0.05, kp=20.0, kd=1.0)
    targets = np.array([[0.0, 0.0], [0.2, 0.01], [0.3, 0.02]], dtype=np.float32)
    controller = IndependentJointTrajectories(
        [RecordedJointTrajectory(targets), RecordedJointTrajectory(-targets)]
    )
    run = sim.capture_run(controller=controller, record=2, joint_io="position")
    assert run.joint_io is not None
    assert clocks(run.launch(2)) == [2, 2]
    np.testing.assert_array_equal(
        run.joint_io.action.numpy(), [targets[2], -targets[2]]
    )
    for i, rec in enumerate(run.records):
        np.testing.assert_array_equal(
            rec.controls.numpy()[1:, :, 0], (1 - 2 * i) * targets[1:]
        )
    assert clocks(run.reset([0])) == [0, 2]
    np.testing.assert_array_equal(
        run.joint_io.action.numpy()[0], np.array([0.05, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        run.records[0].controls[0].numpy(), sim.worlds[0].joint_control.numpy()
    )
    np.testing.assert_array_equal(run.joint_io.action.numpy()[1], -targets[2])


@pytest.mark.parametrize("reference_area", [0.0, 0.001])
def test_reset_applies_explicit_capacity_to_selected_world(reference_area: float):
    sim = batch(n=2, reference_area=reference_area)
    sim.enable_graph()
    sim.step()
    left, right = sim.worlds
    peer, original = sim.execution.solvers
    graph = sim.graph
    for limit in (right.candidate_capacity, 0):
        sim.cache_capacity = limit
        sim.reset([1])
        assert sim.graph is graph and sim.execution.solvers[1] is original
    before = left.positions()
    right.model.contact.capacity = 1024
    sim.reset([1])
    assert right.cap == sim.execution.solvers[1].contact.local_capacity == 1024
    if reference_area:
        assert len(right.contact_slot_area_weight) == right.cap
    assert sim.execution.solvers[1] is not original
    assert sim.execution.solvers[0] is peer and left.cap == 512
    np.testing.assert_array_equal(left.positions(), before)
    sim.step()
    solvers = tuple(sim.execution.solvers)
    sim.reset()
    assert tuple(sim.execution.solvers) == solvers
    assert right.cap == 1024
    sim.cache_capacity = 4096
    sim.reset()
    assert all(w.candidate_capacity == 4096 for w in sim.worlds)
    assert all(s.dat.search_data.capacity == 4096 for s in sim.execution.solvers)
    sim.step()
    solvers = tuple(sim.execution.solvers)
    sim.reset()
    assert tuple(sim.execution.solvers) == solvers and right.cap == 1024


@pytest.mark.parametrize("captured", [False, True])
def test_reset_restores_grown_rows(captured: bool):
    # A small overlapping patch grows incidence lists and sparse rows, and
    # shifts PCG partition boundaries towards the contact-heavy corner.
    n, k = 22, 8
    sheet = cloth(n, ground=False)
    assert isinstance(sheet.rest, gpu.Tensor) and isinstance(
        sheet.data.tri_indices, gpu.Tensor
    )
    v = sheet.rest.numpy(expected=np.float32)
    patch = v.reshape(n, n, 3)[:k, :k].reshape(-1, 3)
    indices = cloth(k, ground=False).data.tri_indices
    assert isinstance(indices, gpu.Tensor)
    faces = indices.numpy(expected=np.int32)
    model = ej.SceneCfg(
        fem=ej.MeshCfg(
            positions=np.vstack((v, patch + [0.001, 0.001, 0.00045])),
            triangles=np.vstack(
                (sheet.data.tri_indices.numpy(expected=np.int32), faces + len(v))
            ),
            collision_thickness=0.00015,
        )
    ).to_model()
    model.contact.capacity = 2048
    model.contact.margin = 0.002
    sim = Simulation(model, cfg=SimulationCfg(sweeps=2), num_envs=2)
    solvers = tuple(sim.execution.solvers)

    def slots(s: DualStateSolve):
        d = s.assembly.data
        return (
            d.rows.numpy(expected=np.int32),
            d.reserve.numpy(expected=np.int32),
            d.arena.numpy(expected=np.int8),
            d.bounds.numpy(),
            d.contact_ends.numpy(expected=np.int32),
            s.local.data.contact_offsets.numpy(),
        )

    initial = slots(solvers[0])
    run = sim.capture_run() if captured else None
    if run:
        assert not run.launch(1).result()["error"]
    else:
        sim.step()
    grown = slots(solvers[0])
    assert grown[0][-1] > initial[0][-1] and grown[1].max() > initial[1].max()
    peer = slots(solvers[1])
    (run or sim).reset([0])
    for solver, expected in zip(solvers, (initial, peer), strict=True):
        for actual, old in zip(slots(solver), expected, strict=True):
            np.testing.assert_array_equal(actual, old)
    assert tuple(sim.execution.solvers) == solvers
    if run:
        assert not run.launch(1).result()["error"]
    else:
        sim.step()
