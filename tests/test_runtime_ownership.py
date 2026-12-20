"""Runtime invariants across solver rebinds, live edits and CUDA streams."""

import numpy as np
import pytest
from solver_helpers import box

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.common import runtime as gpu
from enjade.model.body_model import rotation
from enjade.model.joints import JointModel
from enjade.model.scene import cloth
from enjade.solver.runtime import SolverComparison


def moving_box(affine=False):
    model = cloth(5).with_bodies([box(mode="kinematic")])
    return Simulation(model, cfg=SimulationCfg(sweeps=4, solver=SolverSettings(affine_bodies=affine)))


@pytest.mark.parametrize("affine", [False, True])
def test_command_order_is_independent_of_solver_layout(affine):
    xyz = np.array([0.001, 0.0, 0.5], np.float32)
    quat = np.array([np.cos(0.015), 0, np.sin(0.015), 0], np.float32)
    sim = moving_box(not affine)
    world = sim.world
    world.set_body_target(0, xyz, quat)
    world.body_force[0, 2] = 0.25
    for layout in (affine, not affine, affine):
        sim.solver_options.affine_bodies = layout
        expected = np.r_[xyz, rotation(quat).T.ravel() if layout else quat]
        np.testing.assert_allclose(world.body_target.numpy()[0], expected, atol=1e-7)
        assert float(world.body_force[0, 2]) == 0.25
    sim.solver_options.inner = 9
    control = moving_box(affine)
    control.solver_options.inner = 9
    control.world.set_body_target(0, xyz, quat)
    control.world.body_force[0, 2] = 0.25
    for case in (sim, control):
        case.step()
    np.testing.assert_array_equal(world.body_pose.numpy(), control.world.body_pose.numpy())
    assert float(world.body_pose[0, 0]) == pytest.approx(0.001)
    sim.reset()
    assert float(sim.world.body_target[0, 0]) == 0
    assert float(sim.world.body_force[0, 2]) == 0


def test_contact_edits_use_build_validation_and_leave_no_partial_writes():
    body = box()
    body.soft_contact_width = 0.00035
    model = cloth(5).with_bodies([body])
    sim = Simulation(model)
    world = sim.world
    before = world.settings.numpy(), world.integers.numpy(), world.header.copy()
    with pytest.raises(ValueError, match="soft_contact_width"):
        world.update_contact(radius=0.0002, friction=0.2)
    assert world.model.contact == model.contact
    for old, new in zip(before, (world.settings.numpy(), world.integers.numpy(), world.header), strict=True):
        np.testing.assert_array_equal(new, old)
    world.update_contact(radius=body.soft_contact_width, friction=0.2)
    settings = world.settings.numpy()
    sim.reset()
    np.testing.assert_array_equal(sim.world.settings.numpy(), settings)
    model.contact.radius = 0.0002
    with pytest.raises(ValueError, match="soft_contact_width"):
        Simulation(model)


def test_cross_stream_snapshot_joins_the_last_writer(monkeypatch):
    model = cloth(9, size=0.4, height=0.1)
    model.contact.capacity = 4096
    cfg = SimulationCfg(dt=1/120, sweeps=5, solver=SolverSettings(
        inner=10, linesearch=True, hybrid_dat_coordinates=None,
        comparison=SolverComparison(global_ccd=True), record_dat_stats=True,
    ))
    sim = Simulation(model, cfg=cfg, cache_capacity=8192)
    run = sim.capture_run()
    writer, reader = gpu.Stream(), gpu.Stream()
    joins = []
    wait = gpu.Stream.wait_stream

    def track(self, other):
        if self is reader and other is writer:
            joins.append(True)
        wait(self, other)

    monkeypatch.setattr(gpu.Stream, "wait_stream", track)
    for n, read in enumerate((sim.dat_report, sim.world.positions, sim.world.velocities,
                              sim.world.contact_snapshot, sim.execution_report, sim.positions), 1):
        with gpu.stream(writer):
            run.launch(2)
        joins.clear()
        with gpu.stream(reader):
            snapshot = read()
        assert joins, read
        assert not run.result()["error"]
        if read == sim.dat_report:
            assert snapshot["counts"][0]["calls"] == n * 2 * sim.sweeps
        elif read == sim.world.positions:
            np.testing.assert_array_equal(snapshot, sim.world.positions())


def test_saved_graph_requires_same_generation_and_controls():
    sim = Simulation(cloth(7), cfg=SimulationCfg(sweeps=4, solver=SolverSettings(coarse_modes=4)))
    sim.enable_graph()
    saved = sim.graph
    sim.graph = None
    sim.set_coarse_correction(False)
    sim.graph = saved
    with pytest.raises(RuntimeError, match="enable_graph"):
        sim.step()
    sim.enable_graph()
    saved = sim.graph
    sim.replace_world(0, cloth(6), None, None)
    sim.graph = saved
    with pytest.raises(RuntimeError, match="enable_graph"):
        sim.step()
    assert sim.time == 0
    sim.enable_graph()
    sim.step()


def test_static_contact_bindings_validate_before_mutation():
    sim = Simulation(cloth(7))
    run = sim.capture_run()
    run.set_global_ccd(True)
    before = sim.world.settings.numpy()
    with pytest.raises(ValueError, match="CCD"):
        sim.world.update_contact(radius=0.00025, friction=0.25)
    np.testing.assert_array_equal(sim.world.settings.numpy(), before)
    run.set_global_ccd(False)
    sim.world.update_contact(radius=0.00025, friction=0.25)
    run.set_global_ccd(True)
    assert not run.launch(1).result()["error"]
    model = cloth(7).with_bodies([box(center=(-0.04, 0, 0.5)), box(center=(0.04, 0, 0.5))])
    model = model.with_joints([
        JointModel(0, 1, "revolute", parent_position=[0.04, 0, 0], child_position=[-0.04, 0, 0])
    ])
    fb = Simulation(model, cfg=SimulationCfg(
        solver=SolverSettings.mesh_hybrid(cloth_only_fb_offset=True)))
    fb.world.update_contact(friction=0.25)
    def check_surface():
        settings = fb._solvers[0].contact.force_settings[0].numpy()
        assert settings[0] == 0 and settings[2] == 0.25
        np.testing.assert_array_equal(settings[1:], fb.world.settings.numpy()[1:])

    check_surface()
    fb.solver_options.inner = 8
    check_surface()
    with pytest.raises(ValueError, match="0.5 mm"):
        fb.world.update_contact(radius=0.00025)
    fb.reset()
    check_surface()
    assert not fb.capture_run().launch(1).result()["error"]


def test_failed_rebind_keeps_controls_and_pending_result(monkeypatch):
    sim = moving_box()
    sim.world.set_body_target(0, (0.001, 0, 0.5), (1, 0, 0, 0))
    sim.world.body_force[0, 0] = 1
    run = sim.capture_run()
    run.launch(1)

    def fail():
        raise RuntimeError("capture rejected")

    with monkeypatch.context() as patch:
        patch.setattr(run, "_capture_frames", fail)
        with pytest.raises(RuntimeError, match="capture rejected"):
            run.set_iteration_budget(outer=3, inner=8)
    assert sim.time == sim.dt and not sim.failed
    assert run.result()["completed"] == 1
    assert float(sim.world.body_target[0, 0]) == pytest.approx(0.001)
    assert float(sim.world.body_force[0, 0]) == 1
    assert run.launch(1).result()["completed"] == 2


def test_rejected_storage_cannot_publish_a_partial_world(monkeypatch):
    from enjade.solver._schedule.execution import Execution

    sim = moving_box()
    run = sim.capture_run(record=2)
    run.launch(1)
    old = sim.world
    bind = Execution.bind

    def broken(self, owner, world):
        bind(self, owner, world)
        del owner.pcg.workspace.exchange

    monkeypatch.setattr(Execution, "bind", broken)
    with pytest.raises(TypeError, match="missing.*exchange"):
        sim.replace_world(0, cloth(7), None, None)
    assert sim.world is old and sim.device_run is run
    assert run.launch(1).result()["completed"] == 2


def test_device_capture_cannot_be_discarded_by_assignment():
    sim = Simulation(cloth(5))
    run = sim.capture_run()
    run.launch(1)
    with pytest.raises(AttributeError):
        sim.device_run = None
    assert run.result()["completed"] == 1
