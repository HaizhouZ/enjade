"""Closed revolute loops use the same body columns and edge rows as open chains."""

import numpy as np
import pytest

from solver_helpers import box, matrix
from enjade.model.joints import JointModel
from enjade.model.primitive import Primitive
from enjade.model.scene import Model, cloth
from enjade.solver.runtime import Simulation, SimulationCfg, SolverComparison, SolverSettings


def mechanism(fixed, mesh, *, corner_spheres=False):
    centers = np.array([[-.06, -.06, .18], [.06, -.06, .18], [.06, .06, .18], [-.06, .06, .18]])
    bodies = [box(center=x) for x in centers]
    if fixed:
        bodies[0] = box(mode="static", center=centers[0])
    bodies[3].angular_velocity[:] = (0, 0, 1)
    if mesh:
        model = cloth(7, size=.35, height=.1, pinned=True).with_bodies(bodies)
    else:
        for b in bodies:
            b.collision_faces = np.empty(0, np.int32)
            b.primitives = (tuple(Primitive.sphere(.005, translation=x) for x in b.points)
                            if corner_spheres else (Primitive.sphere(.04),))
        model = Model.mesh([], bodies=bodies)
        model.planes = np.array([[0, 0, 1, 0]], np.float32)
        model.contact.self_contact = False
    model.contact.capacity = 4096
    joints = []
    # A directed cycle exercises the transposed edge. Reverse the last
    # edge for a fixed base, so body 3 has two incoming constraints.
    for p, c in [(0, 1), (1, 2), (2, 3), (0, 3) if fixed else (3, 0)]:
        offset = (centers[c] - centers[p]) / 2
        joints.append(JointModel(p, c, parent_position=offset, child_position=-offset))
    return model.with_joints(joints)


@pytest.mark.parametrize("fixed,mesh", [(False, False), (True, False), (False, True)])
def test_closed_chain(fixed, mesh):
    model = mechanism(fixed, mesh)
    settings = SolverSettings.mesh_hybrid(record_dat_stats=True) if mesh else SolverSettings(
        inner=10, affine_bodies=True, joint_dat=True, linesearch=True, dat_max_passes=8,
        hybrid_dat_coordinates="unit", record_dat_stats=True,
        comparison=SolverComparison(analytic_motion_bounds=not fixed),
    )
    cfg = SimulationCfg(dt=1/300, sweeps=5, solver=settings)
    sim = Simulation(model, cfg=cfg, cache_capacity=8192)
    run = sim.capture_run(record=24)
    status = run.launch(24).result()
    assert status["completed"] == 24 and status["error"] == 0, status
    poses = run.records[0].poses.numpy()
    assert np.isfinite(poses).all()
    assert np.max(np.abs(poses[1:, 3, 3:] - poses[0, 3, 3:])) > 1e-5

    def gap(states, j):
        transforms = states[:, :, 3:].reshape(len(states), 4, 3, 3).swapaxes(-1, -2)
        a = states[:, j.parent, :3] + transforms[:, j.parent] @ j.parent_position
        b = states[:, j.child, :3] + transforms[:, j.child] @ j.child_position
        return np.max(abs(a - b))

    limit = 1e-4 / np.sqrt(3) + 8e-7
    assert max(gap(poses, j) for j in model.joints) <= limit
    assert sim.dat_report(0)["joint_columns"] == 4 - int(fixed)
    if not fixed:
        pcg = sim._solvers[0].pcg
        A, _, _ = matrix(pcg, raw=True)
        block = A[-48:-36, -12:]
        assert np.linalg.norm(block) > 0
        np.testing.assert_array_equal(block.T, A[-12:, -48:-36])

    # Removing just the closing edge must expose a genuine closure error.
    opened = Simulation(model.with_joints(model.joints[:-1]), cfg=cfg, cache_capacity=8192)
    control = opened.capture_run(record=24)
    status = control.launch(24).result()
    assert status["completed"] == 24 and not status["error"]
    assert gap(control.records[0].poses.numpy(), model.joints[-1]) > limit


def test_rigid_linesearch_cycle():
    """The six-DOF line search accounts for every edge of a dynamic loop."""
    model = mechanism(False, False, corner_spheres=True)
    cfg = SimulationCfg(dt=1/300, sweeps=5, solver=SolverSettings(inner=10, linesearch=True))
    sim = Simulation(model, cfg=cfg, cache_capacity=8192)
    run = sim.capture_run(record=12)
    status = run.launch(12).result()
    assert status["completed"] == 12 and not status["error"]
    poses = run.records[0].poses.numpy()
    assert poses.shape == (13, 4, 7)
    assert np.isfinite(poses).all()
    assert np.max(np.abs(poses[-1, 3, 3:] - poses[0, 3, 3:])) > 1e-5
    A, _, _ = matrix(sim._solvers[0].pcg, raw=True)
    assert np.linalg.norm(A[:6, -6:]) > 0


def test_closed_chain_parallel_assembly_matches_serial(monkeypatch):
    from enjade.common import runtime as gpu

    def replay():
        cfg = SimulationCfg(dt=1/300, sweeps=5, solver=SolverSettings.mesh_hybrid(record_dat_stats=True))
        sim = Simulation(mechanism(False, True), cfg=cfg, num_envs=2,
                         batch_execution="concurrent", cache_capacity=8192)
        run = sim.capture_run(record=24)
        status = run.launch(24).result()
        assert not status["error"] and status["completed"] == 24
        return [(r.positions.numpy(), r.poses.numpy(), r.joint_errors.numpy()) for r in run.records]

    def serial(left, right):
        left()
        right()

    parallel = replay()
    monkeypatch.setattr(gpu, "independent", serial)
    reference = replay()
    assert len(parallel) == 2
    for world, control in zip(parallel, reference, strict=True):
        for observed, expected in zip(world, control, strict=True):
            np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("fixed", [False, True])
def test_closed_chain_resident_without_point_workers(monkeypatch, fixed):
    from enjade.model.joint_dat import JointBlockStep

    settings = SolverSettings(
        inner=10, affine_bodies=True, joint_dat=True, linesearch=True, dat_max_passes=8,
        hybrid_dat_coordinates="unit", record_dat_stats=True,
        comparison=SolverComparison(analytic_motion_bounds=not fixed),
    )
    cfg = SimulationCfg(dt=1/300, sweeps=5, solver=settings)

    def replay():
        sim = Simulation(mechanism(fixed, False), cfg=cfg, cache_capacity=8192)
        run = sim.capture_run(record=24)
        status = run.launch(24).result()
        assert status["completed"] == 24 and not status["error"]
        record = run.records[0]
        return record.poses.numpy(), record.joint_errors.numpy(), sim.dat_report(), sim.execution_report()

    resident = replay()
    bindings = []

    def split(step, jobs):
        bindings.append(step.soft_count)
        step.initialize_propagation(step.rounds)

    monkeypatch.setattr(JointBlockStep, "bind_resident", split)
    reference = replay()
    assert bindings and not any(bindings)
    np.testing.assert_array_equal(resident[0], reference[0])
    np.testing.assert_array_equal(resident[1], reference[1])
    assert resident[2:] == reference[2:]
