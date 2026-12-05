"""Device-owned clock/control, failure latch and full Franka grasp regression."""

# ruff: noqa: E402
import argparse
import gc
import json
import sys
import weakref
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ["src", "examples"]
import franka_cloth as fixture
import numpy as np

from enjade.common import runtime as gpu
from enjade.model.trajectory import JointTrajectory, RecordedJointTrajectory
from enjade.model.scene import cloth
from enjade.solver.dual_state_step import DualStateSolve
from enjade.solver.runtime import SolverSettings
from enjade.solver.runtime import Simulation, SimulationCfg


def forbidden(*args, **kwargs):
    raise AssertionError("Host operation during device-owned run")


def sealed_launch(run, steps):
    # Fail if launch performs any state download, synchronization, Python frame
    # dispatch, control update, physical advance or static plan reconstruction.
    with ExitStack() as stack:
        for name in ("numpy", "cpu", "item", "__array__"):
            stack.enter_context(patch.object(gpu.Tensor, name, forbidden))
        for owner, name in (
            (gpu, "synchronize"),
            (Simulation, "step"),
            (Simulation, "_advance"),
        ):
            stack.enter_context(patch.object(owner, name, forbidden))
        stack.enter_context(patch.object(DualStateSolve, "advance", forbidden))
        stack.enter_context(patch.object(gpu.Tensor, "copy_", forbidden))
        run.launch(steps)


def check_lifecycle():
    sim = Simulation(cloth(5, height=2, ground=False), cfg=SimulationCfg(sweeps=2), cache_capacity=4096)
    original = sim.worlds[0].positions()
    run = sim.capture_run(record=8)
    np.testing.assert_array_equal(original, sim.worlds[0].positions())
    sealed_launch(run, 3)
    sealed_launch(run, 5)
    assert run.result() == dict(completed=8, remaining=0, error=0, failed_frame=0)
    assert np.isfinite(run.records[0].positions.numpy()).all()
    sealed_launch(run, 1)
    assert run.result() == dict(completed=8, remaining=1, error=64, failed_frame=9)
    sealed_launch(run, 1)
    assert run.result()["completed"] == 8
    try:
        sim.step()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Host step must not bypass the device clock")
    previous_batch = weakref.ref(sim.runtime_batches[0])
    previous_solver = weakref.ref(sim.solvers[0])
    previous_dat = weakref.ref(sim.solvers[0].dat)
    assert sim.solvers[0].dat.Bounds.numel() > 0
    sim.reset()
    try:
        run.launch(1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Reset must invalidate old device run")
    # Dropping the invalidated graph must release its solver before the next capture.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del run
        assert previous_batch() is None and previous_solver() is None
        assert previous_dat() is None
    finally:
        if was_enabled:
            gc.enable()
    run = sim.capture_run(record=3)
    # Invalid state must stop on device, without running subsequent frames.
    # Inject the committed physical state; prediction overwrites trial state.
    sim.worlds[0].position_data.fill_(float("nan"))
    sealed_launch(run, 3)
    status = run.result()
    assert status["error"] and status["completed"] == 0 and status["failed_frame"] == 1
    print("PASS device clock, continuation, capacity, reset and error stop", flush=True)


def check_counted_sweeps_reset():
    model = cloth(5, height=2, ground=False)
    reference = Simulation(model.clone(), cfg=SimulationCfg(sweeps=4), cache_capacity=4096)
    expected = []
    for _ in range(3):
        reference.step()  # Eager path explicitly dispatches each outer sweep.
        expected.append((reference.worlds[0].positions(), reference.worlds[0].velocities()))
    sim = Simulation(model.clone(), cfg=SimulationCfg(sweeps=4), cache_capacity=4096)
    for attempt in range(2):
        if attempt:
            sim.reset()
        solver = sim.solvers[0]
        assert solver._first_outer_differs
        marks = gpu.full((9,), -1, dtype=gpu.int32)
        head, previous, tail = marks[:1], marks[:-1], marks[1:]
        scratch = gpu.empty_like(previous)

        def mark(first):
            scratch.copy_(previous)
            tail.copy_(scratch)
            head.fill_(first)

        solver.refresh_calls = tuple(
            (*stages, lambda first=first: mark(first))
            for first, stages in enumerate(solver.refresh_calls)
        )
        run = sim.capture_run(record=3)
        sealed_launch(run, 1)
        assert run.result() == dict(completed=1, remaining=0, error=0, failed_frame=0)
        np.testing.assert_array_equal(marks.numpy(), [0] * 3 + [1] + [-1] * 5)
        for actual, target in zip((sim.worlds[0].positions(), sim.worlds[0].velocities()), expected[0]):
            np.testing.assert_allclose(actual, target, rtol=1e-5, atol=1e-6)
        sealed_launch(run, 2)
        assert run.result() == dict(completed=3, remaining=0, error=0, failed_frame=0)
        for actual, target in zip((sim.worlds[0].positions(), sim.worlds[0].velocities()), expected[2]):
            np.testing.assert_allclose(actual, target, rtol=1e-5, atol=1e-6)
    print("PASS counted nested sweeps, multi-step continuation and reset", flush=True)


def check_nested_worlds():
    model = cloth(5, height=2, ground=False)
    reference = Simulation(
        model, num_envs=2, cfg=SimulationCfg(sweeps=3), cache_capacity=4096
    )
    reference.enable_graph()
    for _ in range(5):
        reference.step()
    expected = [w.positions() for w in reference.worlds]
    for execution in ("serial", "concurrent"):
        sim = Simulation(
            model, num_envs=2,
            cfg=SimulationCfg(sweeps=3),
            batch_execution=execution,
            cache_capacity=4096,
        )
        run = sim.capture_run()
        producer, consumer = gpu.Stream(), gpu.Stream()
        with gpu.stream(producer):
            sealed_launch(run, 2)
        with gpu.stream(consumer):
            sealed_launch(run, 3)
        assert run.result()["completed"] == 5
        assert sim.time == 5 * sim.dt
        for world, q in zip(sim.worlds, expected):
            np.testing.assert_array_equal(world.positions(), q)
    print(
        "PASS nested outer loops, independent worlds and launch streams",
        flush=True,
    )


def check_controller(sim, model):
    clock = gpu.zeros(4, dtype=gpu.int32)
    controller = fixture.trajectory().bind(sim, clock)
    rng = np.random.default_rng(704)
    initial = sim.worlds[0].body_pose.numpy()
    for frame in (1, 24, 25, 95, 96, 144, 180, 239, 240, 300, 420):
        pose = initial.copy()
        pose[:, :3] += rng.normal(0, 0.02, size=pose[:, :3].shape)
        pose[:, 3:] += rng.normal(0, 0.04, size=pose[:, 3:].shape)
        pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
        sim.worlds[0].body_pose.copy_(pose)
        clock[1] = frame - 1
        for call in controller:
            call()
        actual = sim.worlds[0].joint_control.numpy()[:, :3]
        reference = np.column_stack(
            (
                fixture.targets(frame * sim.dt),
                (
                    fixture.targets(frame * sim.dt)
                    - fixture.targets((frame - 1) * sim.dt)
                )
                / sim.dt,
                fixture.gravity_efforts(model, pose),
            )
        ).astype(np.float32)
        np.testing.assert_allclose(actual[:, 0], reference[:, 0], rtol=2e-6, atol=2e-6)
        # Velocity differences subtract two float32 interpolated positions before
        # dividing by dt, so their absolute roundoff grows as eps / dt.
        velocity_roundoff = 4 * np.finfo(np.float32).eps / sim.dt
        np.testing.assert_allclose(
            actual[:, 1], reference[:, 1], rtol=2e-6, atol=velocity_roundoff
        )
        np.testing.assert_allclose(actual[:, 2], reference[:, 2], rtol=2e-6, atol=2e-6)
    targets = rng.normal(0, 0.2, (8, len(model.joints)))
    for gravity in (False, True):
        for velocity in (False, True):
            recorded = RecordedJointTrajectory(
                targets, gravity_compensation=gravity, update_velocity=velocity
            ).bind(sim, clock)
            for frame in (1, 4, 7):
                before = sim.worlds[0].joint_control.numpy()
                before[:, 1] = np.float32(0.17)
                before[:, 2] = np.float32(0.29)
                sim.worlds[0].joint_control.copy_(before)
                clock[1] = frame - 1
                for call in recorded:
                    call()
                expected = before.copy()
                expected[:, 0] = targets[frame]
                if velocity:
                    expected[:, 1] = (targets[frame] - targets[frame - 1]) / sim.dt
                if gravity:
                    expected[:, 2] = fixture.gravity_efforts(model, pose)
                np.testing.assert_allclose(
                    sim.worlds[0].joint_control.numpy(),
                    expected,
                    rtol=2e-6,
                    atol=2e-6,
                )
            before = sim.worlds[0].joint_control.numpy()
            clock[1] = len(targets) - 1
            for call in recorded:
                call()
            np.testing.assert_array_equal(sim.worlds[0].joint_control.numpy(), before)
            status = sim.runtime_batches[0].integration.status
            assert status.numpy()[0, 2] & 2
            status[:, 2:].zero_()
    invalid_targets = targets.copy()
    invalid_targets[3, 0] = np.nan
    try:
        RecordedJointTrajectory(invalid_targets)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite recorded targets must fail at preparation")
    sim.worlds[0].body_pose.copy_(initial)
    # Restore controls changed by this independent oracle before capture.
    controls = sim.worlds[0].joint_control.numpy()
    controls[:, 0] = fixture.targets(0)
    controls[:, 1:3] = 0
    sim.worlds[0].joint_control.copy_(controls)
    invalid = JointTrajectory(
        [0.0, 0.0], [fixture.targets(0), fixture.targets(0)], gravity_compensation=True
    )
    for call in invalid.bind(sim, clock):
        call()
    assert sim.runtime_batches[0].integration.status.numpy()[0, 2] & 2
    sim.runtime_batches[0].integration.status[:, 2:].zero_()
    print(
        "PASS GPU keyframes/recorded targets, velocity preservation, bounds, "
        "finite inputs and tree gravity oracle",
        flush=True,
    )


def check_franka(output):
    model, metadata = fixture.build(45)
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 120, sweeps=20))
    sim.solver_options = SolverSettings(inner=5, residual_forwarding=True)
    check_controller(sim, model)
    run = sim.capture_run(controller=fixture.trajectory(), record=420)
    sealed_launch(run, 420)
    status = run.result()
    assert status == dict(completed=420, remaining=0, error=0, failed_frame=0), status
    recording = run.records[0]
    record = {
        "positions": recording.positions.numpy(),
        "poses": recording.poses.numpy(),
        "controls": recording.controls.numpy(),
        "joint_states": recording.joint_states.numpy(),
        "joint_errors": recording.joint_errors.numpy(),
        "body_loads": recording.body_loads.numpy(),
        "body_forces": recording.body_forces.numpy(),
        "body_contacts": recording.body_contacts.numpy(),
        "plane_load": recording.plane_load.numpy(),
    }
    assert all(np.isfinite(value).all() for value in record.values())
    q = record["positions"][:, : model.soft_vertex_count]
    assert q[:, :, 2].min() >= -2e-5
    rest = model.rest.numpy() if isinstance(model.rest, gpu.Tensor) else model.rest
    mask = (abs(rest[: model.soft_vertex_count, 0] - 0.22) < 0.016) & (
        abs(rest[: model.soft_vertex_count, 1] + 0.17525) < 0.02
    )
    # Independent export-only oracle for the new GPU contact summaries.
    contacts = sim.worlds[0].contact_snapshot()
    active = np.count_nonzero(contacts["weights"], axis=1) > 1
    ids = contacts["ids"][active]
    owners = np.where(
        ids >= 0, model.data.vertex_body.numpy()[np.maximum(ids, 0)], -2
    )
    loads = np.maximum(
        0, np.einsum("ij,ij->i", contacts["lam"][active], contacts["normals"][active])
    )
    expected_load = np.zeros(len(model.bodies))
    expected_force = np.zeros((len(model.bodies), 3))
    for body in range(len(model.bodies)):
        hit = np.any(owners == body, axis=1) & np.any(owners == -1, axis=1)
        expected_load[body] = loads[hit].sum()
        weight = np.sum(contacts["weights"][active] * (owners == body), axis=1)
        expected_force[body] = np.sum(
            (weight[hit] * loads[hit])[:, None] * contacts["normals"][active][hit],
            axis=0,
        )
    np.testing.assert_allclose(
        record["body_loads"][-1], expected_load, rtol=3e-6, atol=1e-5
    )
    np.testing.assert_allclose(
        record["body_forces"][-1], expected_force, rtol=3e-6, atol=1e-5
    )
    samples = [
        dict(
            frame=frame,
            world=0,
            height_m=float(q[frame, mask, 2].mean()),
            finger_loads_N=record["body_loads"][frame, metadata["finger_ids"]].tolist(),
        )
        for frame in range(300, 421)
    ]
    report = dict(
        status=status,
        samples=samples,
        passed=all(
            s["height_m"] > 0.1 and min(s["finger_loads_N"]) > 0.1 for s in samples
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output.with_suffix(".npz"), **record)
    print({k: v for k, v in report.items() if k != "samples"}, flush=True)
    assert report["passed"], "Grasp lost height or bilateral load"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--franka", type=Path)
    args = parser.parse_args()
    with patch.object(gpu, "synchronize", forbidden):
        check_lifecycle()
        check_counted_sweeps_reset()
        check_nested_worlds()
        if args.franka:
            check_franka(args.franka)
