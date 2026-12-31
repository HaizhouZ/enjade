"""Independent device clocks and native solver parity for batched rollouts."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
from negative_helpers import expect_failure
from solver_helpers import cloth

from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu
from enjade.execution.trajectory import IndependentJointTrajectories, JointTrajectory


def make_sim(
    *, execution: Literal["serial", "concurrent"] = "concurrent"
) -> Simulation:
    model = cloth(7, height=0.007, pinned=False)
    model.contact.capacity = 512
    sim = Simulation(
        model,
        num_envs=3,
        batch_execution=execution,
        cfg=SimulationCfg(
            dt=1 / 300, sweeps=4, solver=SolverSettings(inner=12, linesearch=True)
        ),
    )
    for index, world in enumerate(sim.worlds):
        world.velocity[:, 2].fill_(-0.2 * index)
    return sim


def test_refill_matches_run_with_idle_and_split_windows():
    sim = make_sim()
    assert (
        sim.execution.solvers[0].assembly.material
        is sim.execution.solvers[1].assembly.material
    )
    ref = sim.capture_run(record=8)
    assert ref.launch(8).result()["error"] == 0
    sim = make_sim()
    run = sim.capture_run(record=8)
    initial = sim.worlds[1].position_data.numpy()
    report = run.launch([6, 0, 4]).result()
    assert "worlds" in report
    assert [r["completed"] for r in report["worlds"]] == [6, 0, 4]
    np.testing.assert_array_equal(initial, sim.worlds[1].position_data.numpy())
    run.launch(np.array([0, 6, 2], dtype=np.int32))
    stream = gpu.Stream()
    with gpu.stream(stream):
        report = run.launch(2).result()
    assert report["completed"] == 8 and report["error"] == 0
    assert sim.time == 8 * sim.dt
    for a, b in zip(ref.records, run.records, strict=True):
        np.testing.assert_array_equal(a.positions.numpy(), b.positions.numpy())
    sim.reset()
    with pytest.raises(RuntimeError, match="invalidated"):
        run.launch(1)


def test_refill_isolates_failure_and_controller_clocks():
    class Probe:
        def __init__(self) -> None:
            self.clocks: list[gpu.Tensor] = []

        def bind_world(
            self, simulation: Simulation, index: int, clock: gpu.Tensor
        ) -> tuple[Callable[[], object], ...]:
            self.clocks.append(clock)
            if index == 1:
                status = simulation.runtime_batches[index].integration.status
                return (lambda: status[:, 2:].fill_(1),)
            return ()

    ctrl = Probe()
    sim = make_sim()
    run = sim.capture_run(record=6, controller=ctrl)
    report = run.launch(4).result()
    # An invalid contact set can also latch the local PCG diagnostic.
    assert report["error"] & 1 and sim.failed
    assert "worlds" in report
    assert [r["failed_frame"] for r in report["worlds"]] == [0, 1, 0]
    assert [c.numpy()[1] for c in ctrl.clocks] == [4, 0, 4]
    assert report["worlds"][1]["remaining"] == 3
    control = make_sim().capture_run(record=6)
    assert control.launch(4).result()["error"] == 0
    for i in (0, 2):
        np.testing.assert_array_equal(
            run.records[i].positions[:5].numpy(),
            control.records[i].positions[:5].numpy(),
        )


def test_refill_validates_before_submitting_and_respects_record_capacity():
    sim = make_sim()
    expect_failure(sim.capture_run, TypeError, "bind_world", controller=object())
    run = sim.capture_run(record=4)
    for invalid in (True, [1], [2, -1, 3], [0, 1, 1.2], [0, 2**31, 3], 0):
        expect_failure(run.launch, ValueError, None, invalid)
    assert run.launch([0, 0, 0]).result()["error"] == 0
    run.set_iteration_budget(outer=3, inner=8)
    report = run.launch([2, 5, 4]).result()
    assert "worlds" in report
    assert [r["completed"] for r in report["worlds"]] == [2, 0, 4]
    assert [r["error"] for r in report["worlds"]] == [0, 64, 0]


def test_refill_device_requests_and_independent_negative_count():
    sim = make_sim()
    run = sim.capture_run()
    for bad in (gpu.zeros(3), gpu.zeros(1, dtype=gpu.int32)):
        with pytest.raises(ValueError, match="CUDA int32"):
            run.launch(bad)
    requested = gpu.tensor([0, 3, 1], dtype=gpu.int32)
    report = run.launch(requested).result()
    assert "worlds" in report
    assert [r["completed"] for r in report["worlds"]] == [0, 3, 1]
    requested.copy_(np.array([4, 1, -1], dtype=np.int32))
    report = run.launch(requested).result()
    assert "worlds" in report
    assert [r["completed"] for r in report["worlds"]] == [4, 4, 1]
    assert [r["error"] for r in report["worlds"]] == [0, 0, 64]


@pytest.mark.parametrize("execution", ["serial", "concurrent"])
def test_shared_clock(execution: Literal["serial", "concurrent"]):
    class Coupled:
        clock: gpu.Tensor

        def bind(
            self, simulation: Simulation, clock: gpu.Tensor
        ) -> tuple[Callable[[], object], ...]:
            self.clock = clock
            return ()

    controller = Coupled() if execution == "concurrent" else None
    run = make_sim(execution=execution).capture_run(controller=controller, record=3)
    assert not run.independent
    with pytest.raises(ValueError, match="shared clock"):
        run.launch([2, 1, 3])
    run.launch(3)
    with pytest.raises(ValueError, match="shared clock"):
        run.reset([0])
    assert run.result()["completed"] == 3
    if controller:
        assert int(controller.clock.numpy()[1]) == 3
    assert run.reset().launch(1).result()["completed"] == 1


def test_independent_trajectory_rejects_a_shared_batch():
    # Validation stops before the trajectory or clock is used.
    trajectory = JointTrajectory.__new__(JointTrajectory)
    trajectories = IndependentJointTrajectories([trajectory])
    simulation = SimpleNamespace(runtime_batches=[SimpleNamespace(size=2)])
    expect_failure(
        trajectories.bind_world,
        ValueError,
        "one joint trajectory per independent world",
        simulation,
        0,
        None,
    )


@pytest.mark.parametrize("maximum", [3, 512, 513, 2048])
def test_contact_grid_switch_covers_the_full_request(maximum: int):
    rows = gpu.zeros(1, dtype=gpu.int32)
    other = gpu.zeros(1, dtype=gpu.int32)
    grid = gpu.zeros(1, dtype=gpu.int32)
    width = 32
    dispatch = gpu.by_contact_count(
        rows,
        lambda size: lambda: grid.fill_(size),
        maximum,
        rows_per_block=width,
        other=other,
    )
    graph = gpu.Graph()
    with gpu.concurrent_worlds():
        graph.capture(dispatch)

    for count, expected in (
        (0, 1),
        (width, 1),
        (width + 1, 2),
        (width * 256, min(256, maximum)),
        (width * 256 + 1, maximum),
        (width * maximum, maximum),
    ):
        other.fill_(count)
        graph.replay()
        assert int(grid.numpy()[0]) == expected


@pytest.mark.parametrize("edit", ["budget", "ccd", "coarse"])
def test_live_edits_reject_unread_failure(edit: str):
    sim = make_sim()
    sim.solver_options.coarse_modes = 5
    run = sim.capture_run()
    run.launch(gpu.tensor([1, -1, 0], dtype=gpu.int32))
    with pytest.raises(ValueError, match="failed"):
        if edit == "budget":
            run.set_iteration_budget(outer=3, inner=7)
        elif edit == "ccd":
            run.set_global_ccd(True)
        else:
            sim.set_coarse_correction(False)
    assert sim.failed and run.result()["error"] == 64
    assert (sim.sweeps, sim.solver_options.inner) == (4, 12)
    assert not sim.using_ccd and sim.coarse_enabled


@pytest.mark.parametrize("edit", ["material", "budget"])
def test_readback_survives_replay_invalidation(edit: str):
    sim = make_sim()
    run = sim.capture_run()
    run.launch(2)
    if edit == "material":
        world = sim.worlds[0]
        world.update_material(
            tri_materials=world.model.data.tri_materials, stiffness_scale=2
        )
    else:
        sim.sweeps += 1
    with pytest.raises(RuntimeError, match="invalidated"):
        run.launch(1)
    assert run.result()["completed"] == 2
    assert sim.time == 2 * sim.dt
    sim.reset()
    with pytest.raises(RuntimeError, match="invalidated"):
        run.result()
