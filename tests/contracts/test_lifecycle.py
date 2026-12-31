"""Contracts at publication and capture boundaries, shared by rigid and mesh worlds."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from solver_helpers import cloth

from enjade import Simulation
from enjade.api import bindings
from enjade.backend import runtime as gpu
from enjade.core.data import PcgWorkspaceData
from enjade.execution.episode import EpisodeReset
from enjade.execution.scheduler.execution import Execution

if TYPE_CHECKING:
    from enjade.api.device_run import DeviceRunAlgo
    from enjade.api.world import World
    from enjade.core.lifecycle import StepGraph
    from enjade.execution.dual_state_step import DualStateSolve

from .scenes import make, moving_box


@pytest.mark.parametrize("factory", [make, moving_box])
@pytest.mark.parametrize("fault", ["reset", "resize", "storage", "budget"])
def test_failed_publication(factory: Callable[[], Simulation], fault: str):
    def start() -> tuple[Simulation, DeviceRunAlgo]:
        sim = factory()
        if sim.worlds[0].model.bodies:
            sim.world.set_body_target(0, (0.001, 0, 0.5), (1, 0, 0, 0))
            sim.world.body_force[0, 0] = 1
        run = sim.capture_run(record=4)
        return sim, run

    sim, run = start()
    worlds, solvers, batches = (
        tuple(sim.worlds),
        tuple(sim.execution.solvers),
        tuple(sim.runtime_batches),
    )
    budget = sim.sweeps, sim.solver_options.inner
    run.launch(2)
    stats, previous, graph = (
        sim.preparation.statistics.copy(),
        run.previous_stream,
        run.graph,
    )
    bind = Execution.bind

    def reject(*args: object) -> None:
        raise RuntimeError("injected publication failure")

    def late(
        schedule: Execution, solver: DualStateSolve, world: World[gpu.Tensor]
    ) -> None:
        bind(schedule, solver, world)
        assert isinstance(solver.pcg.workspace, PcgWorkspaceData)
        del solver.pcg.workspace.exchange

    with pytest.MonkeyPatch.context() as patch:
        if fault == "budget":
            patch.setattr(run, "capture_frames", reject)
            with (
                gpu.stream(gpu.Stream()),
                pytest.raises(RuntimeError, match="injected"),
            ):
                run.set_iteration_budget(outer=4 if sim.sweeps == 3 else 3, inner=8)
            assert run.previous_stream is previous
        elif fault in ("reset", "resize"):
            if fault == "resize":
                for world in worlds:
                    world.model.contact.capacity = 2 * world.cap
            patch.setattr(EpisodeReset, "launch", reject)
            with pytest.raises(RuntimeError, match="injected"):
                sim.reset()
        else:
            patch.setattr(Execution, "bind", late)
            with (
                pytest.raises(TypeError, match="missing.*exchange"),
                bindings.solver_update(sim),
            ):
                pass

    assert sim.device_run is run and run.graph is graph and not sim.failed
    assert tuple(sim.worlds) == worlds and tuple(sim.execution.solvers) == solvers
    assert tuple(sim.runtime_batches) == batches and sim.preparation.statistics == stats
    assert (sim.sweeps, sim.solver_options.inner) == budget
    assert all(s.pcg.inner == budget[1] for s in solvers)
    assert run.result()["completed"] == 2 and sim.time == 2 * sim.dt
    if worlds[0].model.bodies:
        assert float(sim.world.body_target[0, 0]) == pytest.approx(0.001)
        assert float(sim.world.body_force[0, 0]) == 1
    assert run.launch(2).result()["completed"] == 4
    _reference_sim, reference = start()
    assert not reference.launch(4).result()["error"]
    for actual, expected in zip(run.records, reference.records, strict=True):
        np.testing.assert_array_equal(
            actual.positions.numpy(), expected.positions.numpy()
        )


@settings(max_examples=10, deadline=None, derandomize=True)
@given(st.lists(st.sampled_from(["recapture", "reset"]), min_size=1, max_size=4))
@example(["recapture", "reset"])
def test_capture_lifetime(actions: list[str]):
    sim = Simulation(cloth(5))
    owner = sim.world
    retired: list[gpu.Graph | StepGraph] = []
    for action in actions:
        sim.enable_graph()
        step = sim.graph
        assert step is not None
        run = sim.capture_run()
        retired.append(run.graph)
        if action == "recapture":
            run.set_iteration_budget(outer=4 if sim.sweeps == 3 else 3, inner=8)
            assert run.graph is not retired[-1]
            current = run.graph
            run.set_iteration_budget(outer=sim.sweeps, inner=8)
            assert run.graph is current
            run.launch(1)
            with pytest.raises(AttributeError):
                object.__setattr__(sim, "device_run", None)
            assert run.result()["completed"] == 1
            retired.append(run.graph)
        sim.reset()
        assert sim.world is owner
        if action == "reset":
            assert sim.graph is step
        else:
            retired.append(step)
        # Never submit a graph whose storage may already have been freed.
        with pytest.MonkeyPatch.context() as patch:

            def reject_replay(self: gpu.Graph) -> None:
                pytest.fail("retired graph submitted")

            patch.setattr(gpu.Graph, "replay", reject_replay)
            for graph in retired:
                with pytest.raises(RuntimeError, match="invalidated"):
                    graph.replay()
