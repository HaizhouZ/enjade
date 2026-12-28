"""Contracts at publication and capture boundaries, shared by rigid and mesh worlds."""
import numpy as np
import pytest
from hypothesis import example, given, settings, strategies as st

from enjade import Simulation
from enjade.common import runtime as gpu
from enjade.model.scene import cloth
from enjade.solver._schedule.execution import Execution
from .scenes import make, moving_box


@pytest.mark.parametrize("factory", [make, moving_box])
@pytest.mark.parametrize("fault", ["reset", "replace", "storage", "budget"])
def test_failed_publication(factory, fault):
    def start():
        sim = factory()
        if sim.worlds[0].model.bodies:
            sim.world.set_body_target(0, (0.001, 0, 0.5), (1, 0, 0, 0))
            sim.world.body_force[0, 0] = 1
        run = sim.capture_run(record=4)
        return sim, run

    sim, run = start()
    worlds, solvers, batches = tuple(sim.worlds), tuple(sim._solvers), tuple(sim.runtime_batches)
    budget = sim.sweeps, sim.solver_options.inner
    run.launch(2)
    stats, previous, graph = sim.preparation.statistics.copy(), run.previous_stream, run.graph
    bind = Execution.bind

    def reject(*args):
        raise RuntimeError("injected publication failure")

    def late(schedule, solver, world):
        bind(schedule, solver, world)
        if fault == "storage":
            del solver.pcg.workspace.exchange
        else:
            reject()

    with pytest.MonkeyPatch.context() as patch:
        if fault == "budget":
            patch.setattr(run, "_capture_frames", reject)
            with gpu.stream(gpu.Stream()), pytest.raises(RuntimeError, match="injected"):
                run.set_iteration_budget(outer=4 if sim.sweeps == 3 else 3, inner=8)
            assert run.previous_stream is previous
        elif fault == "reset":
            patch.setattr(Execution, "bind", reject)
            with pytest.raises(RuntimeError, match="injected"):
                sim.reset()
        else:
            patch.setattr(Execution, "bind", late)
            error = (TypeError, "missing.*exchange") if fault == "storage" else (RuntimeError, "injected")
            with pytest.raises(error[0], match=error[1]):
                sim.replace_world(0, cloth(6), None, None)

    assert sim.device_run is run and run.graph is graph and not sim.failed
    assert tuple(sim.worlds) == worlds and tuple(sim._solvers) == solvers
    assert tuple(sim.runtime_batches) == batches and sim.preparation.statistics == stats
    assert (sim.sweeps, sim.solver_options.inner) == budget
    assert all(s.pcg.inner == budget[1] for s in solvers)
    assert run.result()["completed"] == 2 and sim.time == 2 * sim.dt
    if worlds[0].model.bodies:
        assert float(sim.world.body_target[0, 0]) == pytest.approx(0.001)
        assert float(sim.world.body_force[0, 0]) == 1
    assert run.launch(2).result()["completed"] == 4
    reference_sim, reference = start()
    assert not reference.launch(4).result()["error"]
    for actual, expected in zip(run.records, reference.records, strict=True):
        np.testing.assert_array_equal(actual.positions.numpy(), expected.positions.numpy())
    if fault == "replace" and len(worlds) > 1:
        sim.replace_world(0, cloth(6), None, None)
        assert sim.worlds[0].n == 36 and sim.worlds[1] is worlds[1]
        sim.enable_graph()
        sim.step()


@settings(max_examples=5, deadline=None, derandomize=True)
@given(st.lists(st.sampled_from(["replace", "recapture", "reset"]), min_size=1, max_size=4))
@example(["replace", "recapture", "reset"])
def test_capture_lifetime(actions):
    sim = Simulation(cloth(5))
    retired = []
    for action in actions:
        if action == "replace":
            sim.enable_graph()
            retired.append(sim.graph)
            sim.replace_world(0, cloth(6), None, None)
        else:
            sim.enable_graph()
            retired.append(sim.graph)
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
                    sim.device_run = None
                assert run.result()["completed"] == 1
                retired.append(run.graph)
            sim.reset()
        # Never submit a graph whose storage may already have been freed.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(gpu.Graph, "replay", lambda self: pytest.fail("retired graph submitted"))
            for graph in retired:
                with pytest.raises(RuntimeError, match="invalidated"):
                    graph.replay()
