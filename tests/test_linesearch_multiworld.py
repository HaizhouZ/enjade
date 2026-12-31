from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NoReturn

import numpy as np
import numpy.typing as npt
import pytest
from solver_helpers import cloth

import enjade as ej
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu
from enjade.execution.dual_state_step import TrialLineSearchAlgo

if TYPE_CHECKING:
    from enjade.api.model import Model
    from enjade.execution.dual_state_step import DualStateSolve


def _search(owner: DualStateSolve) -> TrialLineSearchAlgo:
    if owner.linesearch is None:
        raise ValueError("Expected line search")
    return owner.linesearch


def check_choices(method: Literal["endpoint", "integral"]) -> list[float]:
    model = cloth(5, height=0.03, pinned=False)
    model.contact.capacity = 256
    sim = Simulation(
        model,
        num_envs=8,
        cfg=SimulationCfg(
            solver=SolverSettings(linesearch=True, linesearch_method=method)
        ),
        batch_execution="concurrent",
    )
    # At b=.6 the full step passes Armijo, but the half step has lower work.
    first = 0.5 if method == "integral" else 1.0
    wanted = (first, 0.5, 0.25, 0.0) * 2
    searches: list[TrialLineSearchAlgo] = []
    for batch, owner, b in zip(
        sim.runtime_batches, sim.execution.solvers, (0.6, 0.5, 0.25, -1.0) * 2
    ):
        pcg = owner.pcg
        batch.plane_data.active.zero_()
        batch.integration.status.zero_()
        pcg.soft_result.zero_()
        pcg.soft_result[0, 0] = 0.01
        pcg.assembly.rhs.zero_()
        pcg.assembly.residual.zero_()
        # Independent quadratic m(a) = -.01*b*a + .005*a*a.
        pcg.assembly.rhs[0] = b
        pcg.assembly.residual[0, 0, 0] = b - 1.0
        searches.append(_search(owner))
    graph = gpu.Graph()

    def record_commands() -> None:
        caller = gpu.current_stream()
        for search, stream in zip(searches, sim.execution.batch_streams):
            stream.wait_stream(caller)
            with gpu.stream(stream):
                search()
        searches[-1]()
        for stream in sim.execution.batch_streams:
            caller.wait_stream(stream)

    graph.capture(record_commands)
    graph.replay()
    amounts = [float(search.stats.numpy()[0, 0]) for search in searches]
    np.testing.assert_array_equal(amounts, wanted)
    for owner, alpha in zip(sim.execution.solvers, wanted):
        np.testing.assert_allclose(
            owner.pcg.soft_result.numpy()[0, 0],
            0.01 * alpha,
            rtol=1e-7,
        )
    return amounts


def execute(
    model: Model,
    loads: list[float],
    options: SolverSettings,
    frames: int,
    concurrent: bool,
) -> list[dict[str, npt.NDArray[np.float32]]]:
    sim = Simulation(
        model,
        num_envs=len(loads),
        cfg=SimulationCfg(
            dt=1 / 120,
            sweeps=5,
            solver=options,
        ),
        batch_execution="concurrent" if concurrent else "serial",
    )
    runs: list[list[dict[str, npt.NDArray[np.float32]]]] = []
    for repeat in range(2):
        for world, load in zip(sim.worlds, loads, strict=True):
            if model.bodies:
                world.body_force[1, 0] = load
            else:
                world.force[:, 0].fill_(load)
        run = sim.capture_run(record=frames)
        run.launch(frames)
        status = run.result()
        assert status["completed"] == frames and status["error"] == 0, status
        data = [
            {
                "positions": record.positions.numpy(expected=np.float32),
                "poses": record.poses.numpy(expected=np.float32),
            }
            for record in run.records
        ]
        assert all(
            np.isfinite(value).all() for record in data for value in record.values()
        )
        if repeat:
            for previous, current in zip(runs[0], data):
                for name in previous:
                    np.testing.assert_allclose(
                        current[name], previous[name], atol=2e-6, rtol=0
                    )
        runs.append(data)
        if not repeat:
            sim.reset()
            try:
                run.launch(1)
            except RuntimeError:
                pass
            else:
                raise AssertionError("reset did not invalidate the old graph")
    return runs[-1]


def check_motion(affine: bool) -> dict[str, int | float | bool]:
    if affine:
        from solver_helpers import joint_scene

        reference, _ = joint_scene()
        model = reference.world.model
        loads = [0.0, 0.01, 0.02, 0.03]
        options = SolverSettings(
            inner=10,
            affine_bodies=True,
            joint_dat=True,
            linesearch=True,
            dat_max_passes=8,
        )
    else:
        model = cloth(5, height=0.03, pinned=False)
        model.contact.capacity = 256
        loads = [0.0, 1.0e-5, 2.0e-5, 3.0e-5]
        options = SolverSettings(inner=5, linesearch=True)
    combined = execute(model, loads, options, 40, True)
    assert any(
        not np.array_equal(combined[0]["positions"], state["positions"])
        for state in combined[1:]
    ), "The worlds must exercise distinct physical trajectories"
    error = 0.0
    for load, actual in zip(loads, combined, strict=True):
        expected = execute(model, [load], options, 40, False)[0]
        for name in actual:
            if actual[name].size:
                error = max(error, float(abs(actual[name] - expected[name]).max()))
            np.testing.assert_allclose(actual[name], expected[name], atol=2e-6, rtol=0)
    return {"affine": affine, "worlds": 4, "frames": 40, "maximum_difference": error}


def check_limits():
    from solver_helpers import box

    cfg = SimulationCfg(solver=SolverSettings(affine_bodies=True, joint_dat=True))
    single = Simulation(ej.SceneCfg(obstacles=(box(),)).to_model(), cfg=cfg)
    assert single.capture_run().launch(1).result()["completed"] == 1
    large = ej.SceneCfg(
        obstacles=tuple([box(center=(0.1 * i, 0, 1)) for i in range(31)])
    ).to_model()
    with pytest.raises(ValueError, match="1–30-body"):
        Simulation(large, cfg=cfg)


def test_linesearch_multiworld():
    check_limits()
    check_choices("endpoint")
    check_choices("integral")
    check_motion(False)
    check_motion(True)


def test_endpoint_work_groups():
    """Check every trial, including the ones after the accepted step."""
    from unittest.mock import patch

    from enjade.core.budget import MeshBudget

    def evaluate(share: int) -> npt.NDArray[np.float64]:
        model = cloth(5, height=0.001, pinned=False)
        model.contact.capacity = 256
        cfg = SimulationCfg(
            dt=1 / 120, sweeps=1, solver=SolverSettings(inner=5, linesearch=True)
        )
        with patch.object(MeshBudget, "share", share):
            sim = Simulation(model, cfg=cfg)
            sim.step()
        search = _search(sim.execution.solvers[0])
        # One vector block followed by one ground-plane block for 25 vertices.
        work = search.work.numpy(expected=np.float64)[:2]
        assert np.isfinite(work).all()
        assert np.any(work[1, :9] != 0) and work[1, 9] == 0
        return work

    np.testing.assert_array_equal(evaluate(128), evaluate(512))


@pytest.mark.parametrize("share", [1, 512])
def test_trial_grid_replay_tracks_logical_rows(
    monkeypatch: pytest.MonkeyPatch, share: int
):
    """Poison the tail and cross every former graph branch in one replayable graph."""
    from enjade.core.budget import MeshBudget
    from enjade.core.fields.spec import TRIAL_CONTACT_TILES

    model = cloth(5, height=1.0, pinned=False)
    model.contact.capacity = 32768
    # Exercise both the single-group and split-candidate layouts.
    monkeypatch.setattr(MeshBudget, "share", share)
    sim = Simulation(model, num_envs=2, batch_execution="concurrent")
    owner = sim.execution.solvers[0]
    search = _search(owner)
    batch = sim.runtime_batches[0]
    batch.plane_data.active.zero_()
    owner.pcg.assembly.rhs.zero_()
    owner.pcg.assembly.residual.zero_()
    if (
        search.history is None
        or search.inputs is None
        or search.contact_compliance is None
        or search.contact_tangent_compliance is None
    ):
        raise ValueError("Expected mesh contact line-search data")
    # A row contributes one unit of work for each candidate. Every row
    # references the same prepared slot so the exact total is the live count.
    search.history.rows.zero_()
    search.history.data.zero_()
    search.history.state.zero_()
    search.inputs.zero_()
    search.inputs[0, 0, 4] = 1.0
    search.inputs[0, 0, 8] = 1.0
    search.contact_compliance.zero_()
    search.contact_tangent_compliance.zero_()
    graph = gpu.Graph()

    def reject_switch(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("Line search must not capture a contact-count switch")

    monkeypatch.setattr(gpu, "graph_switch", reject_switch)
    with gpu.concurrent_worlds():
        graph.capture(search)

    for rows in (
        0,
        1,
        16,
        17,
        32,
        33,
        65,
        129,
        257,
        513,
        1025,
        2049,
        8193,
        16385,
        17,
        0,
    ):
        batch.integration.status[0, 1] = rows
        owner.pcg.soft_result.zero_()
        owner.pcg.soft_result[0, 0] = 1.0
        search.work.fill_(float("nan"))
        graph.replay()
        tiles = min(TRIAL_CONTACT_TILES, 1 << ((max(rows, 1) - 1) // 16).bit_length())
        work = search.work.numpy(expected=np.float64)[-TRIAL_CONTACT_TILES:]
        assert np.isnan(work[tiles:]).all()
        assert np.isfinite(work[:tiles]).all()
        groups = (rows + 16 * tiles - 1) // (16 * tiles)
        batch_size = 16 * max(1, groups) if groups <= 4 else 128
        expected = np.bincount((np.arange(rows) // batch_size) % tiles, minlength=tiles)
        np.testing.assert_array_equal(
            work[:tiles, :9], np.repeat(expected[:, None], 9, axis=1)
        )
        assert search.stats.numpy()[0, 3] == rows
