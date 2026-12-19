import numpy as np

from enjade.common import runtime as gpu
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


def check_choices(method):
    model = cloth(5, height=0.03, pinned=False)
    model.contact.capacity = 256
    sim = Simulation(
        model,
        num_envs=8,
        cfg=SimulationCfg(solver=SolverSettings(linesearch=True, linesearch_method=method)),
        batch_execution="concurrent",
    )
    # At b=.6 the full step passes Armijo, but the half step has lower work.
    first = 0.5 if method == "integral" else 1.0
    wanted = (first, 0.5, 0.25, 0.0) * 2
    searches = []
    for batch, owner, b in zip(sim.runtime_batches, sim._solvers, (0.6, 0.5, 0.25, -1.0) * 2):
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
        searches.append(owner.linesearch)
    graph = gpu.Graph()
    with graph.capture():
        caller = gpu.current_stream()
        for search, stream in zip(searches, sim._batch_streams):
            stream.wait_stream(caller)
            with gpu.stream(stream):
                search()
        searches[-1]()
        for stream in sim._batch_streams:
            caller.wait_stream(stream)
    graph.replay()
    amounts = [float(search.stats.numpy()[0, 0]) for search in searches]
    np.testing.assert_array_equal(amounts, wanted)
    for owner, alpha in zip(sim._solvers, wanted):
        np.testing.assert_allclose(
            owner.pcg.soft_result.numpy()[0, 0],
            0.01 * alpha,
            rtol=1e-7,
        )
    return amounts


def execute(models, options, frames, concurrent):
    sim = Simulation(
        models[0],
        num_envs=len(models),
        cfg=SimulationCfg(
            dt=1 / 120, sweeps=5, solver=SolverSettings(**options) if isinstance(options, dict) else options
        ),
        batch_execution="concurrent" if concurrent else "serial",
    )
    for i, item in enumerate(models[1:], 1):
        sim.replace_world(i, item, None, None)
    assert len(sim.runtime_batches) == len(models)
    runs = []
    for repeat in range(2):
        run = sim.capture_run(record=frames)
        run.launch(frames)
        status = run.result()
        assert status["completed"] == frames and status["error"] == 0, status
        data = [
            {"positions": record.positions.numpy(), "poses": record.poses.numpy()} for record in run.records
        ]
        assert all(np.isfinite(value).all() for record in data for value in record.values())
        if repeat:
            for previous, current in zip(runs[0], data):
                for name in previous:
                    np.testing.assert_allclose(current[name], previous[name], atol=2e-6, rtol=0)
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


def check_motion(affine):
    if affine:
        from solver_helpers import joint_scene

        reference, _ = joint_scene()
        base = reference.worlds[0].model
        models = [base.clone() for _ in range(4)]
        for i, model in enumerate(models):
            model.bodies[1].angular_velocity[:] = (0, 0, 0.05 * (i + 1))
        options = dict(
            inner=10,
            affine_bodies=True,
            joint_dat=True,
            linesearch=True,
            dat_max_passes=8,
        )
    else:
        models = [cloth(5, height=h, pinned=False) for h in (0.001, 0.012, 0.03, 0.06)]
        for model in models:
            model.contact.capacity = 256
        options = dict(inner=5, linesearch=True)
    combined = execute(models, options, 40, True)
    assert any(not np.array_equal(combined[0]["positions"], state["positions"]) for state in combined[1:]), (
        "The worlds must exercise distinct physical trajectories"
    )
    error = 0.0
    for model, actual in zip(models, combined):
        expected = execute([model], options, 40, False)[0]
        for name in actual:
            if actual[name].size:
                error = max(error, float(abs(actual[name] - expected[name]).max()))
            np.testing.assert_allclose(actual[name], expected[name], atol=2e-6, rtol=0)
    return dict(affine=affine, worlds=4, frames=40, maximum_difference=error)


def check_limits():
    from solver_helpers import box

    from enjade.model.joints import JointModel
    from enjade.model.scene import Model

    for count in (1, 31):
        model = Model.mesh([], bodies=[box(center=(0.1 * i, 0, 1)) for i in range(count)])
        if count > 1:
            model = model.with_joints([JointModel(i - 1, i, "revolute") for i in range(1, count)])
        try:
            Simulation(model, cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True, joint_dat=True)))
        except ValueError as error:
            assert ("requires rigid bodies with joints" if count == 1 else "2–30-body") in str(error), error
        else:
            raise AssertionError(f"Unsupported body count {count} accepted")


def test_linesearch_multiworld():
    check_limits()
    check_choices("endpoint")
    check_choices("integral")
    check_motion(False)
    check_motion(True)


def test_endpoint_work_groups():
    """Check every trial, including the ones after the accepted step."""
    from unittest.mock import patch

    from enjade.solver._schedule.policy import MeshBudget

    def evaluate(share):
        model = cloth(5, height=0.001, pinned=False)
        model.contact.capacity = 256
        cfg = SimulationCfg(dt=1 / 120, sweeps=1, solver=SolverSettings(inner=5, linesearch=True))
        with patch.object(MeshBudget, "share", share):
            sim = Simulation(model, cfg=cfg)
            sim.step()
        search = sim._solvers[0].linesearch
        # One vector block followed by one ground-plane block for 25 vertices.
        work = search.work.numpy()[:2]
        assert np.isfinite(work).all()
        assert np.any(work[1, :9] != 0) and work[1, 9] == 0
        return work

    np.testing.assert_array_equal(evaluate(128), evaluate(512))
