"""Independent line-search choices and multiworld captured motion/reset."""
import json
import numpy as np
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg
from enjade.common import runtime as gpu
from enjade.model.scene import cloth


def check_choices():
    model = cloth(5, height=0.03, pinned=False)
    model.contact.capacity = 256
    sim = Simulation(
        model, num_envs=8,
        cfg=SimulationCfg(solver=SolverSettings(linesearch=True)),
        batch_execution="concurrent",
    )
    wanted = (1.0, 0.5, 0.25, 0.0) * 2
    searches = []
    for batch, owner, optimum in zip(sim.runtime_batches, sim.solvers, wanted):
        pcg = owner.pcg
        batch.plane_data.active.zero_()
        batch.integration.status.zero_()
        pcg.soft_result.zero_()
        pcg.soft_result[0, 0] = 0.01
        pcg.assembly.rhs.zero_()
        pcg.assembly.residual.zero_()
        # Independent quadratic m(a) = -.01*b*a + .005*a*a.
        b = optimum if optimum else -1.0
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
    for owner, alpha in zip(sim.solvers, wanted):
        np.testing.assert_allclose(
            owner.pcg.soft_result.numpy()[0, 0],
            0.01 * alpha,
            rtol=1e-7,
        )
    return amounts


def execute(models, options, frames, concurrent):
    sim = Simulation(
        models[0], num_envs=len(models),
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=SolverSettings(**options) if isinstance(options, dict) else options),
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
            {"positions": record.positions.numpy(), "poses": record.poses.numpy()}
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


def check_motion(affine):
    if affine:
        from tests.robot.check_joint_block_live import scene

        reference, _ = scene()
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
    assert any(
        not np.array_equal(combined[0]["positions"], state["positions"])
        for state in combined[1:]
    ), "The worlds must exercise distinct physical trajectories"
    error = 0.0
    for model, actual in zip(models, combined):
        expected = execute([model], options, 40, False)[0]
        for name in actual:
            if actual[name].size:
                error = max(error, float(abs(actual[name] - expected[name]).max()))
            np.testing.assert_allclose(actual[name], expected[name], atol=2e-6, rtol=0)
    return dict(affine=affine, worlds=4, frames=40, maximum_difference=error)


def check_limits():
    from enjade.model.scene import Model
    from enjade.model.joints import JointModel
    from tests.body.check_rigid import box

    for count in (1, 31):
        model = Model.mesh([], bodies=[box(center=(0.1*i, 0, 1)) for i in range(count)])
        if count > 1:
            model = model.with_joints([JointModel(i-1, i, "revolute") for i in range(1, count)])
        try:
            Simulation(model, cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True, joint_dat=True)))
        except ValueError as error:
            assert ("requires rigid bodies with joints" if count == 1 else "2–30-body") in str(error), error
        else:
            raise AssertionError(f"Unsupported body count {count} accepted")


def main():
    check_limits()
    result = dict(
        choices=check_choices(), motion=[check_motion(False), check_motion(True)]
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
