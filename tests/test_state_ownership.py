"""World history survives solver rebuild; reset and capture preserve its ownership."""

import numpy as np

from enjade.model.scene import cloth
from enjade.solver.runtime import SolverSettings
from enjade.solver.runtime import Simulation, SimulationCfg


def check(ground):
    model = cloth(3, height=0.05, pinned=False, ground=ground)
    model.contact.capacity = 128
    simulation = Simulation(model, num_envs=2, cfg=SimulationCfg(sweeps=2, solver=SolverSettings(linesearch=True)))
    saved = []
    for batch, solver in zip(simulation.runtime_batches, simulation._solvers, strict=True):
        assert solver.integration is batch.integration
        assert solver.contact.integration is batch.integration
        assert solver.plane.data is batch.plane_data
        assert batch.plane_data.table.shape[1] == int(ground)
    for index, world in enumerate(simulation.worlds):
        world.contact_history.state.fill_(index + 1)
        world.plane_history.state.fill_(index + 3)
        saved.append((world.contact_history.state.numpy(), world.plane_history.state.numpy()))
        assert world.plane_history.state.shape[0] == int(ground)
    simulation.solver_options = SolverSettings(inner=6, linesearch=True)
    for world, (slots, planes) in zip(simulation.worlds, saved, strict=True):
        np.testing.assert_array_equal(world.contact_history.state.numpy(), slots)
        np.testing.assert_array_equal(world.plane_history.state.numpy(), planes)
    simulation.worlds[1].contact_history.state[0, 0] = 9
    simulation.worlds[0].contact_history.state.fill_(7)
    assert float(simulation.worlds[1].contact_history.state.numpy()[0, 0]) == 9
    simulation.reset()
    for world in simulation.worlds:
        np.testing.assert_array_equal(world.contact_history.state.numpy(), 0)
        np.testing.assert_array_equal(world.plane_history.state.numpy(), 0)
    histories = [
        (
            world.contact_history.state.numpy(),
            world.plane_history.state.numpy(),
        )
        for world in simulation.worlds
    ]
    run = simulation.capture_run(record=10)
    for world, (slots, planes) in zip(simulation.worlds, histories, strict=True):
        np.testing.assert_array_equal(world.contact_history.state.numpy(), slots)
        np.testing.assert_array_equal(world.plane_history.state.numpy(), planes)
    run.launch(10)
    result = run.result()
    assert result["completed"] == 10 and result["error"] == 0, result


def test_state_ownership():
    for ground in (False, True):
        check(ground)
    print(
        "PASS empty/nonempty planes, independent world history, rebuild/reset/capture"
    )
