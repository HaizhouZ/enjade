# ruff: noqa: E402
"""Read-only rigid geometry sharing and world isolation across rebuild/reset."""

import sys

sys.path[:0] = ["src", "tests/body"]

import numpy as np

from check_rigid import box
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg


def model(scale=1):
    body = box()
    body.points *= scale
    scene = cloth(3, height=2, ground=False)
    scene.data.particle_flags[:] = 0
    return scene.with_bodies([body])


def main():
    options = SolverSettings(inner=5)
    sim = Simulation(
        model(), num_envs=3, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options)
    )
    sim.replace_world(2, model(1.1), None, None)
    bodies = [solver.body_transition.data for solver in sim.solvers]
    assert sum(map(len, sim.rigid_geometry_cache.values())) == 2
    assert bodies[0].points is bodies[1].points
    assert bodies[0].ranges is bodies[1].ranges
    assert bodies[0].points is not bodies[2].points
    assert bodies[0].ranges is not bodies[2].ranges
    assert bodies[0].committed is not bodies[1].committed
    shared = bodies[0].points
    sim.solver_options = SolverSettings(inner=6)
    assert sim.solvers[0].body_transition.data.points is shared
    sim.solver_options = options
    assert sim.solvers[0].body_transition.data.points is shared
    for _ in range(3):
        sim.step()
    poses = [world.body_pose.numpy() for world in sim.worlds]
    positions = [world.position_data.numpy() for world in sim.worlds]
    velocities = [world.velocity.numpy() for world in sim.worlds]
    for index, scale in enumerate((1, 1, 1.1)):
        independent = Simulation(
            model(scale), cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options)
        )
        for _ in range(3):
            independent.step()
        np.testing.assert_array_equal(
            poses[index], independent.worlds[0].body_pose.numpy()
        )
        np.testing.assert_array_equal(
            positions[index], independent.worlds[0].position_data.numpy()
        )
        np.testing.assert_array_equal(
            velocities[index], independent.worlds[0].velocity.numpy()
        )
    sim.reset()
    bodies = [solver.body_transition.data for solver in sim.solvers]
    assert bodies[0].points is bodies[1].points
    assert bodies[0].points is not bodies[2].points

    changed = Simulation(
        model(), num_envs=2, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=options)
    )
    changed.worlds[1].model.bodies[0].points[0, 0] += 0.001
    changed.solver_options = SolverSettings(inner=6)
    bodies = [solver.body_transition.data for solver in changed.solvers]
    assert bodies[0].points is not bodies[1].points
    np.testing.assert_array_equal(
        bodies[1].points.numpy()[:, :, 0], changed.worlds[1].model.bodies[0].points
    )
    print(
        "PASS rigid geometry sharing, changed input, independent trajectories and reset"
    )


if __name__ == "__main__":
    main()
