"""Inertial URDF links without surfaces, graph replay and collision exclusions."""

import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np

from enjade.common.fields import Field
from enjade.model.body_model import BodyModel
from enjade.model.scene import Model
from enjade.model.robot import load_urdf
from enjade.solver.runtime import Simulation, SimulationCfg


def main():
    dt, frames = 1 / 120, 10
    body = BodyModel([], [], 1, np.eye(3), translation=[0, 0, 1])
    model = Model.mesh([], bodies=[body])
    simulation = Simulation(model, num_envs=2, cfg=SimulationCfg(dt=dt, sweeps=5))
    run = simulation.capture_run()
    run.launch(frames)
    assert run.result()["error"] == 0
    expected_z = 1 - 9.81 * dt**2 * frames * (frames + 1) / 2
    for world in simulation.worlds:
        np.testing.assert_allclose(world.body_pose.numpy()[0, 2], expected_z, atol=3e-6)
        np.testing.assert_allclose(
            world.body_velocity.numpy()[0, 2], -9.81 * dt * frames, atol=5e-5
        )
        assert world.n == 0
    vertices = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]])
    surface = BodyModel(
        vertices,
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        1,
        np.eye(3),
        translation=[1, 0, 1],
    )
    for bodies in ([body, surface], [surface, body]):
        mixed = Model.mesh([], bodies=bodies)
        mixed.contact.self_contact = False
        sim = Simulation(mixed, cfg=SimulationCfg(dt=dt, sweeps=5))
        execution = sim.capture_run()
        execution.launch(frames)
        assert execution.result()["error"] == 0
        np.testing.assert_allclose(
            sim.worlds[0].body_pose.numpy()[:, 2], expected_z, atol=3e-6
        )
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        root = ET.parse("tests/robot/fixtures/arm.urdf").getroot()
        for link in root.findall("link"):
            for collision in link.findall("collision"):
                link.remove(collision)
        path = directory / "empty.urdf"
        path.write_text(ET.tostring(root, encoding="unicode"))
        robot = load_urdf(path, self_collision=False)
        assert len(robot.bodies) == 2 and all(len(b.points) == 0 for b in robot.bodies)
        model = robot.to_model()
        model.contact.rigid_dat = False
        model.save(directory / "model.npz")
        model = Model.load(directory / "model.npz")
        assert not model.contact.rigid_dat
        np.testing.assert_array_equal(model.data.excluded_body_pairs, [[0, 1]])
        simulation = Simulation(model, cfg=SimulationCfg(dt=dt, sweeps=20))
        run = simulation.capture_run()
        run.launch(frames)
        assert run.result()["error"] == 0
        world = simulation.worlds[0]
        assert world.header[Field.rigid_dat_disabled] == 1
        integers = world.integers.numpy()
        offset = integers[Field.body_collision_filter]
        np.testing.assert_array_equal(integers[offset : offset + 4], [0, 1, 1, 0])
        assert np.isfinite(world.body_pose.numpy()).all()
    print(
        "Empty-surface free fall, multiworld graph, URDF joints and option roundtrip passed"
    )


if __name__ == "__main__":
    main()
