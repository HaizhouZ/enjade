"""World-parent DAT path and a live URDF with actual plane contact."""
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import cuda.bindings.driver as cuda

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.model.robot import load_urdf
from vertex_lab.solver.runtime import Simulation, SolverSettings


def check_frozen_paths():
    rng = np.random.default_rng(123)
    for columns in ([-1, 0, 1], [0, 1, 2]):
        nq = max(columns) + 1
        anchor = gpu.tensor(rng.normal(size=(2, 3, 12)).astype("f"))
        trial = gpu.tensor(rng.normal(size=(2, 3, 12)).astype("f"))
        ids = gpu.tensor(np.array(columns, np.int32))
        rows = gpu.zeros((2,), dtype="int32")
        path = gpu.zeros((2, 3, nq, 12))
        programs().model.joint_block.maximal_path(
            path.as_cute(3), rows.as_cute(0), ids.as_cute(0),
            anchor.as_cute(2), trial.as_cute(2), cuda.CUstream(gpu.current_stream().cuda_stream))
        mask = np.array(columns)[:, None] == np.arange(nq)
        np.testing.assert_array_equal(path.numpy(), mask[None, :, :, None] *
                                      (trial.numpy() - anchor.numpy())[:, :, None, :])


def check_urdf_contact():
    source = Path('tests/robot/fixtures/arm.urdf')
    with tempfile.TemporaryDirectory() as directory:
        root = ET.parse(source).getroot()
        link = root.find('link')
        assert link is not None
        collision = ET.SubElement(link, 'collision')
        ET.SubElement(collision, 'origin', xyz='0 0 1.5')
        ET.SubElement(ET.SubElement(collision, 'geometry'), 'box', size='.01 .01 .01')
        explicit = Path(directory) / 'explicit.urdf'
        explicit.write_text(ET.tostring(root, encoding='unicode'))
        robots = [load_urdf(path) for path in (source, explicit)]
        for actual, reference in zip(robots[0].bodies, robots[1].bodies[1:]):
            assert actual.mass == reference.mass
            np.testing.assert_array_equal(actual.inertia, reference.inertia)
        assert [(j.parent, j.child) for j in robots[0].joints] == [(-1, 0), (0, 1)]
        assert [(j.parent, j.child) for j in robots[1].joints] == [(0, 1), (1, 2)]
        simulations = []
        for robot in robots:
            model = robot.to_model()
            model.contact.self_contact = False
            model.planes = np.array([[0, 0, 1, .76]], np.float32)
            for body in model.bodies:
                if body.mode == 'dynamic':
                    body.angular_velocity = np.array([0, 2, 0], np.float32)
            simulations.append(Simulation(
                [model], dt=1/120, sweeps=2,
                solver_options=SolverSettings(affine_bodies=True, joint_dat=True, inner=5),
            ))
        maximum, max_rows = 0., 0
        max_joint_error, min_gap = 0., float("inf")
        for _ in range(10):
            for simulation in simulations:
                simulation.step()
                assert simulation.solvers[0].integration.status.numpy()[0, 2] == 0
                max_rows = max(max_rows, int(simulation.solvers[0].joint_acceptance.Rows.numpy()[0]))
            actual = simulations[0].worlds[0].body_pose.numpy()
            reference = simulations[1].worlds[0].body_pose.numpy()[1:]
            assert np.isfinite(actual).all() and np.isfinite(reference).all()
            for robot, simulation in zip(robots, simulations):
                pose = simulation.worlds[0].body_pose.numpy()
                matrices = pose[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
                for body, x, A in zip(robot.bodies, pose[:, :3], matrices):
                    if body.mode == 'dynamic' and len(body.points):
                        min_gap = min(min_gap, float(np.min((body.points @ A.T + x)[:, 2] - .76)))
                for joint in robot.joints:
                    parent = (joint.parent_position if joint.parent < 0 else
                              pose[joint.parent, :3] + matrices[joint.parent] @ joint.parent_position)
                    child = pose[joint.child, :3] + matrices[joint.child] @ joint.child_position
                    assert np.max(abs(parent-child)) <= 1e-4 / np.sqrt(3) + 8e-7
                    max_joint_error = max(max_joint_error, float(np.linalg.norm(parent-child)))
            maximum = max(maximum, float(np.max(np.abs(actual-reference))))
        assert max_rows > 0, 'No DAT contact row was observed'
        assert maximum < 1e-5, maximum
        assert min_gap >= 0, min_gap
        print(f'10 frames, max contact rows {max_rows}, max affine component difference {maximum:g}, max joint position error {max_joint_error:g} m, min plane gap {min_gap:g} m')


if __name__ == '__main__':
    check_frozen_paths()
    check_urdf_contact()
    print('World-parent revolute/prismatic paths and live contact passed')
