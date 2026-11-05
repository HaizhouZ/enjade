"""Affine native sphere/capsule ground contact, without rigid pose proxies."""

import json
import sys
from pathlib import Path

import numpy as np

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation

sys.path.insert(0, "tests/body")
from check_rigid import box  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from vertex_lab.model.joints import JointModel  # noqa: E402
from vertex_lab.model.scene import Model  # noqa: E402
from vertex_lab.model.primitive import Primitive  # noqa: E402


def scene_model():
    bodies = [box(center=(0.2 * i, 0, 0.3)) for i in range(3)]
    for i, body in enumerate(bodies):
        body.collision_faces = np.empty(0, np.int32)
        shape = (
            Primitive.sphere(0.03)
            if i == 0
            else Primitive.capsule(
                0.025,
                0.06,
                translation=[0.01, 0.02, -0.01],
                rotation=Rotation.from_rotvec([0.4, 0.8, -0.2]).as_matrix(),
            )
        )
        body.primitives = (shape,)
    joints = [
        JointModel(
            i,
            i + 1,
            "revolute",
            parent_position=[0.1, 0, 0],
            child_position=[-0.1, 0, 0],
        )
        for i in range(2)
    ]
    model = Model.mesh([], bodies=bodies).with_joints(joints)
    model.planes = np.array([[0, 0, 1, 0], [0, 1, 0, -0.2]], np.float32)
    model.contact.self_contact = False
    model.contact.capacity = 256
    return model


def main():
    model = scene_model()
    sim = Simulation(
        [model],
        sweeps=5,
        solver_options=SolverSettings(
            affine_bodies=True,
            inner=10,
            residual_forwarding=True,
            joint_dat=True,
            linesearch=True,
            dat_max_passes=8,
        ),
    )
    run = sim.capture_run(record=120)
    run.launch(120)
    status = run.result()
    assert status["completed"] == 120 and status["error"] == 0, status
    poses = run.records[0].poses.numpy()
    minimum = float("inf")
    for frame in poses:
        for body, q in zip(model.bodies, frame):
            A = q[3:].astype(float).reshape(3, 3).T
            for shape in body.primitives:
                for plane in model.planes:
                    normal = plane[:3].astype(float)
                    # Independent exact affine support; no quaternion conversion.
                    point = q[:3] + A @ shape.support(-A.T @ normal)
                    minimum = min(minimum, float(normal @ point - plane[3]))
    assert minimum >= -8e-7, minimum
    report = status | dict(
        frames=120,
        minimum_affine_primitive_plane_gap_m=minimum,
        actual_12d_state=True,
    )
    out = Path("build/abd-complete/primitive-simple-lp")
    out.mkdir(exist_ok=True)
    np.save(out / "poses.npy", poses)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
