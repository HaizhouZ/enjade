"""Fast rotation near a plane: certify the whole shape after each accepted frame."""

# ruff: noqa: E402
import json
from pathlib import Path
import sys

sys.path.insert(0, "src")
import numpy as np
from vertex_lab.model.body_model import BodyModel, rotation
from vertex_lab.model.primitive import Primitive
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    # Exact axis permutation avoids introducing an artificial tilt in the fixture.
    r = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    shapes = [
        Primitive.sphere(0.01).transformed(np.eye(3), [0.06, 0, 0]),
        Primitive.box([0.06, 0.01, 0.01]),
        Primitive.capsule(0.01, 0.06).transformed(r, [0, 0, 0]),
        Primitive.cylinder(0.01, 0.06).transformed(r, [0, 0, 0]),
    ]
    bodies = [
        BodyModel(
            [],
            [],
            0.1,
            np.eye(3) * 0.001,
            translation=[0.4 * b, 0, 0.012],
            angular_velocity=[0, 40, 0],
            primitives=[s],
        )
        for b, s in enumerate(shapes)
    ]
    m = Model.mesh([], bodies=bodies, planes=[[0, 0, 1, 0]])
    m.contact.capacity = 256
    sim = Simulation([m], dt=1 / 120, sweeps=10, gravity=(0, 0, 0), cache_capacity=4096)
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    gaps = []
    for _ in range(10):
        sim.step()
        pose = sim.worlds[0].body_pose.cpu().numpy()
        step = []
        for b, s in enumerate(shapes):
            R = rotation(pose[b, 3:])
            point = pose[b, :3] + R @ s.support(R.T @ np.array([0, 0, -1]))
            step.append(float(point[2]))
            assert point[2] >= -2e-6, (b, point, pose[b])
        gaps.append(step)
    result = dict(
        status="pass",
        angular_velocity_rad_s=40,
        frames=10,
        minimum_gap_m=float(np.min(gaps)),
        no_render_geometry=True,
        gaps=gaps,
    )
    p = Path("results/primitive-geometry-attempt/rotation.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
