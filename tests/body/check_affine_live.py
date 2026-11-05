"""Full dual trial/anchor runtime with affine joint DAT and a contacting cloth."""

import json
import sys
from pathlib import Path

import numpy as np

from vertex_lab.common import runtime as gpu
from vertex_lab.solver.runtime import SolverSettings

sys.path[:0] = ["tests/robot", "tests/body"]
from check_joint_block_live import scene  # noqa: E402


def main():
    sim, joint = scene()
    sim.install_pcg(SolverSettings(inner=10, affine_bodies=True, joint_dat=True, linesearch=True, dat_max_passes=8))
    batch = sim.runtime_batches[0]
    owner = sim.solvers[0]
    bodies = owner.rigid_data
    # The ordinary batch health/contact lifecycle is part of this captured graph.
    graph = gpu.Graph()
    with graph.capture():
        owner.advance(5)
    maximum_joint, maximum_strain, maximum_rows = 0.0, 0.0, 0
    maximum_contact_force = 0.0
    trajectory = []
    for frame in range(120):
        graph.replay()
        status = batch.integration.status.numpy()
        assert status[0, 2] == 0, (
            frame,
            status,
            owner.joint_acceptance.Work.numpy(),
        )
        q = bodies.committed.numpy()[0]
        A = q[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
        endpoints = q[:, :3] + np.einsum(
            "bij,bj->bi", A, [joint.parent_position, joint.child_position]
        )
        error = np.linalg.norm(endpoints[0] - endpoints[1])
        strain = np.linalg.norm(A.transpose(0, 2, 1) @ A - np.eye(3), axis=(1, 2))
        maximum_joint = max(maximum_joint, float(error))
        maximum_strain = max(maximum_strain, float(max(strain)))
        maximum_rows = max(maximum_rows, int(owner.joint_acceptance.Rows.numpy()[0]))
        maximum_contact_force = max(
            maximum_contact_force,
            float(np.max(np.linalg.norm(bodies.partial.numpy()[0, :, :12], axis=1))),
        )
        assert error < 5e-6, (frame, error)
        assert np.all(np.linalg.det(A) > 0), (frame, A)
        assert np.isfinite(owner.integration.anchor.numpy()).all()
        trajectory.append(q)
        if frame % 20 == 0:
            print(frame, maximum_rows, maximum_joint, maximum_strain, flush=True)
    assert maximum_contact_force > 0, "The dynamics must exercise contact forces"
    report = dict(
        frames=120,
        outer=5,
        pcg=10,
        dat_passes=8,
        full_dual_runtime=True,
        graph_replay=True,
        maximum_joint_error_m=maximum_joint,
        maximum_strain=maximum_strain,
        maximum_rows_at_frame_end=maximum_rows,
        maximum_contact_force=maximum_contact_force,
        controller_integrated=False,
    )
    output = Path("build/abd-complete/live")
    output.mkdir(exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(output / "trajectory.npy", trajectory)
    print(report)


if __name__ == "__main__":
    main()
