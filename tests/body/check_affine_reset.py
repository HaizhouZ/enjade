"""Installer ownership, independent worlds, capture invalidation and reset."""

import sys

import numpy as np

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation

sys.path.insert(0, "tests/robot")
from check_joint_block_live import scene  # noqa: E402


def main():
    reference, _ = scene()
    model = reference.worlds[0].model
    sim = Simulation(
        [model.clone(), model.clone()],
        dt=1 / 120,
        sweeps=5,
        solver_options=SolverSettings(
            inner=10,
            joint_dat=True,
            linesearch=True,
            dat_max_passes=8,
            affine_bodies=True,
        ),
    )
    previous = None
    for repetition in range(2):
        assert all(batch.rigid_data.anchor.shape[-1] == 12 for batch in sim.runtime_batches)
        assert all(world.body_pose.shape[-1] == 12 for world in sim.worlds)
        run = sim.capture_run(record=120)
        run.launch(120)
        status = run.result()
        assert status["completed"] == 120 and status["error"] == 0, status
        current = [record.poses.numpy() for record in run.records]
        # Independent atomic contact publication can permute otherwise equal rows.
        np.testing.assert_allclose(current[0], current[1], atol=2e-6, rtol=0)
        if previous is not None:
            for a, b in zip(previous, current):
                np.testing.assert_allclose(a, b, atol=2e-6, rtol=0)
        previous = current
        if repetition == 0:
            sim.reset()
            try:
                run.launch(1)
            except RuntimeError as error:
                assert "invalidated" in str(error)
            else:
                raise AssertionError("Reset retained a stale graph")
    print(
        "Affine installer, 2 worlds x 120 frames, reset and stale graph rejection passed"
    )


if __name__ == "__main__":
    main()
