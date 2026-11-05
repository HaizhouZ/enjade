"""Production DAT switches retain 6D/ABD dynamics without a legacy acceptor."""

import json
from pathlib import Path

import numpy as np

from tests.robot.check_joint_block_live import scene
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def main():
    reference, _ = scene()
    model = reference.worlds[0].model
    results = []
    for affine, joint, rigid, passes in (
        (False, False, True, 1),
        (False, False, True, 2),
        (False, False, True, 8),
        (True, False, True, 2),
        (True, False, True, 8),
        (True, True, True, 8),
        (True, False, False, 8),
    ):
        current = model.clone()
        current.contact.rigid_dat = rigid
        simulation = Simulation(
            [current],
            dt=1 / 120,
            sweeps=5,
            cache_capacity=8192,
            solver_options=SolverSettings(
                inner=5,
                affine_bodies=affine,
                joint_dat=joint,
                dat_max_passes=passes,
            ),
        )
        owner = simulation.solvers[0]
        assert (owner.joint_acceptance is not None) == joint
        assert owner.body_transition.body_dofs == (12 if affine else 6)
        # The switch selects the DAT block, not the dynamics' joint constraints.
        assert owner.joint is not None
        acceptance = owner.dat
        if not joint:
            assert ("Owners" in vars(acceptance)) == (passes > 1)
        run = simulation.capture_run(record=40)
        run.launch(40)
        status = run.result()
        assert status["completed"] == 40 and status["error"] == 0, status
        assert np.isfinite(run.records[0].positions.numpy()).all()
        results.append(
            dict(
                affine=affine,
                joint_dat=joint,
                rigid_dat=rigid,
                passes=passes,
                status=status,
            )
        )
    Path("build/production-cleanup/dat-modes.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
