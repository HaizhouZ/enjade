"""Check solver state is retained between physical substeps in an output frame."""
import sys
import types

import numpy as np

sys.path[:0] = ["src", "tests/robot", "tests/body"]
from check_joint_block_live import scene
from vertex_lab.solver.runtime import Simulation, SolverSettings


def check(affine):
    fixture, _ = scene()
    model = fixture.worlds[0].model.clone()
    sim = Simulation(
        [model], dt=1 / 600, substeps=5, sweeps=1, cache_capacity=8192,
        solver_options=SolverSettings(inner=5, affine_bodies=affine, joint_dat=affine),
    )
    sim.step()
    owner = sim.solvers[0]
    before = {}
    comparisons = []
    prepare, finish = owner.prepare_outer, owner.finish_outer

    def snapshot():
        return (
            owner.integration.trial.numpy()[:, :model.soft_vertex_count].copy(),
            owner.body_transition.data.trial.numpy().copy(),
            owner.pcg.history.numpy().copy(),
            owner.joint.data.multiplier.numpy().copy(),
        )

    def check_prepare(self, first):
        if before:
            assert first == 0
            for actual, expected in zip(snapshot(), before['state'], strict=True):
                np.testing.assert_array_equal(actual, expected)
            comparisons.append(1)
        prepare(first)

    def record_finish(self):
        finish()
        before['state'] = snapshot()

    owner.prepare_outer = types.MethodType(check_prepare, owner)
    owner.finish_outer = types.MethodType(record_finish, owner)
    sim.step()
    assert len(comparisons) == 4
    assert np.any(before['state'][2]) and np.any(before['state'][3])
    print(f'PASS {"ABD" if affine else "6D"} substep trial, PCG and joint state retained')


if __name__ == '__main__':
    check(False)
    check(True)
