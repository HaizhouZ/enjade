"""Empty mesh publication preserves reserved rows without reading their storage."""

# ruff: noqa: E402

import sys

sys.path[:0] = ["src", "tests/body"]

import numpy as np

from check_rigid import box
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def check():
    model = Model.mesh([], bodies=[box()], planes=[(0, 0, 1, 0)])
    sim = Simulation([model], dt=1 / 120, sweeps=3)
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    batch = sim.runtime_batches[0]
    pcg = batch.compact_local.pcg
    arrays = pcg.arrays
    starts = arrays["contact_offsets"].numpy()[:-1].copy()
    assert np.any(starts != 0)

    def empty():
        np.testing.assert_array_equal(arrays["contact_offsets"].numpy()[:-1], starts)
        np.testing.assert_array_equal(arrays["contact_ends"].numpy(), starts)
        assert arrays["contact_offsets"].numpy()[-1] == 0

    for captured in (False, True):
        sim.reset()
        # Unused response memory is deliberately invalid. Empty rows must never
        # consume it, regardless of their reserved addresses.
        arrays["contact_inputs"].fill_(float("nan"))
        if captured:
            run = sim.capture_run()
            run.launch(4)
            status = run.result()
            assert status["error"] == 0 and status["completed"] == 4, status
        else:
            for _ in range(4):
                sim.step()
                empty()
        empty()
        expected = 0.5 - 9.81 / 120**2 * 4 * 5 / 2
        pose = sim.worlds[0].body_pose.numpy()
        np.testing.assert_allclose(pose[0, 2], expected, atol=2e-6)
        assert np.isfinite(pose).all()
    print(
        "empty mesh: preserved reserved starts, zero active intervals, eager/graph/reset pass"
    )


if __name__ == "__main__":
    check()
