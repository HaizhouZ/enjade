# ruff: noqa: E402
"""Fixed-budget RF at an almost exactly solved rigid block must not amplify noise."""

import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import make_scene


def main():
    sim = make_scene(rf=True)
    batch = sim.runtime_batches[0]
    body = batch.rigid_bodies
    rf = batch.compact_local.pcg
    model = sim.worlds[0].model.bodies[0]
    diagonal = np.r_[np.full(3, model.mass), np.diag(model.inertia)] / sim.dt**2
    diagonal = diagonal.astype(np.float32)
    sim.step()
    a = rf.arrays
    a["coefficients"].zero_()
    a["inverse"].zero_()
    rp = a["rowptr"].numpy()
    cols = a["columns"].numpy()
    refs = a["refs"].numpy()
    lo = body.soft_n * 3
    a["inverse"][lo : lo + 6] = np.asarray(np.diag(1 / diagonal))
    for node in range(body.soft_n, body.soft_n + 2):
        begin, end = rp[4 * node : 4 * node + 2]
        at = begin + int(np.flatnonzero(cols[begin:end] == node)[0])
        assert not refs[at] & 3  # Rigid diagonal: full, untransposed 3x3.
        offset = refs[at] >> 2
        d = diagonal[(node - body.soft_n) * 3 : (node - body.soft_n + 1) * 3]
        a["coefficients"][offset : offset + 9] = np.asarray(np.diag(d).ravel())
    start = body.soft_n
    records = []
    for name in ("parallel", "independent", "zero_rhs"):
        rhs = np.array([0.3, -0.7, 0.2, 0.004, 0.009, -0.013], np.float32)
        expected = rhs / diagonal
        history = (
            expected * (1 + np.array([1, -1, 2, -2, 1, 0], np.float32) * 1e-7)
            if name == "parallel"
            else np.array([0.001, -0.002, 0.003, 0.01, -0.03, 0.02], np.float32)
        )
        if name == "zero_rhs":
            rhs[:] = 0
            expected[:] = 0
        for tensor in (
            rf.residual,
            rf.displacement,
            rf.history,
            rf.diagnostic,
            a["rhs"],
        ):
            tensor.zero_()
        a["rhs"][lo : lo + 6] = np.asarray(rhs)
        rf.history[start : start + 2, :, 0] = np.asarray(history.reshape(2, 3))
        rf.solve()
        actual = rf.displacement[start : start + 2, :, 0].numpy().ravel()
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-8)
        assert not bool(np.asarray(rf.diagnostic).any())
        assert np.count_nonzero(np.asarray(rf.history)) == 0
        records.append(
            dict(
                case=name,
                max_absolute_error=float(np.max(np.abs(actual - expected))),
                rhs_norm_threshold=float(np.dot(rhs, rhs / diagonal) * 2**-40),
                actions=5,
            )
        )
    output = Path("results/multi-rigid-body-design/rf-convergence.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2))
    print(records)


if __name__ == "__main__":
    main()
