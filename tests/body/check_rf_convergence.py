# ruff: noqa: E402
"""Fixed-budget RF at an almost exactly solved rigid block must not amplify noise."""

import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
import torch
from check_rigid import make_scene


def main():
    sim = make_scene(rf=True)
    batch = sim.runtime_batches[0]
    body = batch.rigid_bodies
    rf = batch.compact_local.pcg
    model = sim.worlds[0].model.bodies[0]
    diagonal = np.r_[np.full(3, model.mass), np.diag(model.inertia)] / sim.dt**2
    diagonal = diagonal.astype(np.float32)
    body.inverse.zero_()
    body.inverse[0, :, :, 0] = torch.from_numpy(np.diag(1 / diagonal)).cuda()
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
            rf.direction,
            rf.displacement,
            rf.history,
            rf.image,
            rf.parts,
            rf.seed_parts,
            rf.diagnostic,
        ):
            tensor.zero_()
        rf.residual[start : start + 2, :, 0] = torch.from_numpy(
            rhs.reshape(2, 3)
        ).cuda()
        rf.history[start : start + 2, :, 0] = torch.from_numpy(
            history.reshape(2, 3)
        ).cuda()
        rf.direction.copy_(rf.history)
        rf.base.recycled_action()
        rf.reduce("seed")
        rf.vectors["seed_update"](*rf.rf_args, 0)
        rf.reduce("seed_update")
        rf.vectors["project"](*rf.rf_args, 0)
        for it in range(4):
            rf.matrix_action()
            rf.update(*rf.update_args, it % 2)
            rf.reduce("update", it % 2)
            rf.vectors["direction_finish" if it == 3 else "direction"](
                *rf.rf_args, it % 2
            )
        actual = rf.displacement[start : start + 2, :, 0].cpu().numpy().ravel()
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-8)
        assert not bool(rf.diagnostic.any())
        assert torch.count_nonzero(rf.history) == 0
        records.append(
            dict(
                case=name,
                max_absolute_error=float(np.max(np.abs(actual - expected))),
                rhs_norm_threshold=float(rf.rf_scalars[3, 0]),
                actions=5,
            )
        )
    Path("results/multi-rigid-body-design/rf-convergence.json").write_text(
        json.dumps(records, indent=2)
    )
    print(records)


if __name__ == "__main__":
    main()
