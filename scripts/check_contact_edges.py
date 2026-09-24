# ruff: noqa: E402
"""DAT degeneracy/closest-region probes against the retained CUDA oracle."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from throughput import Work, compile_set, CONFIGS
from vertex_lab.tile_contact_stages import make_contact_stage


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    cases = []
    triangle = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    for p in (
        [0.2, 0.2, 0.1],
        [-0.1, -0.1, 0.1],
        [1.2, -0.1, 0.1],
        [-0.1, 1.2, 0.1],
        [0.5, -0.1, 0.1],
        [-0.1, 0.5, 0.1],
        [0.6, 0.6, 0.1],
        [0.2, 0.2, 0],
    ):
        cases.append(("vt-region", 0, [p, *triangle]))
    for points in (
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0.5, 0.1, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]],
    ):
        cases.append(("vt-degenerate", 0, points))
    for points in (
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [0.5, -1, 0], [0.5, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [0, 1e-7, 0], [1, 2e-7, 0]],
    ):
        cases.append(("ee-degenerate", 1, points))
    rng = np.random.default_rng(907)
    for i in range(200):
        cases.append(
            ("random", i % 2, rng.normal(size=(4, 3)) * 10.0 ** rng.uniform(-4, 0))
        )
    scene = dict(np.load(a.input))
    scene["dat_candidates"] = np.array(
        [[kind, *range(4 * i, 4 * i + 4)] for i, (_, kind, _) in enumerate(cases)],
        np.int32,
    )
    scene["reference"] = scene["reference"].copy()
    for i, (_, _, points) in enumerate(cases):
        scene["reference"][4 * i : 4 * i + 4] = np.array(points, np.float32)
    scene["trace_q"] = scene["trace_q"].copy()
    scene["trace_q"][0] = scene["reference"]
    np.savez(a.output / "cases.npz", **scene)
    w = Work(a.output / "cases.npz")
    old = compile_set(w.n, CONFIGS["striped320"], ["split"])[1]
    new = make_contact_stage(w.n, "dat")
    rows = []
    for j in range(4):
        delta = rng.normal(size=(w.n, 3)).astype(np.float32) * [0, 1e-7, 0.1, 2][j]
        w.args[3].copy_(torch.as_tensor(delta, device="cuda"))
        w.args[4].fill_(1)
        old(*w.args, 0)
        expected = w.args[4].cpu().numpy()
        w.args[4].fill_(1)
        new(*w.args, 0)
        actual = w.args[4].cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=0)
        np.testing.assert_array_equal(actual < 1, expected < 1)
        rows.append(
            dict(
                displacement_case=j,
                max_factor_error=float(abs(actual - expected).max()),
                truncated=int((actual < 1).sum()),
            )
        )
    (a.output / "checks.json").write_text(
        json.dumps(dict(candidate_cases=len(cases), rows=rows), indent=2)
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
