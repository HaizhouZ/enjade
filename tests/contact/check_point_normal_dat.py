"""Check the common DAT nullspace, signed normal motion and the scalar plane cap."""
import numpy as np

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


def project(trial, pairs, normals, planes, factors, caps):
    n = len(trial)
    header_size = 1 + max(v for v in vars(Field).values() if isinstance(v, int))
    header = np.zeros((1, header_size + pairs.size), np.int32)
    header[0, Field.candidate_count] = len(pairs)
    header[0, Field.dat_candidates] = header_size
    header[0, header_size:] = pairs.ravel()
    delta = gpu.tensor(np.asarray(trial, np.float32)[None])
    alpha = gpu.tensor(np.asarray(factors, np.float32)[None])
    table = np.zeros((1, len(planes), 22), np.float32)
    table[0, :, :3] = np.asarray(planes).reshape(-1, 3)
    status = gpu.zeros((1, 3), dtype="int32")
    arrays = (gpu.tensor(header), gpu.tensor(np.asarray(normals, np.float32)[None]), gpu.tensor(table),
              gpu.empty((1, n), dtype="int32"), gpu.empty((1, len(pairs), 4), dtype="int32"),
              delta, alpha, gpu.tensor(np.asarray(caps, np.float32)[None]), status)
    call = gpu.BoundLaunch(programs().contact.point_dat.project,
                           *[t.as_cute(t.ndim - 1) for t in arrays], 8e-7)
    call()
    np.testing.assert_array_equal(status.numpy(), 0)
    return delta.numpy()[0] * alpha.numpy()[0, :, None]


def check_common_tangent():
    # 0 has no constraints, 1 has opposite normals, 2 has two independent
    # normals, 3 has three. Points 1 and 2 share a mesh contact.
    normals = np.array([[1, 1, 0], [-1, -1, 0], [0, 1, 1], [0, 0, 2]], np.float32)
    pairs = np.array([[0, 1, 2, 3, 4], [0, 1, 4, 5, 6],
                      [0, 2, 3, 4, 5], [0, 3, 4, 5, 6]], np.int32)
    trial = np.tile([2., 3., -4.], (4, 1)).astype(np.float32)
    alpha = np.array([.1, .2, .3, .4], np.float32)
    n = normals[0].astype(float)
    t = np.cross(n, normals[2])
    expected = trial.copy()
    expected[1] -= (1-alpha[1]) * (n @ trial[1]) * n / (n @ n)
    expected[2] = alpha[2]*trial[2] + (1-alpha[2]) * (t @ trial[2]) * t / (t @ t)
    expected[3] *= alpha[3]
    for order in ([0, 1, 2, 3], [3, 1, 0, 2]):
        result = project(trial, pairs[order], normals[order], [], alpha, np.ones(4))
        np.testing.assert_allclose(result, expected, atol=5e-7)
        np.testing.assert_allclose(t @ result[2], t @ trial[2], atol=5e-7)
        np.testing.assert_allclose(n @ (result[1]-result[2]),
                                   n @ (alpha[1]*trial[1]-alpha[2]*trial[2]), atol=5e-7)
    result = project(trial, pairs, normals, [[0, 0, 1]], np.ones(4), np.full(4, .25))
    np.testing.assert_allclose(result[0], [2, 3, -1], atol=1e-7)
    np.testing.assert_array_equal(result[3], .25 * trial[3])


def check_sandwich(out):
    import json
    import sys
    from pathlib import Path
    from evidence import ROOT, digest
    from controlled_clamp import run

    sys.path.insert(0, str(ROOT / "tests/motosim"))
    out.mkdir(parents=True, exist_ok=False)
    jobs = [f"{mode}-load{load}" for mode in ("disabled", "fb") for load in (25, 80)]
    watched = [Path(__file__).resolve(), ROOT / "tests/contact/controlled_clamp.py",
               ROOT / "src/vertex_lab/contact/point_dat.py", ROOT / "build/native/artifacts/manifest.json"]
    plan = dict(jobs=jobs, source_hashes={str(p.relative_to(ROOT)): digest(p) for p in watched})
    (out / "batch.json").write_text(json.dumps(plan, indent=2))
    results = {}
    for name in jobs:
        run(out, name, point_dat=name.startswith("fb"))
        with np.load(out / name / "trajectory.npz") as data:
            ids = data["specimen_ids"]
            q, poses = data["q"][:, ids], data["poses"]
            for body in (0, 1):
                pose = poses[:, body]
                axes = pose[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
                local = np.linalg.solve(axes, (q - pose[:, None, :3]).transpose(0, 2, 1))
                assert np.isfinite(local).all() and abs(local[120:, :2]).max() <= .025
            drift = np.linalg.norm(q[120:] - q[120], axis=-1)
            results[name] = dict(frames=len(q)-1, max_point_drift_mm=float(drift.max()*1000))
            (out / "sandwich.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    check_common_tangent()
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--sandwich-output", type=Path)
    output = parser.parse_args().sandwich_output
    if output:
        check_sandwich(output)
