"""Same-trial contact response change caused by archived ground DAT acceptance."""

import json
from pathlib import Path
import numpy as np

ROOT = Path("results/contact-persistence")


def response(d, p):
    ids, weights, data, state = [
        d[p + k].astype(int if k == "ids" else float)
        for k in ("ids", "weights", "data", "state")
    ]
    q = d[p + "trial"].astype(float)
    rel = (q[ids] * weights[..., None]).sum(1)
    n = data[:, 3:6]
    depth = data[:, 15] - (rel * n).sum(1)
    ln = (state[:, :3] * n).sum(1)
    fn = np.maximum(
        0, ln + state[:, 3] * np.where(depth < 0, depth, depth - data[:, 14])
    )
    slip = rel - data[:, :3]
    ns = (slip * n).sum(1)
    normal = fn[:, None] * n
    tangent = (
        state[:, :3] - ln[:, None] * n - state[:, 3, None] * (slip - ns[:, None] * n)
    )
    tangent *= np.minimum(
        1, data[:, 12] * fn / np.maximum(np.linalg.norm(tangent, axis=1), 1e-30)
    )[:, None]
    damping = -data[:, 13, None] * np.minimum(ns, 0)[:, None] * n * (fn > 0)[:, None]
    parts = dict(normal=normal, friction=tangent, damping=damping)
    actual = d[p + "response"][:, :3].astype(float)
    error = np.max(np.abs(sum(parts.values()) - actual)) / 100
    assert error < 1e-5, error
    cloth_weight = (weights * (d["group"][ids] == 0)).sum(1)
    return {k: v * cloth_weight[:, None] / 100 for k, v in parts.items()}, error


def main():
    old = np.load(ROOT / "closing-f6/closing-contact-rows.npz")
    new = np.load(ROOT / "closing-pre-fem-opt/closing-contact-rows.npz")
    p = "f43_o2_"
    np.testing.assert_array_equal(old[p + "trial"], new[p + "trial"])
    keys = [{tuple(k): i for i, k in enumerate(d[p + "keys"])} for d in (old, new)]
    common = sorted(keys[0].keys() & keys[1].keys())
    indexes = [[k[c] for c in common] for k in keys]
    parts = []
    errors = []
    for d in (old, new):
        r, e = response(d, p)
        parts.append(r)
        errors.append(e)
    angles = np.rad2deg(
        np.arccos(
            np.clip(
                (
                    old[p + "data"][indexes[0], 3:6] * new[p + "data"][indexes[1], 3:6]
                ).sum(1),
                -1,
                1,
            )
        )
    )
    result = dict(
        frame=43,
        outer=2,
        trial_bitwise_equal=True,
        common=len(common),
        added=len(keys[1].keys() - keys[0].keys()),
        oracle_max_errors_N=errors,
        normal_angle_degrees=dict(
            median=float(np.median(angles)), max=float(angles.max())
        ),
        common_net_force_N=[
            {k: v[idx].sum(0).tolist() for k, v in r.items()}
            for r, idx in zip(parts, indexes)
        ],
        added_net_force_N={
            k: v[[keys[1][c] for c in keys[1].keys() - keys[0].keys()]].sum(0).tolist()
            for k, v in parts[1].items()
        },
    )
    result["common_force_delta_N"] = {
        k: (parts[1][k][indexes[1]].sum(0) - parts[0][k][indexes[0]].sum(0)).tolist()
        for k in parts[0]
    }
    (ROOT / "ground-contact-geometry.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
