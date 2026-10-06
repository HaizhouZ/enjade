"""Consistent geometric summaries of saved attribution trajectories."""

import argparse
import json
from pathlib import Path
import numpy as np


def summarize(path):
    m = np.load(path / "model.npz")
    q = np.load(path / "trajectory.npz")["q"]
    tri = m["tri_indices"]
    p = m["tri_poses"]
    # Unit cancels only if both q and rest_inverse use the saved model units.
    maximum = []
    p99 = []
    area10 = []
    area25 = []
    for x in q:
        f = np.stack((x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), -1) @ p
        s = np.linalg.svd(f, compute_uv=False)[:, 0]
        maximum.append(float(s.max()))
        p99.append(float(np.quantile(s, 0.99)))
        area10.append(float(np.sum(m["tri_areas"][s > 1.1]) / m["tri_areas"].sum()))
        area25.append(float(np.sum(m["tri_areas"][s > 1.25]) / m["tri_areas"].sum()))
    report = json.loads((path / "report.json").read_text())
    result = dict(
        path=str(path),
        frames=len(q) - 1,
        peak_stretch=max(maximum),
        peak_frame=int(np.argmax(maximum)),
        max_p99=max(p99),
        final_stretch=maximum[-1],
        max_area_above10pct=max(area10),
        max_area_above25pct=max(area25),
        checks=report.get("checks"),
        error=report.get("error"),
        maximum=maximum,
        p99=p99,
    )
    (path / "strain-summary.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k not in ("maximum", "p99", "checks")})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    a = p.parse_args()
    for path in a.paths:
        summarize(path)
