"""Side-view diagnostics from raw 3D water samples. No surface reconstruction."""

import argparse
import json
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enjade.core.particle_diagnostics import components


class AnalysisStats(TypedDict, total=False):
    front_m_s: float
    wall_ms: float | None
    wall_peak_mm: float
    span_50ms_mm: float
    crest_mm: float
    crest_ms: float
    peak_single: int
    frames_with_fragments: int
    peak_fragment_samples: int
    link_ratio: float


def analyze(
    folder: Path, ratio: float = 1.65
) -> tuple[AnalysisStats, npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    m = json.loads((folder / "run.json").read_text())
    q = np.load(folder / "samples.npz")["q"]
    box = np.asarray(m["box"])
    case, dp, fps = m["case"], m["dp"], m["fps"]
    t = np.arange(len(q)) / fps
    stats = json.loads((folder / "report.json").read_text())
    if case == "dam":
        front = q[:, :, 0].max(axis=1)
        at_wall = np.flatnonzero(front >= box[0] - dp)
        arrival = int(at_wall[0]) if len(at_wall) else len(t)
        use = (t * np.sqrt(9.81 / m["level"]) > 1) & (np.arange(len(t)) < arrival)
        speed = np.polyfit(t[use], front[use], 1)[0]
        trace = np.where(q[:, :, 0] > box[0] - 0.05, q[:, :, 2], 0).max(axis=1)
        stats.update(
            front_m_s=float(speed),
            wall_ms=1000 * t[arrival] if arrival < len(t) else None,
            wall_peak_mm=1000 * float(trace.max()),
        )
        # Detect fragments at the advancing tip and above the run-up.
        active = t > 0
    elif case == "twin":
        trace = np.ptp(q[:, :, 1], axis=1)
        # Two incoming columns, followed by sheet formation, then bed impact.
        active = (t >= 0.025) & (np.min(q[:, :, 2], axis=1) > dp)
        stats.update(span_50ms_mm=1000 * float(trace[round(0.05 * fps)]))
    else:
        radius = np.linalg.norm(q[:, :, :2] - 0.108, axis=2)
        trace = np.where(
            (radius > 0.018) & (radius < 0.095), q[:, :, 2] - m["level"], 0
        ).max(axis=1)
        active = t <= 0.24
        stats.update(
            crest_mm=1000 * float(trace[active].max()),
            crest_ms=t[active][trace[active].argmax()] * 1000,
        )
    # Require at least three identical sample IDs airborne together for
    # three consecutive frames. Keep single samples separate in the report.
    groups = []
    isolated = []
    for f, x in enumerate(q):
        selected = []
        single = 0
        if active[f]:
            label, count = components(x, ratio * dp)
            height = (0 if case in ("dam", "twin") else m["level"]) + 2 * dp
            low = np.full(len(count), np.inf)
            # Reject wall run-up and samples sliding along a wall. A hole
            # in a sparse sheet can still create a false positive.
            lateral = np.minimum(x[:, :2], box[:2] - x[:, :2]).min(axis=1)
            np.minimum.at(low, label, np.minimum(x[:, 2] - height, lateral - 2 * dp))
            keep = (low > 0) & (count <= max(3, len(x) * 0.01))
            if case in ("slow", "fast", "dry"):
                # Reject still falling nozzle material and the incoming core.
                off_axis = np.bincount(label, weights=radius[f]) / count
                keep &= off_axis > 0.018
            single = int(np.sum(keep & (count == 1)))
            for k in np.flatnonzero(keep & (count >= 3)):
                selected.append(np.flatnonzero(label == k))
        groups.append(selected)
        isolated.append(single)
    marked = np.zeros(q.shape[:2], bool)
    for f in range(1, len(q) - 1):
        for current in groups[f]:
            for prev in groups[f - 1]:
                pair = np.intersect1d(prev, current)
                if len(pair) < 3:
                    continue
                for after in groups[f + 1]:
                    same = np.intersect1d(pair, after)
                    if len(same) >= 3:
                        marked[f - 1 : f + 2, same] = True
    stats.update(
        peak_single=max(isolated),
        frames_with_fragments=int(marked.any(1).sum()),
        peak_fragment_samples=int(marked.sum(1).max()),
        link_ratio=ratio,
    )
    return stats, trace, marked


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directories", type=Path, nargs="+")
    ap.add_argument("--link", type=float, default=1.65)
    args = ap.parse_args()
    for folder in args.directories:
        stats, trace, marked = analyze(folder, args.link)
        (folder / f"metrics-{args.link}.json").write_text(json.dumps(stats, indent=2))
        np.savez_compressed(
            folder / f"trace-{args.link}.npz", trace=trace, marked=marked
        )
        print(
            folder.name,
            {k: round(v, 5) if isinstance(v, float) else v for k, v in stats.items()},
            flush=True,
        )
