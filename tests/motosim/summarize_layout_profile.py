"""Summarize Nsight step ranges and graph execution by launch correlation."""

import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np

p = argparse.ArgumentParser(__doc__)
p.add_argument("profiles", type=Path, nargs="+")
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
result = []
for root in a.profiles:
    c = sqlite3.connect(root / "profile.sqlite")
    ranges = c.execute(
        "select text,start,end from NVTX_EVENTS where text like 'frame/%' order by start"
    ).fetchall()
    elapsed = np.array([(hi - lo) / 1e6 for _, lo, hi in ranges])
    gpu = c.execute(
        "select (g.end-g.start)/1e6 from CUPTI_ACTIVITY_KIND_GRAPH_TRACE g "
        "join CUPTI_ACTIVITY_KIND_RUNTIME r using(correlationId) "
        "where exists (select 1 from NVTX_EVENTS n where n.text like 'frame/%' "
        "and n.start<=r.start and r.end<=n.end)"
    ).fetchall()
    row = json.loads((root / "run.json").read_text())
    assert row.get("error") is None and row["accepted_frames"] == row["frames"], (
        f"Incomplete trajectory: {root}"
    )
    row.update(
        root=str(root),
        measured_frames=len(ranges),
        step_mean_ms=float(elapsed.mean()),
        step_median_ms=float(np.median(elapsed)),
        step_p95_ms=float(np.percentile(elapsed, 95)),
        graph_mean_ms=float(np.mean(gpu)),
        graph_count=len(gpu),
    )
    assert len(ranges) == len(gpu) == row["frames"]
    result.append(row)
a.output.write_text(json.dumps(result, indent=2) + "\n")
for r in result:
    print(r["root"], r["step_mean_ms"], r["graph_mean_ms"])
