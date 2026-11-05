"""Summarize measured CUDA graphs by the enclosing NVTX launch range."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(path):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    ranges = connection.execute(
        "select n.start,n.end,coalesce(n.text,s.value) name from NVTX_EVENTS n "
        "left join StringIds s on n.textId=s.id where n.end is not null"
    ).fetchall()
    ranges = [
        r
        for r in ranges
        if r["name"] and r["name"].startswith(("frame/", "compare/", "measure/"))
    ]
    runtime = {
        r["correlationId"]: r
        for r in connection.execute(
            "select correlationId,start,end from CUPTI_ACTIVITY_KIND_RUNTIME"
        )
    }
    samples = defaultdict(list)
    for graph in connection.execute("select * from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
        launch = runtime[graph["correlationId"]]
        matches = [
            r
            for r in ranges
            if r["start"] <= launch["start"] and launch["end"] <= r["end"]
        ]
        if not matches:
            continue
        name = min(matches, key=lambda r: r["end"] - r["start"])["name"]
        name = "frames" if name.startswith("frame/") else name.rsplit("/", 1)[0]
        samples[name].append((graph["end"] - graph["start"]) / 1e6)
    connection.close()
    if not samples:
        raise ValueError(
            "No measured graphs found; use Nsight --cuda-graph-trace=graph"
        )
    return {
        name: dict(
            n=len(values),
            mean_ms=float(np.mean(values)),
            median_ms=float(np.median(values)),
            p95_ms=float(np.quantile(values, 0.95)),
            max_ms=max(values),
        )
        for name, values in samples.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    result = summarize(args.sqlite)
    args.sqlite.with_suffix(".timing.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
