"""Attribute graph-node GPU durations to the NVTX range at node creation."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("database", type=Path)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--case", help="Filter a profile_bodies --matrix case")
    a = ap.parse_args()
    db = sqlite3.connect(a.database)
    strings = dict(db.execute("select id,value from StringIds"))
    correlations = None
    window = None
    if a.case:
        windows = [
            (start, end)
            for start, end, text, textid in db.execute(
                "select start,end,text,textId from NVTX_EVENTS where end is not null"
            )
            if (text or strings.get(textid, "")) == "measure/case-" + a.case
        ]
        if len(windows) != 1:
            raise ValueError(f"Expected one range for {a.case}, found {len(windows)}")
        start, end = windows[0]
        window = (start, end)
        correlations = {
            row[0]
            for row in db.execute(
                "select correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start>=? and end<=?",
                (start, end),
            )
        }
    ranges = defaultdict(list)
    for start, end, tid, text, textid in db.execute(
        "select start,end,globalTid,text,textId from NVTX_EVENTS where end is not null"
    ):
        if window is not None and not (window[0] <= start <= end <= window[1]):
            continue
        text = text or strings.get(textid, "")
        if text.startswith("stage/"):
            ranges[tid].append((start, end, text))
    nodes, origins = {}, {}
    for start, tid, node, original in db.execute(
        "select start,globalTid,graphNodeId,originalGraphNodeId from CUDA_GRAPH_NODE_EVENTS"
    ):
        if window is not None and not (window[0] <= start <= window[1]):
            continue
        covering = [
            (end - begin, text)
            for begin, end, text in ranges[tid]
            if begin <= start <= end
        ]
        if covering:
            nodes[node] = min(covering)[1]
        if original:
            origins[node] = original

    def label(node):
        visited = set()
        while node not in visited:
            if node in nodes:
                return nodes[node]
            visited.add(node)
            node = origins.get(node)
            if node is None:
                break
        return "unattributed"

    stages = defaultdict(lambda: [0, 0])
    launches = defaultdict(list)
    total = 0
    for start, end, node, correlation in db.execute(
        "select start,end,graphNodeId,correlationId from CUPTI_ACTIVITY_KIND_KERNEL where graphNodeId != 0"
    ):
        if correlations is not None and correlation not in correlations:
            continue
        stages[label(node)][0] += end - start
        stages[label(node)][1] += 1
        total += end - start
        launches[correlation].append((start, end))
    spans = [
        max(e for s, e in rows) - min(s for s, e in rows) for rows in launches.values()
    ]
    result = dict(
        source=str(a.database),
        frames=a.frames,
        kernel_sum_ms_per_frame=total / 1e6 / a.frames,
        graph_launches=len(launches),
        graph_kernel_span_ms_mean=sum(spans) / max(1, len(spans)) / 1e6,
        stages={
            k: dict(ms_per_frame=v[0] / 1e6 / a.frames, calls_per_frame=v[1] / a.frames)
            for k, v in sorted(stages.items())
        },
    )
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
