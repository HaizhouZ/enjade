"""Attribute eager GPU kernels to operation/stage NVTX launch ranges."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import sqlite3


def summarize(path):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    ranges = connection.execute(
        "select n.start,n.end,coalesce(n.text,s.value) name from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null order by n.start"
    ).fetchall()
    selected = {
        p: [r for r in ranges if r["name"] and r["name"].startswith(p + "/")]
        for p in ["measure", "stage", "operation"]
    }
    starts = {p: [r["start"] for r in rows] for p, rows in selected.items()}

    def enclosing(prefix, start, end):
        rows = selected[prefix]
        i = bisect_right(starts[prefix], start) - 1
        while i >= 0:
            row = rows[i]
            if row["start"] <= start and end <= row["end"]:
                return row["name"]
            if start - row["start"] > 10**9:
                break
            i -= 1
        return "unlabelled"

    result = {
        p: defaultdict(lambda: dict(calls=0, total_ms=0, registers=[], local_bytes=[]))
        for p in ["stage", "operation"]
    }
    kernels = connection.execute(
        "select k.*,r.start launch_start,r.end launch_end from CUPTI_ACTIVITY_KIND_KERNEL k join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId=r.correlationId order by k.start"
    ).fetchall()
    for row in kernels:
        if enclosing("measure", row["launch_start"], row["launch_end"]) == "unlabelled":
            continue
        for prefix in result:
            name = enclosing(prefix, row["launch_start"], row["launch_end"])
            item = result[prefix][name]
            item["calls"] += 1
            item["total_ms"] += (row["end"] - row["start"]) / 1e6
            item["registers"].append(row["registersPerThread"])
            item["local_bytes"].append(row["localMemoryPerThread"])
    repeats = len(selected["measure"])
    for groups in result.values():
        for item in groups.values():
            item["calls_per_step"] = item["calls"] / repeats
            item["ms_per_step"] = item["total_ms"] / repeats
            item["registers"] = sorted(set(item["registers"]))
            item["local_bytes"] = sorted(set(item["local_bytes"]))
    return dict(repeats=repeats, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("sqlite", type=Path)
    a = p.parse_args()
    result = summarize(a.sqlite)
    a.sqlite.with_suffix(".attribution.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for prefix in ["stage", "operation"]:
        print(prefix)
        for name, item in sorted(
            result[prefix].items(), key=lambda x: -x[1]["ms_per_step"]
        )[:12]:
            print(
                round(item["ms_per_step"], 4),
                item["calls_per_step"],
                name,
                "regs",
                item["registers"],
                "local",
                item["local_bytes"],
            )
