"""Map graph node kernels to captured owner calls; reject ambiguous attribution."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def summarize(path, calls_path):
    calls = json.loads(calls_path.read_text())
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "select k.graphNodeId, s.value name, min(k.start) first, count(*) calls, "
        "sum(k.end-k.start)/1e6 ms, max(k.registersPerThread) registers, "
        "max(k.staticSharedMemory+k.dynamicSharedMemory) shared_bytes, "
        "max(k.localMemoryPerThread) local_bytes "
        "from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id "
        "where k.graphNodeId is not null "
        "group by k.graphNodeId,s.value order by first"
    ).fetchall()
    symbols = {call.get("symbol", "main_kernel") for call in calls}
    generic = [row for row in rows if row["name"] in symbols]
    if len(generic) != len(calls):
        raise ValueError(f"Cannot attribute {len(generic)} nodes to {len(calls)} calls")
    if any(
        row["name"] != call.get("symbol", "main_kernel")
        for row, call in zip(generic, calls)
    ):
        raise ValueError("Captured call order does not match device kernel symbols")
    owners = {row["graphNodeId"]: call for row, call in zip(generic, calls)}
    groups = defaultdict(
        lambda: dict(
            calls=0, total_ms=0, registers=set(), shared_bytes=set(), local_bytes=set()
        )
    )
    for row in rows:
        owner = owners.get(row["graphNodeId"])
        if owner is None:
            name = row["name"].split("(")[0]
            if name == "pcg":
                stage = "stage/pcg/solve"
            elif name.startswith("contact_support") or name == "contact_retire":
                stage = "stage/contact_refresh/support"
            elif name.startswith(("live_", "material_")):
                stage = "stage/bsr/assembly"
            else:
                stage = "memory"
            owner = dict(stage=stage, operation=name)
        for key in ("stage", "operation"):
            group = groups[key + ":" + owner[key]]
            group["calls"] += row["calls"]
            group["total_ms"] += row["ms"]
            for resource in ("registers", "shared_bytes", "local_bytes"):
                group[resource].add(row[resource])
    for group in groups.values():
        for resource in ("registers", "shared_bytes", "local_bytes"):
            group[resource] = sorted(group[resource])
    return dict(instrumented=True, groups=dict(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("calls", type=Path)
    args = parser.parse_args()
    result = summarize(args.sqlite, args.calls)
    args.sqlite.with_suffix(".attribution.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for name, group in sorted(
        result["groups"].items(), key=lambda item: -item[1]["total_ms"]
    ):
        if name.startswith("stage:"):
            print(f"{group['total_ms']:.4f} ms {group['calls']:4d} calls {name}")
