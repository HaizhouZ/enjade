"""Attribute graph GPU timings using a signature-verified eager launch sequence."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("sqlite", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--range", default="measure/graph", dest="graph_range")
    args = ap.parse_args()
    conn = sqlite3.connect(args.sqlite)
    conn.row_factory = sqlite3.Row
    ranges = conn.execute(
        "select coalesce(n.text,s.value) name,n.start,n.end from NVTX_EVENTS n "
        "left join StringIds s on n.textId=s.id where n.end is not null"
    ).fetchall()

    def enclosing(label):
        return next(r for r in ranges if r["name"] == label)

    def kernels(label):
        r = enclosing(label)
        return conn.execute(
            "select * from CUPTI_ACTIVITY_KIND_KERNEL "
            "where start>=? and end<=? order by start",
            (r["start"], r["end"]),
        ).fetchall()

    eager, graph = kernels("measure/eager"), kernels(args.graph_range)
    signature = (
        "demangledName",
        "registersPerThread",
        "gridX",
        "gridY",
        "gridZ",
        "blockX",
        "blockY",
        "blockZ",
        "staticSharedMemory",
        "dynamicSharedMemory",
        "localMemoryPerThread",
    )
    assert len(eager) == len(graph)
    assert all(b["start"] >= a["end"] for a, b in zip(eager, eager[1:]))
    assert len({k["streamId"] for k in graph}) == 1
    assert all(all(a[f] == b[f] for f in signature) for a, b in zip(eager, graph))
    runtimes = {
        r["correlationId"]: r
        for r in conn.execute(
            "select correlationId,start,end from CUPTI_ACTIVITY_KIND_RUNTIME"
        )
    }
    parent = enclosing("measure/eager")
    child = [
        r for r in ranges if parent["start"] <= r["start"] and r["end"] <= parent["end"]
    ]
    names = dict(conn.execute("select id,value from StringIds"))
    grouped = defaultdict(lambda: dict(calls=0, gpu_ms=0.0))
    totals = defaultdict(float)
    for a, b in zip(eager, graph):
        launch = runtimes[a["correlationId"]]
        matches = [
            r
            for r in child
            if r["start"] <= launch["start"] and launch["end"] <= r["end"]
        ]
        stage = min(matches, key=lambda r: r["end"] - r["start"])["name"]
        name = names[a["demangledName"]]
        elapsed = (b["end"] - b["start"]) / 1e6
        row = grouped[(stage, name, a["gridX"], a["blockX"], a["registersPerThread"])]
        row["calls"] += 1
        row["gpu_ms"] += elapsed
        if stage == "stage/local_pcg/body_action":
            group = "body_action"
        elif stage.startswith("stage/local_pcg/") and stage not in (
            "stage/local_pcg/assembly",
            "stage/local_pcg/contact_action",
            "stage/local_pcg/action",
            "stage/local_pcg/rf_action",
        ):
            group = "pcg_vectors_and_rf"
        elif stage.startswith("stage/dual_state/"):
            group = "state_and_al"
        elif stage.startswith("stage/joint/"):
            group = "joint_" + stage.rsplit("/", 1)[-1]
        elif (
            stage in ("stage/local_pcg/action", "stage/local_pcg/rf_action")
            and a["gridX"] > 1
        ):
            group = "soft_action_and_rf"
        elif stage == "stage/local_pcg/contact_action":
            group = "shared_contact_action"
        elif stage == "stage/dat_anchor/body_truncate":
            group = "mixed_dat_truncate"
        elif stage.startswith("stage/dat_anchor/"):
            group = "other_dat_search_geometry_cache"
        elif stage == "stage/local_pcg/assembly":
            group = "soft_and_contact_assembly"
        elif stage.startswith("stage/contact_refresh/"):
            group = "contact_refresh"
        elif stage.startswith("stage/body/chunks_") or stage.startswith(
            "stage/body/reduce_"
        ):
            group = "body_local"
        else:
            group = "other_kernels"
        totals[group] += elapsed
    parent = enclosing(args.graph_range)
    wall = (parent["end"] - parent["start"]) / 1e6
    kernel_sum = sum(totals.values())
    result = dict(
        source=str(args.sqlite),
        graph_range=args.graph_range,
        method="Non-overlapping eager execution order matches all graph kernel signatures; durations from graph only",
        kernels=len(graph),
        wall_ms=wall,
        gpu_span_ms=(graph[-1]["end"] - graph[0]["start"]) / 1e6,
        wall_scope="Nsight NVTX frame range including launch and synchronization; gpu_span is first-to-last kernel",
        kernel_sum_ms=kernel_sum,
        outside_kernels_ms=wall - kernel_sum,
        groups=dict(totals),
        rows=[
            dict(
                stage=k[0], kernel=k[1], grid_x=k[2], block_x=k[3], registers=k[4], **v
            )
            for k, v in sorted(grouped.items(), key=lambda x: -x[1]["gpu_ms"])
        ],
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
