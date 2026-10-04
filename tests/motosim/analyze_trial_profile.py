"""Attribute Nsight SQLite events; no manual stopwatch measurements."""

import json
import sqlite3
from pathlib import Path

root = Path("results")
c = sqlite3.connect(root / "trial-acceptance-profile.sqlite")
nvtx = c.execute(
    "select coalesce(n.text,s.value), n.start,n.end from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null"
).fetchall()
rows = []
for name, a, b in nvtx:
    if not name or not name.startswith("profile/"):
        continue
    k = c.execute(
        "select count(*),sum(end-start)/1e6 from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and end<=?",
        (a, b),
    ).fetchone()
    copy = c.execute(
        "select copyKind,count(*),sum(end-start)/1e6,sum(bytes) from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=? group by copyKind",
        (a, b),
    ).fetchall()
    stages = {}
    for stage in [
        "ablation/assemble_rhs",
        "ablation/snapshot",
        "ablation/restore",
        "ablation/readback",
    ]:
        ranges = [
            (s, e) for label, s, e in nvtx if label == stage and a <= s and e <= b
        ]
        gpu = []
        for start, end in ranges:
            gpu.extend(
                c.execute(
                    "select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId=r.correlationId where r.start>=? and r.end<=?",
                    (start, end),
                ).fetchall()
            )
        stages[stage] = dict(
            calls=len(ranges),
            host_inclusive_ms=sum(e - s for s, e in ranges) / 1e6,
            kernel_ms=sum(e - s for s, e in set(gpu)) / 1e6,
        )
    rows.append(
        dict(
            mode=name,
            wall_ms=(b - a) / 1e6,
            kernel_count=k[0],
            kernel_sum_ms=k[1],
            copies=copy,
            stages=stages,
        )
    )
report = dict(
    source="Nsight Systems 2025.3.2, CUDA+NVTX, cudaProfilerApi, graph node trace",
    scope="Single world: 121 cloth vertices, 2 boxes, capacity262144; same frame10 snapshot, frame11 20x5; host diagnostic implementation, not tuned throughput benchmark. Nested CPU ranges include GPU waiting; do not add them to kernel sums.",
    rows=rows,
)
(root / "trial-acceptance-profile-summary.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(json.dumps(report, indent=2))
