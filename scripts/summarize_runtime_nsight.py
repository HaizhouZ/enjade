"""Extract complete NVTX samples and kernel statistics from an Nsight SQLite export."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median


def union_ns(intervals):
    total, right = 0, None
    for start, end in sorted(intervals):
        total += (
            end - max(start, right if right is not None else start)
            if right is None or end > right
            else 0
        )
        right = max(end, right if right is not None else end)
    return total


def summarize(path, prefix):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    strings = dict(con.execute("SELECT id, value FROM StringIds"))
    ranges = []
    for row in con.execute(
        "SELECT start,end,text,textId FROM NVTX_EVENTS WHERE end IS NOT NULL"
    ):
        name = row["text"] or strings.get(row["textId"], "")
        if name.startswith(prefix):
            ranges.append((name, row["start"], row["end"]))
    if not ranges:
        raise ValueError(f"No NVTX range beginning with {prefix!r}")
    results = []
    for name, start, end in ranges:
        kernels = [
            dict(r)
            for r in con.execute(
                "SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=? ORDER BY start",
                (start, end),
            )
        ]
        if not kernels:
            raise ValueError(f"No GPU kernels inside {name}")
        intervals = [(k["start"], k["end"]) for k in kernels]
        # Include device copies/memsets in the GPU extent, not host-side launch gaps.
        activity = list(intervals)
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if con.execute(
                "SELECT 1 FROM sqlite_master WHERE name=?", (table,)
            ).fetchone():
                activity.extend(
                    con.execute(
                        f"SELECT start,end FROM {table} WHERE start>=? AND end<=?",
                        (start, end),
                    )
                )
        stats = defaultdict(list)
        for k in kernels:
            signature = (
                strings[k["demangledName"]],
                k["gridX"],
                k["gridY"],
                k["gridZ"],
                k["blockX"],
                k["blockY"],
                k["blockZ"],
                k["registersPerThread"],
                k["staticSharedMemory"],
                k["dynamicSharedMemory"],
                k["localMemoryPerThread"],
            )
            stats[signature].append(k["end"] - k["start"])
        results.append(
            dict(
                range=name,
                nvtx_host_ms=(end - start) / 1e6,
                gpu_activity_span_ms=(
                    max(e for _, e in activity) - min(s for s, _ in activity)
                )
                / 1e6,
                kernel_span_ms=(
                    max(e for _, e in intervals) - min(s for s, _ in intervals)
                )
                / 1e6,
                kernel_union_ms=union_ns(intervals) / 1e6,
                kernel_count=len(kernels),
                kernels=[
                    dict(
                        name=sig[0],
                        grid=list(sig[1:4]),
                        block=list(sig[4:7]),
                        registers=sig[7],
                        static_shared_bytes=sig[8],
                        dynamic_shared_bytes=sig[9],
                        local_bytes_per_thread=sig[10],
                        calls=len(durations),
                        sum_ms=sum(durations) / 1e6,
                        median_us=median(durations) / 1e3,
                    )
                    for sig, durations in stats.items()
                ],
            )
        )
    con.close()
    return dict(
        source=str(path),
        scope="Nsight timestamps only. Kernel sums may overlap across streams; kernel_union removes overlap. Activity span excludes host work before first/after last GPU activity; NVTX host span includes submission/completion. Nsight tracing may perturb execution; these are not CUDA-event-derived estimates.",
        samples=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--range-prefix", default="runtime/")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = summarize(a.sqlite, a.range_prefix)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    for sample in result["samples"]:
        print(
            sample["range"],
            f"GPU span {sample['gpu_activity_span_ms']:.3f} ms; host range {sample['nvtx_host_ms']:.3f} ms",
        )
