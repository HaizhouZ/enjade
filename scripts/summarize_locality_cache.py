"""Compare matching cache populations; preserve replay closure discrepancies."""

import csv
import json
from pathlib import Path

rows = {}
for variant in ("previous", "locality"):
    with Path(f"results/world-pack-cache-{variant}.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 2, "Expected unit row and exactly one kernel"
    raw = records[-1]
    row = {}
    for level, prefix in (
        ("L1_global_load", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld"),
        ("L2_TEX_read", "lts__t_sectors_srcunit_tex_op_read"),
    ):
        requests = float(raw[prefix + ".sum"])
        hits = float(raw[prefix + "_lookup_hit.sum"])
        misses = float(raw[prefix + "_lookup_miss.sum"])
        row[level] = dict(
            request_sectors=requests,
            hit_sectors=hits,
            miss_sectors=misses,
            miss_percent=100 * misses / requests,
            hit_percent=100 * hits / requests,
            hit_plus_miss_minus_requests=hits + misses - requests,
            closure_error_percent=100 * ((hits + misses) / requests - 1),
        )
    for key in (
        "gpu__time_duration.sum",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
        "smsp__inst_executed.sum",
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
        "smsp__warps_eligible.avg.per_cycle_active",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
    ):
        row[key] = float(raw[key])
    row["input"] = json.loads(
        Path(f"results/world-pack-cache-{variant}-input.json").read_text()
    )
    rows[variant] = row
assert (
    rows["previous"]["input"]["source_sha256"]
    == rows["locality"]["input"]["source_sha256"]
)
result = dict(
    scope="256 replicated native110 worlds; color0 after eight-color local-only warmup; same binary",
    replay="four application passes per layout; file buffering, cache-control none, clock-control none",
    layouts=rows,
    conclusion="No material cache/DRAM benefit established. L2 closure discrepancies limit tiny-effect interpretation; not full-sweep evidence.",
)
Path("results/world-pack-locality-cache.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
record_path = Path("docs/records/world-pack-results.json")
record = json.loads(record_path.read_text())
record["layout_only_cache"] = result
record_path.write_text(json.dumps(record, indent=2) + "\n")
for variant, row in rows.items():
    print(
        variant,
        {k: v["miss_percent"] for k, v in row.items() if k.startswith("L")},
        "DRAM bytes",
        row["dram__bytes_read.sum"],
    )
