"""Summarize measured storage/counter evidence, keeping scopes and units explicit."""

import csv
import json
from pathlib import Path

r = json.loads(Path("results/storage-check-256.json").read_text())
counters = {}
keys = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "smsp__inst_executed.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "lts__t_sectors_op_read.sum",
)
for variant in ("original", "fp16"):
    rows = list(csv.DictReader(open(f"results/storage-{variant}-256-c0.csv")))
    counters[variant] = {
        key: dict(value=float(rows[1][key]), unit=rows[0][key]) for key in keys
    }
quality = {}
for precision in ("fp32", "fp16"):
    proposal = max(x["max_abs"] for x in r["fixed_local"][precision])
    position = max(x["positions"]["max_abs"] for x in r["one_sweep"][precision])
    factor = max(x["factors"]["max_abs"] for x in r["one_sweep"][precision])
    quality[precision] = dict(
        max_proposal_error_m=proposal,
        max_position_error_m=position,
        max_factor_error=factor,
        passes_existing_numeric_bounds=proposal <= 1e-7
        and position <= 1e-7
        and factor <= 2e-5,
    )
r.update(
    counters_color0=counters,
    quality=quality,
    adopted=False,
    numeric_capacity_bytes={k: sum(v.values()) for k, v in r["bytes"].items()},
    open=[
        "FP16 accuracy gate failed",
        "No local speedup observed",
        "Register/residency target not met",
        "Decoded finite-range and all internal branch audit not complete",
        "No dynamic scene/material edit lifecycle integration or complete-substep throughput validation",
    ],
)
Path("results/storage-summary.json").write_text(json.dumps(r, indent=2) + "\n")
record = Path("docs/records/world-pack-results.json")
data = json.loads(record.read_text())
data["storage_experiment"] = {
    k: r[k]
    for k in (
        "worlds",
        "input",
        "construction_seconds",
        "gpu_allocated_bytes",
        "resources",
        "quality",
        "prepare_ms",
        "encode_ms",
        "bytes",
        "numeric_capacity_bytes",
        "median_ms",
        "samples_ms",
        "counters_color0",
        "scope",
        "adopted",
        "open",
    )
}
data["storage_experiment"]["evidence"] = (
    "results/storage-summary.json; storage-check-256.json; storage-{original,fp16}-256-c0.ncu-rep/.csv"
)
record.write_text(json.dumps(data, indent=2) + "\n")
print(
    json.dumps(
        {k: r[k] for k in ("median_ms", "numeric_capacity_bytes", "quality")}, indent=2
    )
)
