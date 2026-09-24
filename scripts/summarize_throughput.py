"""Check throughput evidence and write a compact tracked report."""

import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
read = lambda name: json.loads((root / name).read_text())
r = read("results/throughput-final/summary.json")
assert r["work_items"] == 96 and r["repeats"] == 201
assert len(r["checks"]) == 8 and all(c["exact"] for c in r["checks"])
assert all(max(e) == 0 for c in r["checks"] for e in c["max_errors"])
# The resource-inspection utility received a post-timing correction for dynamic
# shared memory. Timed source, tests and benchmark implementation are unchanged.
for path, want in r["source_hashes"].items():
    if path == "scripts/inspect_resources.py":
        continue
    assert hashlib.sha256((root / path).read_bytes()).hexdigest() == want, path
schedule = read("results/schedule-checks.json")
sparse = read("results/sparse-checks.json")
assert sum("color" in row for row in schedule) == 24 and all(
    row["exact"] for row in schedule
)
assert sum(len(row.get("membership_sizes_tested", [])) for row in schedule) == 15
assert len(sparse) == 72 and all(row["exact"] for row in sparse)
external = read("data/native-probes/settings.json")["sources"]
for path, want in external.items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == want
metrics = [
    "gpu__time_duration.sum",
    "dram__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum.per_second",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__average_warp_latency_per_inst_issued.ratio",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "launch__registers_per_thread",
]
counters = {}
for label in ["base-fused", "striped320-fused", "striped320-owned"]:
    with (root / f"results/ncu-final-{label}.csv").open() as f:
        rows = list(csv.DictReader(f))
    unit, values = rows
    counters[label] = {
        key: dict(value=float(values[key].replace(",", "")), unit=unit[key])
        for key in metrics
    }
resources = {
    name: read(f"results/throughput-resources-{name}/resources.json")
    for name in ["base", "striped", "membership-corrected"]
}
for rows in resources.values():
    for row in rows:
        assert row["grid_blocks"] <= row["cooperative_grid_capacity"]
assert resources["membership-corrected"][0]["dynamic_shared_bytes"] == 26412
base = r["summary"]["base/fused"]
chosen = r["summary"]["striped320/fused"]
owned = r["summary"]["striped320/owned"]
refresh = r["summary"]["striped320/owned_refresh"]
out = dict(
    date="2026-09-24",
    scope=r["scope"],
    final_measurements=r,
    selected_experiment="striped320/fused: 24 blocks x 320 threads, 8 lanes/vertex, warp-interleaved vertex groups, original 3 grid barriers/color",
    throughput_gain_percent=100 * (chosen["sweeps_per_s"] / base["sweeps_per_s"] - 1),
    cost_reduction_percent=100
    * (1 - chosen["amortized_us_per_sweep"] / base["amortized_us_per_sweep"]),
    membership_incremental_amortized_us=refresh["amortized_us_per_sweep"]
    - owned["amortized_us_per_sweep"],
    checks=dict(native_color=schedule, perturbed_DAT_apply=sparse),
    resources=resources,
    counters=counters,
    stage_trace=read("results/stage-times.json"),
    external_sources_unchanged=external,
    resource_inspector_sha256=hashlib.sha256(
        (root / "scripts/inspect_resources.py").read_bytes()
    ).hexdigest(),
    limitations=[
        "Prepared real-state work items restored on device; not consecutive physical timesteps or a dynamic grasp result.",
        "No collision detection/contact geometry/history refresh, predictor, transfers or rendering in timed scope.",
        "Original scene refreshes candidates every sweep; owned_refresh includes its new endpoint membership rebuild every item.",
        "Nsight Compute is separate, replayed and unlocked-clock profiling; do not substitute its durations for unprofiled timing.",
        "Sparse union update and several layouts did not improve throughput; two-barrier ownership is worse on the larger candidate state.",
        "Desktop clocks/scheduling are unlocked; no hard latency guarantee or quantitative distance to global optimum.",
    ],
)
(root / "docs/records/throughput-results.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print(
    "Verified 8 final variants on 3 states, 24 native colors, 72 DAT/apply cases, 15 membership changes, source hashes and residency."
)
print(
    "Throughput gain:",
    out["throughput_gain_percent"],
    "%; cost reduction:",
    out["cost_reduction_percent"],
    "%",
)
