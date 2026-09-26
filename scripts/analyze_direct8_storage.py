"""Summarize verified dense8 storage timing and continuous-range counters."""

import hashlib
import json
from pathlib import Path

import ncu_report


check = json.loads(Path("results/direct8-storage-check.json").read_text())
inp = json.loads(Path("results/direct8-storage-pack8-input.json").read_text())
for key in ("fixture_sha256", "metadata", "resources", "grid", "tensor_allocations"):
    assert check[key] == inp[key], key
assert len(check["quality"]) == 8
for row in check["quality"]:
    for field in ("proposals", "factors", "positions"):
        assert all(value == 0 for value in row[field].values())
for label, prefix in (("stride32", "storage-"), ("pack8", "storage-pack8-")):
    for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
        assert hashlib.sha256(Path(f"results/{prefix}directw8-fp32.{ext}").read_bytes()).hexdigest() == check["resources"][label][key]

captures = {}
for label, filename in (
    ("stride32", "direct8-cache-graph"),
    ("pack8", "direct8-storage-pack8"),
):
    report = ncu_report.load_report(f"results/{filename}.ncu-rep")
    r = report.range_by_idx(0)
    assert r.num_actions() == 1
    a = r.action_by_idx(0)

    def m(name):
        return a.metric_by_name(name).as_double()

    caches = {}
    for name, prefix in (
        ("L1", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld"),
        ("L2", "lts__t_sectors_srcunit_tex_op_read"),
    ):
        req, hit, miss = [m(prefix + s) for s in (".sum", "_lookup_hit.sum", "_lookup_miss.sum")]
        caches[name] = dict(
            hit_percent=100 * hit / req, miss_percent=100 * miss / req,
            closure_percent=100 * (hit + miss - req) / req,
            request_MB_per_sweep=req * 32 / 50e6,
        )
    captures[label] = dict(
        report=f"results/{filename}.ncu-rep", cache=caches,
        range_ms=m("gpu__time_duration.sum") / 1e6,
        sm_clock_GHz=m("sm__cycles_elapsed.avg.per_second") / 1e9,
        DRAM_read_MB_per_sweep=m("dram__bytes_read.sum") / 50e6,
        DRAM_write_MB_per_sweep=m("dram__bytes_write.sum") / 50e6,
        issued=m("smsp__inst_issued.sum"),
        issue_active_percent=m("smsp__issue_active.avg.pct_of_peak_sustained_active"),
        eligible_warps=m("smsp__warps_eligible.avg.per_cycle_active"),
        long_scoreboard_percent=m("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
    )
old, new = [check["median_50_local_sweeps_ms"][k] for k in ("stride32", "pack8")]
result = dict(
    check=check, captures=captures,
    speedup=old / new, time_reduction_percent=100 * (1 - new / old),
    paired_faster_count=sum(b < a for a, b in zip(*[check["samples_50_local_sweeps_ms"][k] for k in ("stride32", "pack8")])),
    local_sweep_ms={k: v / 50 for k, v in check["median_50_local_sweeps_ms"].items()},
    aggregate_50_local_sweep_equivalents_per_second={k: 8000 / v for k, v in check["median_50_local_sweeps_ms"].items()},
    limits=[
        "Ordinary timings are alternating paired samples with per-variant rewarming; unlocked clocks and desktop contention cause spread.",
        "Counters compare two separately captured warm continuous50x8local ranges. Baseline is the previous stride32 capture, not a fresh paired capture.",
        "L2 read counters are sector hits after L1; DRAM includes other clients/writebacks, so it need not equal L2 read misses times32.",
        "Register count103vs118 does not increase resource-limited residency: both4blocks/SM. Grid remains55blocks on24SM.",
        "Measured fixed-Q local only; no complete dynamic substep timing or grasp/penetration claim. Dual8 factory parameterized but not GPU-verified.",
        "No new FP instruction counters; old FP counts must not be presented as measured dense8 FLOPs. Runtime default unchanged.",
    ],
)
Path("results/direct8-storage-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: v for k, v in result.items() if k != "check"}, indent=2))
