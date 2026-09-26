"""Counter-derived exposed wait and hardware bounds; no raw load latency claim."""

import json
from pathlib import Path

import ncu_report


check = json.loads(Path("results/direct8-storage-check.json").read_text())
fp = json.loads(Path("results/direct8-cache-analysis.json").read_text())["full_sweep_8world_flops"]
device = json.loads(Path("results/world-pack-roofline-256-c0.json").read_text())["raw"]
assert int(device["device__attribute_num_schedulers_per_multiprocessor"]) == 4
assert int(device["device__attribute_max_ipc_per_scheduler"]) == 1
assert int(device["device__attribute_max_warps_per_scheduler"]) == 12
report = ncu_report.load_report("results/direct8-storage-pack8.ncu-rep")
a = report.range_by_idx(0).action_by_idx(0)


def m(name):
    return a.metric_by_name(name).as_double()


clock = m("sm__cycles_elapsed.avg.per_second")
seconds = m("gpu__time_duration.sum") * 1e-9
active = m("smsp__warps_active.avg.per_cycle_active")
issue = m("smsp__issue_active.avg.pct_of_peak_sustained_active") / 100
ls = m("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct") / 100
inst = m("smsp__inst_issued.sum")
warp_interval = active / issue
ls_interval = warp_interval * ls
schedulers = 24 * 4
issue_floor = inst / (schedulers * clock)
fp_peak = 24 * 128 * 2 * clock
mix_roof = fp * 50 / issue_floor / fp_peak
resource = check["resources"]["pack8"]
resident = resource["resident_blocks_per_sm"] * resource["threads"] / 32 / 4
result = dict(
    report="results/direct8-storage-pack8.ncu-rep",
    method="Ratios of aggregate active-normalized counters give approximate warp-cycles per issued instruction; not a per-load latency measurement.",
    clock_GHz=clock / 1e9,
    ns_per_cycle=1e9 / clock,
    active_warps_per_scheduler=active,
    issue_instructions_per_active_scheduler_cycle=issue,
    estimated_warp_cycles_per_issued_instruction=warp_interval,
    estimated_warp_ns_per_issued_instruction=warp_interval * 1e9 / clock,
    estimated_long_scoreboard_warp_cycles_per_issued_instruction=ls_interval,
    estimated_long_scoreboard_warp_ns_per_issued_instruction=ls_interval * 1e9 / clock,
    register_resource_resident_warps_per_scheduler=resident,
    hardware_max_warps_per_scheduler=12,
    conditional_warps_needed_for_one_issue_per_cycle=warp_interval,
    conditional_issue_fraction_at_current_residency=min(1, resident / warp_interval),
    range_issue_capacity_fraction=inst / (schedulers * clock * seconds),
    local_sweep_range_ms=seconds * 1e3 / 50,
    ideal_unchanged_instruction_local_sweep_ms=issue_floor * 1e3 / 50,
    equivalent_FP_fraction_of_peak_at_ideal_issue=mix_roof,
    equivalent_FP_fraction_of_peak_measured=fp * 50 / seconds / fp_peak,
    conditional_FP_fraction_at_residency_and_unchanged_warp_interval=mix_roof * min(1, resident / warp_interval),
    raw_L2_load_latency_ns=None,
    limits=[
        "Counter averages have differing scheduler/warp weights and come from multipass replay; cycle estimates are approximate.",
        "Warp wait includes L1TEX dependency exposure, pipeline/queue effects and overlapping loads. No dynamic per-load start/completion timestamps exist in this report.",
        "Dividing total wall time or warp stall cycles by sectors would not recover load latency: sectors, instructions and overlapped requests are different populations.",
        "The four-warp extrapolation freezes measured per-warp intervals and assumes balanced desynchronized work. More warps can change contention/cache behavior; it is not a predicted speedup or a proven roof.",
        "The issue floor assumes every one of96schedulers issues each cycle for the entire range; ignores color critical paths, scheduling gaps and pipe restrictions.",
        "Equivalent FP ceilings use the previous identical-output kernel's operation count; dense8 FP instructions have not been recounted.",
        "Raw dependent L2 load latency and its saturated-throughput response remain unmeasured. No new GPU/CPU physics work was run.",
    ],
    sources=[
        "https://docs.nvidia.com/nsight-compute/ProfilingGuide/",
        "https://docs.nvidia.com/cuda/ada-tuning-guide/index.html",
        "https://forums.developer.nvidia.com/t/long-score-board-metrics/351326",
    ],
)
Path("results/direct8-latency-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
