"""Current compressed-local roof/issue model from one bounded NCU collection."""

import csv
import hashlib
import json
from pathlib import Path

units, raw = list(csv.DictReader(Path("results/storage-pipeline-256-c0.csv").open()))
scales = {
    "ms": 1e-3,
    "us": 1e-6,
    "nsecond": 1e-9,
    "Ghz": 1e9,
    "Mbyte": 1e6,
    "Gbyte/s": 1e9,
    "inst": 1,
    "warp": 1,
    "%": 1,
    "": 1,
}


def v(name):
    return float(raw[name]) * scales[units[name]]


ops = {
    key: v(f"smsp__sass_thread_inst_executed_op_{key}_pred_on.sum")
    for key in (
        "fadd",
        "fmul",
        "ffma",
        "integer",
        "memory",
        "control",
        "bit",
        "conversion",
        "misc",
        "uniform",
    )
}
flops = ops["fadd"] + ops["fmul"] + 2 * ops["ffma"]
issued = v("smsp__inst_issued.sum")
clock = v("sm__cycles_elapsed.avg.per_second")
sms = v("device__attribute_multiprocessor_count")
schedulers = v("device__attribute_num_schedulers_per_multiprocessor")
ipc = v("device__attribute_max_ipc_per_scheduler")
peak = sms * 128 * 2 * clock
issue_peak = sms * schedulers * ipc * clock
elapsed = v("gpu__time_duration.sum")
traffic = v("dram__bytes_read.sum") + v("dram__bytes_write.sum")
bw = v("dram__bytes.sum.peak_sustained_elapsed.per_second")
issue_active = v("smsp__issue_active.avg.pct_of_peak_sustained_active") / 100
result = dict(
    scope="Compressed FP16 storage, 256 independent-material worlds, fixed-Q color0, same saved cubin. Analysis only, not quality acceptance or full simulation.",
    collection="application replay, file buffer, one launch, no kernel replay/JIT; uncontrolled clock/cache; multi-pass counters, not a paired latency comparison",
    source_sha256=hashlib.sha256(
        Path("results/storage-local-fp16.cu").read_bytes()
    ).hexdigest(),
    units=units,
    raw=raw,
    thread_instruction_categories=ops,
    flops=flops,
    issued_warp_instructions=issued,
    ms=elapsed * 1e3,
    TFLOPs=flops / elapsed / 1e12,
    observed_clock_GHz=clock / 1e9,
    observed_clock_peak_TFLOPs=peak / 1e12,
    peak_fraction=flops / elapsed / peak,
    dram_MB=traffic / 1e6,
    dram_GBps=traffic / elapsed / 1e9,
    dram_peak_GBps=bw / 1e9,
    flops_per_dram_byte=flops / traffic,
    flops_per_issued_warp_instruction=flops / issued,
    ideal_issue_mix_peak_fraction=(flops / issued) * issue_peak / peak,
    measured_issue_fraction=issue_active,
    active_warps_per_scheduler=v("smsp__warps_active.avg.per_cycle_active"),
    eligible_warps_per_scheduler=v("smsp__warps_eligible.avg.per_cycle_active"),
    stalls={key: v(key) for key in raw if key.startswith("smsp__warp_issue_stalled_")},
    ceilings_current_workload=dict(
        memory_TFLOPs=flops / traffic * bw / 1e12,
        perfect_issue_TFLOPs=flops / issued * issue_peak / 1e12,
        memory_ms=traffic / bw * 1e3,
        perfect_issue_ms=issued / issue_peak * 1e3,
    ),
    half_peak_necessary_budgets=dict(
        target_ms=flops / (peak / 2) * 1e3,
        max_dram_MB=flops / (peak / 2) * bw / 1e6,
        max_issued_warp_instructions=flops / (peak / 2) * issue_peak,
        min_traffic_reduction=1 - (flops / (peak / 2) * bw) / traffic,
        min_instruction_reduction=1 - (flops / (peak / 2) * issue_peak) / issued,
    ),
    resource_model=dict(
        block_threads=128,
        registers=142,
        shared_bytes_per_block=9216,
        resident_blocks_per_SM=3,
        resident_warps_per_SM=12,
        hardware_warps_per_SM=48,
        launched_blocks=219 * 8,
        blocks_per_SM_on_average=219 * 8 / 24,
        register_only_targets=[
            dict(
                registers=r,
                blocks=min(65536 // (128 * r), 102400 // 9216, 1536 // 128),
                warps=4 * min(65536 // (128 * r), 102400 // 9216, 1536 // 128),
            )
            for r in (128, 96, 80, 64)
        ],
    ),
    limits=[
        "Stall percentages describe average warp states, not separable wall-clock shares.",
        "Long-scoreboard is all L1TEX dependencies, not exclusively DRAM misses or dictionary lookup.",
        "Source declares current/next FP32 numeric fragments; does not prove each declared variable occupies a distinct physical register.",
        "No intervention here isolates dictionary, decode, pointer or arithmetic lifetime contributions.",
        "Ceilings assume unchanged counted basic FLOPs and traffic/instruction mix; special functions are not converted into claimed useful FLOPs.",
    ],
)
Path("results/storage-pipeline-analysis.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
p = Path("docs/records/world-pack-results.json")
r = json.loads(p.read_text())
r["compressed_pipeline_analysis"] = result
p.write_text(json.dumps(r, indent=2) + "\n")
for key in (
    "flops",
    "ms",
    "TFLOPs",
    "observed_clock_peak_TFLOPs",
    "peak_fraction",
    "dram_MB",
    "dram_GBps",
    "dram_peak_GBps",
    "flops_per_issued_warp_instruction",
    "ideal_issue_mix_peak_fraction",
    "ceilings_current_workload",
    "half_peak_necessary_budgets",
):
    print(key, result[key])
