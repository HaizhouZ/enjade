"""Derive necessary limits from one unchanged-kernel NCU report, not a solver."""

import csv
import json
from pathlib import Path

import numpy as np

from vertex_lab.world_pack_plan import topology_plan

records = list(csv.DictReader(Path("results/world-pack-roofline-256-c0.csv").open()))
assert len(records) == 2, "Expected units and one kernel"
raw = records[-1]


def value(key):
    return float(raw[key])


ops = {
    name: value(f"smsp__sass_thread_inst_executed_op_{name}_pred_on.sum")
    for name in (
        "fadd", "fmul", "ffma", "integer", "memory", "control", "bit",
        "conversion", "misc", "uniform",
    )
}
flops = ops["fadd"] + ops["fmul"] + 2 * ops["ffma"]
duration = value("gpu__time_duration.sum") * 1e-9
traffic = value("dram__bytes_read.sum") + value("dram__bytes_write.sum")
issued = value("smsp__inst_issued.sum")
sms = value("device__attribute_multiprocessor_count")
schedulers = value("device__attribute_num_schedulers_per_multiprocessor")
ipc = value("device__attribute_max_ipc_per_scheduler")
clock = value("sm__cycles_elapsed.avg.per_second")
bw = value("dram__bytes.sum.peak_sustained_elapsed.per_second")
nominal_clock = value("device__attribute_clock_rate") * 1000
# AD107: 128 FP32 lanes per SM, two operations per FMA.
fp32_per_cycle = sms * 128 * 2
peak = fp32_per_cycle * clock
issue_capacity = sms * schedulers * ipc * clock
result = dict(
    scope="256 replicated native110 worlds, fixed Q, color0 after eight local colors; no DAT/apply/search/integration",
    collection="Five application replay passes, file buffer, unchanged cached cubin; clocks/cache uncontrolled; not a paired speed comparison",
    raw=raw,
    counted_basic_fp_operations=flops,
    instruction_categories_active_thread_counts=ops,
    duration_seconds=duration,
    dram_bytes=traffic,
    flop_per_dram_byte=flops / traffic,
    measured_TFLOPs=flops / duration / 1e12,
    measured_dram_GBps=traffic / duration / 1e9,
    observed_clock_peak_TFLOPs=peak / 1e12,
    nominal_clock_peak_TFLOPs=fp32_per_cycle * nominal_clock / 1e12,
    observed_clock_peak_fraction=flops / duration / peak,
    unchanged_traffic_roof_TFLOPs=flops / traffic * bw / 1e12,
    unchanged_issue_mix_optimistic_peak_fraction=flops / issued * issue_capacity / peak,
)
result["half_peak_necessary_budgets"] = {
    label: dict(
        peak_TFLOPs=p / 1e12,
        target_seconds=flops / (p / 2),
        max_dram_bytes_at_peak_bandwidth=flops / (p / 2) * bw,
        min_dram_reduction_fraction=1 - flops / (p / 2) * bw / traffic,
    )
    for label, p in (("observed_clock", peak), ("nominal_clock", fp32_per_cycle * nominal_clock))
}
result["half_peak_necessary_issue_budgets"] = {
    str(efficiency): dict(
        max_warp_instructions=efficiency * flops / (peak / 2) * issue_capacity,
        min_instruction_reduction_fraction=1 - efficiency * flops / (peak / 2) * issue_capacity / issued,
    )
    for efficiency in (1.0, 0.8)
}

# Descriptor accounting only: logical loads, explicitly not measured DRAM attribution.
p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
jobs, ranges, entries, neighbors = topology_plan(p)
logical = {}
for kind, name in enumerate(("membrane", "bending", "tet")):
    rows = np.concatenate([np.arange(int(a), int(b)) for a, b in ranges[0, :, kind]])
    valid = entries[rows] >= 0
    count = int(valid.sum())
    logical[name] = dict(
        valid_incidence_slots=count,
        all_incidence_slots=int(valid.size),
        prefetched_numeric_bytes=count * (11, 6, 12)[kind] * 4 * 256,
        rest_material_subset_bytes=count * (8, 4, 12)[kind] * 4 * 256,
        scheduled_neighbor_coordinate_bytes=int(valid.size) * 9 * 4 * 256,
    )
result["logical_load_accounting_not_dram"] = logical
Path("results/world-pack-roofline-256-c0.json").write_text(json.dumps(result, indent=2) + "\n")
record = Path("docs/records/world-pack-results.json")
data = json.loads(record.read_text())
data["half_peak_diagnosis"] = result
record.write_text(json.dumps(data, indent=2) + "\n")
for key, item in result.items():
    if isinstance(item, (float, int)):
        print(key, item)
