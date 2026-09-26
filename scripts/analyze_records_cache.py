"""Read-only cache/traffic attribution of the verified direct-records kernel.

PYTHONPATH=/opt/nvidia/nsight-compute/2025.3.1/extras/python .venv/bin/python ...
No CPU numerical solver or GPU execution. Cache metrics span six application
passes; do not interpret individual PC load latency from aggregate miss counts.
"""

import hashlib
import json
from pathlib import Path

import ncu_report
import numpy as np

report = "results/direct-records-cache-256-c0.ncu-rep"
action = ncu_report.load_report(report).range_by_idx(0).action_by_idx(0)


def metric(name):
    return action.metric_by_name(name).as_double()


inp = json.loads(Path("results/direct-records-cache-input.json").read_text())
old = json.loads(Path("results/records-check-256.json").read_text())
assert inp["input"]["input_sha256"] == old["metadata"]["input_sha256"]
for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
    assert (
        hashlib.sha256(
            Path(f"results/storage-directrecords-fp32.{ext}").read_bytes()
        ).hexdigest()
        == inp["resource"][key]
    )

cache = {}
for level, prefix in (
    ("L1_global_load", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld"),
    ("L2_TEX_read", "lts__t_sectors_srcunit_tex_op_read"),
):
    requests = metric(prefix + ".sum")
    hits = metric(prefix + "_lookup_hit.sum")
    misses = metric(prefix + "_lookup_miss.sum")
    cache[level] = dict(
        requests=requests,
        hits=hits,
        misses=misses,
        miss_percent=100 * misses / requests,
        closure_error_percent=100 * (hits + misses - requests) / requests,
    )

read_bytes = metric("dram__bytes_read.sum")
write_bytes = metric("dram__bytes_write.sum")
seconds = metric("gpu__time_duration.sum") * 1e-9
peak_bytes_per_second = (
    metric("device__attribute_memory_clock_rate")
    * 1000
    * 2
    * metric("device__attribute_global_memory_bus_width")
    / 8
)
# Topology footprint only. Count every geometrical element referenced by an
# enabled color0 vertex; this is not the measured set of issued load addresses.
p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
enabled = (
    (p["particle_colors"] == 0)
    & ((p["particle_flags"] & 1) != 0)
    & (p["particle_mass"] != 0)
)
referenced = {}
for name, fields in (("tri_indices", 5), ("edge_indices", 2), ("tet_indices", 9)):
    ids = p[name]
    selected = np.all(ids >= 0, axis=1) & np.any(enabled[np.maximum(ids, 0)], axis=1)
    referenced[name] = dict(
        elements=int(selected.sum()), rest_bytes=int(selected.sum()) * fields * 256 * 4
    )

result = dict(
    scope="verified grouped direct FP32, native110 x256 worlds, color0 local only",
    report=report,
    replay_passes=6,
    input=inp,
    cache=cache,
    elapsed_ms=seconds * 1e3,
    dram_read_MB=read_bytes / 1e6,
    dram_write_MB=write_bytes / 1e6,
    dram_GB_per_second=(read_bytes + write_bytes) / seconds / 1e9,
    dram_peak_percent=metric("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
    nominal_peak_GB_per_second=peak_bytes_per_second / 1e9,
    fixed_traffic_time_floor_ms=(read_bytes + write_bytes)
    / peak_bytes_per_second
    * 1e3,
    L1_throughput_percent=metric("l1tex__throughput.avg.pct_of_peak_sustained_elapsed"),
    L2_throughput_percent=metric("lts__throughput.avg.pct_of_peak_sustained_elapsed"),
    load_issue_queue_throttle_percent=metric(
        "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct"
    ),
    issue_percent=metric("smsp__issue_active.avg.pct_of_peak_sustained_active"),
    long_scoreboard_percent=metric(
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
    ),
    l2_capacity_bytes=int(metric("device__attribute_l2_cache_size")),
    referenced_geometry=referenced,
    referenced_rest_bytes=sum(x["rest_bytes"] for x in referenced.values()),
    limits=[
        "aggregate cache populations do not identify an individual material-ID load's cache level or latency",
        "traffic lower bound assumes unchanged measured bytes and nominal memory clock; not a predicted optimization time",
        "misses include compulsory/capacity/conflict effects; these are not separately measured",
        "L2 hit+miss closure differs by about0.30% across replay passes",
        "no full sweep, FP16 or dynamic simulation attribution",
    ],
)
Path("results/direct-records-cache-analysis.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
doc = Path("docs/records/world-pack-results.json")
data = json.loads(doc.read_text())
data["direct_records_cache_diagnosis"] = result
doc.write_text(json.dumps(data, indent=2) + "\n")
print(
    json.dumps(
        {
            k: result[k]
            for k in (
                "cache",
                "elapsed_ms",
                "dram_GB_per_second",
                "dram_peak_percent",
                "fixed_traffic_time_floor_ms",
                "referenced_rest_bytes",
            )
        },
        indent=2,
    )
)
