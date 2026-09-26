"""Offline comparison of direct8 cache evidence against capacity assumptions."""

import hashlib
import json
from pathlib import Path

import ncu_report


check = json.loads(Path("results/direct8-check.json").read_text())
inp = json.loads(Path("results/direct8-cache-graph-input.json").read_text())
assert check["metadata"] == inp["metadata"]
assert check["resource"] == inp["resource"]
for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
    assert hashlib.sha256(Path(f"results/storage-directw8-fp32.{ext}").read_bytes()).hexdigest() == check["resource"][key]

nodes = ncu_report.load_report("results/direct8-cache.ncu-rep").range_by_idx(0)
assert nodes.num_actions() == 8
flops = sum(
    nodes.action_by_idx(c).metric_by_name(
        f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum"
    ).as_double() * factor
    for c in range(8)
    for op, factor in (("fadd", 1), ("fmul", 1), ("ffma", 2))
)
node_issued = sum(nodes.action_by_idx(c).metric_by_name("smsp__inst_issued.sum").as_double() for c in range(8))
report = ncu_report.load_report("results/direct8-cache-graph.ncu-rep")
assert report.range_by_idx(0).num_actions() == 1
a = report.range_by_idx(0).action_by_idx(0)


def m(name):
    return a.metric_by_name(name).as_double()


cache = {}
for name, prefix in (
    ("L1_global_load", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld"),
    ("L2_TEX_read", "lts__t_sectors_srcunit_tex_op_read"),
):
    requests, hits, misses = [m(prefix + suffix) for suffix in (".sum", "_lookup_hit.sum", "_lookup_miss.sum")]
    cache[name] = dict(
        requests=requests, hits=hits, misses=misses,
        hit_percent=100 * hits / requests,
        miss_percent=100 * misses / requests,
        closure_percent=100 * (hits + misses - requests) / requests,
    )
seconds = m("gpu__time_duration.sum") * 1e-9
clock = m("sm__cycles_elapsed.avg.per_second")
issued = m("smsp__inst_issued.sum")
assert abs(issued / (node_issued * 50) - 1) < 1e-4
dram_r, dram_w = m("dram__bytes_read.sum"), m("dram__bytes_write.sum")
prior = json.loads(Path("results/ideal-cache-throughput-estimate.json").read_text())
capacity = json.loads(Path("results/cache-capacity-roof.json").read_text())
rest_prior = sum(capacity["per_world_fields_bytes"][k] for k in ("rest", "prior"))
line_subset = dict(
    rest_prior=rest_prior * 32,
    Q=6603 * 3 * 128,
    D=6603 * 3 * 128,
    factors=6603 * 128,
    topology=check["topology_bytes"],
)
result = dict(
    check=check,
    primary_report="results/direct8-cache-graph.ncu-rep",
    primary_capture="50x8 local nodes in one cuProfilerStart/Stop range; five application-range passes, no state backup, no cache flush, no JIT",
    rejected_cache_capture="Initial per-node seven-pass capture had31.96MB DRAM writes/sweep, exceeding2.324MB source-store payload; do not use its cache rates as the steady benchmark. Retain its kernel-attributed FP/instruction counts.",
    cache=cache,
    range_ms=seconds * 1e3,
    range_per_sweep_ms=seconds * 1e3 / 50,
    per_sweep_DRAM_read_MB=dram_r / 50e6,
    per_sweep_DRAM_write_MB=dram_w / 50e6,
    per_sweep_L2_read_request_MB=cache["L2_TEX_read"]["requests"] * 32 / 50e6,
    dram_GBps=(dram_r + dram_w) / seconds / 1e9,
    dram_peak_percent=m("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
    sm_clock_GHz=clock / 1e9,
    full_sweep_8world_flops=flops,
    per_world_sweep_flops=flops / 8,
    prior_per_world_flop_estimate_relative_error=(prior["local_FLOP_per_world_sweep_estimate"] / (flops / 8) - 1),
    range_basic_FP_TFLOPs=flops * 50 / seconds / 1e12,
    range_observed_clock_FP_peak_percent=100 * flops * 50 / seconds / (24 * 128 * 2 * clock),
    issued_instructions=issued,
    issue_count_closure_relative=issued / (node_issued * 50) - 1,
    issue_active_percent=m("smsp__issue_active.avg.pct_of_peak_sustained_active"),
    eligible_warps_per_scheduler=m("smsp__warps_eligible.avg.per_cycle_active"),
    active_warps_per_scheduler=m("smsp__warps_active.avg.per_cycle_active"),
    long_scoreboard_percent=m("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
    line_envelope_subset_bytes=line_subset,
    line_envelope_subset_total_MB=sum(line_subset.values()) / 1e6,
    original_dense_payload_core_MB=(8 * sum(capacity["per_world_fields_bytes"].values()) + check["topology_bytes"]) / 1e6,
    hardware_reference="https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#quantities",
    interpretation="Current FP32 row stride128B stores32worlds; the8active worlds read only32B in each such128B line. Rest/prior line envelope alone23.172MB; adding Q,D,factors and topology gives34.368MB before contact/inertia/old-Q etc. This invalidates the former dense-payload fit assumption for this strided binary, without claiming each miss has been causally assigned.",
    limits=[
        "Source-referenced line envelope is not an exact compiler-gated resident cache set or a measured eviction trace; topology estimate includes padding.",
        "The graph range still shares the graphics GPU and uses unlocked clocks/cache; L2 population closure and DRAM-vs-miss differences limit precision.",
        "No compact8world storage kernel was compiled or tested; only the saved8world logical tile with32world strides.",
        "Only current fixture cache hypothesis tested, not a scene-agnostic coefficient model or physical penetration/grasp success.",
        "Low issue and short grid show ideal full-utilization assumptions are unmet; sample percentages are not wall-time decomposition.",
        "Timing includes fixed-Q local only, no DAT/apply/dual/detection/integration. No physical substep throughput claim.",
    ],
)
Path("results/direct8-cache-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result[k] for k in (
    "cache", "range_ms", "per_sweep_DRAM_read_MB", "per_sweep_DRAM_write_MB",
    "per_sweep_L2_read_request_MB", "dram_GBps", "dram_peak_percent",
    "per_world_sweep_flops", "prior_per_world_flop_estimate_relative_error",
    "range_basic_FP_TFLOPs", "range_observed_clock_FP_peak_percent",
    "issue_active_percent", "eligible_warps_per_scheduler",
    "line_envelope_subset_total_MB", "original_dense_payload_core_MB",
)}, indent=2))
