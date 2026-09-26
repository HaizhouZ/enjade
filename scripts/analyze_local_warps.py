"""Read existing NCU reports; no simulation or GPU work is launched."""

import sys
import collections
import json
import csv
import hashlib
import argparse
from pathlib import Path

sys.path.insert(0, "/opt/nvidia/nsight-compute/2025.3.1/extras/python")
import ncu_report as n


def group(file, line):
    if not file.endswith("tvm_kernels.cu"):
        return (
            "reduction/helpers"
            if file.endswith(("reduce.h", "sm_30_intrinsics.hpp", "common.h"))
            else "math/helpers"
        )
    if line < 133:
        return "setup"
    if line < 262:
        return "membrane"
    if line < 451:
        return "bending"
    if line < 618:
        return "tet"
    if line < 629:
        return "material reduction"
    if line < 779:
        return "contact"
    if line < 786:
        return "contact reduction"
    return "inertia/solve/store"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, default=Path("results/local-warp-audit"))
parser.add_argument(
    "--output", type=Path, default=Path("results/local-warp-source-analysis.json")
)
parser.add_argument(
    "--compact", type=Path, default=Path("docs/records/local-warp-audit.json")
)
args = parser.parse_args()
allrows = {}
compact = {}
metric_keys = [
    "gpu__time_duration.sum",
    "launch__registers_per_thread",
    "launch__registers_per_thread_allocated",
    "launch__occupancy_limit_registers",
    "sm__maximum_warps_per_active_cycle_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warps_active.avg.per_cycle_active",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "smsp__thread_inst_executed_pred_on_per_inst_executed.ratio",
    "smsp__average_warps_active_per_inst_executed.ratio",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_membar_per_issue_active.ratio",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "memory_l2_theoretical_sectors_global",
    "memory_l2_theoretical_sectors_global_ideal",
]

for tag in ["w1-c0", "w8-c0", "w8-c1", "w8-c7"]:
    source = (args.input / f"{tag}-source.cu").read_text()
    source_lines = source.splitlines()
    # Reject a different generated kernel instead of silently misclassifying PCs.
    markers = {
        133: "for (int step =",
        262: "for (int step_1 =",
        451: "for (int step_2 =",
        618: "for (int i_20 =",
        629: "int v_3 = vertex_ids[0]",
        779: "}",
        786: "threadIdx.x) % 8) == 0",
    }
    for line, marker in markers.items():
        assert marker in source_lines[line - 1], (tag, line, marker)
    with (args.input / f"{tag}-raw.csv").open() as f:
        raw = list(csv.DictReader(f))[-1]
    hardware = {key: float(raw[key]) for key in metric_keys}
    rep = n.load_report(str(args.input / f"{tag}.ncu-rep"))
    a = rep.range_by_idx(0).action_by_idx(0)
    groups = collections.defaultdict(lambda: collections.Counter())
    lines = collections.defaultdict(lambda: collections.Counter())
    opcodes = collections.Counter()
    names = [
        "inst_executed",
        "thread_inst_executed_true",
        "memory_l2_theoretical_sectors_global",
        "memory_l2_theoretical_sectors_global_ideal",
        "smsp__pcsamp_warps_issue_stalled_long_scoreboard",
    ]
    for name in names:
        m = a.metric_by_name(name)
        c = m.correlation_ids()
        for i in range(m.num_instances()):
            pc = c.as_uint64(i)
            v = m.as_uint64(i)
            si = a.source_info(pc)
            file, line = (si.file_name(), si.line()) if si else ("unknown", 0)
            groups[group(file, line)][name] += v
            lines[(file.split("/")[-1], line)][name] += v
            if name == "inst_executed":
                tokens = a.sass_by_pc(pc).strip().split()
                op = tokens[1] if tokens[0].startswith("@") else tokens[0]
                opcodes[op] += v
    for key, g in groups.items():
        g["effective_lanes"] = g["thread_inst_executed_true"] / max(
            1, g["inst_executed"]
        )
        g["instruction_pct"] = (
            100 * g["inst_executed"] / a.metric_by_name("inst_executed").as_uint64()
        )
        g["long_scoreboard_sample_pct"] = (
            100 * g[names[-1]] / max(1, a.metric_by_name(names[-1]).as_uint64())
        )
        g["excess_sectors"] = g[names[2]] - g[names[3]]

    stalls = {
        k.removeprefix("smsp__pcsamp_warps_issue_stalled_"): a.metric_by_name(
            k
        ).as_uint64()
        for k in a.metric_names()
        if k.startswith("smsp__pcsamp_warps_issue_stalled_")
        and not k.endswith("_not_issued")
    }

    allrows[tag] = dict(
        groups=groups,
        opcodes=opcodes,
        stall_samples=stalls,
        lines=[
            dict(file=f, line=line, **v)
            for (f, line), v in sorted(
                lines.items(), key=lambda x: x[1][names[-1]], reverse=True
            )
        ],
    )
    compact[tag] = dict(
        hardware=hardware,
        groups=groups,
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        setup=json.loads((args.input / f"{tag}-source.json").read_text()),
        top_long_scoreboard_lines=allrows[tag]["lines"][:12],
    )
    print(
        f"{tag}: {hardware['gpu__time_duration.sum'] / 1000:.3f} us, "
        f"{hardware['smsp__issue_active.avg.pct_of_peak_sustained_active']:.2f}% issue active"
    )
args.output.write_text(json.dumps(allrows, indent=2) + "\n")
args.compact.write_text(
    json.dumps(
        dict(
            scope="Original local, native frame110 color-entry states; NCU kernel replay. Colors zero-based. No algorithm changes.",
            caveats=[
                "Source groups are instruction counts and PC samples, not component timings.",
                "Excess theoretical sectors are coalescing estimates, not measured wasted DRAM bytes.",
                "Clock/cache control disabled; these are profiler durations, not graph latency.",
                "Compiler temporary source disappeared; exact generated source was exported separately.",
            ],
            cases=compact,
        ),
        indent=2,
    )
    + "\n"
)
