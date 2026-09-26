"""Offline attribution of cached counters and native PC samples; no GPU work.

Run with PYTHONPATH=/opt/nvidia/nsight-compute/2025.3.1/extras/python.
PC sample shares are not elapsed-time shares. Source phases are correlations,
not independently timed stages. Join relocated kernels by function-relative PC.
"""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import ncu_report

from local_counter_metrics import counters


SOURCE = Path("results/storage-directrecords-fp32.cu")
HASHES = {
    str(SOURCE): "cf373a085a9dade86533d0b3c5c1e5ecf84e0543788d341f0723784a068d8a0b",
    "results/storage-directrecords-fp32.cubin":
        "bd9683e9309ee02d09b96f650a1f8b262cd83fc6e3c45994a26f5795ce9704dc",
}
for path, sha in HASHES.items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
source = SOURCE.read_text().splitlines()
focused = "results/direct-records-fp32-pipeline-256-c0-focused.ncu-rep"
native = "results/direct-records-native-pc-256-c0.ncu-rep"
focused_action = ncu_report.load_report(focused).range_by_idx(0).action_by_idx(0)
fp_thread_instructions = sum(
    focused_action.metric_by_name(
        f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum"
    ).as_uint64() for op in ("fadd", "fmul", "ffma")
)
rows = {}
totals = {}
prefix = "smsp__pcsamp_warps_issue_stalled_"
for path in (focused, native):
    action = ncu_report.load_report(path).range_by_idx(0).action_by_idx(0)
    base = action.metric_by_name("launch__function_pcs").as_uint64(0)
    names = ["inst_executed"] if path == focused else [
        n for n in action.metric_names() if n.startswith(prefix)
    ]
    for name in names:
        metric = action.metric_by_name(name)
        ids = metric.correlation_ids()
        key = name.removeprefix(prefix)
        total = 0
        for i in range(metric.num_instances()):
            pc = ids.as_uint64(i)
            offset = pc - base
            value = metric.as_uint64(i)
            info = action.source_info(pc)
            line = info.line() if info else 0
            sass = action.sass_by_pc(pc).strip()
            sass = re.sub(r"0x[0-9a-fA-F]+", lambda match: (
                hex(int(match[0], 16) - base)
                if base <= int(match[0], 16) < base + 0x10000 else match[0]
            ), sass)
            if offset in rows:
                assert rows[offset]["sass"] == sass, hex(offset)
            else:
                rows[offset] = dict(offset=hex(offset), line=line, sass=sass)
            rows[offset][key] = value
            total += value
        totals[key] = total


def phase(offset, line):
    if offset >= 0x8080:
        return "out_of_line_math_helpers"
    for boundary, label in ((162, "setup"), (410, "membrane"), (682, "bending"),
                            (899, "tet"), (1035, "contact_and_setup")):
        if line < boundary:
            return label
    return "inertia_solve_output"


def category(op):
    groups = {
        "basic_fp": {"FFMA", "FADD", "FMUL"},
        "integer_arithmetic_including_addresses": {"LEA", "IMAD", "IADD3", "ULEA", "UIMAD"},
        "bit_predicate_integer_select": {"ISETP", "LOP3", "SHF", "P2R", "PLOP3", "SEL"},
        "moves_register_reads": {"MOV", "CS2R", "S2R", "ULDC", "S2UR"},
        "control": {"BRA", "BSSY", "BSYNC", "CALL", "RET", "EXIT"},
        "global_memory": {"LDG", "STG"},
        "fp_compare_select_special_convert": {"FSETP", "FSEL", "MUFU", "FCHK", "FMNMX", "I2FP", "F2I"},
    }
    return next(key for key, ops in groups.items() if op in ops)


ops, categories, phases = Counter(), Counter(), defaultdict(Counter)
for offset, row in rows.items():
    words = row["sass"].split()
    op = words[1 if words[0].startswith("@") else 0].split(".")[0]
    row.update(opcode=op, category=category(op), phase=phase(offset, row["line"]))
    row["source"] = source[row["line"] - 1].strip() if 0 < row["line"] <= len(source) else ""
    count = row.get("inst_executed", 0)
    ops[op] += count
    categories[row["category"]] += count
    for key in ("inst_executed", "long_scoreboard", "long_scoreboard_not_issued", "wait_not_issued"):
        phases[row["phase"]][key] += row.get(key, 0)

# Manually reviewed direct register producers. Hardware scoreboard barriers can
# group multiple outstanding loads: these edges identify dependencies at the
# blocked PC, not a measurement of an individual load's latency/cache miss.
edges = {
    "material_id_to_dictionary_address": {0x920: [0x830], 0x24b0: [0x24a0], 0x41d0: [0x41b0]},
    "bending_prior_valid_to_conversion": {0x28d0: [0x2840]},
    "descriptor_to_active_gate": {0x6f0: [0x6b0], 0x23e0: [0x2390], 0x40f0: [0x40b0]},
    "membrane_neighbor_q_to_edge": {0xc50: [0xa60, 0xab0]},
}
reviewed = {}
for name, consumers in edges.items():
    reviewed[name] = dict(
        long_scoreboard=sum(rows[pc].get("long_scoreboard", 0) for pc in consumers),
        long_scoreboard_not_issued=sum(rows[pc].get("long_scoreboard_not_issued", 0) for pc in consumers),
        dependencies=[dict(consumer=rows[pc], producers=[rows[p] for p in producers])
                      for pc, producers in consumers.items()],
    )
    for producers in consumers.values():
        assert all(rows[p]["opcode"] == "LDG" for p in producers)

hw = counters(focused.replace(".ncu-rep", ".csv"))
full_lane_flops = 32 * (ops["FADD"] + ops["FMUL"] + 2 * ops["FFMA"])
assert totals["inst_executed"] == sum(ops.values()) == 66_946_712
assert hw["flops"] == 1_566_313_216
result = dict(
    scope="native110, 256 independent material worlds, grouped-record FP32 local, color0 only",
    source_and_binary_hashes=HASHES, reports=[focused, native],
    new_gpu_capture="native PC sampling, 3 application replay passes; sampling aggregates 2 passes",
    limits=["sample shares are not elapsed-time shares or predicted savings",
            "long scoreboard does not identify the cache level or prove a DRAM miss",
            "reviewed direct register edges do not uniquely isolate hardware barrier producer latency",
            "basic-FP lane ratio does not measure all instruction divergence",
            "one color, fixed-Q local only; not a complete sweep/substep attribution"],
    hardware_counters=hw, totals=totals, opcodes=dict(ops), categories=dict(categories),
    phases=dict(phases), basic_fp_full_lane_flops=full_lane_flops,
    basic_fp_flop_weighted_active_lane_percent=100 * hw["flops"] / full_lane_flops,
    basic_fp_active_lane_percent=100 * fp_thread_instructions / (32 * categories["basic_fp"]),
    reviewed_dependencies=reviewed,
    hot_long_scoreboard=sorted(rows.values(), key=lambda r: r.get("long_scoreboard", 0), reverse=True)[:30],
    hot_not_issued_wait=sorted(rows.values(), key=lambda r: r.get("wait_not_issued", 0), reverse=True)[:15],
)
Path("results/records-pc-attribution.json").write_text(json.dumps(result, indent=2) + "\n")
fields = sorted({k for row in rows.values() for k in row})
with Path("results/records-pc-attribution.csv").open("w") as handle:
    writer = csv.DictWriter(handle, fields)
    writer.writeheader()
    writer.writerows(rows[k] for k in sorted(rows))
print(json.dumps({k: result[k] for k in ("totals", "categories", "phases", "basic_fp_active_lane_percent")}, indent=2))
for name, data in reviewed.items():
    print(name, data["long_scoreboard"], data["long_scoreboard_not_issued"])
