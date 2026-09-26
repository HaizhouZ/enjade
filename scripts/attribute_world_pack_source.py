"""Read-only per-PC attribution and topology address counting; no CPU solver.

Run with PYTHONPATH=src:/opt/nvidia/nsight-compute/2025.3.1/extras/python.
Source regions are pinned to the profiled generated-source SHA. Source correlation
is not exclusive execution-time attribution. Requested sectors are not DRAM bytes.
"""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import ncu_report
import numpy as np

from vertex_lab.world_pack_plan import topology_plan

SOURCE = Path("results/world-pack-packed-1024.cu")
SHA = "beeb19bcc0d13d3185b09f2318032ed45d43daab86f3316393bcc4d1119e9211"
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SHA
source = SOURCE.read_text().splitlines()
report = ncu_report.load_report("results/world-pack-source-256-c0.ncu-rep")
action = report.range_by_idx(0).action_by_idx(0)
metrics = (
    "inst_executed", "thread_inst_executed_true",
    "memory_l2_theoretical_sectors_global",
    "memory_l2_theoretical_sectors_global_ideal", "memory_access_size_type",
)
by_pc = {}
for name in metrics:
    metric = action.metric_by_name(name)
    ids = metric.correlation_ids()
    for index in range(metric.num_instances()):
        pc = ids.as_uint64(index)
        if pc not in by_pc:
            info = action.source_info(pc)
            by_pc[pc] = dict(
                pc=pc, sass=action.sass_by_pc(pc).strip(),
                file=info.file_name() if info else "",
                line=info.line() if info else 0,
            )
        by_pc[pc][name] = metric.as_uint64(index)
rows = sorted(by_pc.values(), key=lambda row: row["pc"])
base = rows[0]["pc"]


def stage(row):
    offset = row["pc"] - base
    # nvdisasm function symbols, not the misleading inherited final source line.
    if offset >= 0x12500:
        return "division_library_slowpath"
    if offset >= 0x12390:
        return "sqrt_library_slowpath"
    if offset >= 0x12020:
        return "reciprocal_library_slowpath"
    if not row["file"].endswith("tvm_kernels.cu"):
        return "copy_helper_unassigned"
    for boundary, name in (
        (161, "setup"), (726, "membrane"), (1306, "bending"),
        (1744, "tet"), (1880, "contact"), (1918, "inertia_solve_output"),
    ):
        if row["line"] < boundary:
            return name
    raise ValueError(row)


def opcode(row):
    words = row["sass"].split()
    return words[1 if words[0].startswith("@") else 0].split(".")[0]


def op_category(op):
    if op in ("FADD", "FMUL", "FFMA"):
        return "basic_fp"
    if op in ("LEA", "IMAD", "IADD3"):
        return "integer_arithmetic_including_addresses"
    if op in ("SHF", "LOP3", "ISETP", "SEL", "PLOP3", "P2R", "R2P"):
        return "integer_bit_predicate"
    if op in ("MOV", "UMOV", "CS2R", "S2R", "ULDC"):
        return "moves_and_register_reads"
    if op in ("BRA", "BSSY", "BSYNC", "CALL", "RET", "EXIT"):
        return "control"
    if op in ("LDG", "STG", "LDGSTS"):
        return "global_memory"
    if op in ("LDS", "STS"):
        return "shared_memory"
    if op in ("BAR", "DEPBAR", "LDGDEPBAR"):
        return "buffer_synchronization"
    return "other_including_special_math"


def memory_group(row, text, op):
    line = row["line"]
    if op == "STG":
        return "factor_reset" if line == 157 else "D_write"
    if op == "LDGSTS":
        return "material_neighbor_Q"
    if op != "LDG":
        return ""
    if "numeric[" in text:
        return stage(row) + "_numeric_prefetch"
    if re.match(r"float dt(?:_\d+)? =|invdt2 =", text):
        return "dt_reloads"
    if 1744 <= line < 1880:
        # Includes one compiler-hoisted load correlated with pointer setup1750.
        return "contact_inputs_and_CSR"
    if "corners[" in text or any(x in text for x in ("Neighbors[", "Entries[", "Jobs[", "Ranges[")):
        return "shared_topology_descriptors"
    if 1306 <= line < 1744:
        return "tet_prior_state"
    return {
        146: "flags_and_initial_mass", 149: "center_Q", 1880: "mass_reload",
        1884: "inertia", 1906: "D_read",
    }.get(line, "unassigned")


stages, categories, ops = defaultdict(Counter), Counter(), Counter()
memory, lines = defaultdict(Counter), defaultdict(Counter)
for row in rows:
    line = row["line"]
    text = source[line - 1].strip() if row["file"].endswith("tvm_kernels.cu") else ""
    op = opcode(row)
    row.update(offset=hex(row["pc"] - base), stage=stage(row), opcode=op,
               category=op_category(op), source=text)
    count = row.get("inst_executed", 0)
    fp = row.get("thread_inst_executed_true", 0) * {"FADD": 1, "FMUL": 1, "FFMA": 2}.get(op, 0)
    stages[row["stage"]]["warp_instructions"] += count
    stages[row["stage"]]["basic_fp_operations"] += fp
    categories[row["category"]] += count
    ops[op] += count
    if text and row["pc"] - base < 0x12020:
        lines[line]["warp_instructions"] += count
    group = memory_group(row, text, op)
    row["memory_group"] = group
    if group:
        memory[group]["warp_instructions"] += count
        memory[group]["active_thread_payload_bytes"] += row.get("thread_inst_executed_true", 0) * row.get("memory_access_size_type", 0) // 8
        memory[group]["requested_sector_bytes"] += row.get("memory_l2_theoretical_sectors_global", 0) * 32
        memory[group]["ideal_sector_bytes"] += row.get("memory_l2_theoretical_sectors_global_ideal", 0) * 32

total = sum(categories.values())
assert total == 85_967_080
assert sum(s["basic_fp_operations"] for s in stages.values()) == 1_593_061_632
assert "unassigned" not in memory
assert sum(x["requested_sector_bytes"] for x in memory.values()) == 14_734_864 * 32
read_sector_bytes = sum(v["requested_sector_bytes"] for k, v in memory.items() if k not in ("factor_reset", "D_write"))
assert read_sector_bytes == 14_439_664 * 32  # matches preceding hardware L1-load count
assert all(row.get("memory_l2_theoretical_sectors_global", 0) == row.get("memory_l2_theoretical_sectors_global_ideal", 0) for row in rows)
for val in stages.values():
    val["instruction_percent"] = 100 * val["warp_instructions"] / total

hot_regions = defaultdict(Counter)
corner_ranges = ((248, 267), (510, 529), (814, 833), (1083, 1102), (1372, 1393), (1577, 1596))
for row in rows:
    if row["pc"] - base >= 0x12020 or not row["file"].endswith("tvm_kernels.cu"):
        continue
    labels = []
    if "tl::cp_async_gs" in row["source"]:
        labels.append("coordinate_copy_source_lines")
    if "atan2f(" in row["source"]:
        labels.append("atan2_source_lines")
    if any(lo <= row["line"] <= hi for lo, hi in corner_ranges):
        labels.append("corner_reconstruction_source_lines")
    for label in labels:
        hot_regions[label][row["category"]] += row.get("inst_executed", 0)

# Only address/index counting. Worlds retain distinct addresses even though this
# fixture repeats a state; no merging by equal floating-point values.
p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
jobs, ranges, entries, neighbors = topology_plan(p)
address_counts = {}
all_neighbors = []
for kind, name in enumerate(("membrane", "bending", "tet")):
    packets = np.concatenate([np.arange(int(a), int(b)) for a, b in ranges[0, :, kind]])
    records = entries[packets]
    valid = records >= 0
    degree, width = (3, 4, 4)[kind], (11, 6, 12)[kind]
    ids = records[valid] // degree
    count = int(valid.sum())
    needed_neighbors = []
    for index, packet in enumerate(packets):
        needed_neighbors.extend(neighbors[packet, :degree - 1, valid[index]].ravel().tolist())
        assert np.all(neighbors[packet, :, ~valid[index]] == 0)
        if kind == 0:
            assert np.all(neighbors[packet, 2] == 0)
    all_neighbors.extend(needed_neighbors)
    address_counts[name] = dict(
        valid_incidences=count, padded_slots=int(valid.size), unique_elements=len(np.unique(ids)),
        numeric_prefetch_bytes=count * width * 4 * 256,
        unique_numeric_address_payload_bytes=len(np.unique(ids)) * width * 4 * 256,
        scheduled_coordinate_bytes=int(valid.size) * 9 * 4 * 256,
        padded_coordinate_bytes=int((~valid).sum()) * 9 * 4 * 256,
        unused_membrane_neighbor_bytes=count * 3 * 4 * 256 if kind == 0 else 0,
        distinct_used_neighbor_vertices=len(np.unique(needed_neighbors)),
    )
    assert address_counts[name]["numeric_prefetch_bytes"] == memory[name + "_numeric_prefetch"]["active_thread_payload_bytes"]
unique_neighbors = len(np.unique(all_neighbors))
unique_numeric = sum(x["unique_numeric_address_payload_bytes"] for x in address_counts.values())
logical_numeric = sum(x["numeric_prefetch_bytes"] for x in address_counts.values())
numeric_group = [value for key, value in memory.items() if key.endswith("_numeric_prefetch")]
assert logical_numeric == sum(x["requested_sector_bytes"] for x in numeric_group)

result = dict(
    scope="256 independent-address replicated native110 worlds, color0; original cached local; one source-counter application pass; no timing claim",
    source_sha256=SHA, total_warp_instructions=total, stages=dict(stages),
    categories=dict(categories), opcodes=dict(ops), memory=dict(memory),
    hot_source_regions=dict(hot_regions),
    requested_read_sector_bytes=read_sector_bytes,
    source_regions="Generated-source lines; inline copy helpers unassigned; out-of-line math separated by function PC ranges",
    top_source_lines=[dict(line=line, **counts, source=source[line - 1].strip()) for line, counts in sorted(lines.items(), key=lambda item: -item[1]["warp_instructions"])[:20]],
    address_counting=dict(
        by_material=address_counts, numeric_logical_bytes=logical_numeric,
        numeric_unique_address_payload_bytes=unique_numeric,
        numeric_within_world_repeat_bytes=logical_numeric - unique_numeric,
        used_neighbor_unique_payload_bytes=unique_neighbors * 3 * 4 * 256,
        used_neighbor_distinct_vertices=unique_neighbors,
        unused_or_padded_coordinate_bytes=sum(x["padded_coordinate_bytes"] + x["unused_membrane_neighbor_bytes"] for x in address_counts.values()),
    ),
    limitations=[
        "Per-PC sectors are theoretical coalesced requests, not L2 misses or DRAM bytes; prior hardware L1 total agrees exactly.",
        "Compiler source-line attribution can move instructions; category integer is not synonymous with removable addressing.",
        "Unique-address payload describes current prefetched records, not a proved constitutive minimum or cold DRAM bound.",
        "Independent worlds cannot share numerical values; no coordinate/prior reuse across changed state versions.",
        "Instruction shares are not time shares; instrumentation timing is not used.",
    ],
)
Path("results/world-pack-source-instructions.json").write_text(json.dumps(rows, indent=2) + "\n")
with Path("results/world-pack-source-instructions.csv").open("w") as stream:
    fields = ["offset", "stage", "category", "line", "sass", "inst_executed", "thread_inst_executed_true", "memory_group", "memory_l2_theoretical_sectors_global", "source"]
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
Path("results/world-pack-source-attribution.json").write_text(json.dumps(result, indent=2) + "\n")
record = Path("docs/records/world-pack-results.json")
saved = json.loads(record.read_text())
saved["source_attribution"] = result
record.write_text(json.dumps(saved, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("stages", "categories", "memory", "address_counting")}, indent=2))
