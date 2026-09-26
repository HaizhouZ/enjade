"""Join native PC samples with reviewed load-to-consumer SASS windows.

Static window sizes are instructions, not cycles. Samples locate exposed
dependencies, not individual load latency or recoverable wall time.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import ncu_report


check = json.loads(Path("results/direct8-storage-check.json").read_text())
inp = json.loads(Path("results/direct8-storage-pack8-pc-input.json").read_text())
for key in ("fixture_sha256", "metadata", "resources", "grid"):
    assert check[key] == inp[key]
for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
    path = Path(f"results/storage-pack8-directw8-fp32.{ext}")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == inp["resources"]["pack8"][key]

sass = Path("results/direct8-storage-sass.txt").read_text().split(".text.main_kernel:", 1)[1]
instructions = {}
for match in re.finditer(r"/\*([0-9a-f]{4,})\*/\s+((?:@!?P\d+\s+)?[A-Z][^;]*);", sass):
    pc = int(match[1], 16)
    text = match[2].strip()
    words = text.split()
    opcode = words[1 if words[0].startswith("@") else 0].split(".")[0]
    assert pc not in instructions
    instructions[pc] = dict(pc=hex(pc), sass=text, opcode=opcode)

report = ncu_report.load_report("results/direct8-storage-native-pc.ncu-rep").range_by_idx(0)
assert report.num_actions() == 8
rows, totals, colors = {}, Counter(), []
prefix = "smsp__pcsamp_warps_issue_stalled_"
for color in range(8):
    action = report.action_by_idx(color)
    base = action.metric_by_name("launch__function_pcs").as_uint64(0)
    color_totals = Counter()
    for name in action.metric_names():
        if not name.startswith(prefix):
            continue
        key = name.removeprefix(prefix)
        metric = action.metric_by_name(name)
        ids = metric.correlation_ids()
        for i in range(metric.num_instances()):
            pc = ids.as_uint64(i)
            offset = pc - base
            value = metric.as_uint64(i)
            if offset not in rows:
                text = action.sass_by_pc(pc).strip()
                info = action.source_info(pc)
                rows[offset] = dict(pc=hex(offset), sass=text, line=info.line() if info else 0, samples={})
            counts = rows[offset]["samples"]
            counts[key] = counts.get(key, 0) + value
            totals[key] += value
            color_totals[key] += value
    colors.append(dict(color=color, totals=dict(color_totals)))


def window(start, end):
    span = [instructions[p] for p in sorted(instructions) if start <= p <= end]
    ops = Counter(row["opcode"] for row in span)
    return dict(start=hex(start), end=hex(end), static_instructions=len(span),
                basic_FP_instructions=sum(ops[k] for k in ("FADD", "FMUL", "FFMA")),
                opcodes=dict(ops), instructions=span)


# Review direct register producers, including packed64bit material R10/R11.
# No claim that the shared scoreboard barrier waits solely on this producer.
specs = [
    ("bending_element_validity", 0x22a0, 0x22b0, "R70"),
    ("bending_descriptor_to_material_ID_address", 0x22d0, 0x2350, "R10"),
    ("bending_material_ID_to_dictionary_address", 0x2390, 0x23a0, "R11"),
    ("bending_material_coefficient_to_damping_gate", 0x23d0, 0x2400, "R11"),
    ("membrane_material_ID_to_dictionary_address", 0x700, 0x710, "R8"),
    ("membrane_geometry_to_deformation", 0xb90, 0xc40, "R46"),
    ("bending_neighbor_Q_to_edge", 0x2810, 0x28f0, "R81"),
    ("bending_prior_offset_to_prior_address", 0x2410, 0x2710, "R60"),
]
edges = []
for name, producer, consumer, register in specs:
    assert instructions[producer]["opcode"] == "LDG"
    assert re.search(rf"\b{register}\b", instructions[consumer]["sass"])
    # Confirm sampled consumer is the exact opcode/register instruction.
    def normalized(text):
        return re.sub(r"\s+", " ", text.replace(".reuse", ""))

    assert normalized(rows[consumer]["sass"]) == normalized(instructions[consumer]["sass"]), hex(consumer)
    middle = window(producer + 16, consumer - 16)
    counts = rows[consumer]["samples"]
    edges.append(dict(
        name=name, producer=instructions[producer], consumer=rows[consumer], register=register,
        intervening=middle,
        long_scoreboard_sample_percent=100 * counts.get("long_scoreboard", 0) / totals["long_scoreboard"],
        no_issue_long_scoreboard_sample_percent=100 * counts.get("long_scoreboard_not_issued", 0) / totals["long_scoreboard_not_issued"],
    ))

spans = dict(
    membrane_main_body=window(0xbd0, 0x2080),
    bending_main_body=window(0x28f0, 0x3ea0),
    membrane_accumulation_tail=window(0x1fc0, 0x2070),
    bending_accumulation_tail=window(0x3df0, 0x3ea0),
)
for span in spans.values():
    assert span["opcodes"].get("LDG", 0) == 0

result = dict(
    report="results/direct8-storage-native-pc.ncu-rep", source_and_binary=inp["resources"]["pack8"],
    capture="Eight warmed local colors, native PC sampling, three application passes; no kernel modification/JIT/CPU physics.",
    totals=dict(totals), colors=colors, edges=edges, computation_spans=spans,
    first_four_bending_consumers_no_issue_long_scoreboard_percent=sum(e["no_issue_long_scoreboard_sample_percent"] for e in edges[:4]),
    hot_consumers=sorted(rows.values(), key=lambda row: row["samples"].get("long_scoreboard_not_issued", 0), reverse=True)[:25],
    limits=[
        "Sample percentages use this capture's warp stall population, not wall time or the previous continuous-range43% statistic.",
        "Per-node profiling gaps may change cache/clock behavior; do not claim these are continuous-range cache rates or ns/load.",
        "SASS order counts intervening instruction opportunities, not independent execution cycles; other instructions may themselves wait or be predicated off.",
        "Reviewed register edges do not uniquely isolate a hardware scoreboard's load group; actual latency needs load completion measurement.",
        "Main-body static counts include alternate branch paths and exclude called slow-path helper instruction counts; they are not dynamic work per incidence.",
        "No next-incidence loads occur in the reviewed compute spans. This supports an unexploited overlap opportunity but proves no achievable speedup under register pressure.",
    ],
)
Path("results/direct8-pc-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print("Totals:", dict(totals))
for edge in edges:
    print(edge["name"], "instructions", edge["intervening"]["static_instructions"],
          "basic_FP", edge["intervening"]["basic_FP_instructions"],
          "no-issue LS sample%", round(edge["no_issue_long_scoreboard_sample_percent"], 2))
print("First four sample%:", result["first_four_bending_consumers_no_issue_long_scoreboard_percent"])
for name, span in spans.items():
    print(name, span["static_instructions"], span["basic_FP_instructions"])
