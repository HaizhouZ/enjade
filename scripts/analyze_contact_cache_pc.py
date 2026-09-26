"""Native PC source attribution; sampling counts are not time shares."""

from collections import Counter
import json
from pathlib import Path
import ncu_report

root = Path(__file__).resolve().parents[1]
result = {}
rows = []
r = ncu_report.load_report(
    str(root / "results/contact-cache-native-pc.ncu-rep")
).range_by_idx(0)
assert r.num_actions() == 16
for idx in range(16):
    action = r.action_by_idx(idx)
    kind = "response" if idx % 2 == 0 else "local"
    source = root / f"results/contact-cache-{kind}.cu"
    lines = source.read_text().splitlines()
    if kind == "local":
        tokens = [
            ("  for (int window =", "initialization"),
            ("  for (int window_1 =", "membrane"),
            ("  for (int window_2 =", "bending"),
            ("  int vertex_1 =", "tet"),
            ("      mass =", "contact_gather_lhs"),
        ]
    else:
        tokens = [
            ("      float depth =", "input_gather"),
            ("      bool active =", "force_clamp"),
        ]
    boundaries = [
        (next(i + 1 for i, line_text in enumerate(lines) if token in line_text), phase)
        for token, phase in tokens
    ]
    metric = action.metric_by_name("smsp__pcsamp_warps_issue_stalled_long_scoreboard")
    ids = metric.correlation_ids()
    base = action.metric_by_name("launch__function_pcs").as_uint64(0)
    for j in range(metric.num_instances()):
        count = metric.as_uint64(j)
        if count == 0:
            continue
        pc = ids.as_uint64(j)
        info = action.source_info(pc)
        line = info.line() if info else 0
        file = info.file_name() if info else ""
        phase = (
            next(
                (phase for boundary, phase in boundaries if line < boundary),
                "inertia_solve_output"
                if kind == "local"
                else "lhs_coefficients_output",
            )
            if line > 0 and Path(file).name == source.name
            else "unmapped_or_helper"
        )
        rows.append(
            dict(
                kind=kind,
                color=idx // 2,
                pc=hex(pc - base),
                line=line,
                file=file,
                phase=phase,
                long_scoreboard_samples=int(count),
                sass=action.sass_by_pc(pc).strip(),
                source=lines[line - 1].strip()
                if Path(file).name == source.name and 0 < line <= len(lines)
                else "",
            )
        )
for kind in ["local", "response"]:
    selected = [x for x in rows if x["kind"] == kind]
    counts = Counter()
    for row in selected:
        counts[row["phase"]] += row["long_scoreboard_samples"]
    merged = {}
    for row in selected:
        key = row["pc"]
        if key not in merged:
            merged[key] = dict(row, total_long_scoreboard_samples=0)
        merged[key]["total_long_scoreboard_samples"] += row["long_scoreboard_samples"]
    result[kind] = dict(
        samples=sum(counts.values()),
        by_phase=dict(counts),
        hot=sorted(
            merged.values(),
            key=lambda r: r["total_long_scoreboard_samples"],
            reverse=True,
        )[:18],
    )
result["limits"] = (
    "Source-correlated blocked consumer PC samples, not independently timed phases or proof that the associated source load missed L2. Library/unmapped samples retained. Native saved numerical binaries, no timestamp instrumentation."
)
(root / "results/contact-cache-pc-analysis.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
for kind in ["local", "response"]:
    print(kind, result[kind]["by_phase"])
    for row in result[kind]["hot"][:10]:
        print(
            row["total_long_scoreboard_samples"],
            row["phase"],
            row["line"],
            row["sass"],
            row["source"],
        )
