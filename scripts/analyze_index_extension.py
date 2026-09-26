"""Focused assembly lookahead accounting; stall shares are not elapsed time."""

import argparse
import json
import hashlib
from pathlib import Path
import ncu_report

root = Path(__file__).resolve().parents[1]
metrics = [
    "gpu__time_duration.sum",
    "sm__cycles_elapsed.avg.per_second",
    "smsp__inst_issued.sum",
    "smsp__cycles_elapsed.sum",
    "smsp__cycles_active.sum",
    "smsp__issue_active.sum",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__warps_active.avg.per_cycle_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "lts__t_sectors_srcunit_tex_op_read.sum",
    "dram__bytes_read.sum",
]
parser = argparse.ArgumentParser()
parser.add_argument(
    "--extension",
    choices=("complete-v2", "payload-v1", "payload", "payload-early"),
    default="complete-v2",
)
args = parser.parse_args()
archived = args.extension == "complete-v2"
prefix = "index-pipeline-extension-" + ("complete" if archived else args.extension)
tag = "-audit" if archived else "-current-audit"
result = {}
# This capture is bound to the archived v2 binary; never relabel it as v3.
for label in ("global", "table"):
    captured = json.loads(
        (root / f"results/{prefix}-{label}{tag}-input.json").read_text()
    )
    resource = captured["resources"]["baseline" if label == "global" else "local"]
    mode = (
        "lookahead"
        if label == "global"
        else ("full-v2" if archived else args.extension)
    )
    for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
        assert (
            hashlib.sha256(
                (root / f"results/index-pipeline-{mode}.{ext}").read_bytes()
            ).hexdigest()
            == resource[key]
        ), "Profile and current artifact differ"
    r = ncu_report.load_report(
        str(root / f"results/{prefix}-{label}{tag}.ncu-rep")
    ).range_by_idx(0)
    assert r.num_actions() == 1
    action = r.action_by_idx(0)
    row = {name: action.metric_by_name(name).as_double() for name in metrics}
    elapsed, active, issued = (
        row[k]
        for k in (
            "smsp__cycles_elapsed.sum",
            "smsp__cycles_active.sum",
            "smsp__issue_active.sum",
        )
    )
    row["empty_pct"] = 100 * (elapsed - active) / elapsed
    row["resident_without_issue_pct"] = 100 * (active - issued) / elapsed
    row["issue_pct"] = 100 * issued / elapsed
    row["sweep_us"] = row["gpu__time_duration.sum"] / 50 / 1000
    row["warp_instructions_per_sweep"] = row["smsp__inst_issued.sum"] / 50
    row["L2_read_MB_per_sweep"] = (
        row["lts__t_sectors_srcunit_tex_op_read.sum"] * 32 / 50 / 1e6
    )
    row["global_read_MB_per_sweep"] = (
        row["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"] * 32 / 50 / 1e6
    )
    result[label] = row
(
    root
    / (
        "results/index-pipeline-extension-analysis.json"
        if archived
        else f"results/{prefix}-analysis.json"
    )
).write_text(json.dumps(result, indent=2) + "\n")
for label, row in result.items():
    print(label, json.dumps(row))
