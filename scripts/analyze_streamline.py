"""Summarize the bounded material-pipeline experiment, without rerunning GPU work."""

import csv
import hashlib
import json
from pathlib import Path


def counters(name):
    units, row = list(
        csv.DictReader(Path(f"results/{name}-pipeline-256-c0.csv").open())
    )
    scales = {"ms": 1e-3, "Ghz": 1e9, "Mbyte": 1e6, "inst": 1, "%": 1, "warp": 1}

    def value(key):
        return float(row[key]) * scales[units[key]]

    flops = sum(
        factor * value(f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum")
        for op, factor in (("fadd", 1), ("fmul", 1), ("ffma", 2))
    )
    seconds = value("gpu__time_duration.sum")
    clock = value("sm__cycles_elapsed.avg.per_second")
    return dict(
        flops=flops,
        ms=seconds * 1e3,
        TFLOPs=flops / seconds / 1e12,
        observed_clock_peak_fraction=flops / seconds / (24 * 128 * 2 * clock),
        issued_warp_instructions=value("smsp__inst_issued.sum"),
        dram_MB=sum(value(f"dram__bytes_{op}.sum") for op in ("read", "write")) / 1e6,
        active_warps=value("smsp__warps_active.avg.per_cycle_active"),
        eligible_warps=value("smsp__warps_eligible.avg.per_cycle_active"),
        issue_percent=value("smsp__issue_active.avg.pct_of_peak_sustained_active"),
        stalls_percent={
            key: value(f"smsp__warp_issue_stalled_{key}_per_warp_active.pct")
            for key in ("long_scoreboard", "short_scoreboard", "wait", "barrier")
        },
    )


check = json.loads(Path("results/streamline-check-256.json").read_text())
for precision in ("fp16", "fp32"):
    source = Path(f"results/storage-streamline-{precision}.cu").read_bytes()
    assert hashlib.sha256(source).hexdigest() == check["resources"][
        "stream-" + precision
    ]["source_sha256"]
result = dict(
    scope="256 worlds; eight fixed-Q local colors timed. One local/DAT/apply sweep checked. Material pipeline only; no full-substep throughput claim.",
    check=check,
    counters={name: counters(name) for name in ("storage", "streamline")},
    timing_limit="Counters are separate multi-pass application-replay color0 captures with unlocked clocks/cache, not paired timing. Use check.samples_ms for same-session eight-color comparisons.",
    rejected_codegen=[
        dict(
            variant="drain current coordinates/numbers before reusing one payload buffer",
            shared_bytes=11520,
            registers=163,
            stack_bytes=40,
            gpu_executed=False,
            reason="Earlier drain lengthens current FP32 lifetime across producers; register/local-storage gate fails.",
        ),
        dict(
            variant="buffered payload with per-channel material-ID fragment",
            gpu_executed=False,
            reason="TileLang layout inference rejects versioned fragment access: non-zero fragment index within T.Parallel.",
        ),
    ],
    remaining=[
        "No measured material-pipeline throughput gain; <=128-register gate missed for FP16, residency not improved for either precision.",
        "Contact staging/workspace reuse and direct compact-prior preparation not implemented; material-stage gate remains open.",
        "Existing FP16-vs-original precision failure remains. Same-encoding agreement is not original-physics acceptance.",
        "Native110 does not exercise positive tet damping, all topology/contact branch transitions, or long dynamics.",
    ],
)
Path("results/streamline-summary.json").write_text(json.dumps(result, indent=2) + "\n")
records = Path("docs/records/world-pack-results.json")
document = json.loads(records.read_text())
document["streamline_material_experiment"] = result
records.write_text(json.dumps(document, indent=2) + "\n")
print(json.dumps({"timings_ms": check["median_ms"], "counters": result["counters"]}, indent=2))
