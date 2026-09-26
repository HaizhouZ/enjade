"""Summarize verified direct-local binaries and bounded GPU evidence."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re


def read_counters(path):
    units, raw = list(csv.DictReader(Path(path).open()))
    scales = {
        "ms": 1e-3,
        "us": 1e-6,
        "Ghz": 1e9,
        "Mbyte": 1e6,
        "inst": 1,
        "%": 1,
        "warp": 1,
    }

    def value(key):
        return float(raw[key]) * scales[units[key]]

    flops = sum(
        factor * value(f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum")
        for op, factor in (("fadd", 1), ("fmul", 1), ("ffma", 2))
    )
    seconds = value("gpu__time_duration.sum")
    clock = value("sm__cycles_elapsed.avg.per_second")
    issued = value("smsp__inst_issued.sum")
    traffic = sum(value(f"dram__bytes_{op}.sum") for op in ("read", "write"))
    return dict(
        raw=raw,
        units=units,
        ms=seconds * 1e3,
        flops=flops,
        TFLOPs=flops / seconds / 1e12,
        observed_clock_peak_fraction=flops / seconds / (24 * 128 * 2 * clock),
        issued_warp_instructions=issued,
        dram_MB=traffic / 1e6,
        dram_GBps=traffic / seconds / 1e9,
        ideal_issue_mix_peak_fraction=flops / issued / 64,
        active_warps=value("smsp__warps_active.avg.per_cycle_active"),
        eligible_warps=value("smsp__warps_eligible.avg.per_cycle_active"),
        issue_percent=value("smsp__issue_active.avg.pct_of_peak_sustained_active"),
        long_scoreboard_percent=value(
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
        ),
        barrier_percent=value("smsp__warp_issue_stalled_barrier_per_warp_active.pct"),
    )


check = json.loads(Path("results/direct-check-256.json").read_text())
branch = json.loads(Path("results/direct-positive-damping-check-256.json").read_text())
static_sites = {}
for precision in ("fp32", "fp16"):
    prefix = f"results/storage-direct-{precision}"
    for ext, key in ((".cu", "source_sha256"), (".cubin", "cubin_sha256")):
        assert (
            hashlib.sha256(Path(prefix + ext).read_bytes()).hexdigest()
            == check["resources"]["direct-" + precision][key]
        )
    static_sites[precision] = dict(
        Counter(
            re.findall(
                r"\b(?:LDG|STG|LDS|STS|BAR|LDL|STL)[A-Z.0-9]*",
                Path(prefix + ".sass").read_text(),
            )
        )
    )

counts = {
    precision: read_counters(f"results/direct-{precision}-pipeline-256-c0-focused.csv")
    for precision in ("fp32", "fp16")
}
prior = read_counters("results/storage-pipeline-256-c0.csv")
medians = check["median_ms"]
result = dict(
    check=check,
    positive_tet_damping_check=branch,
    counter_scope="Each precision: one color0, four application replay/file-buffer passes, same saved binary; no kernel backup. Clocks/cache uncontrolled; use paired graph samples for timing comparisons.",
    counters=counts,
    same_encoding_fp16_counter_change=dict(
        prior=prior,
        issued_reduction=1
        - counts["fp16"]["issued_warp_instructions"]
        / prior["issued_warp_instructions"],
        dram_reduction=1 - counts["fp16"]["dram_MB"] / prior["dram_MB"],
    ),
    local_time_reduction=dict(
        fp32_vs_original=1 - medians["direct-fp32"] / medians["original"],
        fp32_vs_compressed=1 - medians["direct-fp32"] / medians["fp32"],
        fp16_vs_compressed=1 - medians["direct-fp16"] / medians["fp16"],
    ),
    static_memory_instruction_sites=static_sites,
    static_count_limit="Static sites establish generated instruction widths and no shared/local accesses; they are not executed instruction counts.",
    adoption=False,
    remaining=[
        "Half-peak and end-to-end 50-sweep throughput targets remain unmet; no full dynamics or runtime integration.",
        "113/118 registers miss 96/80 goal; all direct variants permit four resident blocks, not five or six.",
        "FP16 matches same encoding but still fails original-FP32 quality gate.",
        "Material/topology preparation requires explicit caller rebuild; automated runtime invalidation remains open.",
        "Most coordinate/geometry accesses remain scalar; int32 descriptors do not imply all emitted pointer arithmetic is 32-bit.",
        "Vector coefficients reduce static load sites but show no isolated timing benefit versus scalar direct control.",
        "No isolated causal speed attribution among invariant preparation, direct loads, descriptors and geometry scheduling.",
    ],
)
Path("results/direct-summary.json").write_text(json.dumps(result, indent=2) + "\n")
record = Path("docs/records/world-pack-results.json")
doc = json.loads(record.read_text())
doc["direct_material_experiment"] = result
record.write_text(json.dumps(doc, indent=2) + "\n")
print(
    json.dumps(
        dict(
            times=medians,
            reductions=result["local_time_reduction"],
            counters={
                p: {k: v for k, v in c.items() if k not in ("raw", "units")}
                for p, c in counts.items()
            },
        ),
        indent=2,
    )
)
