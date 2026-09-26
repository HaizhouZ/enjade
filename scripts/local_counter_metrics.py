"""Read one Nsight raw CSV capture; normalize metrics to SI units."""

import csv
from pathlib import Path


def counters(path):
    units, raw = list(csv.DictReader(Path(path).open()))
    scales = {
        "us": 1e-6,
        "ms": 1e-3,
        "Ghz": 1e9,
        "Mbyte": 1e6,
        "inst": 1,
        "%": 1,
        "warp": 1,
    }

    def value(key):
        return float(raw[key]) * scales[units[key]]

    elapsed = value("gpu__time_duration.sum")
    clock = value("sm__cycles_elapsed.avg.per_second")
    flops = sum(
        f * value(f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum")
        for op, f in (("fadd", 1), ("fmul", 1), ("ffma", 2))
    )
    return dict(
        ms=elapsed * 1e3,
        flops=flops,
        TFLOPs=flops / elapsed / 1e12,
        peak_percent=100 * flops / elapsed / (24 * 128 * 2 * clock),
        issued_million=value("smsp__inst_issued.sum") / 1e6,
        dram_MB=sum(value(f"dram__bytes_{op}.sum") for op in ("read", "write")) / 1e6,
        eligible_warps=value("smsp__warps_eligible.avg.per_cycle_active"),
        active_warps=value("smsp__warps_active.avg.per_cycle_active"),
        issue_percent=value("smsp__issue_active.avg.pct_of_peak_sustained_active"),
        long_scoreboard_percent=value(
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
        ),
        barrier_percent=value("smsp__warp_issue_stalled_barrier_per_warp_active.pct"),
    )
