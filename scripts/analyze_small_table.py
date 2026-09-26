"""Read existing Nsight reports; no GPU execution or physics reference."""

import json
from pathlib import Path
import ncu_report

check = json.loads(Path("results/small-table-check.json").read_text())
rows = {}
for label in ("global", "table"):
    a = (
        ncu_report.load_report(f"results/small-table-{label}-counters.ncu-rep")
        .range_by_idx(0)
        .action_by_idx(0)
    )
    raw = {}
    for name in a.metric_names():
        if name.startswith(
            (
                "gpu__",
                "smsp__",
                "l1tex__",
                "lts__",
                "dram__",
                "sm__cycles_elapsed.avg.per_second",
            )
        ):
            raw[name] = a.metric_by_name(name).as_double()
    rows[label] = dict(
        raw=raw,
        local_sweep_us=check["median_50_local_sweeps_ms"][label] * 1000 / 50,
        profile_sweep_us=raw["gpu__time_duration.sum"] / 1000 / 50,
        clock_GHz=raw["sm__cycles_elapsed.avg.per_second"] / 1e9,
        l1_global_read_MB=raw["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]
        * 32
        / 50
        / 1e6,
        l1_hit_pct=100
        * raw["l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum"]
        / raw["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"],
        l2_read_MB=raw["lts__t_sectors_srcunit_tex_op_read.sum"] * 32 / 50 / 1e6,
        l2_hit_pct=100
        * raw["lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"]
        / raw["lts__t_sectors_srcunit_tex_op_read.sum"],
        dram_read_MB=raw["dram__bytes_read.sum"] / 50 / 1e6,
        issued_M=raw["smsp__inst_issued.sum"] / 50 / 1e6,
        long_scoreboard_pct=raw[
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
        ],
        short_scoreboard_pct=raw[
            "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"
        ],
        barrier_pct=raw["smsp__warp_issue_stalled_barrier_per_warp_active.pct"],
        shared_load_bank_conflicts=raw[
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
        ]
        / 50,
        eligible_warps=raw["smsp__warps_eligible.avg.per_cycle_active"],
        resource=check["resources"][label],
    )
result = dict(
    rows=rows,
    paired_samples=check["samples_50_local_sweeps_ms"],
    scope="8 independent worlds, fixed Q, 8 colors/sweep. Both variants use the same decoded FP16 geometry. Local includes table fill and synchronization, plus one table preparation per50sweeps in the table graph. Five alternating timing pairs; profiling is separate continuous50-sweep ranges with unlocked clock/cache. One evolving per-color local/DAT/apply traversal bitwise equal. Not full-substep or grasp validation.",
    shared_bytes_per_block=20480,
    table_metadata=check["table_metadata"],
    limits="Counters cover all local data, not per-material traffic isolation. Warp stall percentages are not wall-time percentages. Different clocks/replays; profiler duration not a paired speed comparison.",
    adopted=False,
)
Path("results/small-table-analysis.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
for label, row in rows.items():
    print(
        label,
        json.dumps(
            {k: v for k, v in row.items() if k not in ("raw", "resource")}, indent=2
        ),
    )
