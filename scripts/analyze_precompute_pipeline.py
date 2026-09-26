"""Arithmetic architecture budget from saved evidence; no GPU or physics run."""

import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    latency = json.loads((results / "direct8-latency-analysis.json").read_text())
    reuse = json.loads((results / "direct-reuse-fp16-analysis.json").read_text())
    counts = {
        kind: {
            key: sum(c["kinds"][kind][key] for c in reuse["by_color"])
            for key in ("incidences", "damped_incidences")
        }
        for kind in ("membrane", "bending", "tet")
    }
    m, b, t = (counts[k]["incidences"] for k in counts)
    md, bd, td = (counts[k]["damped_incidences"] for k in counts)
    worlds = 8
    clock = latency["clock_GHz"] * 1e9
    fp_peak = 24 * 128 * 2 * clock
    issue_peak = 96 * clock
    fp_equivalent = 280055160
    issue = 12914442.02
    rows = []
    for name, seconds in (
        ("direct ordinary paired median (measured local only)", 0.00043343872),
        ("unchanged issue count, ideal issue floor", issue / issue_peak),
        ("old equivalent work, ideal FP32 floor only", fp_equivalent / fp_peak),
        (
            "old equivalent work at half FP32 peak, FP floor only",
            fp_equivalent / (0.5 * fp_peak),
        ),
        (
            "conditional half I and F, 70% issue, compute/issue floor",
            max(0.5 * issue / (0.7 * issue_peak), 0.5 * fp_equivalent / fp_peak),
        ),
        (
            "conditional quarter I and F, 70% issue, compute/issue floor",
            max(0.25 * issue / (0.7 * issue_peak), 0.25 * fp_equivalent / fp_peak),
        ),
    ):
        rows.append(
            {
                "case": name,
                "local_sweep_us": seconds * 1e6,
                "fifty_local_sweeps_ms": seconds * 50 * 1e3,
                "aggregate_world_substeps_per_s_local_only": worlds / (seconds * 50),
            }
        )
    report = {
        "status": "Design arithmetic, not a performance prediction or implementation result.",
        "scope": "8 independent worlds, saved native110 topology, 50 sweeps/substep. FP32.",
        "clock_GHz": clock / 1e9,
        "fp_peak_TF_per_s": fp_peak / 1e12,
        "issue_peak_Gwarpinst_per_s": issue_peak / 1e9,
        "old_equivalent_FLOPs_per_sweep": fp_equivalent,
        "dense8_warp_instructions_per_sweep": issue,
        "counts_per_world": counts,
        "source_numeric_read_bytes_per_8world_sweep": {
            "old_material_including_neighbor_Q": worlds
            * (64 * m + 12 * md + 52 * b + 4 * bd + 96 * t + 24 * td),
            "compact_material_including_neighbor_Q": worlds
            * (48 * m + 12 * md + 48 * b + 4 * bd + 68 * t + 24 * td),
            "neighbor_Q_subset_before_tile_reuse": worlds * (24 * m + 36 * (b + t)),
        },
        "global_incremental_state_counterexample": {
            "extra_E_or_F_storage_bytes": worlds * 4 * (11976 * 6 + 4096 * 9),
            "read_modify_write_bytes_if_each_active_corner_commits": worlds
            * 8
            * (m * 6 + t * 9),
            "note": "Additional to local state reads; excludes delta loads, bending, contact, and DAT-induced moves of other vertices. Not an unavoidable lower bound for all possible incremental schemes.",
        },
        "rows": rows,
        "target_8000": {
            "batch8_substep_ms": 1,
            "all_in_sweep_budget_us": 20,
            "necessary_I_ratio_at_ideal_issue_with_no_other_cost": 20e-6
            * issue_peak
            / issue,
            "necessary_F_ratio_at_half_peak_with_no_other_cost": 20e-6
            * 0.5
            * fp_peak
            / fp_equivalent,
            "illustration_only_local_budget_us": 15,
            "illustration_only_other_amortized_cost_us": 5,
            "necessary_I_ratio_at_75percent_issue_and_15us": 15e-6
            * 0.75
            * issue_peak
            / issue,
            "necessary_F_ratio_at_half_peak_and_15us": 15e-6
            * 0.5
            * fp_peak
            / fp_equivalent,
        },
        "limits": [
            "The measured ordinary timing and profiler clock came from separate captures. All ideal bounds are normalized to the profiler clock, not a fixed-clock speedup measurement.",
            "Old stride32 same-output FLOP count is equivalent work; dense8 and proposed FLOPs were not recounted.",
            "Conditional half/quarter reductions are not derived savings of the design. Memory, dependence, resource, launch and nonlocal costs can dominate these optimistic floors.",
            "Logical active-path payloads are not hardware traffic. Contact, topology, padding, additional tile metadata and compiler pruning are excluded.",
            "Tile reuse ratio, L2 saturated bandwidth, exact rewritten instruction count, register use and preparation cost remain unknown; no defensible new-runtime time is available.",
        ],
    }
    path = results / "local-precompute-pipeline-model.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
