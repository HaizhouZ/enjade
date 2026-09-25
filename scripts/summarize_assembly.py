"""Compact measured assembly experiments; no inferred whole-step speedups."""

import hashlib
import json
from pathlib import Path
import sys
from collections import Counter

sys.path.insert(0, "/opt/nvidia/nsight-compute/2025.3.1/extras/python")
import ncu_report  # noqa: E402

paired = []
for name, baseline in [
    ("assembly-paired-v1", "offsets"),
    ("assembly-paired-v2", "offsets"),
    ("serial-paired-v1", "bound"),
    ("contact-serial-paired", "offsets"),
    ("symmetric-paired", "offsets"),
    ("four-paired", "offsets"),
    ("four-symmetric-paired", "offsets"),
]:
    path = Path("results") / (name + ".json")
    for row in json.loads(path.read_text()):
        paired.append(
            dict(
                source=str(path),
                baseline=baseline,
                candidate=row["ablation"],
                worlds=row["worlds"],
                frame=row["frame"],
                sweeps=row["sweeps"],
                repeats=row["repeats"],
                before_ms=row["uncached"]["complete_ms"],
                after_ms=row["cached"]["complete_ms"],
                paired_saving_ms=row["median_paired_complete_saving_ms"],
                candidate_world_substeps_per_second=row["cached"][
                    "world_substeps_per_second"
                ],
                position_difference_m=row["max_paired_position_difference_m"],
                baseline_repeat_scatter_m=row["uncached"][
                    "max_repeat_position_spread_m"
                ],
            )
        )
counters = []
for name in [
    "offsets",
    "assembly",
    "bound",
    "final-offsets",
    "final-assembly",
    "final-symmetric",
    "final-contact_serial",
    "final-serial",
    "final-four",
    "final-four_symmetric",
]:
    path = Path("results") / f"ncu-assembly-{name}.ncu-rep"
    if not path.exists():
        continue
    report = ncu_report.load_report(str(path)).range_by_idx(0)
    counts = Counter()
    inst = []
    sectors = []
    for color in range(report.num_actions()):
        action = report.action_by_idx(color)
        metric = action.metric_by_name("sass__inst_executed_per_opcode_category")
        ids = metric.correlation_ids()
        for i in range(metric.num_instances()):
            counts[ids.value(i)] += metric.value(i)
        inst.append(action.metric_by_name("smsp__inst_executed.sum").value())
        sectors.append(
            action.metric_by_name("memory_l2_theoretical_sectors_global").value()
        )
    action = report.action_by_idx(0)
    counters.append(
        dict(
            source=str(path),
            worlds=8,
            frame=110,
            colors=len(inst),
            issued_warp_instructions=sum(inst),
            instructions_by_color=inst,
            opcode_categories=dict(counts),
            global_request_sectors=sum(sectors),
            registers_per_thread=action.metric_by_name(
                "launch__registers_per_thread"
            ).value(),
            local_request_sectors=sum(
                report.action_by_idx(c)
                .metric_by_name("memory_l2_theoretical_sectors_local")
                .value()
                for c in range(report.num_actions())
            ),
        )
    )
native = {}
for name in [
    "assembly",
    "bound",
    "serial",
    "contact-serial",
    "symmetric",
    "four",
    "four-symmetric",
]:
    path = Path("results") / (name + "-native.log")
    native[name] = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith('{"frame"')
    ]
result = dict(
    baseline_commit="4d68a20",
    default_changed=False,
    target_batch_ms=1,
    paired_steps=paired,
    counters=counters,
    native_colors=native,
    component_checks=json.loads(Path("results/assembly-final-check.json").read_text()),
    failed_bound_tet_lifecycle=dict(
        passed=False,
        source="results/assembly-final-check.log",
        position_atol_m=1e-7,
        position_rtol=1e-5,
        max_violating_difference_m=1.6554259e-7,
        setup="Two independent deformed tetrahedra, damping0.2,5sweeps ×2substeps; material/rest mutation, reset and replacement test. Stopped at first assertion failure; no loosened tolerance.",
    ),
    storage=dict(
        tet_invariant_floats_per_element=19,
        tets_per_native_world=4096,
        optional_bytes_per_world=19 * 4096 * 4,
        default_extra_bytes=0,
    ),
    limitations=[
        "Matched complete50-sweep substeps include preparation, roots/status, refreshed contacts, per-color DAT, integration and completion; restore/render/startup excluded. Each row has its own alternating baseline; unlocked clocks.",
        "Earlier paired experiments before four use common311296-byte/world unused tet-tail allocation in both baseline and candidate. Final default/offsets/symmetric/four paths no longer allocate that unused tail; compact tet pipelines still own it.",
        "Counter categories are issued warp instructions of one native110 color interval, not duration fractions or a measured dynamic50-sweep instruction total. Floating-point includes assembly; integer/control/load work is not automatically removable.",
        "serial reduces instruction count but also reduces grid parallelism; it is substantially slower. Fewer instructions, Hessian entries or requests do not imply proportional latency gains.",
        "Full-nine-entry oracle is retained. Symmetric storage copies rounded upper values to lower; regrouped incidence paths change float32 summation order.",
        "No default adoption, no1ms target achievement, no new successful dynamic grasp. RT4/RT5 and RT7/RT8/RT9 remain open.",
        "Material Hessian reuse across sweeps was asked as a mathematical-scope question and has not been implemented without a user answer.",
    ],
)
for name in (
    "four-assembly-check.json",
    "assembly-lifecycle.json",
    "assembly-runtime-batch.json",
):
    p = Path("results") / name
    if p.exists():
        result[name] = json.loads(p.read_text())
result["source_sha256"] = {
    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [
        Path("src/vertex_lab") / n
        for n in (
            "tile_math.py",
            "tile_sweep.py",
            "tile_worlds.py",
            "tile_material_state.py",
            "runtime.py",
        )
    ]
}
Path("docs/records/assembly-results.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(
    json.dumps(
        dict(
            paired_rows=len(paired),
            counter_rows=len(counters),
            native_variants=len(native),
        )
    )
)
