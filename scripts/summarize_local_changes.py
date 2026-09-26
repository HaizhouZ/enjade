"""Summarize GPU local changes; reads saved measurements without rerunning physics."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np

runs = {
    "incidence_expanded": ("incidence-complete", "incidence"),
    "incidence": ("incidence-compact-complete", "incidence"),
    "element_access": ("element-access-complete", "element_access"),
    "local_staged_initial_aos": ("local-staged-complete", "local_staged"),
    "local_staged": ("local-staged-compact-complete", "local_staged"),
}
rows = []
for name, (file, key) in runs.items():
    run = json.loads(Path(f"results/{file}.json").read_text())
    for entry in run["rows"]:
        base, trial = entry["results"]["native"], entry["results"][key]
        rows.append(
            dict(
                variant=name,
                worlds=entry["worlds"],
                repeats=entry["repeats"],
                baseline_ms=base["p50_ms"],
                candidate_ms=trial["p50_ms"],
                paired_saving_ms=trial["median_same_round_saving_ms"],
                baseline_samples_ms=[v["complete_ms"] for v in base["samples"]],
                candidate_samples_ms=[v["complete_ms"] for v in trial["samples"]],
                resources=trial["resources"],
            )
        )
keys = [
    "gpu__time_duration.sum",
    "launch__registers_per_thread",
    "launch__grid_size",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__thread_inst_executed_pred_on_per_inst_executed.ratio",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "memory_l2_theoretical_sectors_global",
    "memory_l2_theoretical_sectors_global_ideal",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
]
counters = {}
for directory in ("incidence-counters", "local-changes-counters"):
    for file in sorted(Path("results", directory).glob("*-raw.csv")):
        with file.open() as f:
            raw = list(csv.DictReader(f))[-1]
        counters[f"{directory}/{file.stem}"] = {key: float(raw[key]) for key in keys}
with np.load("data/original-grasp-v3/model.npz") as data:
    nt, ne = [
        int(np.count_nonzero(data[k] >= 0)) for k in ("tri_indices", "edge_indices")
    ]
    mt, me = [len(data[k]) for k in ("tri_indices", "edge_indices")]
    extent = int(np.bincount(data["particle_colors"]).max())
footprint = dict(
    incidence_expanded=4 * (14 * nt + 10 * ne),
    incidence=4 * (3 * nt + 4 * ne + 11 * mt + 6 * me),
    element_access=4 * (14 * mt + 10 * me),
    local_staged=4 * 12 * extent,
)
checks = {}
for name in (
    "incidence-native-check",
    "incidence-compact-check",
    "element-access-check",
    "local-staged-check",
    "local-staged-final-check",
    "local-staged-dense-check",
    "local-changes-lifecycle",
    "local-changes-empty",
):
    file = Path("results", name + ".json")
    if file.exists():
        checks[name] = json.loads(file.read_text())
files = [
    "src/vertex_lab/" + x
    for x in ("incidence_local.py", "local_staged.py", "tile_sweep.py", "tile_math.py")
]
report = dict(
    scope="GPU changes, native110 full50-sweep h=1/480 steps; paired runs separate by variant. No default adoption.",
    rows=rows,
    counters=counters,
    extra_bytes_per_world=footprint,
    gpu_checks=checks,
    source_sha256={x: hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in files},
    caveats=[
        "Counter captures are isolated kernel replay, not full-step traffic or additive time partitions.",
        "Clock/cache controls disabled. Compare timings within paired runs only.",
        "All trials remain experimental; no gain or new successful grasp is established.",
        "Initial incidence-counters/incidence captured incidence_expanded before its explicit rename.",
        "Initial staged AoS source was replaced by compact scratch; its failed timing is historical evidence.",
    ],
)
Path("docs/records/local-changes-results.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
for row in rows:
    print(
        row["variant"],
        row["worlds"],
        f"{row['baseline_ms']:.3f} -> {row['candidate_ms']:.3f} ms",
    )
print("extra bytes/world", footprint)
