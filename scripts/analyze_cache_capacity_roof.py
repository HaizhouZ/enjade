"""Cache-capacity and conditional throughput model; no GPU/CPU physics run.

The byte envelope is neither a hardware cache trace nor a hit-rate predictor.
The L2-request/FLOP ratio is a color0 calibration, not an eight-color measurement.
"""

import json
from pathlib import Path

import numpy as np

from vertex_lab.world_pack_plan import topology_plan


p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
reuse = json.loads(Path("results/direct-reuse-fp16-analysis.json").read_text())
compute = json.loads(Path("results/ideal-cache-throughput-estimate.json").read_text())
cache = json.loads(Path("results/direct-records-cache-analysis.json").read_text())
pc = json.loads(Path("results/records-pc-attribution.json").read_text())
jobs, ranges, entries, _ = topology_plan(p)
fields = {
    k: int(v / 256) for k, v in reuse["full_sweep_unique_static_fields"].items()
}
# Referenced rest/prior above; complete core/contact arrays below form a
# conservative payload envelope within this subset. Other stages need more.
for name in ("Q", "D", "old_Q", "inertia", "reference"):
    fields[name] = p["inertia"].nbytes
for name in ("factors", "mass", "flags"):
    fields[name] = p["particle_mass"].nbytes
for name in (
    "contact_ids", "contact_weights", "contact_normals", "contact_params",
    "contact_lam", "contact_slip_offset", "dat_candidates",
):
    fields[name] = p[name].nbytes
fields.update(
    prepared_materials=303104 // 256,
    contact_offsets=(len(p["particle_mass"]) + 1) * 4,
    contact_inc=int(np.count_nonzero(p["contact_ids"] >= 0)) * 4,
    contact_K=len(p["contact_ids"]) * 4,
)
topology = entries.size * 12 * 4 + jobs.nbytes + ranges.nbytes
rest_prior = fields["rest"] + fields["prior"]
per_world = sum(fields.values())
capacity = cache["l2_capacity_bytes"]
footprints = [
    dict(
        worlds=w,
        fp32_MB=(topology + w * per_world) / 1e6,
        fp16_rest_prior_MB=(topology + w * (per_world - rest_prior / 2)) / 1e6,
    ) for w in (8, 16, 32, 64, 256)
]
substep_flops = compute["local_FLOP_per_world_sweep_estimate"] * 50
c0_l2_request_bytes = cache["cache"]["L2_TEX_read"]["requests"] * 32
q = c0_l2_request_bytes / pc["hardware_counters"]["flops"] * substep_flops
dram_bw = cache["nominal_peak_GB_per_second"] * 1e9
issue_roof = compute["ideal_issue_local_only_world_substep_s"]
# Illustrative ideal write-back: each dirty state field reaches DRAM once per
# substep. This is not true of the current capture or guaranteed by fitting.
writeback = sum(fields[k] for k in ("Q", "D", "factors", "contact_lam", "contact_K"))
requirements = []
for fraction in (1.0, 0.5):
    for rate in (issue_roof, compute["raw_FMA_local_only_world_substep_s"]):
        read_bytes = q * fraction
        requirements.append(dict(
            remaining_L2_requests_fraction=fraction,
            local_only_world_substeps_per_second=rate,
            required_effective_L2_read_TBps=read_bytes * rate / 1e12,
            minimum_L2_read_hit_fraction=max(
                0.0, 1 - (dram_bw / rate - writeback) / read_bytes
            ),
        ))
sensitivity = []
for h in (0.3, 0.5, 0.7, 0.9):
    memory_roof = dram_bw / ((1 - h) * q + writeback)
    sensitivity.append(dict(
        L2_read_hit_fraction=h,
        DRAM_only_world_substeps_per_second=memory_roof,
        min_DRAM_and_issue_ceiling=min(memory_roof, issue_roof),
    ))
result = dict(
    scope="native110 x independent worlds, core/contact envelope and conditional local-only 50-sweep model",
    l2_capacity_bytes=capacity,
    per_world_fields_bytes=fields,
    topology_shared_bytes=topology,
    footprints=footprints,
    possible_world_counts_by_capacity_budget={
        str(fraction): {
            precision: max(0, int((fraction * capacity - topology) / size))
            for precision, size in (
                ("fp32", per_world), ("fp16_rest_prior", per_world - rest_prior / 2)
            )
        } for fraction in (0.8, 0.9, 1.0)
    },
    calibrated_L2_read_bytes_per_world_substep=q,
    assumed_ideal_DRAM_writeback_bytes_per_world_substep=writeback,
    requirements=requirements,
    hit_sensitivity=sensitivity,
    limits=[
        "Capacity occupancy is not cache hit efficiency; do not set h=capacity/working_set.",
        "Payload envelope excludes cache-line/sector overhead, other kernels' full workspaces, desktop contention and exact replacement/interleaving; includes complete arrays for conservative core state.",
        "Keeping a bounded group resident through colors and sweeps is an assumption, not current runtime behavior or authorization to change ordering.",
        "FP16 footprint assumes compact sector use; current fixed32world packing can waste sectors with short active prefixes. Existing FP16 accuracy failure remains.",
        "L2 read bytes are extrapolated by color0 L2-request/basic-FLOP ratio, not a full-substep capture; improved L1/shared reuse changes this ratio.",
        "Half L2 requests is sensitivity only, not an achieved or promised optimization.",
        "L2 effective read bandwidth after competing writes/atomics has not been measured; cache throughput-percent metric is not its byte-bandwidth peak.",
        "Hit scenarios include compulsory reads; ideal writeback assumes no repeated dirty eviction. Real writeback can be much larger.",
        "Shared memory is per-SM/per-block, not extra unified L2 capacity; current direct has no shared allocations and any staged design adds resource/synchronization cost.",
        "All throughput bounds omit additional DAT/apply/dual/detection/prior/integration compute and single-world critical path. No GPU execution or CPU physics.",
    ],
)
Path("results/cache-capacity-roof.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result[k] for k in (
    "footprints", "possible_world_counts_by_capacity_budget",
    "calibrated_L2_read_bytes_per_world_substep", "requirements", "hit_sensitivity",
)}, indent=2))
