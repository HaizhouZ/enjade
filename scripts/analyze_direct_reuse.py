"""Address/footprint diagnosis only: no CPU physics, JIT or GPU execution.

Counts source-requested fields of direct load_record on enabled incidences.
Not a GPU trace: compiler gates, sectors and block interleaving can differ.
All worlds have independent addresses, including equal fixture geometry.
"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from vertex_lab.world_pack_plan import topology_plan


WORLDS = 256
KINDS = (
    ("membrane", "tri_indices", "tri_materials", 5, 3, 2),
    ("bending", "edge_indices", "edge_bending_properties", 2, 1, 1),
    ("tet", "tet_indices", "tet_materials", 9, 6, 2),
)
p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
enabled = ((p["particle_flags"] & 1) != 0) & (p["particle_mass"] != 0)
jobs, ranges, entries, neighbors = topology_plan(p)
colors = p["particle_colors"]
by_color = []
element_color_visits = defaultdict(set)
all_selected = {name: set() for name, *_ in KINDS}
all_damped = {name: set() for name, *_ in KINDS}
union_fields = defaultdict(int)


def field_bytes(count, damped, kind, rest, prior):
    return dict(
        rest=count * rest * WORLDS * 4,
        prior=damped * prior * WORLDS * 4,
        material_ids=count * WORLDS,
        valid=(damped * WORLDS if kind == 1 else 0),
        volume=(count * WORLDS * 4 if kind == 2 else 0),
    )


for color in range(len(jobs)):
    selected_vertices = enabled & (colors == color)
    detail = {}
    neighbor_ids = []
    unique_fields, requested_fields = defaultdict(int), defaultdict(int)
    for kind, (name, key, material, rest, prior, damping_col) in enumerate(KINDS):
        indices = p[key]
        valid = np.all(indices >= 0, axis=1)
        owners = selected_vertices[np.maximum(indices, 0)] & valid[:, None]
        elem, corner = np.nonzero(owners)
        distinct = np.unique(elem)
        damp = p[material][:, damping_col] > 0
        damped_count = int(damp[elem].sum())
        damped_distinct = distinct[damp[distinct]]
        logical = field_bytes(len(elem), damped_count, kind, rest, prior)
        unique = field_bytes(len(distinct), len(damped_distinct), kind, rest, prior)
        for k in logical:
            requested_fields[k] += logical[k]
            unique_fields[k] += unique[k]
        width = indices.shape[1]
        others = indices[elem][np.arange(width)[None, :] != corner[:, None]]
        neighbor_ids.extend(others.tolist())
        blocks = defaultdict(set)
        planned = []
        for block in range(jobs.shape[1]):
            for slot, vertex in enumerate(jobs[color, block]):
                if vertex < 0 or not enabled[vertex]:
                    continue
                a, b = ranges[color, block, kind]
                for entry in entries[a:b, slot]:
                    if entry >= 0:
                        e = int(entry) // width
                        blocks[e].add(block)
                        planned.append(e)
        assert np.array_equal(np.sort(planned), np.sort(elem))
        gaps = [
            gap
            for bs in blocks.values()
            for gap in np.diff(sorted(bs)).tolist()
        ]
        all_selected[name].update(distinct.tolist())
        all_damped[name].update(damped_distinct.tolist())
        for e in distinct:
            element_color_visits[name, int(e)].add(color)
        detail[name] = dict(
            incidences=len(elem),
            unique_elements=len(distinct),
            damped_incidences=damped_count,
            damped_unique=len(damped_distinct),
            requested_bytes=logical,
            unique_bytes=unique,
            repeated_element_block_gap=(
                dict(
                    count=len(gaps),
                    median=float(np.median(gaps)),
                    p90=float(np.percentile(gaps, 90)),
                    max=max(gaps),
                )
                if gaps else None
            ),
        )
    requested_fields["neighbor_Q"] = len(neighbor_ids) * 3 * WORLDS * 4
    unique_fields["neighbor_Q"] = len(set(neighbor_ids)) * 3 * WORLDS * 4
    by_color.append(dict(
        color=color,
        enabled_vertices=int(selected_vertices.sum()),
        kinds=detail,
        unique_fields=dict(unique_fields),
        source_requested_fields=dict(requested_fields),
        rest_prior_unique_bytes=unique_fields["rest"] + unique_fields["prior"],
    ))

for kind, (name, _, _, rest, prior, _) in enumerate(KINDS):
    for key, value in field_bytes(
        len(all_selected[name]), len(all_damped[name]), kind, rest, prior
    ).items():
        union_fields[key] += value

old = json.loads(Path("results/direct-summary.json").read_text())
cache = json.loads(Path("results/direct-records-cache-analysis.json").read_text())
assert old["check"]["metadata"]["input_sha256"] == cache["input"]["input"]["input_sha256"]
for precision in ("fp32", "fp16"):
    for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
        assert hashlib.sha256(
            Path(f"results/storage-direct-{precision}.{ext}").read_bytes()
        ).hexdigest() == old["check"]["resources"][f"direct-{precision}"][key]

measurements = {}
for precision in ("fp32", "fp16"):
    c = old["counters"][precision]
    assert c["units"]["dram__bytes_read.sum"] == "Mbyte"
    measurements[precision] = dict(
        read_MB=float(c["raw"]["dram__bytes_read.sum"]),
        write_MB=float(c["raw"]["dram__bytes_write.sum"]),
        total_MB=c["dram_MB"],
        eight_local_median_ms=old["check"]["median_ms"][f"direct-{precision}"],
        issued_warp_instructions=c["issued_warp_instructions"],
    )
comparison = {
    key: 1 - measurements["fp16"][key] / measurements["fp32"][key]
    for key in measurements["fp32"]
}
c0 = by_color[0]
rest_prior = c0["rest_prior_unique_bytes"]
current_read = cache["dram_read_MB"]
current_total = current_read + cache["dram_write_MB"]
# Conditional streaming estimate, not a measured attribution: one DRAM visit
# per unique referenced rest/prior field. Cache/sector effects can change it.
saved_MB = rest_prior / 2e6
scenario = dict(
    condition="Every unique color0 rest/prior field fetched once from DRAM; other traffic unchanged",
    fp32_rest_prior_unique_MB=rest_prior / 1e6,
    fp16_rest_prior_unique_MB=saved_MB,
    saved_MB=saved_MB,
    estimated_read_MB=current_read - saved_MB,
    estimated_total_MB=current_total - saved_MB,
    estimated_total_reduction=saved_MB / current_total,
    nominal_traffic_floor_ms=(current_total - saved_MB)
    / cache["nominal_peak_GB_per_second"],
)
alloc = {}
for precision, width in (("fp32", 4), ("fp16", 2)):
    geometry = sum(len(p[key]) * rest for _, key, _, rest, _, _ in KINDS)
    prior = sum(len(p[key]) * prior for _, key, _, _, prior, _ in KINDS)
    alloc[precision] = dict(
        geometry_MB=geometry * WORLDS * width / 1e6,
        prior_float_MB=prior * WORLDS * width / 1e6,
        full_rest_prior_MB=(geometry + prior) * WORLDS * width / 1e6,
        per_32world_pack_rest_prior_MB=(geometry + prior) * 32 * width / 1e6,
    )
result = dict(
    scope="native110 x256 independent worlds, current direct source address model; eight colors",
    by_color=by_color,
    full_sweep_unique_static_fields=dict(union_fields),
    cross_color_repeated_rest_prior_bytes=sum(c["rest_prior_unique_bytes"] for c in by_color)
    - union_fields["rest"] - union_fields["prior"],
    allocations=alloc,
    l2_bytes=cache["l2_capacity_bytes"],
    per_32world_full_Q_bytes=len(colors) * 3 * 32 * 4,
    current_color0_conditional_fp16_estimate=scenario,
    previous_ungrouped_direct_measurements=measurements,
    previous_fp16_fraction_reduction=comparison,
    previous_fp16_max_position_error_m=max(
        r["positions"]["max_abs"] for r in old["check"]["one_sweep"]["fp16"]
    ),
    limits=[
        "Host counts are source address footprints, not issued loads or DRAM attribution; compiler/material gates may skip fields.",
        "Block gaps are index distances, not actual GPU execution/reuse distances; no cache conflict model.",
        "Static rest/prior can be reused across colors in one substep; mutable Q must use the current color-entry state.",
        "FP16 estimate covers rest/prior only; material values, Q/contact/volume, accumulation and outputs remain FP32.",
        "Current grouped-record FP16 was not compiled/measured; prior direct uses ungrouped descriptors and unlocked clocks/cache.",
        "Conditional byte subtraction is not a speed forecast or a measured partition of compulsory/capacity misses.",
        "No new GPU test or CPU physics; prior FP16 precision gate and runtime integration remain open.",
    ],
)
Path("results/direct-reuse-fp16-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(
    color0=c0,
    allocation=alloc,
    cross_color_repeated_rest_prior_MB=result["cross_color_repeated_rest_prior_bytes"] / 1e6,
    scenario=scenario,
    previous=measurements,
    reductions=comparison,
), indent=2))
