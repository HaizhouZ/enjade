"""Count a topology-specialized schedule's inputs; no solver/JIT/device run.

Exact signatures preserve corner and incidence order and encoded geometry/material
identities. Values remain independent for every world. Rare signatures use the
existing degree-sorted 16-vertex grouping in the budget, not a proposed runtime
fallback. All byte counts describe source-level demand, not DRAM transactions.
"""

import bisect
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
p = dict(np.load(ROOT / "data/native-probes/probe_110/sweep.npz"))
old = json.loads((ROOT / "results/small-table-check.json").read_text())
scales = old["metadata"]["scales"]
n = len(p["reference"])
colors = p["particle_colors"]
rows = [p[k] for k in ("tri_indices", "edge_indices", "tet_indices")]
materials = [
    p[k] for k in ("tri_materials", "edge_bending_properties", "tet_materials")
]
geometry_keys = [
    ("tri_poses", "tri_areas"),
    ("edge_rest_length", "edge_rest_angle"),
    ("tet_poses",),
]
geo_bytes = [10, 4, 18]
mat_bytes = [20, 8, 20]
geo_floats = [5, 2, 9]
mat_floats = [5, 2, 5]
identity = []
seq = [[[] for _ in range(n)] for _ in range(3)]
scale = 0
for kind in range(3):
    encoded = []
    for name in geometry_keys[kind]:
        a = p[name].reshape(len(p[name]), -1)
        encoded.append((a / scales[scale]).astype(np.float16).view(np.uint16))
        scale += 1
    _, gi = np.unique(np.concatenate(encoded, axis=1), axis=0, return_inverse=True)
    width = 2 if kind == 1 else 3
    mb = np.concatenate(
        [
            np.ascontiguousarray(
                materials[kind][:, :width] * np.float32(1 + w / 1024)
            ).view(np.uint32)
            for w in range(8)
        ],
        axis=1,
    )
    _, mi = np.unique(mb, axis=0, return_inverse=True)
    identity.append((gi, mi))
    for e, row in enumerate(rows[kind]):
        good = bool(np.all(row >= 0))
        for corner, vertex in enumerate(row):
            if vertex >= 0:
                seq[kind][vertex].append(
                    (e, corner, int(gi[e]), int(mi[e])) if good else (-1, -1, -1, -1)
                )
counts = np.array([[len(seq[k][v]) for k in range(3)] for v in range(n)])
valid_counts = np.array(
    [[sum(t[0] >= 0 for t in seq[k][v]) for k in range(3)] for v in range(n)]
)


def signature(v, stencil=False):
    parts = []
    for k in range(3):
        first = next((t[0] for t in seq[k][v] if t[0] >= 0), 0)
        entries = []
        for e, corner, gi, mi in seq[k][v]:
            base = (corner, gi, mi)
            if stencil:
                base += (
                    (e - first, tuple(int(x) - v for x in rows[k][e]))
                    if e >= 0
                    else (-1, ())
                )
            entries.append(base)
        parts.append(tuple(entries))
    return tuple(parts)


def program_signature(v):
    program = []
    for k in range(3):
        gm, mm = {}, {}
        ops = []
        for e, corner, gi, mi in seq[k][v]:
            if e < 0:
                ops.append((-1, -1, -1))
            else:
                gm.setdefault(gi, len(gm))
                mm.setdefault(mi, len(mm))
                ops.append((corner, gm[gi], mm[mi]))
        program.append(tuple(ops))
    return tuple(program)


program_keys = [program_signature(v) for v in range(n)]
keys = [signature(v) for v in range(n)]
stencils = [signature(v, True) for v in range(n)]
groups = collections.defaultdict(list)
for v, key in enumerate(keys):
    groups[key].append(v)
ranked = sorted(
    groups, key=lambda key: -sum(int(valid_counts[v].sum()) for v in groups[key])
)


def parameter_intervals(v):
    peak = 0
    extra_peak = 0
    unique_bytes = 0
    for k in range(3):
        intervals = {}
        for step, (e, _, gi, mi) in enumerate(seq[k][v]):
            if e < 0:
                continue
            for tag, ident, weight, size in (
                (0, gi, geo_floats[k], geo_bytes[k]),
                (1, mi, mat_floats[k], mat_bytes[k]),
            ):
                key = (tag, ident)
                if key not in intervals:
                    intervals[key] = [step, step, weight]
                    unique_bytes += size
                intervals[key][1] = step
        for step in range(len(seq[k][v])):
            peak = max(
                peak,
                sum(
                    weight
                    for first, last, weight in intervals.values()
                    if first <= step <= last
                ),
            )
            e, _, gi, mi = seq[k][v][step]
            current = geo_floats[k] + mat_floats[k] if e >= 0 else 0
            live = sum(
                weight
                for first, last, weight in intervals.values()
                if first <= step <= last
            )
            extra_peak = max(extra_peak, live - current)
    return peak, unique_bytes, extra_peak


peaks = [parameter_intervals(v) for v in range(n)]


def budget(blocks):
    b = collections.Counter()
    for vs, static in blocks:
        b["blocks"] += 1
        b["vertex_slots"] += 16
        b["static_blocks"] += int(static)
        b["static_vertices"] += len(vs) if static else 0
        b["group_header_bytes"] += (
            16 if static else 0
        )  # conservative program/job/base descriptor
        for k in range(3):
            steps = max((len(seq[k][v]) for v in vs), default=0)
            gs, ms = set(), set()
            for step in range(steps):
                slots = [
                    seq[k][v][step] if step < len(seq[k][v]) else (-1, -1, -1, -1)
                    for v in vs
                ]
                live = [x for x in slots if x[0] >= 0]
                if static:
                    # No order/TemplateIds/center ID load; keep e and all non-center IDs.
                    b["metadata_bytes"] += len(live) * (3 if k == 0 else 4) * 4
                    b["static_incidences"] += len(live)
                else:
                    b["metadata_bytes"] += 16 * (6 if k == 0 else 7) * 4
                g = {x[2] for x in live}
                m = {x[3] for x in live}
                if not static and (len(gs | g) > 64 or len(ms | m) > 16):
                    b["fill_bytes"] += (
                        len(gs) * geo_bytes[k] + len(ms) * mat_bytes[k]
                    ) * 8
                    b[f"geometry_fills_kind{k}"] += len(gs)
                    b[f"material_fills_kind{k}"] += len(ms)
                    b["windows"] += 1
                    b["window_row_metadata_bytes"] += 24 + 4 * (len(gs) + len(ms))
                    gs, ms = set(), set()
                gs |= g
                ms |= m
                b["logical_parameter_bytes"] += (
                    len(live) * (geo_bytes[k] + mat_bytes[k]) * 8
                )
                for j in range(0, len(vs), 4):
                    warp = [x for x in slots[j : j + 4] if x[0] >= 0]
                    if not static:
                        b["warp_parameter_demand_bytes"] += (
                            len({x[2] for x in warp}) * geo_bytes[k]
                            + len({x[3] for x in warp}) * mat_bytes[k]
                        ) * 8
            if steps:
                # For static: one load per unique template per group, no capacity split.
                fill = (len(gs) * geo_bytes[k] + len(ms) * mat_bytes[k]) * 8
                b["fill_bytes"] += fill
                b[f"geometry_fills_kind{k}"] += len(gs)
                b[f"material_fills_kind{k}"] += len(ms)
                if static:
                    b["warp_parameter_demand_bytes"] += fill * math.ceil(len(vs) / 4)
                    b["static_kind_stages"] += 1
                else:
                    b["windows"] += 1
                    b["window_row_metadata_bytes"] += 24 + 4 * (len(gs) + len(ms))
    return dict(b)


def make_blocks(selected, program_mode=False, full_only=False):
    blocks = []
    for color in np.unique(colors):
        generic = []
        grouped = collections.defaultdict(list)
        for v in np.flatnonzero(colors == color):
            if (program_keys[v] if program_mode else keys[v]) in selected:
                grouped[keys[v]].append(int(v))
            else:
                generic.append(int(v))
        for vs in grouped.values():
            stop = (len(vs) // 16) * 16 if full_only else len(vs)
            blocks.extend((vs[i : i + 16], True) for i in range(0, stop, 16))
            if full_only:
                generic.extend(vs[stop:])
        generic.sort(key=lambda v: (*counts[v], v))
        blocks.extend((generic[i : i + 16], False) for i in range(0, len(generic), 16))
    return blocks


base = budget(make_blocks(set()))
assert base["fill_bytes"] == old["table_metadata"]["filled_value_bytes_per_sweep"]
assert base["windows"] == old["table_metadata"]["windows"]
profiles = {}
for limit in (8, 16, 32, len(ranked)):
    selected = set(ranked[:limit])
    b = budget(make_blocks(selected))
    selected_vs = [v for key in selected for v in groups[key]]
    b["programs"] = limit
    b["vertices_covered_pct"] = 100 * len(selected_vs) / n
    b["incidences_covered_pct"] = (
        100 * b.get("static_incidences", 0) / int(valid_counts.sum())
    )
    b["unrolled_material_evaluations_across_programs"] = sum(
        int(valid_counts[groups[key][0]].sum()) for key in selected
    )
    b["cached_parameter_peak_floats_p50_p95_max"] = np.percentile(
        [peaks[v][0] for v in selected_vs], [50, 95, 100]
    ).tolist()
    profiles[str(limit)] = b
# Reuse programs across different parameter bindings. Vertices within one block
# still have identical actual template sequences, as requested.
pgroups = collections.defaultdict(list)
for v, key in enumerate(program_keys):
    pgroups[key].append(v)
pranked = sorted(
    pgroups, key=lambda key: -sum(int(valid_counts[v].sum()) for v in pgroups[key])
)
program_profiles = {}
for limit in sorted(set((8, 16, 32, len(pranked)))):
    selected = set(pranked[:limit])
    blocks = make_blocks(selected, program_mode=True)
    b = budget(blocks)
    sv = [v for key in selected for v in pgroups[key]]
    bindings = 0
    for vs, static in blocks:
        if static:
            for k in range(3):
                entries = [x for x in seq[k][vs[0]] if x[0] >= 0]
                bindings += 4 * (
                    len({x[2] for x in entries}) + len({x[3] for x in entries})
                )
    b.update(
        programs=limit,
        parameter_binding_bytes=bindings,
        vertices_covered_pct=100 * len(sv) / n,
        incidences_covered_pct=100
        * b.get("static_incidences", 0)
        / int(valid_counts.sum()),
        unrolled_material_evaluations_across_programs=sum(
            int(valid_counts[pgroups[key][0]].sum()) for key in selected
        ),
        cached_parameter_peak_floats_p50_p95_max=np.percentile(
            [peaks[v][0] for v in sv], [50, 95, 100]
        ).tolist(),
        extra_retained_parameter_floats_p50_p95_max=np.percentile(
            [peaks[v][2] for v in sv], [50, 95, 100]
        ).tolist(),
    )
    program_profiles[str(limit)] = b

full_blocks = make_blocks(set(pranked[:32]), program_mode=True, full_only=True)
full = budget(full_blocks)
full["parameter_binding_bytes"] = sum(
    4
    * (
        len({x[2] for x in seq[k][vs[0]] if x[0] >= 0})
        + len({x[3] for x in seq[k][vs[0]] if x[0] >= 0})
    )
    for vs, static in full_blocks
    if static
    for k in range(3)
)
full["incidences_covered_pct"] = (
    100 * full["static_incidences"] / int(valid_counts.sum())
)
full["vertices_covered_pct"] = 100 * full["static_vertices"] / n
full["programs_used"] = len(
    {program_keys[vs[0]] for vs, static in full_blocks if static}
)
full["program_evaluation_sites"] = sum(
    int(valid_counts[next(v for v in range(n) if program_keys[v] == key)].sum())
    for key in {program_keys[vs[0]] for vs, static in full_blocks if static}
)
# Dynamic data budget: source-level payload, with each association's other corners retained.
q_bytes = int(np.dot(valid_counts.sum(axis=0), [24, 36, 36])) * 8
history = 0
history_by_kind = []
for k in range(3):
    damping = materials[k][:, 1 if k == 1 else 2] > 0
    kind_history = (
        sum(
            (12 if k == 0 else 5 if k == 1 else 24)
            for v in range(n)
            for e, _, _, _ in seq[k][v]
            if e >= 0 and damping[e]
        )
        * 8
    )
    history_by_kind.append(kind_history)
    history += kind_history
volume = int(valid_counts[:, 2].sum()) * 4 * 8
stencil_counts = collections.Counter(stencils)
stencil_rank = sorted(
    stencil_counts,
    key=lambda key: (
        -sum(1 for part in key for entry in part if entry[0] >= 0) * stencil_counts[key]
    ),
)
stencil_top = {}
for limit in (8, 16, 32):
    chosen = stencil_rank[:limit]
    stencil_top[str(limit)] = {
        "vertices": sum(stencil_counts[key] for key in chosen),
        "incidences": sum(
            stencil_counts[key]
            * sum(1 for part in key for entry in part if entry[0] >= 0)
            for key in chosen
        ),
    }
# Stronger dataflow option: keep a vertex's repeated current-Q neighbors until
# their last use, across its original membrane/bending/tet association order.
# This is legal for the separate local -> DAT -> apply color-entry snapshot,
# but is a resource-sensitive extension, not an implemented optimization.
q_unique_bytes = 0
q_peaks, q_extra = [], []
q_bounded = {6: [], 8: []}
q_raw_by_vertex = []
dataflow_keys = []
for v in range(n):
    operations = []
    ordered_aliases = []
    aliases = {}
    intervals = {}
    next_uses = collections.defaultdict(list)
    for k in range(3):
        for e, corner, _, _ in seq[k][v]:
            if e < 0:
                continue
            need = {
                int(x) for j, x in enumerate(rows[k][e]) if j != corner and int(x) != v
            }
            step = len(operations)
            operations.append(need)
            ordered_aliases.append(
                tuple(
                    aliases.setdefault(int(x), len(aliases))
                    for j, x in enumerate(rows[k][e])
                    if j != corner and int(x) != v
                )
            )
            for neighbor in need:
                next_uses[neighbor].append(step)
            for neighbor in need:
                if neighbor not in intervals:
                    intervals[neighbor] = [step, step]
                intervals[neighbor][1] = step
    q_unique_bytes += len(intervals) * 12 * 8
    dataflow_keys.append((program_keys[v], tuple(ordered_aliases)))
    q_raw_by_vertex.append(sum(len(need) for need in operations) * 12 * 8)
    for capacity in q_bounded:
        resident = set()
        loads = 0
        for step, need in enumerate(operations):
            for neighbor in sorted(need - resident):
                if len(resident) >= capacity:
                    candidates = resident - need
                    assert candidates

                    def next_use(x):
                        pos = bisect.bisect_right(next_uses[x], step)
                        return (
                            next_uses[x][pos]
                            if pos < len(next_uses[x])
                            else len(operations) + 1
                        )

                    resident.remove(max(candidates, key=lambda x: (next_use(x), x)))
                resident.add(neighbor)
                loads += 1
        q_bounded[capacity].append(loads * 12 * 8)
    peak = extra = 0
    for step, need in enumerate(operations):
        alive = sum(first <= step <= last for first, last in intervals.values())
        peak = max(peak, alive * 3)
        extra = max(extra, (alive - len(need)) * 3)
    q_peaks.append(peak)
    q_extra.append(extra)
dgroups = collections.defaultdict(list)
for v, key in enumerate(dataflow_keys):
    dgroups[key].append(v)
dranked = sorted(
    dgroups, key=lambda key: -sum(int(valid_counts[v].sum()) for v in dgroups[key])
)
dataflow_coverage = {}
for limit in (8, 16, 32):
    selected_vertices = {v for key in dranked[:limit] for v in dgroups[key]}
    dataflow_coverage[str(limit)] = dict(
        vertices=len(selected_vertices),
        incidences=sum(int(valid_counts[v].sum()) for v in selected_vertices),
        total_Q_bytes_with8slots=sum(
            q_bounded[8][v] if v in selected_vertices else q_raw_by_vertex[v]
            for v in range(n)
        ),
    )
q_reuse = dict(
    current_logical_neighbor_Q_bytes=q_bytes,
    bounded_cache_bytes={str(k): sum(v) for k, v in q_bounded.items()},
    dataflow_programs=len(dgroups),
    common_dataflow_program_coverage=dataflow_coverage,
    single_load_per_neighbor_logical_bytes=q_unique_bytes,
    saving_pct=100 * (1 - q_unique_bytes / q_bytes),
    coordinate_cache_peak_float_p50_p95_max=np.percentile(
        q_peaks, [50, 95, 100]
    ).tolist(),
    extra_retained_coordinate_float_p50_p95_max=np.percentile(
        q_extra, [50, 95, 100]
    ).tolist(),
    assumption="Per-vertex dynamic Q retained first-to-last use; bounded variants use topology-planned farthest-next-use eviction excluding current operands, which becomes fixed loads/slots, not runtime cache lookups. No inter-vertex/world sharing or incidence reordering. Cache/Hessian/force live sets excluded. Source-request savings, not measured physical traffic; requires independent resource/codegen validation.",
)
# Same top32 vertex set is required before combining the metadata and Q budgets.
canonical_top32_vertices = {v for key in pranked[:32] for v in pgroups[key]}
flow_top32_vertices = {v for key in dranked[:32] for v in dgroups[key]}
assert canonical_top32_vertices == flow_top32_vertices
assert sum(q_raw_by_vertex) == q_bytes
base_metadata = base["metadata_bytes"] + base["window_row_metadata_bytes"]
s32 = program_profiles["32"]
meta32 = sum(
    s32[k]
    for k in (
        "metadata_bytes",
        "window_row_metadata_bytes",
        "group_header_bytes",
        "parameter_binding_bytes",
    )
)
# One int neighbor ID per coordinate-cache miss instead of per association use.
q32 = dataflow_coverage["32"]["total_Q_bytes_with8slots"]
neighbor_index_saving = (q_bytes - q32) // 24
input_summary = dict(
    baseline_metadata_bytes=base_metadata,
    top32_metadata_bytes_with_neighbor_reuse=meta32 - neighbor_index_saving,
    baseline_material_global_payload_bytes=base_metadata
    + base["fill_bytes"]
    + q_bytes
    + history
    + volume,
    top32_material_global_payload_bytes=meta32
    - neighbor_index_saving
    + s32["fill_bytes"]
    + q32
    + history
    + volume,
    exclusions="Includes only association metadata/bindings, parameter fills, material Q/prior/valid/volume. Excludes inertia/contact/DAT/apply/other state, code fetch, cache-line overfetch and dispatch. Shared consumption not added to global payload.",
)
result = dict(
    scope="8world/6603 vertices, original color and incidence order. Static source-demand model, no CPU physics, no GPU measurement. Exact encoded geometry; independent per-world material values.",
    fixture_sha256=hashlib.sha256(
        (ROOT / "data/native-probes/probe_110/sweep.npz").read_bytes()
    ).hexdigest(),
    baseline=base,
    top32_combined_source_payload=input_summary,
    repeated_neighbor_dataflow=q_reuse,
    profiles=profiles,
    canonical_program_count=len(pgroups),
    canonical_program_profiles=program_profiles,
    top32_full_blocks_only=full,
    exact_signatures=len(groups),
    exact_affine_stencil_signatures=len(stencil_counts),
    affine_stencil_top=stencil_top,
    remaining_material_input_bytes=dict(
        neighbor_Q=q_bytes,
        prior_valid=history,
        prior_valid_by_kind=history_by_kind,
        tet_volume=volume,
        total=q_bytes + history + volume,
    ),
    assumptions=[
        "Metadata is unique logical int payload per vertex, not multiplied by worlds; actual repeated warp requests/sectors are not modeled.",
        "Warp demand merges equal addresses inside a 4vertex x8world warp. Static case retains each template in private registers from first use to last use; 4 warps may load the same parameter independently.",
        "Unique templates are loaded once per static group per kind. Fill count is not a guarantee that shared allocation or barriers disappear.",
        "Rare signatures budgeted with current count-sorted dynamic loop. Changing topology/material equality classes invalidates program/group identities.",
        "Program IDs and template IDs may be embedded in compiled code; numeric values are not baked or shared across independent worlds. Code size and instruction-cache cost are not included.",
        "Contact response, contact CSR, inertia, DAT, apply and launch costs are outside these material input budgets.",
        "No overlap between global-fill byte saving and shared-consumer byte saving is assumed; do not add them into a DRAM savings claim.",
    ],
)
(ROOT / "docs/records/static-schedule-budget.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(json.dumps(result, indent=2))
