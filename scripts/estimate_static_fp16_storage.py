"""Logical byte budget for the proposed vector-aligned mixed-precision storage.

Reads static planning evidence only. No quantization accuracy test or device work.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "docs/records/static-schedule-budget.json").read_text())
s = r["canonical_program_profiles"]["32"]
b = r["top32_combined_source_payload"]
worlds, vertices, sweeps = 8, 6603, 50
geo = sum(s[f"geometry_fills_kind{k}"] * n for k, n in enumerate([10, 4, 18])) * worlds
mat = sum(s[f"material_fills_kind{k}"] * n for k, n in enumerate([12, 6, 12])) * worlds
history_old = r["remaining_material_input_bytes"]["prior_valid_by_kind"]
history = sum(
    int(x / old * new) for x, old, new in zip(history_old, [12, 5, 24], [8, 4, 12])
)
# Compress ID words, not headers/offsets/counts. Keep window descriptors at 24 B.
old_neighbor_saving = (
    r["repeated_neighbor_dataflow"]["current_logical_neighbor_Q_bytes"]
    - r["repeated_neighbor_dataflow"]["common_dataflow_program_coverage"]["32"][
        "total_Q_bytes_with8slots"
    ]
) // 24
ids = s["metadata_bytes"] - old_neighbor_saving
window_headers = s["windows"] * 24
row_ids = s["window_row_metadata_bytes"] - window_headers
metadata = (
    (ids + row_ids + s["parameter_binding_bytes"]) // 2
    + window_headers
    + s["group_header_bytes"]
)
# A conservative streaming tail allowance: at most 14 bytes per vertex for
# each of two binding streams, and per static block for each of two row streams.
# This is charged as fetched padding; a concrete allocation may need less.
padding_bound = (vertices * 2 + s["static_blocks"] * 2) * 14
q16 = (
    r["repeated_neighbor_dataflow"]["common_dataflow_program_coverage"]["32"][
        "total_Q_bytes_with8slots"
    ]
    // 12
    * 8
)
center16 = vertices * worlds * 8
volume32 = r["remaining_material_input_bytes"]["tet_volume"]
read_base = metadata + padding_bound + geo + mat + history + volume32 + q16 + center16
mirror_write = vertices * worlds * 8
seed_write_amortized = mirror_write / sweeps
# Origin lookup when encoding: zero for compile-time origin=0; upper source-use
# payload 3 FP32/vertex/world when loading a fixed per-world floating origin.
origin_read_upper = vertices * worlds * 12
result = dict(
    scope="8world, 6603vertices, 32 static programs plus generic remainder; source-payload model, not measured sectors or timing.",
    design="docs/contracts/static-schedule-storage-experiment.md",
    baseline_material_read_subset_bytes=b["baseline_material_global_payload_bytes"],
    static_fp32_read_subset_bytes=b["top32_material_global_payload_bytes"],
    fp16_vector_read_subset=dict(
        metadata_ids_headers=metadata,
        metadata_vector_tail_upper=padding_bound,
        rest_geometry_fill=geo,
        material_fill_with_flags=mat,
        prior_with_valid_and_padding=history,
        tet_volume_fp32=volume32,
        neighbor_Q_half4=q16,
        additional_center_Q_half4=center16,
        total_upper=read_base,
    ),
    incremental_maintenance=dict(
        Q16_resident_allocation=mirror_write,
        apply_Q16_write_per_sweep=mirror_write,
        fused_prediction_seed_write_amortized_per_sweep=seed_write_amortized,
        origin_lookup_per_sweep_source_payload_range=[0, origin_read_upper],
        origin_scale_state_bytes=worlds * 6 * 4,
    ),
    new_read_plus_incremental_maintenance_range=[
        read_base + mirror_write + seed_write_amortized,
        read_base + mirror_write + seed_write_amortized + origin_read_upper,
    ],
    Q_source_load_events=dict(
        original_scalar32_loads=r["repeated_neighbor_dataflow"][
            "current_logical_neighbor_Q_bytes"
        ]
        // 4,
        static32_scalar32_loads=r["repeated_neighbor_dataflow"][
            "common_dataflow_program_coverage"
        ]["32"]["total_Q_bytes_with8slots"]
        // 4,
        planned_half4_vector64_loads=q16 // 8,
        caveat="Logical per-world operand events, not dynamic warp instructions; only valid if codegen emits the proposed vector loads.",
    ),
    whole_graph_Q8slot_vector_upper_case=r["repeated_neighbor_dataflow"][
        "bounded_cache_bytes"
    ]["8"]
    // 12
    * 8,
    exclusions=[
        "Contact/inertia/DAT and existing apply reads/writes are outside the read subset; unchanged common work is not counted as saving.",
        "Extra compressed center load is included because FP32 inertia/contact still need the original center.",
        "No extra full-graph compression or reconstruction pass each sweep. Q16 seed assumes fused prediction; an unfused seed adds a full FP32 Q read and dispatch.",
        "Prior encoding/packing, Q encode/decode, flags and address arithmetic instructions need GPU measurement.",
        "Material and coordinate values are independent across worlds. Geometry is already FP16, not counted twice.",
        "Metadata tail allowance is an upper budget, not a concrete allocated/fetched layout. Final generated mapping must replace it with exact sizes.",
        "Load widths and packed-register allocation are targets, not proven compiler output. No performance promise.",
    ],
)
(ROOT / "docs/records/static-fp16-storage-budget.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(json.dumps(result, indent=2))
