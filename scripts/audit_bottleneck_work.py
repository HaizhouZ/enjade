"""CPU work audit of the unchanged native scene; byte counts are not DRAM traffic."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model


def run():
    model = Model.load("data/original-grasp-v3/model.npz")
    a = model.data
    n = len(model.rest)
    active = ((a["particle_flags"] & 1) != 0) & (a["particle_mass"] > 0)
    colors = a["particle_colors"]
    components = {}
    for name, indices, material in (
        ("membrane", "tri_indices", "tri_materials"),
        ("bending", "edge_indices", "edge_bending_properties"),
        ("tet", "tet_indices", "tet_materials"),
    ):
        ids = a[indices]
        valid = ids >= 0
        degrees = np.bincount(ids[valid], minlength=n)
        # Same entry coefficient gate as the original numerical macro.
        enabled = (a[material][:, 0] > 0) | (a[material][:, 1] > 0)
        if name == "bending":
            enabled = (a[material][:, 0] > 0) & (ids[:, :2] >= 0).all(axis=1)
        live_corners = valid & active[np.maximum(ids, 0)]
        calls = int(live_corners.sum())
        effective = int((live_corners & enabled[:, None]).sum())
        slots = int((8 * ((degrees[active] + 7) // 8)).sum())
        components[name] = dict(
            elements=len(ids),
            coefficient_enabled_elements=int(enabled.sum()),
            active_corner_calls_per_sweep=calls,
            calls_passing_coefficient_gate=effective,
            lane_slots_per_sweep=slots,
            adjacency_lane_fraction=calls / slots if slots else 0,
            nominal_current_position_vectors_per_sweep=effective * ids.shape[1],
            degree_percentiles=np.percentile(
                degrees[active], [0, 50, 95, 100]
            ).tolist(),
        )
    states = []
    for frame in (56, 110, 156):
        p = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
        ids = p["contact_ids"]
        valid = ids >= 0
        degrees = np.bincount(ids[valid], minlength=n)
        corners = int((valid & active[np.maximum(ids, 0)]).sum())
        slots = int((8 * ((degrees[active] + 7) // 8)).sum())
        endpoints = np.unique(p["dat_candidates"][:, 1:])
        endpoints = endpoints[endpoints >= 0]
        unions = [
            len(np.union1d(endpoints, np.flatnonzero(colors == c)))
            for c in range(int(colors.max()) + 1)
        ]
        states.append(
            dict(
                frame=frame,
                contacts=len(ids),
                active_contact_corner_calls=corners,
                contact_lane_slots=slots,
                contact_adjacency_lane_fraction=corners / slots,
                dat_candidates=len(p["dat_candidates"]),
                dat_unique_endpoints=len(endpoints),
                sparse_apply_vertex_visits_per_sweep=sum(unions),
                dense_apply_vertex_visits_per_sweep=n * len(unions),
                apply_union_per_color=unions,
            )
        )
    result = dict(
        vertices=n,
        active_vertices=int(active.sum()),
        colors=np.bincount(colors).tolist(),
        material_components=components,
        native_states=states,
        fifty_sweep_batch={
            str(worlds): dict(
                vertex_solves=int(active.sum()) * 50 * worlds,
                material_corner_calls=sum(
                    c["active_corner_calls_per_sweep"] for c in components.values()
                )
                * 50
                * worlds,
                enabled_material_corner_calls=sum(
                    c["calls_passing_coefficient_gate"] for c in components.values()
                )
                * 50
                * worlds,
                # Three-vector D/reference reads, D/Q writes and at least one factor.
                dense_apply_min_logical_bytes=n * 52 * 401 * worlds,
                dense_factor_reset_logical_bytes=n * 4 * 400 * worlds,
                matrix_solves_per_second_at_target=int(active.sum())
                * 50
                * worlds
                * 1000,
            )
            for worlds in (1, 8)
        },
        scope="CPU counts on original-grasp-v3 and native fixtures. Coefficient gates match entry branches; later geometric gates may skip work. Lane-slot fractions ignore warp grouping, divergence and compiler scheduling, and are not hardware utilization. Logical load/store bytes may be served from caches and are not measured DRAM bytes. Sparse apply is an opportunity count, not a recommendation or new solver path.",
    )
    path = Path("results/bottleneck-work.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
