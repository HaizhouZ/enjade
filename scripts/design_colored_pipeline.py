"""CPU storage/dependency prototype; no simulation or GPU speed claim."""

import hashlib
import heapq
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model, colors_for


ELEMENTS = ("tri_indices", "edge_indices", "tet_indices")


def neighborhoods(n, row_sets):
    result = [{v} for v in range(n)]
    for rows in row_sets:
        for row in rows:
            valid = set(int(v) for v in row if v >= 0)
            for v in valid:
                result[v].update(valid)
    return result


def components(n, rows):
    parent = np.arange(n)

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return int(v)

    used = set()
    for row in rows:
        valid = [int(v) for v in row if v >= 0]
        if not valid:
            continue
        used.update(valid)
        for v in valid[1:]:
            parent[root(v)] = root(valid[0])
    groups = {}
    for v in sorted(used):
        groups.setdefault(root(v), []).append(v)
    return [set(vs) for vs in groups.values()]


def spatial_order(model, neighbors):
    n = len(model.rest)
    body = np.full(n, -1, np.int32)
    index = 0
    for start in range(n):
        if body[start] >= 0:
            continue
        todo = [start]
        body[start] = index
        while todo:
            for v in neighbors[todo.pop()]:
                if body[v] < 0:
                    body[v] = index
                    todo.append(v)
        index += 1
    x = model.rest.astype(np.float64)
    quantized = np.floor(
        (x - x.min(0)) / np.maximum(np.ptp(x, axis=0), 1e-30) * 4095
    ).astype(np.uint64)
    morton = np.zeros(n, np.uint64)
    for bit in range(12):
        for axis in range(3):
            morton |= ((quantized[:, axis] >> bit) & 1) << (3 * bit + axis)
    return np.lexsort((np.arange(n), morton, body)), body, morton


def check_permutation(model, order):
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    assert np.array_equal(order[inverse], np.arange(len(order)))
    mapped = model.clone()
    mapped.rest = model.rest[order].copy()
    for key in ("particle_mass", "particle_flags", "particle_colors"):
        mapped.data[key] = model.data[key][order].copy()
        assert np.array_equal(mapped.data[key][inverse], model.data[key])
    for key in ELEMENTS:
        rows = model.data[key]
        mapped.data[key] = np.where(rows >= 0, inverse[np.maximum(rows, 0)], -1)
        restored = np.where(
            mapped.data[key] >= 0, order[np.maximum(mapped.data[key], 0)], -1
        )
        assert np.array_equal(rows, restored)
    mapped.validate()
    return inverse


def recolor_spatial(model, spatial, element_names):
    n = len(model.rest)
    neighbors = neighborhoods(n, [model.data[k] for k in element_names])
    adjacent = [vertices - {v} for v, vertices in enumerate(neighbors)]
    rank = np.empty(n, np.int32)
    rank[spatial] = np.arange(n)
    colors = np.full(n, -1, np.int32)
    used = [set() for _ in range(n)]
    heap = [(0, -len(adjacent[v]), int(rank[v]), v) for v in range(n)]
    heapq.heapify(heap)
    while heap:
        negative_saturation, _, _, v = heapq.heappop(heap)
        if colors[v] >= 0 or -negative_saturation != len(used[v]):
            continue
        color = 0
        while color in used[v]:
            color += 1
        colors[v] = color
        for neighbor in adjacent[v]:
            if colors[neighbor] < 0 and color not in used[neighbor]:
                used[neighbor].add(color)
                heapq.heappush(
                    heap,
                    (
                        -len(used[neighbor]),
                        -len(adjacent[neighbor]),
                        int(rank[neighbor]),
                        neighbor,
                    ),
                )
    counts = np.bincount(colors)
    passes = 0
    while True:
        changes = 0
        for v in spatial:
            forbidden = {colors[u] for u in adjacent[v]}
            allowed = [c for c in range(len(counts)) if c not in forbidden]
            target = min(allowed, key=lambda c: (counts[c], c))
            source = colors[v]
            if counts[source] > counts[target] + 1:
                colors[v] = target
                counts[source] -= 1
                counts[target] += 1
                changes += 1
        passes += 1
        if not changes:
            break
    for v, adjacent_vertices in enumerate(adjacent):
        assert all(colors[v] != colors[u] for u in adjacent_vertices)
    candidate = model.clone()
    candidate.data["particle_colors"] = colors
    candidate.validate()
    return candidate, dict(
        colors=len(counts),
        counts=counts.tolist(),
        balancing_passes=passes,
        conflicting_row_families=element_names,
        graph_valid=True,
        numerically_equivalent_to_native=False,
        scope="Topology-valid candidate only. Recoloring changes finite-budget iteration and has no native convergence/motion acceptance yet.",
    )


def sector_proxy(order, colors, neighbors, logical_tile=16):
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    own, gather, unique_vertices = [], [], []

    def sectors(ids):
        addresses = inverse[np.asarray(sorted(ids))][:, None] * 12 + np.array([0, 4, 8])
        return len(np.unique(addresses // 32))

    for color in range(int(colors.max()) + 1):
        jobs = order[colors[order] == color]
        for start in range(0, len(jobs), logical_tile):
            vertices = jobs[start : start + logical_tile]
            read = set().union(*(neighbors[v] for v in vertices))
            own.append(sectors(vertices))
            gather.append(sectors(read))
            unique_vertices.append(len(read))
    return dict(
        tiles=len(own),
        own_position_sector_sum=sum(own),
        neighborhood_position_sector_sum=sum(gather),
        mean_unique_neighbor_vertices=float(np.mean(unique_vertices)),
        scope="CPU distinct32-byte address sectors per logical16-vertex tile, AoS xyz, conservative full structural material read union. Not requested GPU sectors, cache misses, DRAM bytes or a latency model.",
    )


def temporal_closure(colors, active, neighbors, dat_groups, spatial):
    rows = []
    patches = [set(spatial[i : i + 128].tolist()) for i in range(0, len(spatial), 128)]
    color_sets = [set(np.flatnonzero((colors == c) & active)) for c in range(8)]
    for width in (1, 2, 4, 8):
        needed_updates = 0
        max_inputs = 0
        inputs = []
        for first in range(0, 8, width):
            for owned in patches:
                wanted = set(owned)
                for color in reversed(range(first, first + width)):
                    # Full component closure is conservative for vertex outputs.
                    for group in dat_groups:
                        if not wanted.isdisjoint(group):
                            wanted.update(group)
                    local = wanted & color_sets[color]
                    needed_updates += len(local)
                    wanted.update(set().union(*(neighbors[v] for v in local)))
                max_inputs = max(max_inputs, len(wanted))
                inputs.append(len(wanted))
        rows.append(
            dict(
                colors_per_interval=width,
                duplicated_local_updates=needed_updates,
                unique_required_local_updates=int(active.sum()),
                local_update_multiplier=needed_updates / int(active.sum()),
                max_input_vertices_per_patch=max_inputs,
                mean_input_vertices_per_patch=float(np.mean(inputs)),
            )
        )
    return rows


def trace_check(probe, dat_groups):
    colors, reference = probe["particle_colors"], probe["reference"]
    mask = np.zeros(len(colors), bool)
    for group in dat_groups:
        mask[list(group)] = True
    rng = np.random.default_rng(17)
    checks = 0
    same_color_contacts = 0
    for row in probe["contact_ids"]:
        c = colors[row[row >= 0]]
        same_color_contacts += int(len(c) > len(set(c.tolist())))
    for color in range(8):
        entry, after = probe["trace_q"][color], probe["trace_qout"][color]
        ordinary = (colors == color) & ~mask
        assert np.array_equal(entry[ordinary], reference[ordinary])
        assert np.all(probe["trace_t"][color][~mask] == 1)
        # Any subset may already have published Q. Read versions must stay exact.
        writers = np.flatnonzero(ordinary | mask)
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            live = entry.copy()
            done = rng.permutation(writers)[: int(len(writers) * fraction)]
            live[done] = after[done]
            read = live.copy()
            read[ordinary] = reference[ordinary]
            read[mask] = entry[mask]
            assert np.array_equal(read, entry)
            checks += 1
        live = entry.copy()
        live[writers] = after[writers]
        assert np.array_equal(live, after)
        if color:
            before_d = probe["trace_dout"][color - 1]
        else:
            before_d = np.zeros_like(reference)
        assert np.all(before_d[ordinary] == 0)
    return dict(
        arbitrary_publication_checks=checks,
        all_read_versions_bitwise_exact=True,
        complete_writer_coverage_exact=True,
        non_dat_current_color_displacement_zero=True,
        same_color_contact_rows=same_color_contacts,
        scope="Captured native values verify the read-version and writer-coverage argument; local forces and DAT factors are not recomputed by this CPU test. No fused GPU correctness or performance claim.",
    )


def main():
    started = time.perf_counter()
    model = Model.load("data/original-grasp-v3/model.npz")
    n = len(model.rest)
    colors = model.data["particle_colors"]
    active = ((model.data["particle_flags"] & 1) != 0) & (
        model.data["particle_mass"] > 0
    )
    neighbors = neighborhoods(n, [model.data[k] for k in ELEMENTS])
    spatial, body, morton = spatial_order(model, neighbors)
    orders = {
        "original_storage": np.arange(n),
        "color_major_stable": np.argsort(colors, kind="stable"),
        "color_major_body_morton": np.lexsort((np.arange(n), morton, body, colors)),
    }
    plans = {}
    Path("results").mkdir(exist_ok=True)
    for name, order in orders.items():
        inverse = check_permutation(model, order)
        plans[name] = sector_proxy(order, colors, neighbors)
        plans[name]["permutation_round_trip"] = True
        np.savez_compressed(
            f"results/ordered-color-{name}.npz",
            old_from_new=order,
            new_from_old=inverse,
        )
    strict = colors_for(n, [model.data[k] for k in ELEMENTS])
    recolorings = {}
    for name, families in (
        ("all_material", ELEMENTS),
        ("tri_tet_with_snapshot_bending", ("tri_indices", "tet_indices")),
    ):
        candidate, audit = recolor_spatial(model, spatial, families)
        new_colors = candidate.data["particle_colors"]
        order = np.lexsort((np.arange(n), morton, body, new_colors))
        inverse = check_permutation(candidate, order)
        audit["storage_proxy"] = sector_proxy(order, new_colors, neighbors)
        recolorings[name] = audit
        np.savez_compressed(
            f"results/ordered-color-recolored-{name}.npz",
            colors=new_colors,
            old_from_new=order,
            new_from_old=inverse,
        )
    states = []
    for frame in (56, 110, 156):
        p = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
        assert np.array_equal(colors, p["particle_colors"])
        groups = components(n, p["dat_candidates"][:, 1:])
        owner = np.full(n, -1, np.int32)
        for g, vertices in enumerate(groups):
            owner[list(vertices)] = g
        for row in p["dat_candidates"][:, 1:]:
            assert np.all(owner[row] == owner[row[0]])
        needed = owner >= 0
        reads = neighborhoods(n, [model.data[k] for k in ELEMENTS] + [p["contact_ids"]])
        states.append(
            dict(
                frame=frame,
                candidates=len(p["dat_candidates"]),
                dat_endpoints=int(needed.sum()),
                component_endpoint_counts=sorted(
                    [len(g) for g in groups], reverse=True
                ),
                endpoint_double_position_displacement_bank_bytes=int(needed.sum())
                * 2
                * 6
                * 4,
                endpoint_index_map_bytes=n * 4,
                candidate_reference_geometry_bytes=len(p["dat_candidates"]) * 10 * 4,
                max_component_proposal_factor_minimum_bytes=max(
                    map(len, groups), default=0
                )
                * 4
                * 4,
                trace_checks=trace_check(p, groups),
                temporal_closure=temporal_closure(
                    colors, active, reads, groups, spatial
                ),
            )
        )
    result = dict(
        scope="CPU design audit on actual native topology/states, not a GPU benchmark or production plan builder. Default, coloring and numerical laws unchanged.",
        vertices=n,
        original_colors=int(colors.max()) + 1,
        strict_full_material_greedy_colors=int(strict.max()) + 1,
        strict_color_counts=np.bincount(strict).tolist(),
        same_color_bending_rows=sum(
            len(set(colors[row[row >= 0]].tolist())) < int((row >= 0).sum())
            for row in model.data["edge_indices"]
        ),
        body_count=int(body.max()) + 1,
        orderings=plans,
        recoloring_candidates=recolorings,
        states=states,
        temporal_scope="Spatial128-vertex ownership patches; complete material and contact read unions plus conservative DAT component closure. Count duplicated active local updates under backward dependency closure, with no stale halo. Structural zero-coefficient terms retained for safety under edits. These logical patch sizes do not specify threads/warps. No GPU speed or memory residency prediction.",
        total_cpu_audit_seconds=time.perf_counter() - started,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        command=".venv/bin/python scripts/design_colored_pipeline.py",
    )
    Path("docs/records/ordered-color-design-results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
