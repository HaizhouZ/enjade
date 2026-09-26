"""Topology/address bookkeeping only; no CPU physical or numerical oracle."""

import json
import time
from pathlib import Path
import numpy as np
from vertex_lab.compact_plan import locality_order, permute_payload, compact_plan
from vertex_lab.packing import incidence
from vertex_lab.world_pack_plan import topology_plan

p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
t = time.perf_counter()
order = locality_order(p)
grouping = time.perf_counter() - t
t = time.perf_counter()
q, inverse = permute_payload(p, order)
permutation = time.perf_counter() - t
t = time.perf_counter()
plan, stats = compact_plan(q)
planning = time.perf_counter() - t
jobs, ranges, entries, slots, windows, neighbors = plan
# Verify descriptor expansion is exactly the original ordered incidence list.
for kind, key in enumerate(("tri_indices", "edge_indices", "tet_indices")):
    rows = q[key]
    offsets, encoded = incidence(rows, len(order))
    arity = rows.shape[1]
    for c in range(jobs.shape[0]):
        for b in range(jobs.shape[1]):
            for lane, v in enumerate(jobs[c, b]):
                if v < 0:
                    continue
                seen = []
                for window in range(*ranges[c, b, kind]):
                    for step in range(*windows[window]):
                        e = int(entries[step, lane])
                        if e < 0:
                            continue
                        seen.append(e)
                        assert np.array_equal(
                            neighbors[window, slots[step, : arity - 1, lane]],
                            np.delete(rows[e // arity], e % arity),
                        )
                expected = [
                    int(e)
                    for e in encoded[offsets[v] : offsets[v + 1]]
                    if np.all(rows[e // arity] >= 0)
                ]
                assert seen == expected
for key in ("tri_indices", "edge_indices", "tet_indices", "contact_ids"):
    ids = q[key]
    valid = ids >= 0
    assert np.array_equal(order[ids[valid]], p[key][valid])
assert np.array_equal(order[q["dat_candidates"][:, 1:]], p["dat_candidates"][:, 1:])
old = topology_plan(p)
result = dict(
    stats,
    grouping_seconds=grouping,
    permutation_seconds=permutation,
    plan_seconds=planning,
    old_descriptor_bytes=sum(a.nbytes for a in old),
    old_padded_entries=int(old[2].size),
    old_unconditional_coordinate_loads=int(old[2].size * 3),
    reduction_against_old_unconditional_loads=1
    - stats["unique_coordinate_loads"] / (old[2].size * 3),
    structural_mapping="passed; no numerical solver",
)
Path("results/world-pack-compact-plan.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(json.dumps(result, indent=2))
