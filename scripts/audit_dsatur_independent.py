"""Independent unpinned HiGHS graph check; no physics or production changes."""

import json
import itertools
import time
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix
import scipy

p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
model = dict(np.load("data/original-grasp-v3/model.npz"))
saved = json.load(open("docs/records/dsatur-five-obstruction.json"))
vs = saved["vertices"]
subset = set(vs)
# Independently rebuild all induced edges directly from element rows.
edges = set()
for tet in p["tet_indices"]:
    ids = [int(v) for v in tet if int(v) in subset]
    for u, v in itertools.combinations(ids, 2):
        edges.add(tuple(sorted((u, v))))
assert edges == {tuple(sorted(e)) for e in saved["edges"]}
assert np.array_equal(p["tet_indices"], model["tet_indices"])
assert all(p["particle_flags"][v] & 1 and p["particle_mass"][v] > 0 for v in vs)
report = dict(
    scipy=scipy.__version__,
    edge_count=len(edges),
    all_core_vertices_active=True,
    fixture_matches_scene_tetrahedra=True,
    cases={},
)
for label, k, vertices in [
    ("full5", 5, vs),
    ("full6", 6, vs),
    ("without_P5", 5, [v for v in vs if v != 6034]),
]:
    idx = {v: i for i, v in enumerate(vertices)}
    ee = [(u, v) for u, v in sorted(edges) if u in idx and v in idx]
    n = len(vertices)
    row = []
    col = []
    data = []
    lo = []
    hi = []
    for v in vertices:
        r = len(lo)
        lo.append(1)
        hi.append(1)
        for c in range(k):
            row.append(r)
            col.append(idx[v] * k + c)
            data.append(1.0)
    for u, v in ee:
        for c in range(k):
            r = len(lo)
            lo.append(-np.inf)
            hi.append(1.0)
            row.extend([r, r])
            col.extend([idx[u] * k + c, idx[v] * k + c])
            data.extend([1.0, 1.0])
    mat = csc_matrix((data, (row, col)), shape=(len(lo), n * k))
    start = time.perf_counter()
    result = milp(
        np.zeros(n * k),
        integrality=np.ones(n * k),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(mat, np.array(lo), np.array(hi)),
        options={"time_limit": 20.0, "mip_rel_gap": 0.0},
    )
    record = dict(
        status=int(result.status),
        message=result.message,
        seconds=time.perf_counter() - start,
        node_count=getattr(result, "mip_node_count", None),
        fixed_colors=0,
    )
    if result.x is not None:
        x = result.x.reshape(n, k)
        colors = {v: int(x[idx[v]].argmax()) for v in vertices}
        assert np.allclose(x.sum(axis=1), 1) and np.max(abs(x - np.round(x))) < 1e-6
        assert all(colors[u] != colors[v] for u, v in ee)
        record["colors"] = colors
    report["cases"][label] = record
    print(label, record["status"], record["message"], record["seconds"], flush=True)
assert {k: v["status"] for k, v in report["cases"].items()} == {
    "full5": 2,
    "full6": 0,
    "without_P5": 0,
}, "Timeout/unknown or contradictory outcome is not an impossibility proof"

from check_five_color_obstruction import enumerate_five  # noqa: E402

full = enumerate_five(vs, sorted(edges), [])
rest = enumerate_five(
    [v for v in vs if v != 6034], sorted(edges), [], saved["enumeration"]["neighbors"]
)
assert full["solutions"] == 0 and rest["solutions"] == 120
assert all(len(set(p.split(","))) == 5 for p in rest["neighbor_patterns"])
report["unpinned_exhaustive"] = {
    "full_solutions": full["solutions"],
    "full_search_nodes": full["search_nodes"],
    "without_P_solutions": rest["solutions"],
    "without_P_search_nodes": rest["search_nodes"],
    "neighbor_patterns": len(rest["neighbor_patterns"]),
    "every_pattern_uses_five_colors": True,
}

Path("results/dsatur-independent-milp.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
