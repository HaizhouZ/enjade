"""Real-fixture graph audit only, no host physics solve."""

import json
import time
from pathlib import Path
import numpy as np
from vertex_lab.coloring import conflict_graph, dsatur, balance_colors
from vertex_lab.model import colors_for

p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
n = len(p["reference"])
result = {}
for name, keys in (
    ("native", ("tri_indices", "tet_indices")),
    ("strict", ("tri_indices", "tet_indices", "edge_indices")),
):
    t = time.perf_counter()
    graph = conflict_graph(n, [p[k] for k in keys])
    build = time.perf_counter() - t
    candidate, meta = dsatur(graph)
    t = time.perf_counter()
    greedy = colors_for(n, [p[k] for k in keys])
    greedy_time = time.perf_counter() - t
    rows = {}
    for label, colors in (
        ("original", p["particle_colors"]),
        ("greedy", greedy),
        ("dsatur", candidate),
    ):
        conflicts = sum(
            colors[v] == colors[u] for v, adj in enumerate(graph) for u in adj if u > v
        )
        rows[label] = dict(
            colors=int(colors.max()) + 1,
            counts=np.bincount(colors).tolist(),
            conflicting_edges=int(conflicts),
        )
    result[name] = dict(
        graph_build_seconds=build,
        edges=sum(map(len, graph)) // 2,
        dsatur=meta,
        greedy_build_and_color_seconds=greedy_time,
        results=rows,
    )
    np.save(f"results/dsatur-{name}-colors.npy", candidate)
Path("results/dsatur-audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))

native = np.load("results/dsatur-native-colors.npy")
graph = conflict_graph(n, [p[k] for k in ("tri_indices", "tet_indices")])
balanced, meta = balance_colors(graph, native)
np.save("results/dsatur-balanced-colors.npy", balanced)
result["balanced"] = dict(
    **meta, colors=int(balanced.max()) + 1, counts=np.bincount(balanced).tolist()
)
Path("results/dsatur-audit.json").write_text(json.dumps(result, indent=2) + "\n")
print("balanced", result["balanced"])
