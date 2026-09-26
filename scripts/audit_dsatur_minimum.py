"""Offline graph certificates for the native fixture; no CPU physics solve."""

import collections
import hashlib
import heapq
import itertools
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np
import z3

from vertex_lab.coloring import conflict_graph, dsatur, validate_coloring


def solve_k(graph, clique, k):
    started = time.perf_counter()
    solver = z3.Solver()
    solver.set(timeout=15000)
    variables = [[z3.Bool(f"v{v}c{c}") for c in range(k)] for v in range(len(graph))]
    for row in variables:
        solver.add(z3.PbEq([(value, 1) for value in row], 1))
    for v, adjacent in enumerate(graph):
        for u in adjacent:
            if v < u:
                for c in range(k):
                    solver.add(z3.Or(z3.Not(variables[v][c]), z3.Not(variables[u][c])))
    # WLOG rename the four different colors of one tetrahedron to 0..3.
    for color, vertex in enumerate(clique):
        solver.add(variables[int(vertex)][color])
    smt = solver.to_smt2()
    Path(f"results/dsatur-finger-{k}.smt2").write_text(smt)
    status = solver.check()
    result = dict(
        status=str(status),
        seconds=time.perf_counter() - started,
        smt_sha256=hashlib.sha256(smt.encode()).hexdigest(),
    )
    if status == z3.sat:
        model = solver.model()
        colors = np.asarray(
            [
                next(c for c, var in enumerate(row) if z3.is_true(model[var]))
                for row in variables
            ],
            np.int32,
        )
        validate_coloring(graph, colors)
        result["colors"] = colors.tolist()
    elif status == z3.unknown:
        result["reason"] = solver.reason_unknown()
    return result


def first_seventh(graph, expected):
    colors = np.full(len(graph), -1, np.int32)
    used = [set() for _ in graph]
    heap = [(0, -len(adj), v) for v, adj in enumerate(graph)]
    heapq.heapify(heap)
    first = None
    while heap:
        saturation, _, v = heapq.heappop(heap)
        if colors[v] >= 0 or -saturation != len(used[v]):
            continue
        color = next(c for c in range(len(graph)) if c not in used[v])
        if color == 6 and first is None:
            first = dict(
                vertex=v,
                degree=len(graph[v]),
                colored_neighbors={
                    str(c): sorted(u for u in graph[v] if colors[u] == c)
                    for c in range(6)
                },
            )
        colors[v] = color
        for u in sorted(graph[v]):
            if colors[u] < 0 and color not in used[u]:
                used[u].add(color)
                heapq.heappush(heap, (-len(used[u]), -len(graph[u]), u))
    assert np.array_equal(colors, expected)
    return first


def main():
    fixture = Path("data/native-probes/probe_110/sweep.npz")
    p = dict(np.load(fixture))
    n = len(p["reference"])
    graph = conflict_graph(n, [p[k] for k in ("tri_indices", "tet_indices")])
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((v, u) for v, adj in enumerate(graph) for u in adj if v < u)
    components = sorted(nx.connected_components(G), key=lambda c: (-len(c), min(c)))
    colors, _ = dsatur(graph)
    rows = []
    for component in components:
        sub = G.subgraph(component)
        rows.append(
            dict(
                vertices=len(component),
                min_vertex=min(component),
                max_vertex=max(component),
                edges=sub.number_of_edges(),
                dsatur_colors=len(set(colors[list(component)])),
                largest_clique=sorted(max(nx.find_cliques(sub), key=len)),
            )
        )
    assert [len(c) for c in components] == [5625, 489, 489]
    finger = sorted(components[1])
    offset, count = finger[0], len(finger)
    local = [{u - offset for u in graph[v]} for v in finger]
    other = sorted(components[2])
    assert local == [{u - other[0] for u in graph[v]} for v in other]
    tetra_ids = [
        i for i, row in enumerate(p["tet_indices"]) if int(row[0]) in components[1]
    ]
    tets = p["tet_indices"][tetra_ids]
    assert local == conflict_graph(count, [tets - offset])

    # Edge endpoints require two colors. Its odd link cycle needs three more.
    links = collections.defaultdict(list)
    for ti, row in zip(tetra_ids, tets):
        ids = set(map(int, row))
        for edge in itertools.combinations(sorted(ids), 2):
            a, b = sorted(ids - set(edge))
            links[edge].append((a, b, ti))
    witness = None
    for edge, entries in links.items():
        link = nx.Graph()
        link.add_edges_from((a, b) for a, b, _ in entries)
        odd = next((c for c in nx.cycle_basis(link) if len(c) % 2), None)
        if odd is None:
            continue
        tet_ids = [
            next(ti for u, v, ti in entries if {u, v} == {a, b})
            for a, b in zip(odd, odd[1:] + odd[:1])
        ]
        assert all(v in graph[u] for u in edge for v in odd)
        assert edge[1] in graph[edge[0]]
        assert all(b in graph[a] for a, b in zip(odd, odd[1:] + odd[:1]))
        witness = dict(
            edge=list(edge),
            odd_cycle=odd,
            tetrahedron_ids=tet_ids,
            tetrahedra=p["tet_indices"][tet_ids].tolist(),
            lower_bound=5,
        )
        break
    assert witness is not None
    exact = {str(k): solve_k(local, tets[0] - offset, k) for k in (5, 6)}
    assert exact["5"]["status"] == "unsat" and exact["6"]["status"] == "sat", exact
    six = colors.copy()
    for component in components[1:]:
        six[sorted(component)] = exact["6"]["colors"]
    validate_coloring(graph, six)
    assert int(six.max()) == 5
    np.save("results/dsatur-six-colors.npy", six)
    strict = conflict_graph(
        n, [p[k] for k in ("tri_indices", "tet_indices", "edge_indices")]
    )
    strict_conflicts = sum(
        six[u] == six[v] for v, adj in enumerate(strict) for u in adj if u > v
    )
    report = dict(
        scope="Offline native-compatible triangle/tet graph audit. No recoloring adoption or simulation claim. SAT cost is not the online coloring cost.",
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        components=rows,
        first_seventh_color=first_seventh(graph, colors),
        four_color_counterexample=witness,
        finger_graphs_equal_after_offset=True,
        z3_version=z3.get_version_string(),
        exact=exact,
        six_color_counts=np.bincount(six).tolist(),
        six_color_native_conflicts=0,
        six_color_strict_conflicts=int(strict_conflicts),
    )
    Path("results/dsatur-minimum.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "exact"}, indent=2))
    print(
        "EXACT",
        {
            k: {kk: vv for kk, vv in v.items() if kk != "colors"}
            for k, v in exact.items()
        },
    )


if __name__ == "__main__":
    main()
