"""Verify a small coloring obstruction by exhaustive search, without SAT/physics."""

import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.coloring import conflict_graph, dsatur


def enumerate_five(vertices, edges, fixed, neighbor_ids=()):
    index = {v: i for i, v in enumerate(vertices)}
    adjacent = [0] * len(vertices)
    for u, v in edges:
        if u in index and v in index:
            adjacent[index[u]] |= 1 << index[v]
            adjacent[index[v]] |= 1 << index[u]
    assigned = [-1] * len(vertices)
    masks = [0] * 5
    todo = (1 << len(vertices)) - 1
    for color, vertex in enumerate(fixed):
        i = index[vertex]
        assigned[i] = color
        masks[color] |= 1 << i
        todo ^= 1 << i
    result = dict(
        search_nodes=0, solutions=0, neighbor_patterns={}, first_coloring=None
    )

    def visit(remaining):
        result["search_nodes"] += 1
        if result["search_nodes"] > 1000000:
            raise RuntimeError("Verification budget exceeded; no conclusion accepted")
        if not remaining:
            result["solutions"] += 1
            pattern = ",".join(str(assigned[index[v]]) for v in neighbor_ids)
            result["neighbor_patterns"][pattern] = (
                result["neighbor_patterns"].get(pattern, 0) + 1
            )
            if result["first_coloring"] is None:
                result["first_coloring"] = dict(zip(vertices, assigned))
            return
        best, choices, best_rank = None, 0, None
        bits = remaining
        while bits:
            bit = bits & -bits
            bits ^= bit
            i = bit.bit_length() - 1
            available = sum(1 << c for c in range(5) if not adjacent[i] & masks[c])
            if not available:
                return
            rank = (available.bit_count(), -adjacent[i].bit_count(), i)
            if best_rank is None or rank < best_rank:
                best, choices, best_rank = i, available, rank
        bit = 1 << best
        while choices:
            color_bit = choices & -choices
            choices ^= color_bit
            color = color_bit.bit_length() - 1
            assigned[best] = color
            masks[color] |= bit
            visit(remaining ^ bit)
            masks[color] ^= bit
        assigned[best] = -1

    visit(todo)
    if result["first_coloring"]:
        colors = result["first_coloring"]
        assert all(
            colors[u] != colors[v] for u, v in edges if u in index and v in index
        )
    return result


def main():
    started = time.perf_counter()
    record = json.loads(Path("docs/records/dsatur-certificate.json").read_text())
    fixture = Path("data/native-probes/probe_110/sweep.npz")
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == record["fixture_sha256"]
    p = dict(np.load(fixture))
    vertices = record["vertices"]
    edges = record["edges"]
    assert len(set(vertices)) == 30 and len({tuple(e) for e in edges}) == 120
    for (u, v), ti in zip(edges, record["edge_tetrahedra"], strict=True):
        assert {u, v} <= set(map(int, p["tet_indices"][ti]))
    subset = set(vertices)
    rebuilt = {
        tuple(sorted((int(u), int(v))))
        for tet in p["tet_indices"]
        for u, v in itertools.combinations(tet, 2)
        if int(u) in subset and int(v) in subset
    }
    assert rebuilt == {tuple(e) for e in edges}
    assert all(
        p["particle_flags"][v] & 1 and p["particle_mass"][v] > 0 for v in vertices
    )
    fixed = record["fixed_clique"]
    edge_set = {tuple(e) for e in edges}
    assert len(fixed) == 4
    assert all(tuple(sorted(e)) in edge_set for e in itertools.combinations(fixed, 2))
    # Any five-color solution can rename these four distinct colors to 0..3.
    # This removes color-name symmetry, never a valid coloring possibility.
    omitted = record["omitted_vertex"]
    neighbors = sorted(v if u == omitted else u for u, v in edges if omitted in (u, v))
    assert neighbors == record["neighbors"]
    rest = enumerate_five(
        [v for v in vertices if v != omitted], edges, fixed, neighbors
    )
    full = enumerate_five(vertices, edges, fixed)
    assert rest["solutions"] == 1 and full["solutions"] == 0
    pattern = next(iter(rest["neighbor_patterns"]))
    assert len(set(pattern.split(","))) == 5
    # Also enumerate without assigning any colors in advance.
    unpinned_full = enumerate_five(vertices, edges, [])
    unpinned_rest = enumerate_five(
        [v for v in vertices if v != omitted], edges, [], neighbors
    )
    assert unpinned_full["solutions"] == 0 and unpinned_rest["solutions"] == 120
    assert all(
        len(set(pattern.split(","))) == 5
        for pattern in unpinned_rest["neighbor_patterns"]
    )
    # Validate the six-color upper bound against every real triangle/tetrahedron.
    cloth_n = record["finger_offsets"][0]
    cloth_tri = p["tri_indices"][np.all(p["tri_indices"] < cloth_n, axis=1)]
    cloth_colors, _ = dsatur(conflict_graph(cloth_n, [cloth_tri]))
    assert cloth_colors.max() == 2
    six = np.full(len(p["reference"]), -1, np.int32)
    six[:cloth_n] = cloth_colors
    for offset in record["finger_offsets"]:
        six[offset : offset + len(record["finger_colors"])] = record["finger_colors"]
    assert np.all((six >= 0) & (six < 6))
    for rows in (p["tri_indices"], p["tet_indices"]):
        assert all(len(set(six[row])) == len(row) for row in rows)
    result = dict(
        omitted_vertex=omitted,
        neighbors=neighbors,
        remainder=rest,
        full=full,
        six_color_witness_valid=True,
        unpinned_full_solutions=unpinned_full["solutions"],
        unpinned_remainder_solutions=unpinned_rest["solutions"],
        seconds=time.perf_counter() - started,
    )
    Path("results/coloring-certificate.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
