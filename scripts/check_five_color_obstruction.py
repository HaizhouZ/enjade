"""Verify a small coloring obstruction by exhaustive search, without SAT/physics."""

import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np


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
    record = json.loads(Path("docs/records/dsatur-five-obstruction.json").read_text())
    fixture = Path("data/native-probes/probe_110/sweep.npz")
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == record["fixture_sha256"]
    p = dict(np.load(fixture))
    vertices = record["vertices"]
    edges = record["edges"]
    assert len(set(vertices)) == 30 and len({tuple(e) for e in edges}) == 120
    for (u, v), ti in zip(edges, record["edge_tetrahedra"], strict=True):
        assert {u, v} <= set(map(int, p["tet_indices"][ti]))
    fixed = record["enumeration"]["fixed_clique"]
    edge_set = {tuple(e) for e in edges}
    assert len(fixed) == 4
    assert all(tuple(sorted(e)) in edge_set for e in itertools.combinations(fixed, 2))
    # Any five-color solution can rename these four distinct colors to 0..3.
    # This removes color-name symmetry, never a valid coloring possibility.
    omitted = record["enumeration"]["omitted_vertex"]
    neighbors = sorted(v if u == omitted else u for u, v in edges if omitted in (u, v))
    assert neighbors == record["enumeration"]["neighbors"]
    rest = enumerate_five(
        [v for v in vertices if v != omitted], edges, fixed, neighbors
    )
    full = enumerate_five(vertices, edges, fixed)
    assert rest["solutions"] == 1 and full["solutions"] == 0
    pattern = next(iter(rest["neighbor_patterns"]))
    assert len(set(pattern.split(","))) == 5
    # Independently check the previously obtained six-color upper bound.
    six = json.loads(Path("docs/records/dsatur-minimum-results.json").read_text())[
        "exact"
    ]["6"]["colors"]
    assert all(six[u - 5625] != six[v - 5625] for u, v in edges)
    result = dict(
        omitted_vertex=omitted,
        neighbors=neighbors,
        remainder=rest,
        full=full,
        six_color_witness_valid=True,
        seconds=time.perf_counter() - started,
    )
    Path("results/dsatur-five-obstruction-verified.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
