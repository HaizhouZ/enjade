"""Exact, topology-only grouping and compact material coordinate descriptors."""

import numpy as np

from .packing import incidence
from .world_pack_plan import VERTICES

NEIGHBORS = 16
MESSAGES = 4


def locality_order(p, *, vertices=VERTICES):
    """Greedily group same-color readers; never change element/incidence order."""
    if vertices <= 0:
        raise ValueError("Positive locality group size required")
    colors = np.asarray(p["particle_colors"])
    n = len(colors)
    reads = [set() for _ in range(n)]
    degrees = np.zeros((n, 3), np.int32)
    for kind, key in enumerate(("tri_indices", "edge_indices", "tet_indices")):
        for row in p[key]:
            if np.all(row >= 0):
                for v in row:
                    reads[v].update(int(x) for x in row if x != v)
                    degrees[v, kind] += 1
    order = []
    degree_keys = [tuple(int(d) for d in row) for row in degrees]
    for color in range(int(colors.max()) + 1):
        remaining = set(int(v) for v in np.flatnonzero(colors == color))
        readers = {}
        degree_groups = {}
        for v in remaining:
            degree_groups.setdefault(degree_keys[v], set()).add(v)
            for neighbor in reads[v]:
                readers.setdefault(neighbor, set()).add(v)
        seeds = iter(sorted(remaining, key=lambda v: (*degree_keys[v], v)))
        while remaining:
            seed = next(v for v in seeds if v in remaining)
            group, union = [], set()
            maxima = np.zeros(3, np.int32)
            v = seed
            while True:
                group.append(v)
                remaining.remove(v)
                union.update(reads[v])
                maxima = np.maximum(maxima, degrees[v])
                if len(group) == vertices or not remaining:
                    break
                candidates = set()
                for neighbor in union:
                    candidates.update(readers[neighbor] & remaining)
                candidates.update(degree_groups[degree_keys[seed]] & remaining)
                if not candidates:
                    # Disconnected components: favor comparable work then ID.
                    candidates = remaining

                def score(candidate):
                    common = len(reads[candidate] & union)
                    added = len(reads[candidate] - union)
                    padding = sum(
                        max(d - int(m), 0) * len(group) + max(int(m) - d, 0)
                        for d, m in zip(degree_keys[candidate], maxima)
                    )
                    return (
                        -padding,
                        common / max(1, added),
                        -abs(candidate - seed),
                        -candidate,
                    )

                v = max(candidates, key=score)
            order.extend(group)
    return np.asarray(order, np.int32)


def permute_payload(p, order):
    """Remap native/runtime payload before packing; retain stable external IDs.

    order[storage] = external, inverse[external] = storage. Derived CSR/color/
    DAT update metadata is reconstructed by packing.pack from remapped endpoints.
    Caller must apply the same maps to any separately owned velocity/force data.
    """
    n = len(p["reference"])
    order = np.asarray(order, np.int32)
    if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Vertex order must be a complete bijection")
    inverse = np.empty(n, np.int32)
    inverse[order] = np.arange(n, dtype=np.int32)
    result = dict(p)
    for key in (
        "particle_flags",
        "particle_colors",
        "particle_mass",
        "reference",
        "old_q",
        "inertia",
    ):
        result[key] = np.asarray(p[key])[order].copy()
    for key in ("tri_indices", "edge_indices", "tet_indices", "contact_ids"):
        ids = np.asarray(p[key])
        if np.any(ids >= n):
            raise ValueError(f"Invalid vertex index in {key}")
        result[key] = np.where(ids >= 0, inverse[np.maximum(ids, 0)], ids).astype(
            np.int32
        )
    result["dat_candidates"] = np.array(p["dat_candidates"], copy=True)
    endpoints = result["dat_candidates"][:, 1:]
    if np.any(endpoints < 0) or np.any(endpoints >= n):
        raise ValueError("Invalid DAT endpoint")
    endpoints[:] = inverse[endpoints]
    return result, inverse


def compact_plan(p):
    """Consume physically ordered vertices; preserve CSR order inside windows."""
    colors = np.asarray(p["particle_colors"])
    n, nc = len(colors), int(colors.max()) + 1
    arrays = [p[k] for k in ("tri_indices", "edge_indices", "tet_indices")]
    csrs = [incidence(a, n) for a in arrays]
    blocks = max(
        (np.count_nonzero(colors == c) + VERTICES - 1) // VERTICES for c in range(nc)
    )
    jobs = np.full((nc, blocks, VERTICES), -1, np.int32)
    ranges = np.zeros((nc, blocks, 3, 2), np.int32)
    entries, slots, windows, neighbors = [], [], [], []
    occurrences = unique = valid_entries = padded_entries = 0
    for c in range(nc):
        ids = np.flatnonzero(colors == c)
        for b in range(blocks):
            vertices = ids[b * VERTICES : (b + 1) * VERTICES]
            jobs[c, b, : len(vertices)] = vertices
            for kind, (rows, (offsets, encoded)) in enumerate(zip(arrays, csrs)):
                window_begin = len(windows)
                start = len(entries)
                lookup = {}

                def flush():
                    nonlocal start, lookup, unique
                    if len(entries) == start:
                        return
                    windows.append((start, len(entries)))
                    ids = np.full(NEIGHBORS, -1, np.int32)
                    ids[: len(lookup)] = list(lookup)
                    neighbors.append(ids)
                    unique += len(lookup)
                    start, lookup = len(entries), {}

                arity = rows.shape[1]
                count = max((offsets[v + 1] - offsets[v] for v in vertices), default=0)
                for k in range(count):
                    es = np.full(VERTICES, -1, np.int32)
                    packet_neighbors = np.full((3, VERTICES), -1, np.int32)
                    for lane, v in enumerate(vertices):
                        if k < offsets[v + 1] - offsets[v]:
                            e = int(encoded[offsets[v] + k])
                            row = rows[e // arity]
                            if np.all(row >= 0):
                                es[lane] = e
                                packet_neighbors[: arity - 1, lane] = np.delete(
                                    row, e % arity
                                )
                    required = set(int(v) for v in packet_neighbors.ravel() if v >= 0)
                    if not np.any(es >= 0):
                        continue
                    if (
                        len(entries) - start == MESSAGES
                        or len(required | lookup.keys()) > NEIGHBORS
                    ):
                        flush()
                    if len(required) > NEIGHBORS:
                        raise ValueError("One incidence packet exceeds neighbor budget")
                    mapping = np.zeros((3, VERTICES), np.uint8)
                    for index in np.ndindex(packet_neighbors.shape):
                        v = int(packet_neighbors[index])
                        if v >= 0:
                            if v not in lookup:
                                lookup[v] = len(lookup)
                            mapping[index] = lookup[v]
                            occurrences += 1
                    entries.append(es)
                    slots.append(mapping)
                    valid_entries += int(np.count_nonzero(es >= 0))
                    padded_entries += VERTICES
                flush()
                ranges[c, b, kind] = (window_begin, len(windows))
    plan = (
        jobs,
        ranges,
        np.asarray(entries or [np.full(VERTICES, -1, np.int32)], np.int32),
        np.asarray(slots or [np.zeros((3, VERTICES), np.uint8)], np.uint8),
        np.asarray(windows or [(0, 0)], np.int32),
        np.asarray(neighbors or [np.full(NEIGHBORS, -1, np.int32)], np.int32),
    )
    stats = dict(
        coordinate_occurrences=occurrences,
        unique_coordinate_loads=unique,
        valid_entries=valid_entries,
        padded_entries=padded_entries,
        windows=len(windows),
        descriptor_bytes=sum(a.nbytes for a in plan),
        logical_coordinate_reduction=1 - unique / occurrences if occurrences else 0,
    )
    return plan, stats


def implementation_hash():
    """Bind a saved GPU comparison to all numerical/planning dependencies."""
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in (
        "compact_plan.py",
        "world_pack_compact.py",
        "world_pack.py",
        "world_pack_plan.py",
        "packing.py",
        "fields.py",
        "tile_math.py",
        "tile_contact.py",
        "tile_backend.py",
        "tile_worlds.py",
        "tile_material_state.py",
    ):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
