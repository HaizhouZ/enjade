"""Compact read sets for the original striped jobs; valid for one contact topology."""

import hashlib
import numpy as np
from .packing import incidence


def topology_hash(a):
    digest = hashlib.sha256()
    for name in (
        "particle_colors",
        "tri_indices",
        "tet_indices",
        "edge_indices",
        "contact_ids",
    ):
        value = np.ascontiguousarray(a[name], dtype=np.int32)
        digest.update(name.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def prepare_gather(a, blocks=24, vertices=40):
    n = len(a["particle_colors"])
    color_ids = [np.flatnonzero(a["particle_colors"] == c) for c in range(8)]
    assert len(np.unique(a["particle_colors"])) == 8
    assert max(map(len, color_ids)) <= blocks * vertices
    tables = []
    for key in ("tri_indices", "edge_indices", "tet_indices", "contact_ids"):
        rows = a[key]
        offsets, inc = incidence(rows, n)
        tables.append((rows, offsets, inc))
    required = []
    for bx in range(blocks):
        index = (np.arange(vertices) // 4 * blocks + bx) * 4 + np.arange(vertices) % 4
        jobs = np.concatenate([ids[index[index < len(ids)]] for ids in color_ids])
        reads = [jobs]
        for rows, offsets, inc in tables:
            selected = np.concatenate([inc[offsets[v] : offsets[v + 1]] for v in jobs])
            reads.append(rows[np.unique(selected // rows.shape[1])].ravel())
        ids = np.unique(np.concatenate(reads))
        required.append(ids[ids >= 0].astype(np.int32))
    counts = np.array([len(ids) for ids in required], np.int32)
    capacity = int(counts.max())
    gather = np.zeros((blocks, capacity), np.int32)
    lookup = np.full((blocks, n), -1, np.int32)
    for bx, ids in enumerate(required):
        gather[bx, : len(ids)] = ids
        lookup[bx, ids] = np.arange(len(ids), dtype=np.int32)
    return dict(
        gather=gather,
        counts=counts,
        lookup=lookup,
        topology=topology_hash(a),
        blocks=blocks,
        vertices=vertices,
    )


def validate_gather(plan, a):
    if plan["topology"] != topology_hash(a):
        raise ValueError("Gather plan does not match the current contact/work topology")
    gather, counts, lookup = (plan[k] for k in ("gather", "counts", "lookup"))
    assert gather.shape[0] == plan["blocks"]
    assert np.all((counts >= 0) & (counts <= gather.shape[1]))
    for bx, count in enumerate(counts):
        ids = gather[bx, :count]
        np.testing.assert_array_equal(lookup[bx, ids], np.arange(count))
