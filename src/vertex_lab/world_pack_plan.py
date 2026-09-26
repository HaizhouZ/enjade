"""Host topology descriptors only; no numerical solver or device runtime imports."""

import numpy as np

PACK = 32
VERTICES = 4


def topology_plan(p, *, preserve_order=False, vertices=VERTICES):
    """Expand all incidences; optionally retain physical within-color order."""
    from .packing import incidence

    if vertices <= 0:
        raise ValueError("Positive vertex tile required")
    colors = np.asarray(p["particle_colors"])
    n = len(colors)
    arrays = [p[k] for k in ("tri_indices", "edge_indices", "tet_indices")]
    csr = [incidence(a, n) for a in arrays]
    counts = np.stack([np.diff(o) for o, _ in csr], axis=1)
    nc = int(colors.max()) + 1
    blocks = max(
        (np.count_nonzero(colors == c) + vertices - 1) // vertices for c in range(nc)
    )
    jobs = np.full((nc, blocks, vertices), -1, np.int32)
    ranges = np.zeros((nc, blocks, 3, 2), np.int32)
    entries, neighbors = [], []
    for c in range(nc):
        ids = np.flatnonzero(colors == c)
        if not preserve_order:
            ids = ids[np.lexsort((ids, counts[ids, 2], counts[ids, 1], counts[ids, 0]))]
        for b in range(blocks):
            vs = ids[b * vertices : (b + 1) * vertices]
            jobs[c, b, : len(vs)] = vs
            for kind, (a, (offset, inc)) in enumerate(zip(arrays, csr)):
                begin = len(entries)
                width = a.shape[1]
                for k in range(max((counts[v, kind] for v in vs), default=0)):
                    es = np.full(vertices, -1, np.int32)
                    ns = np.zeros((3, vertices), np.int32)
                    for j, v in enumerate(vs):
                        if k < counts[v, kind]:
                            e = int(inc[offset[v] + k])
                            row = a[e // width]
                            if np.all(row >= 0):
                                es[j] = e
                                other = np.delete(row, e % width)
                                ns[: len(other), j] = other
                    entries.append(es)
                    neighbors.append(ns)
                ranges[c, b, kind] = (begin, len(entries))
    # Empty material sets still need valid descriptor tensor shapes. All ranges
    # stay empty; the sentinel is never consumed by a material iteration.
    return (
        jobs,
        ranges,
        np.asarray(entries or [np.full(vertices, -1, np.int32)], dtype=np.int32),
        np.asarray(neighbors or [np.zeros((3, vertices), np.int32)], dtype=np.int32),
    )
