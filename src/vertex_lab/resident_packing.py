"""Static spatial ownership and exact visibility masks for resident tiles."""

import numpy as np


def spatial_order(q, blocks):
    capacity = (len(q) + blocks - 1) // blocks

    def split(ids, count):
        if count == 1:
            return np.sort(ids)
        axis = np.ptp(q[ids], axis=0).argmax()
        ids = ids[np.lexsort((ids, q[ids, axis]))]
        left = count // 2
        cut = left * capacity
        return np.r_[split(ids[:cut], left), split(ids[cut:], count - left)]

    return split(np.arange(len(q)), blocks).astype(np.int32)


def prepare(a, permutation, blocks):
    n = len(permutation)
    np.testing.assert_array_equal(np.sort(permutation), np.arange(n))
    assert np.all((a["particle_colors"] >= 0) & (a["particle_colors"] < 8))
    assert int(a["particle_colors"].max()) == 7
    inverse = np.argsort(permutation)
    out = {k: v.copy() for k, v in a.items()}
    for key in [
        "particle_mass",
        "particle_flags",
        "particle_colors",
        "reference",
        "old_q",
        "inertia",
    ]:
        out[key] = a[key][permutation]
    for key in ["trace_q", "trace_dstar", "trace_qout", "trace_dout", "trace_t"]:
        out[key] = a[key][:, permutation]
    for key in ["tri_indices", "tet_indices", "edge_indices", "contact_ids"]:
        rows = a[key]
        out[key] = np.where(rows >= 0, inverse[np.maximum(rows, 0)], -1).astype(
            np.int32
        )
    out["dat_candidates"][:, 1:] = inverse[a["dat_candidates"][:, 1:]]
    cap = (n + blocks - 1) // blocks
    colors = out["particle_colors"]
    nc = int(colors.max()) + 1
    lists = [
        [np.flatnonzero((np.arange(n) // cap == b) & (colors == c)) for c in range(nc)]
        for b in range(blocks)
    ]
    width = max(len(ids) for block in lists for ids in block)
    jobs = np.full((blocks, nc, width), -1, np.int32)
    counts = np.zeros((blocks, nc), np.int32)
    for b in range(blocks):
        for c in range(nc):
            ids = lists[b][c]
            jobs[b, c, : len(ids)] = ids
            counts[b, c] = len(ids)
    static = np.zeros(n, np.int32)

    def mark(rows, mask):
        for row in rows:
            ids = row[row >= 0]
            if len(np.unique(ids // cap)) > 1:
                mask[ids] = 1

    for key in ["tri_indices", "tet_indices", "edge_indices"]:
        mark(out[key], static)
    expected = np.stack([static, np.zeros(n, np.int32)], axis=1)
    mark(out["contact_ids"], expected[:, 0])
    expected[out["dat_candidates"][:, 1:].ravel(), 1] = 1
    return out, jobs, counts, static, expected


def traffic(a, cap, mask):
    # Source-level vector requests; excludes compiler CSE/cache hits, immutable
    # fields, index loads, dual and metadata. This is not a DRAM-byte counter.
    internal = remote = 0
    for key in ["tri_indices", "tet_indices", "edge_indices", "contact_ids"]:
        for row in a[key]:
            ids = row[row >= 0]
            for v in ids:
                if (a["particle_flags"][v] & 1) and a["particle_mass"][v] != 0:
                    internal += int(np.sum(ids // cap == v // cap))
                    remote += int(np.sum(ids // cap != v // cap))
    n = len(a["reference"])
    nc = int(a["particle_colors"].max()) + 1
    boundary = int(mask[:, 0].sum())
    endpoints = int(mask[:, 1].sum())
    return dict(
        owned_position_requests=internal,
        remote_position_requests=remote,
        owned_fraction=internal / (internal + remote),
        boundary_vertices=boundary,
        candidate_endpoint_vertices=endpoints,
        baseline_apply_qd_bytes=nc * n * 3 * 4 * 2,
        resident_qd_publication_bytes=((nc - 1) * boundary + n + nc * endpoints + n)
        * 3
        * 4,
        note="Logical endpoint vector requests, not measured physical traffic; arithmetic can repeat/CSE reads.",
    )


def balanced_order(q, colors, blocks):
    """Fixed color quotas per spatial tile; no change to the color labels."""
    from scipy.optimize import linear_sum_assignment

    n = len(q)
    cap = (n + blocks - 1) // blocks
    initial = spatial_order(q, blocks)
    centers = np.array(
        [q[initial[b * cap : min((b + 1) * cap, n)]].mean(0) for b in range(blocks)]
    )
    remaining = np.minimum(cap, np.maximum(0, n - np.arange(blocks) * cap))
    owner = np.empty(n, np.int32)
    for color in range(int(colors.max()) + 1):
        ids = np.flatnonzero(colors == color)
        exact = len(ids) * remaining / remaining.sum()
        quota = np.floor(exact).astype(int)
        for b in np.argsort(-(exact - quota), kind="stable")[: len(ids) - quota.sum()]:
            quota[b] += 1
        slots = np.repeat(np.arange(blocks), quota)
        cost = ((q[ids, None, :].astype(float) - centers[slots][None, :, :]) ** 2).sum(
            2
        )
        rows, cols = linear_sum_assignment(cost)
        owner[ids[rows]] = slots[cols]
        remaining -= quota
    assert not remaining.any()
    return np.argsort(owner, kind="stable").astype(np.int32)
