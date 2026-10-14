"""Independent bit-interleaving oracle and unchanged query identities."""

import numpy as np
from vertex_lab.contact.morton import morton_order


def oracle(points, ids):
    x = np.asarray(points, dtype=np.float64)
    if not len(x):
        return ids.copy()
    x = x - x.min(0)
    scale = x.max()
    q = (
        np.zeros_like(x, dtype=np.int64)
        if scale == 0
        else np.floor(x / scale * ((1 << 21) - 1)).astype(np.int64)
    )
    keys = [
        sum(
            ((int(row[a]) >> b) & 1) << (3 * b + a) for b in range(21) for a in range(3)
        )
        for row in q
    ]
    return ids[sorted(range(len(ids)), key=lambda i: (keys[i], int(ids[i])))]


rng = np.random.default_rng(17)
for n in (0, 1, 7, 129, 2025, 6603):
    ids = rng.permutation(n).astype(np.int32)
    for points in (
        rng.normal(size=(n, 3)),
        np.zeros((n, 3)),
        np.column_stack((np.arange(n), np.zeros((n, 2)))),
    ):
        expected = oracle(points, ids)
        np.testing.assert_array_equal(morton_order(points, ids), expected)
        np.testing.assert_array_equal(np.sort(expected), np.arange(n))
        np.testing.assert_array_equal(morton_order(points, ids), expected)
points = np.array([[0, 1, 2], [3, 0, 1], [1, 2, 3], [0, 1, 2]], dtype=float)
np.testing.assert_array_equal(morton_order(points), morton_order(points * 100 + 1024))
for invalid in (np.array([[np.nan, 0, 0]]), np.zeros((2, 2))):
    try:
        morton_order(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid coordinate accepted")
print("PASS Morton scalar oracle, degenerate axes, duplicates, units, finite inputs")
