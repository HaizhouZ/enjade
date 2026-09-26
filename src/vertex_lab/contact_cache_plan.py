"""Contact identity/color metadata, no physical evaluation."""

import numpy as np


def contact_color_jobs(p):
    ids = p["contact_ids"]
    colors = p["particle_colors"]
    rows = []
    for c in range(int(colors.max()) + 1):
        present = np.zeros(len(ids), bool)
        for j in range(4):
            valid = ids[:, j] >= 0
            present[valid] |= colors[ids[valid, j]] == c
        rows.append(np.flatnonzero(present))
    result = np.full((len(rows), max(map(len, rows))), -1, np.int32)
    for c, row in enumerate(rows):
        result[c, : len(row)] = row
    return result
