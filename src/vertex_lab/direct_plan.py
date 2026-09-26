"""Immutable topology metadata for the direct local experiment; no physics."""

import numpy as np


def direct_descriptors(plan, spec, *, storage_pack=32):
    if storage_pack <= 0:
        raise ValueError("Storage pack must be positive")
    jobs, ranges, entries, neighbors = plan
    vertices = jobs.shape[2]
    vertex_count = int(jobs.max(initial=-1)) + 1
    # e, corner, material ID offset, rest offset, rest auxiliary offset,
    # prior offset, original four corner vertex IDs. Inactive rows remain -1.
    desc = np.full((len(entries), 10, vertices), -1, np.int64)
    for color in range(len(jobs)):
        for block in range(jobs.shape[1]):
            for kind in range(3):
                degree = 3 if kind == 0 else 4
                for step in range(*ranges[color, block, kind]):
                    for v in range(vertices):
                        entry = int(entries[step, v])
                        if entry < 0:
                            continue
                        e, corner = divmod(entry, degree)
                        if e >= (spec.nt, spec.ne, spec.nz)[kind]:
                            raise ValueError(
                                "Topology element exceeds material-kind count"
                            )
                        if kind == 0:
                            offsets = (e, e * 4, spec.nt * 4 + e, e * 3)
                        elif kind == 1:
                            offsets = (
                                spec.nt + e,
                                spec.nt * 5 + e,
                                spec.nt * 5 + spec.ne + e,
                                spec.nt * 3 + e,
                            )
                        else:
                            offsets = (
                                spec.nt + spec.ne + e,
                                spec.nt * 5 + spec.ne * 2 + e * 9,
                                0,
                                spec.nt * 3 + spec.ne + e * 6,
                            )
                        desc[step, :6, v] = (e, corner, *offsets)
                        others = neighbors[step, : degree - 1, v]
                        desc[step, 6 : 6 + degree, v] = np.insert(
                            others, corner, jobs[color, block, v]
                        )
    if desc[:, 6:, :].max(initial=-1) >= vertex_count:
        raise ValueError("Descriptor corner exceeds vertex range")
    if max(spec.geometry, spec.prior, spec.ids) * storage_pack > np.iinfo(np.int32).max:
        raise OverflowError("Pack-relative offset exceeds int32")
    if desc.max(initial=0) > np.iinfo(np.int32).max:
        raise OverflowError("Topology descriptor exceeds int32")
    if (desc[:, 6:, :].max(initial=0) + 1) * 3 * storage_pack > np.iinfo(np.int32).max:
        raise OverflowError("Coordinate pack-relative offset exceeds int32")
    return desc.astype(np.int32)
