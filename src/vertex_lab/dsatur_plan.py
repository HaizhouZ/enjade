"""Recolor fixture metadata inside the original packed capacities."""

import numpy as np
from .packing import pack, INT
from .coloring import conflict_graph, validate_coloring


def recolor_fixture(original, variant):
    p = dict(original)
    if variant != "original":
        path = (
            "results/dsatur-native-colors.npy"
            if variant == "raw"
            else "results/dsatur-balanced-colors.npy"
        )
        p["particle_colors"] = np.load(path)
    graph = conflict_graph(
        len(p["reference"]), [p[k] for k in ("tri_indices", "tet_indices")]
    )
    validate_coloring(graph, p["particle_colors"])
    i, f = pack(original)
    packed, other_f = pack(p)
    assert np.array_equal(f, other_f)
    keys = list(INT)
    for key in (
        "particle_colors",
        "color_offsets",
        "color_ids",
        "update_offsets",
        "update_ids",
    ):
        index = keys.index(key)
        old_start, new_start = int(i[INT[key]]), int(packed[INT[key]])
        old_stop = int(i[INT[keys[index + 1]]]) if index + 1 < len(keys) else len(i)
        new_stop = (
            int(packed[INT[keys[index + 1]]]) if index + 1 < len(keys) else len(packed)
        )
        if new_stop - new_start > old_stop - old_start:
            raise ValueError(
                "Recoloring exceeds baseline packed capacity; rebuild dependent kernels"
            )
        i[old_start : old_start + new_stop - new_start] = packed[new_start:new_stop]
    i[1] = packed[1]
    # All field payloads, including new update ranges, agree with fresh packing.
    for index, key in enumerate(keys):
        begin = int(packed[INT[key]])
        end = (
            int(packed[INT[keys[index + 1]]]) if index + 1 < len(keys) else len(packed)
        )
        assert np.array_equal(
            i[int(i[INT[key]]) : int(i[INT[key]]) + end - begin], packed[begin:end]
        ), key
    return p, i, f
