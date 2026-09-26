"""Bounded color-entry coordinate windows; topology only, no numerical values."""

import numpy as np


def precompute_plan(plan, budget=64):
    jobs, ranges, entries, others = plan
    vertices = jobs.shape[2]
    if budget < 3 * vertices:
        raise ValueError("Window must fit one complete incidence packet")
    result_ranges = np.zeros_like(ranges)
    descriptors = np.full((len(entries), 4, vertices), -1, np.int32)
    windows, neighbors = [], []
    occurrences = unique = 0
    for c, b, kind in np.ndindex(ranges.shape[:3]):
        begin, end = ranges[c, b, kind]
        first = len(windows)
        start, lookup = int(begin), {}
        degree = 3 if kind == 0 else 4

        def flush(stop):
            nonlocal start, lookup, unique
            if stop > start:
                row = np.full(budget, -1, np.int32)
                row[: len(lookup)] = list(lookup)
                neighbors.append(row)
                windows.append((start, stop))
                unique += len(lookup)
            start, lookup = stop, {}

        for step in range(begin, end):
            required = {
                int(others[step, j, v])
                for v in range(vertices)
                if entries[step, v] >= 0
                for j in range(degree - 1)
            }
            if len(required | lookup.keys()) > budget:
                flush(step)
            for v in range(vertices):
                entry = int(entries[step, v])
                if entry < 0:
                    continue
                e, corner = divmod(entry, degree)
                if e >= 2**29:
                    raise OverflowError("Compact element identity exceeds int32")
                descriptors[step, 0, v] = e * 4 + corner
                for j in range(degree - 1):
                    vertex = int(others[step, j, v])
                    if vertex not in lookup:
                        lookup[vertex] = len(lookup)
                    descriptors[step, j + 1, v] = lookup[vertex]
                    occurrences += 1
        flush(int(end))
        result_ranges[c, b, kind] = (first, len(windows))
    arrays = (
        jobs,
        result_ranges,
        descriptors,
        np.asarray(windows or [(0, 0)], np.int32),
        np.asarray(neighbors or [np.full(budget, -1, np.int32)], np.int32),
    )
    return arrays, dict(
        windows=len(windows),
        coordinate_occurrences=occurrences,
        unique_coordinate_loads=unique,
        coordinate_reduction=1 - unique / max(1, occurrences),
        topology_bytes=sum(x.nbytes for x in arrays),
    )


def neighborhood_plan(plan, budget=128):
    """Retain a complete tile's Q across kinds when it fits the byte budget.

    Large neighborhoods use bounded windows in original incidence order.
    No cross-color reuse; no numerical data enters this topology compilation.
    """
    jobs, raw_ranges, entries, other = plan
    vertices = jobs.shape[2]
    if budget < 3 * vertices:
        raise ValueError("Neighbor budget must fit a packet")
    ranges = np.zeros_like(raw_ranges)
    desc = np.full((len(entries), 4, vertices), -1, np.int32)
    windows, groups = [], []
    occurrences = unique = resident = 0
    for color, block in np.ndindex(jobs.shape[:2]):
        union = {}
        for kind in range(3):
            for step in range(*raw_ranges[color, block, kind]):
                for v in range(vertices):
                    if entries[step, v] >= 0:
                        for j in range(2 if kind == 0 else 3):
                            vertex = int(other[step, j, v])
                            union.setdefault(vertex, len(union))
        whole = len(union) <= budget and bool(union)

        def add_group(lookup):
            nonlocal unique
            row = np.full(budget, -1, np.int32)
            row[: len(lookup)] = list(lookup)
            groups.append(row)
            unique += len(lookup)
            return len(groups) - 1

        whole_group = add_group(union) if whole else -1
        resident += int(whole)
        for kind in range(3):
            begin, end = map(int, raw_ranges[color, block, kind])
            first = len(windows)
            start = begin
            lookup = dict(union) if whole else {}
            degree = 3 if kind == 0 else 4
            for step in range(begin, end):
                required = {
                    int(other[step, j, v])
                    for v in range(vertices)
                    if entries[step, v] >= 0
                    for j in range(degree - 1)
                }
                if len(required | lookup.keys()) > budget:
                    windows.append((start, step, add_group(lookup)))
                    start = step
                    lookup = {}
                for v in range(vertices):
                    encoded = int(entries[step, v])
                    if encoded < 0:
                        continue
                    e, corner = divmod(encoded, degree)
                    if e >= 2**29:
                        raise OverflowError("Compact identity exceeds int32")
                    desc[step, 0, v] = e * 4 + corner
                    for j in range(degree - 1):
                        vertex = int(other[step, j, v])
                        lookup.setdefault(vertex, len(lookup))
                        desc[step, j + 1, v] = lookup[vertex]
                        occurrences += 1
            if end > start:
                windows.append(
                    (start, end, whole_group if whole else add_group(lookup))
                )
            ranges[color, block, kind] = (first, len(windows))
    arrays = (
        jobs,
        ranges,
        desc,
        np.asarray(windows or [(0, 0, 0)], np.int32),
        np.asarray(groups or [np.full(budget, -1, np.int32)], np.int32),
    )
    return arrays, dict(
        windows=len(windows),
        coordinate_groups=len(groups),
        whole_neighborhood_tiles=resident,
        coordinate_occurrences=occurrences,
        unique_coordinate_loads=unique,
        coordinate_reduction=1 - unique / max(1, occurrences),
        topology_bytes=sum(x.nbytes for x in arrays),
    )
