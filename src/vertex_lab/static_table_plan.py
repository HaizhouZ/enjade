"""Exact static parameter equivalence and bounded shared-table topology.

Host work is representation construction only; derived material values and
volumes are prepared on GPU. Values are never shared between worlds.
"""

import time
import numpy as np


def static_table_plan(payloads, plan, capacity=64):
    if not payloads or capacity < plan[0].shape[2]:
        raise ValueError("Table capacity must fit one incidence packet")
    started = time.perf_counter()
    fields = (
        (("tri_materials", 3), ("tri_poses", 4), ("tri_areas", 1)),
        (
            ("edge_bending_properties", 2),
            ("edge_rest_length", 1),
            ("edge_rest_angle", 1),
        ),
        (("tet_materials", 3), ("tet_poses", 9)),
    )
    representatives, identities, unique_counts = [], [], []
    for kind, names in enumerate(fields):
        worlds = []
        for p in payloads:
            values = np.concatenate(
                [
                    np.asarray(p[name], np.float32).reshape(len(p[name]), -1)[:, :width]
                    for name, width in names
                ],
                axis=1,
            )
            if not np.isfinite(values).all():
                raise ValueError("Static parameters must be finite")
            worlds.append(values)
        if any(v.shape != worlds[0].shape for v in worlds):
            raise ValueError("World topology group must have matching element counts")
        bits = np.ascontiguousarray(np.concatenate(worlds, axis=1)).view(np.uint32)
        _, first, inverse = np.unique(
            bits, axis=0, return_index=True, return_inverse=True
        )
        # Verify exact representation, including signed zero, for EVERY world.
        assert np.array_equal(bits, bits[first][inverse])
        identities.append(inverse + len(representatives))
        representatives.extend((kind, int(e)) for e in first)
        unique_counts.append(len(first))
    jobs, raw_ranges, entries, _ = plan
    ranges = np.zeros_like(raw_ranges)
    ids = np.full_like(entries, -1)
    windows, rows, fill_by_kind = [], [], [0, 0, 0]
    for color, block, kind in np.ndindex(raw_ranges.shape[:3]):
        begin, end = map(int, raw_ranges[color, block, kind])
        first_window = len(windows)
        start, lookup = begin, {}

        def flush(stop):
            nonlocal start, lookup
            if stop > start:
                windows.append((start, stop, len(rows), len(lookup)))
                rows.extend(lookup)
                fill_by_kind[kind] += len(lookup)
            start, lookup = stop, {}

        for step in range(begin, end):
            active = entries[step] >= 0
            elements = entries[step, active] // (3 if kind == 0 else 4)
            templates = identities[kind][elements]
            if len(set(map(int, templates)) | lookup.keys()) > capacity:
                flush(step)
            for v, template in zip(np.flatnonzero(active), templates):
                template = int(template)
                lookup.setdefault(template, len(lookup))
                ids[step, v] = lookup[template]
        flush(end)
        ranges[color, block, kind] = (first_window, len(windows))
    arrays = dict(
        TemplateRanges=ranges,
        TemplateIds=ids,
        TemplateWindows=np.asarray(windows or [(0, 0, 0, 0)], np.int32),
        TemplateRows=np.asarray(rows or [0], np.int32),
        Representatives=np.asarray(representatives or [(0, 0)], np.int32),
    )
    width = np.asarray([10, 4, 15])
    return arrays, dict(
        worlds=len(payloads),
        capacity=capacity,
        unique_templates=unique_counts,
        windows=len(windows),
        template_fills_by_kind=fill_by_kind,
        filled_value_bytes_per_sweep=int(np.dot(fill_by_kind, width))
        * 4
        * len(payloads),
        logical_dictionary_bytes=int(np.dot(unique_counts, width)) * 4 * len(payloads),
        allocated_dictionary_bytes=len(representatives) * 16 * 4 * len(payloads),
        incidence_index_bytes=ids.nbytes,
        window_and_row_index_bytes=sum(
            arrays[k].nbytes
            for k in ("TemplateRanges", "TemplateWindows", "TemplateRows")
        ),
        shared_bytes=capacity * 16 * 4 * len(payloads),
        construction_seconds=time.perf_counter() - started,
        exact_reconstruction=True,
    )
