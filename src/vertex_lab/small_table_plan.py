"""Factored material/FP16-geometry tables; representation work, no CPU solver."""

import time
import numpy as np


def small_table_plan(payloads, plan, spec):
    if not payloads or plan[0].shape[2] > 16:
        raise ValueError(
            "A nonempty world group and at most16 vertices per tile are required"
        )
    started = time.perf_counter()
    materials = (
        ("tri_materials", 3),
        ("edge_bending_properties", 2),
        ("tet_materials", 3),
    )
    geometry = (
        ("tri_poses", "tri_areas"),
        ("edge_rest_length", "edge_rest_angle"),
        ("tet_poses",),
    )
    scales = (
        (spec.scales[0], spec.scales[1]),
        (spec.scales[2], spec.scales[3]),
        (spec.scales[4],),
    )
    reps = {"Geometry": [], "Material": []}
    identities = {"Geometry": [], "Material": []}
    errors = []
    counts = {"Geometry": [], "Material": []}
    for kind in range(3):
        for name in reps:
            values = []
            for p in payloads:
                if name == "Material":
                    key, width = materials[kind]
                    raw = np.ascontiguousarray(p[key][:, :width], np.float32)
                    if not np.isfinite(raw).all():
                        raise ValueError("Material table must be finite")
                    value = raw.view(np.uint32)
                else:
                    fields = []
                    for key, scale in zip(geometry[kind], scales[kind]):
                        original = np.asarray(p[key], np.float32).reshape(
                            len(p[key]), -1
                        )
                        half = (original / np.float32(scale)).astype(np.float16)
                        if not np.isfinite(half).all():
                            raise ValueError("Geometry encoding overflow")
                        decoded = half.astype(np.float32) * np.float32(scale)
                        errors.append(
                            dict(
                                field=key,
                                max_abs=float(
                                    np.max(np.abs(decoded - original), initial=0)
                                ),
                            )
                        )
                        fields.append(half.view(np.uint16))
                    value = np.concatenate(fields, axis=1)
                values.append(value)
            bits = np.concatenate(values, axis=1)
            _, first, inverse = np.unique(
                bits, axis=0, return_index=True, return_inverse=True
            )
            assert np.array_equal(bits, bits[first][inverse])
            identities[name].append(inverse + len(reps[name]))
            reps[name].extend((kind, int(e)) for e in first)
            counts[name].append(len(first))
    jobs, raw, entries, _ = plan
    ranges = np.zeros_like(raw)
    ids = np.full_like(entries, -1)
    windows, grows, mrows = [], [], []
    gfills, mfills = [0, 0, 0], [0, 0, 0]
    for color, block, kind in np.ndindex(raw.shape[:3]):
        begin, end = map(int, raw[color, block, kind])
        first_window = len(windows)
        start, gl, ml = begin, {}, {}

        def flush(stop):
            nonlocal start, gl, ml
            if stop > start:
                windows.append((start, stop, len(grows), len(gl), len(mrows), len(ml)))
                grows.extend(gl)
                mrows.extend(ml)
                gfills[kind] += len(gl)
                mfills[kind] += len(ml)
            start, gl, ml = stop, {}, {}

        for step in range(begin, end):
            active = np.flatnonzero(entries[step] >= 0)
            e = entries[step, active] // (3 if kind == 0 else 4)
            gi, mi = identities["Geometry"][kind][e], identities["Material"][kind][e]
            if (
                len(set(map(int, gi)) | gl.keys()) > 64
                or len(set(map(int, mi)) | ml.keys()) > 16
            ):
                flush(step)
            for v, g, m in zip(active, gi, mi):
                g, m = int(g), int(m)
                gl.setdefault(g, len(gl))
                ml.setdefault(m, len(ml))
                ids[step, v] = gl[g] | (ml[m] << 6)
        flush(end)
        ranges[color, block, kind] = first_window, len(windows)
    arrays = dict(
        TemplateRanges=ranges,
        TemplateIds=ids,
        TemplateWindows=np.asarray(windows or [(0,) * 6], np.int32),
        GeometryRows=np.asarray(grows or [0], np.int32),
        MaterialRows=np.asarray(mrows or [0], np.int32),
        GeometryReps=np.asarray(reps["Geometry"] or [(0, 0)], np.int32),
        MaterialReps=np.asarray(reps["Material"] or [(0, 0)], np.int32),
    )
    nw = len(payloads)
    return arrays, dict(
        worlds=nw,
        unique_templates=counts,
        windows=len(windows),
        geometry_fills=gfills,
        material_fills=mfills,
        filled_value_bytes_per_sweep=int(
            np.dot(gfills, [5, 2, 9]) * 2 + np.dot(mfills, [5, 2, 5]) * 4
        )
        * nw,
        allocated_dictionary_bytes=(
            len(reps["Geometry"]) * 16 * 2 + len(reps["Material"]) * 8 * 4
        )
        * nw,
        incidence_index_bytes=ids.nbytes,
        window_and_row_index_bytes=sum(
            arrays[k].nbytes
            for k in (
                "TemplateRanges",
                "TemplateWindows",
                "GeometryRows",
                "MaterialRows",
            )
        ),
        shared_bytes=64 * 16 * 8 * 2 + 16 * 8 * 8 * 4,
        construction_seconds=time.perf_counter() - started,
        exact_encoded_reconstruction=True,
        geometry_rounding=errors,
    )
