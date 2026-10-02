"""Build material incidence jobs; no generated source or solver imports."""

from dataclasses import dataclass
import hashlib
import math
import time

import numpy as np

from .packing import incidence
from .storage_plan import build_storage_plan, MATERIALS


@dataclass
class StaticGroup:
    arrays: dict
    steps: int
    blocks: int
    active_blocks: tuple
    material_kinds: int


def build_compact_static_plan(payloads):
    vertices = 16
    started = time.perf_counter()
    p = payloads[0]
    keys = ("tri_indices", "edge_indices", "tet_indices")
    for q in payloads[1:]:
        for key in (*keys, "particle_colors"):
            if not np.array_equal(p[key], q[key]):
                raise ValueError(
                    "A compiled world group requires identical topology/colors"
                )
    spec, ids, table, storage_meta = build_storage_plan(
        payloads, storage_pack=len(payloads)
    )
    geo_keys = (
        ("tri_poses", "tri_areas"),
        ("edge_rest_length", "edge_rest_angle"),
        ("tet_poses",),
    )
    geo_scales = (
        (spec.scales[0], spec.scales[1]),
        (spec.scales[2], spec.scales[3]),
        (spec.scales[4],),
    )
    gi, mi, greps, mreps = [], [], [], []
    for kind in range(3):
        for mode, inverse_list, rep_list in (("g", gi, greps), ("m", mi, mreps)):
            columns = []
            for q in payloads:
                if mode == "g":
                    cols = [
                        (
                            q[key].reshape(len(q[key]), int(np.prod(q[key].shape[1:])))
                            / scale
                        )
                        .astype(np.float32)
                        .view(np.uint32)
                        for key, scale in zip(geo_keys[kind], geo_scales[kind])
                    ]
                    columns.append(np.concatenate(cols, axis=1))
                else:
                    key, width = MATERIALS[kind]
                    columns.append(
                        np.ascontiguousarray(q[key][:, :width], np.float32).view(
                            np.uint32
                        )
                    )
            bits = np.concatenate(columns, axis=1)
            _, first, inv = np.unique(
                bits, axis=0, return_index=True, return_inverse=True
            )
            inverse_list.append(inv)
            rep_list.append(first.astype(np.int32))
    n = len(p["reference"])
    solve_n = int(np.sum(p["vertex_body"] < 0)) if "vertex_body" in p else n
    rows = [p[key] for key in keys]
    csrs = [incidence(row, n) for row in rows]
    sequences = []
    for vertex in range(n):
        records = []
        for kind, (row, (offset, inc)) in enumerate(zip(rows, csrs)):
            for item in inc[offset[vertex] : offset[vertex + 1]]:
                element, corner = divmod(int(item), row.shape[1])
                if np.any(row[element] < 0):
                    continue  # The original local program omits invalid associations.
                records.append(
                    (
                        kind,
                        element,
                        corner,
                        int(gi[kind][element]),
                        int(mi[kind][element]),
                        *map(int, row[element]),
                        *([0] if kind == 0 else []),
                    )
                )
        sequences.append(records)
    colors = p["particle_colors"]
    nc = int(colors.max()) + 1
    limit = max(
        n, *(len(r) for r in rows), *(len(r) for r in greps), *(len(r) for r in mreps)
    )
    dtype = "uint16" if limit < 65535 else "uint32"
    sentinel = int(np.iinfo(dtype).max)
    groups = []
    kind_masks = [
        sum(1 << k for k in {record[0] for record in seq}) for seq in sequences
    ]
    for material_kinds in sorted(set(kind_masks)):
        tiles = []
        for color in range(nc):
            owned = [
                v
                for v in range(solve_n)
                if colors[v] == color and kind_masks[v] == material_kinds
            ]
            owned.sort(
                key=lambda v: (
                    tuple(record[0] for record in sequences[v]),
                    tuple(record[2] for record in sequences[v]),
                )
            )
            tiles.append(
                [
                    owned[start : start + vertices]
                    for start in range(0, len(owned), vertices)
                ]
            )
        blocks = max(map(len, tiles))
        if blocks == 0:
            continue
        jobs = np.full((nc, blocks, vertices), -1, np.int32)
        steps = max(
            1, max(len(sequences[v]) for tile in tiles for vs in tile for v in vs)
        )
        generic = np.full((nc, blocks, steps, vertices, 9), sentinel, dtype)
        lengths = np.zeros((nc, blocks, vertices), np.int32)
        for color, tile in enumerate(tiles):
            for block, owned in enumerate(tile):
                jobs[color, block, : len(owned)] = owned
                for lane, vertex in enumerate(owned):
                    lengths[color, block, lane] = len(sequences[vertex])
                    for step, record in enumerate(sequences[vertex]):
                        generic[color, block, step, lane] = record
        arrays = dict(
            Jobs=jobs,
            Generic=generic,
            BlockSteps=lengths.reshape(nc, blocks, 2, vertices // 2).max(axis=3),
        )
        groups.append(
            StaticGroup(arrays, steps, blocks, tuple(map(len, tiles)), material_kinds)
        )
    # Coverage/association identity checks, no numerical integration.
    seen = [int(v) for group in groups for v in group.arrays["Jobs"].ravel() if v >= 0]
    if sorted(seen) != list(range(solve_n)):
        raise AssertionError("Every vertex must occur once per sweep")
    source_digest = hashlib.sha256()
    for q in payloads:
        for key in (
            *keys,
            "particle_colors",
            *(k for ks in geo_keys for k in ks),
            *(k for k, _ in MATERIALS),
        ):
            source_digest.update(np.ascontiguousarray(q[key]).tobytes())
    # One exponent per kind; preserves all values in a compact table without per-record scales.
    mat_scales = []
    for kind, (key, width) in enumerate(MATERIALS):
        maxima = [
            max(float(np.abs(q[key][:, f]).max(initial=0)) for q in payloads)
            for f in range(width)
        ]
        if kind != 1:
            maxima += [maxima[0] + maxima[1], 1.0]
        mat_scales.append(tuple(2.0 ** math.frexp(x)[1] if x else 1.0 for x in maxima))
    meta = dict(
        worlds=len(payloads),
        vertices=vertices,
        n=n,
        colors=nc,
        id_dtype=dtype,
        sentinel=sentinel,
        input_sha256=source_digest.hexdigest(),
        material_groups=len(groups),
        nonempty_blocks=sum(sum(g.active_blocks) for g in groups),
        metadata_bytes=sum(a.nbytes for g in groups for a in g.arrays.values()),
        construction_seconds=time.perf_counter() - started,
        storage=storage_meta,
    )
    return dict(
        spec=spec,
        material_ids=ids,
        material_table=table,
        greps=greps,
        mreps=mreps,
        gi=gi,
        mat_scales=tuple(mat_scales),
        groups=groups,
        metadata=meta,
    )
