"""Topology/template traffic model; no physics or device execution."""

import json
import numpy as np
from pathlib import Path

p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
meta = json.loads(Path("results/small-table-check.json").read_text())
scales = meta["metadata"]["scales"]
n = len(p["reference"])
colors = p["particle_colors"]
rows = [p[k] for k in ("tri_indices", "edge_indices", "tet_indices")]
mats = [p[k] for k in ("tri_materials", "edge_bending_properties", "tet_materials")]
gkeys = [
    ("tri_poses", "tri_areas"),
    ("edge_rest_length", "edge_rest_angle"),
    ("tet_poses",),
]
ids = []
vertices = [[[] for _ in range(n)] for _ in range(3)]
counts = np.zeros((n, 3), int)
sidx = 0
for kind in range(3):
    geo = []
    for k in gkeys[kind]:
        a = p[k].reshape(len(p[k]), -1)
        geo.append((a / scales[sidx]).astype(np.float16).view(np.uint16))
        sidx += 1
    _, gi = np.unique(np.concatenate(geo, axis=1), axis=0, return_inverse=True)
    fields = 2 if kind == 1 else 3
    mb = np.concatenate(
        [
            np.ascontiguousarray(
                mats[kind][:, :fields] * np.float32(1 + w / 1024)
            ).view(np.uint32)
            for w in range(8)
        ],
        axis=1,
    )
    _, mi = np.unique(mb, axis=0, return_inverse=True)
    ids.append((gi, mi))
    for e, r in enumerate(rows[kind]):
        valid = np.all(r >= 0)
        for v in r[r >= 0]:
            vertices[kind][v].append(e if valid else -1)
            counts[v, kind] += 1


def signature(v, geometry):
    return tuple(
        tuple(
            ((-1, -1) if geometry else -1)
            if e < 0
            else (
                (int(ids[k][1][e]), int(ids[k][0][e]))
                if geometry
                else int(ids[k][1][e])
            )
            for e in vertices[k][v]
        )
        for k in range(3)
    )


# None of these orders change an individual vertex's association order.
keys = {
    mode: [signature(v, mode == "material_geometry") for v in range(n)]
    for mode in ("material", "material_geometry")
}


def budget(mode):
    gf = np.zeros(3, int)
    mf = np.zeros(3, int)
    windows = 0
    slots = 0
    uniform = 0
    valid_total = 0
    uniform_valid = 0
    shared_reuse_bytes = 0
    index_reuse_bytes = 0
    warp_unique_bytes = 0
    for color in np.unique(colors):
        vv = np.flatnonzero(colors == color).tolist()
        vv.sort(
            key=(lambda v: (*counts[v], v))
            if mode == "baseline"
            else (lambda v: (keys[mode][v], v))
        )
        for begin in range(0, len(vv), 16):
            block = vv[begin : begin + 16]
            for k in range(3):
                gs = set()
                ms = set()
                steps = max(counts[v, k] for v in block)
                for step in range(steps):
                    es = [
                        vertices[k][v][step] if step < len(vertices[k][v]) else -1
                        for v in block
                    ]
                    for j in range(0, len(es), 4):
                        we = [e for e in es[j : j + 4] if e >= 0]
                        wg = len(set(int(ids[k][0][e]) for e in we))
                        wm = len(set(int(ids[k][1][e]) for e in we))
                        warp_unique_bytes += (
                            wg * [10, 4, 18][k] + wm * [20, 8, 20][k]
                        ) * 8
                    es = [e for e in es if e >= 0]
                    g = set(int(ids[k][0][e]) for e in es)
                    m = set(int(ids[k][1][e]) for e in es)
                    if len(gs | g) > 64 or len(ms | m) > 16:
                        gf[k] += len(gs)
                        mf[k] += len(ms)
                        windows += 1
                        gs = set()
                        ms = set()
                    gs |= g
                    ms |= m
                    slots += 16
                    valid_total += len(es)
                    if len(g) == 1 and len(m) == 1:
                        uniform += 1
                        uniform_valid += len(es)
                        shared_reuse_bytes += (len(es) - 1) * [30, 12, 38][k] * 8
                        index_reuse_bytes += (len(es) - 1) * 4
                if steps:
                    gf[k] += len(gs)
                    mf[k] += len(ms)
                    windows += 1
    return dict(
        geometry_fills=gf.tolist(),
        material_fills=mf.tolist(),
        windows=windows,
        global_parameter_payload_bytes=int(
            np.dot(gf, [10, 4, 18]) + np.dot(mf, [20, 8, 20])
        )
        * 8,
        template_index_slots=slots,
        uniform_step_packets=uniform,
        uniform_valid_incidences=uniform_valid,
        valid_incidences=valid_total,
        uniform_packet_logical_shared_saving_bytes=shared_reuse_bytes,
        uniform_packet_logical_index_saving_bytes=index_reuse_bytes,
        warp_unique_parameter_bytes=warp_unique_bytes,
    )


r = {k: budget(k) for k in ("baseline", "material", "material_geometry")}
assert (
    r["baseline"]["global_parameter_payload_bytes"]
    == meta["table_metadata"]["filled_value_bytes_per_sweep"]
)
r["logical_shared_parameter_read_bytes"] = (
    int(
        np.dot(
            [sum(e >= 0 for es in vertices[k] for e in es) for k in range(3)],
            [30, 12, 38],
        )
    )
    * 8
)
r["scope"] = (
    "Static traffic accounting only; original colors and incidence order, 16 vertices/block, 8 independent worlds. Candidate orders are illustrative lexicographic grouping, not an optimum or performance test. Logical bytes exclude sector/cache effects. warp_unique_parameter_bytes merges equal addresses within each 4vertex x8world warp for each incidence step: a payload-demand proxy, not measured shared transactions or LDS instruction savings. Block-level logical reuse counts are optimistic and require a new consumer; they do not subtract free existing hardware broadcasts twice."
)
Path("docs/records/vertex-grouping-traffic-budget.json").write_text(
    json.dumps(r, indent=2) + "\n"
)
print(json.dumps(r, indent=2))
