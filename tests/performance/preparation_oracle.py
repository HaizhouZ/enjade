"""Frozen independent CPU oracles for GPU initialization; never production code."""

# ruff: noqa: E741
import hashlib
import math
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

PACK = 32


MATERIALS = (("tri_materials", 3), ("edge_bending_properties", 2), ("tet_materials", 3))


GEOMETRY = (
    "tri_poses",
    "tri_areas",
    "edge_rest_length",
    "edge_rest_angle",
    "tet_poses",
)


@dataclass(frozen=True)
class StorageSpec:
    nt: int
    ne: int
    nz: int
    capacities: tuple
    id_dtype: str
    scales: tuple

    @property
    def ids(self):
        return self.nt + self.ne + self.nz

    @property
    def table(self):
        return self.capacities[0] * 3 + self.capacities[1] * 2 + self.capacities[2] * 3

    @property
    def geometry(self):
        return self.nt * 5 + self.ne * 2 + self.nz * 9

    @property
    def prior(self):
        return self.nt * 3 + self.ne + self.nz * 6

    def constants(self):
        return (
            self.nt,
            self.ne,
            self.nz,
            *self.capacities,
            self.id_dtype,
            *self.scales,
        )


def build_storage_plan(payloads, *, storage_pack=PACK):
    """Metadata only; geometry/prior conversion is performed on GPU.

    Rebuild on edits: this immutable plan contains no references to mutable source
    material arrays. IDs never refer to another world's coefficients.
    """
    if storage_pack <= 0:
        raise ValueError("Storage pack must be positive")
    if not payloads:
        raise ValueError("At least one world is required")
    counts = tuple(len(payloads[0][key]) for key, _ in MATERIALS)
    groups, capacities = [], [1, 1, 1]
    digest = hashlib.sha256()
    maxima = np.zeros(5, np.float64)
    for payload in payloads:
        if tuple(len(payload[key]) for key, _ in MATERIALS) != counts:
            raise ValueError("Storage group requires matching element counts")
        world = []
        for kind, (key, width) in enumerate(MATERIALS):
            values = np.ascontiguousarray(payload[key][:, :width], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {key}")
            digest.update(values.tobytes())
            bits, inverse = np.unique(
                values.view(np.uint32), axis=0, return_inverse=True
            )
            capacities[kind] = max(capacities[kind], len(bits))
            world.append((bits.view(np.float32), inverse))
        for kind, key in enumerate(GEOMETRY):
            values = np.asarray(payload[key], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {key}")
            digest.update(values.tobytes())
            maxima[kind] = max(maxima[kind], float(np.abs(values).max(initial=0)))
        groups.append(world)
    limit = max(capacities)
    dtype = "uint8" if limit <= 256 else "uint16" if limit <= 65536 else "uint32"
    scales = tuple(
        2.0 ** min(127, max(-126, math.frexp(float(x))[1])) if x else 1.0
        for x in maxima
    )
    spec = StorageSpec(*counts, tuple(capacities), dtype, scales)
    packs = (len(payloads) + storage_pack - 1) // storage_pack
    ids = np.zeros((packs, max(1, spec.ids), storage_pack), dtype=dtype)
    table = np.zeros((packs, max(1, spec.table), storage_pack), np.float32)
    for w, world in enumerate(groups):
        ibase = tbase = 0
        for kind, ((_, width), (values, inverse)) in enumerate(zip(MATERIALS, world)):
            ids[w // storage_pack, ibase : ibase + counts[kind], w % storage_pack] = (
                inverse
            )
            table[w // storage_pack, tbase : tbase + values.size, w % storage_pack] = (
                values.ravel()
            )
            ibase += counts[kind]
            tbase += capacities[kind] * width
    return (
        spec,
        ids,
        table,
        dict(
            input_sha256=digest.hexdigest(),
            worlds=len(payloads),
            storage_pack=storage_pack,
            unique_materials_per_world=[[len(x[0]) for x in world] for world in groups],
            material_id_bytes=ids.nbytes,
            material_table_bytes=table.nbytes,
            scales=scales,
            capacities=capacities,
            id_dtype=dtype,
        ),
    )


def build_compact_static_plan(payloads):
    started = time.perf_counter()
    p = payloads[0]
    keys = ("tri_indices", "edge_indices", "tet_indices")
    for q in payloads[1:]:
        for key in keys:
            if not np.array_equal(p[key], q[key]):
                raise ValueError("A compiled world group requires identical topology")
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
    rows = [p[key] for key in keys]
    limit = max(
        n, *(len(r) for r in rows), *(len(r) for r in greps), *(len(r) for r in mreps)
    )
    dtype = "uint16" if limit < 65535 else "uint32"
    records = []
    for kind, topology in enumerate(rows):
        items = []
        for element, ids_row in enumerate(topology):
            if np.any(ids_row < 0):
                continue
            corners = list(map(int, ids_row)) + ([0] if kind == 0 else [])
            items.append(
                [element, int(gi[kind][element]), int(mi[kind][element]), *corners]
            )
        records.append(np.asarray(items, dtype=np.int32).reshape(-1, 7))
    source_digest = hashlib.sha256()
    for q in payloads:
        for key in (
            *keys,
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
        n=n,
        id_dtype=dtype,
        input_sha256=source_digest.hexdigest(),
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
        records=records,
        metadata=meta,
    )


def element_records(plan, soft_n):
    """Canonical material records, shared by geometry and BSR preparation."""
    for kind, records in enumerate(plan["records"]):
        arity = 3 if kind == 0 else 4
        if np.any(records[:, 3 : 3 + arity] >= soft_n):
            raise ValueError("Rigid proxy in material")
    return plan["records"]


def material_plan(local, soft):
    # Only topology/material input is read on the host. No contact snapshot.
    local._run("tables")
    state = {
        k: v.numpy()
        for k, v in local.values.items()
        if k
        in (
            "GeometryScale",
            "MaterialScale",
            "Geo0",
            "Geo0Tail",
            "Mat0",
            "Mat0Tail",
            "Geo1",
            "Mat1",
            "Mat1Tail",
        )
    }
    plan = local.plan
    records = element_records(plan, soft)
    dtype = np.dtype(
        [
            ("v", np.int32, 4),
            ("kind", np.int32),
            ("prior", np.int32),
            ("flags", np.int32),
            ("rest", np.float32, 4),
            ("c", np.float32, 5),
            ("measure", np.float32),
        ]
    )
    elems = np.zeros(sum(len(r) for r in records), dtype=dtype)
    adj = [[] for _ in range(soft)]
    GS = state["GeometryScale"]
    MS = state["MaterialScale"]
    off = 0
    for kind, rs in enumerate(records):
        if len(rs) == 0:
            continue
        assert kind < 2
        for rec in rs:
            e, g, m, *vs = map(int, rec)
            x = elems[off]
            x["v"] = vs
            x["kind"] = kind
            x["prior"] = e
            x["measure"] = 1
            if kind == 0:
                x["rest"] = state["Geo0"][g, 0] * GS[0]
                x["c"][:4] = state["Mat0"][m, 0] * MS[0, :4]
                x["c"][4] = 1 + float(state["Mat0Tail"][m, 0, 0]) * MS[0, 4]
                x["flags"] = int(state["Mat0Tail"][m, 0, 1].view(np.uint32))
                x["measure"] = float(state["Geo0Tail"][g, 0]) * GS[1]
            else:
                x["rest"][:2] = state["Geo1"][g, 0] * GS[2:4]
                x["c"][:2] = state["Mat1"][m, 0] * MS[1, :2]
                x["flags"] = int(state["Mat1Tail"][m, 0, 0].view(np.uint32))
            verts = vs[: 3 if kind == 0 else 4]
            for c, v in enumerate(verts):
                adj[v].append(off * 4 + c)
            off += 1

    links = defaultdict(list)
    neighbors = [set() for _ in range(soft)]
    for e, item in enumerate(elems):
        arity = 3 if item["kind"] == 0 else 4
        vertices = item["v"][:arity]
        for a, v in enumerate(vertices):
            neighbors[v].update(map(int, vertices))
            for b in range(a, arity):
                u = int(vertices[b])
                i, j = (a, b) if v <= u else (b, a)
                links[min(v, u), max(v, u)].append(e * 16 + i * 4 + j)
    for v in range(soft):
        links.setdefault((v, v), [])
    pairs = sorted(links)
    sources = [code for pair in pairs for code in links[pair]]
    offsets = np.r_[0, np.cumsum([len(links[pair]) for pair in pairs])].astype(np.int32)
    return dict(
        elements=elems.view(np.uint8),
        records=records,
        offsets=np.r_[0, np.cumsum([len(row) for row in adj])].astype(np.int32),
        inc=np.array([code for row in adj for code in row], np.int32),
        pairs=np.array(pairs, np.int32),
        sources=np.array(sources, np.int32),
        contributions=offsets,
        material_rows=np.r_[0, np.cumsum([len(row) for row in neighbors])].astype(
            np.int32
        ),
        material_cols=np.array([u for row in neighbors for u in sorted(row)], np.int32),
    )


def query_order(world, kind, tree=None):
    """Execution IDs matching the queried tree, without changing physical IDs."""
    model = world.model
    if kind == 0:
        ids = np.flatnonzero(model.collision_vertex_mask[world.storage_order]).astype(
            np.int32
        )
        centers = model.rest[world.storage_order[ids]]
    else:
        ids = np.arange(len(model.collision_edges), dtype=np.int32)
        centers = model.rest[model.collision_edges[:, 2:]].mean(axis=1)
    if tree is None:
        return morton_order(centers, ids)
    leaves = np.asarray(tree)[np.asarray(tree)[:, 3] >= 0, 3]
    if kind == 1:
        return leaves.copy()
    # A vertex can belong to several leaves: assign one stable owner solely
    # for scheduling. Keep isolated collision particles rather than dropping them.
    ranks = np.full(len(model.rest), len(leaves), dtype=np.int32)
    for rank, primitive in enumerate(leaves):
        vertices = model.collision_triangles[primitive]
        ranks[vertices] = np.minimum(ranks[vertices], rank)
    order = morton_order(centers, ids)
    connected = ranks[world.storage_order[ids]] < len(leaves)
    incident = ids[connected]
    incident = incident[np.lexsort((incident, ranks[world.storage_order[incident]]))]
    isolated = order[ranks[world.storage_order[order]] == len(leaves)]
    return np.concatenate((incident, isolated))


def morton_order(points, ids=None):
    """Return IDs ordered by 63-bit Morton code, then by stable physical ID.

    Scene preparation only. Use vectorized bit dilation (not per-point Python
    loops); a common axis scale preserves the geometry's aspect ratio. Float64
    subtraction avoids overflowing finite FP32 coordinate ranges. Quantization
    affects execution order only and never collision bounds or predicates.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Morton points must be a finite (n, 3) array")
    ids = np.arange(len(points), dtype=np.int32) if ids is None else np.asarray(ids)
    if ids.shape != (len(points),) or ids.dtype.kind not in "iu":
        raise ValueError("Morton IDs must be one integer per point")
    if len(points) < 2:
        return ids.copy()
    relative = points - points.min(axis=0)
    extent = relative.max()
    quantized = (
        np.zeros(points.shape, dtype=np.uint64)
        if extent == 0
        else np.floor((relative / extent) * ((1 << 21) - 1)).astype(np.uint64)
    )
    # Spread the 21 bits of each axis into every third bit of a uint64.
    x = quantized
    for shift, mask in (
        (32, 0x1F00000000FFFF),
        (16, 0x1F0000FF0000FF),
        (8, 0x100F00F00F00F00F),
        (4, 0x10C30C30C30C30C3),
        (2, 0x1249249249249249),
    ):
        x = (x | (x << np.uint64(shift))) & np.uint64(mask)
    keys = x[:, 0] | (x[:, 1] << np.uint64(1)) | (x[:, 2] << np.uint64(2))
    return ids[np.lexsort((ids, keys))].copy()


def build_tree(rest, primitives):
    """Preorder nodes [left, right, escape, primitive]; level IDs for GPU refit."""
    centers = rest[primitives].mean(axis=1) if len(primitives) else np.empty((0, 3))
    nodes, levels = [], []

    def build(ids, depth):
        node = len(nodes)
        nodes.append([-1, -1, -1, -1])
        if depth == len(levels):
            levels.append([])
        levels[depth].append(node)
        if len(ids) == 1:
            nodes[node][3] = int(ids[0])
        else:
            axis = int(np.ptp(centers[ids], axis=0).argmax())
            order = ids[np.argsort(centers[ids, axis], kind="stable")]
            mid = len(order) // 2
            nodes[node][0] = build(order[:mid], depth + 1)
            nodes[node][1] = build(order[mid:], depth + 1)
        nodes[node][2] = len(nodes)
        return node

    if len(primitives):
        build(np.arange(len(primitives)), 0)
    else:
        nodes = [[-1, -1, 1, -1]]
    internal = [[i for i in row if nodes[i][3] < 0] for row in levels]
    leaves = [i for i, row in enumerate(nodes) if row[3] >= 0]
    return np.asarray(nodes, np.int32), [np.asarray(leaves, np.int32)] + [
        np.asarray(row, np.int32) for row in reversed(internal) if row
    ]


def build_query_plan(tree, query_ids, lanes, *, symmetric=False):
    """Resolve topology-only walks once; bounds and dirty tests remain dynamic."""
    if lanes < 1 or lanes & (lanes - 1):
        raise ValueError("Query subdivision must be a positive power of two")
    tree = np.asarray(tree, dtype=np.int32)
    query_ids = np.asarray(query_ids, dtype=np.int32)
    count, nodes = len(query_ids), len(tree)
    result = np.zeros((count + lanes, 2), dtype=np.int32)
    result[:count, 0] = query_ids
    if symmetric:
        leaf_nodes = np.flatnonzero(tree[:, 3] >= 0)
        lookup = np.empty(len(leaf_nodes), dtype=np.int32)
        lookup[tree[leaf_nodes, 3]] = leaf_nodes
        result[:count, 1] = lookup[query_ids] + 1
    for lane in range(lanes):
        node = 0
        for level in range(lanes.bit_length() - 1):
            branch = (lane >> (lanes.bit_length() - 2 - level)) & 1
            if node < nodes:
                if tree[node, 3] < 0:
                    child = int(tree[node, branch])
                    node = child if child >= 0 else nodes
                elif branch:
                    node = nodes
        result[count + lane] = (node, tree[node, 2] if node < nodes else nodes)
    return result
