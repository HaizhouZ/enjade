# ruff: noqa: E741
"""Material storage, incidence plans and the BSR assembly ABI."""

from dataclasses import dataclass
import hashlib
import math
import numpy as np
import time
from vertex_lab.common.packing import incidence
import ctypes
from collections import defaultdict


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


def element_records(plan, soft_n):
    """Canonical material records, shared by geometry and BSR preparation."""
    records = [dict() for _ in range(3)]
    sentinel = plan["metadata"]["sentinel"]
    for group in plan["groups"]:
        for rec in group.arrays["Generic"].reshape(-1, 9):
            if rec[0] == sentinel:
                continue
            k, e, _, g, m = map(int, rec[:5])
            ids = rec[5:9].astype(np.int64)
            ids[ids == sentinel] = -1
            arity = 3 if k == 0 else 4
            if np.any(ids[:arity] < 0):
                continue
            if np.any(ids[:arity] >= soft_n):
                raise ValueError("Rigid proxy in material")
            record = [e, g, m, *map(int, ids)]
            if e in records[k]:
                assert records[k][e] == record
            records[k][e] = record
    return [
        np.asarray([r[e] for e in sorted(r)], dtype=np.int32).reshape(-1, 7)
        for r in records
    ]


ptrs = [
    "elements",
    "offsets",
    "inc",
    "dest",
    "q",
    "prior0",
    "prior1",
    "F",
    "I",
    "coff",
    "cinc",
    "ids",
    "weights",
    "response",
    "data",
    "pose",
    "plane_state",
    "plane_active",
    "plane_depth",
    "plane_table",
    "body_mass",
    "body_mode",
    "body_plane",
    "joint_ids",
    "joint_jac",
    "joint_weight",
    "body_inverse",
    "coefficient_offsets",
    "coefficient_sources",
    "force_offsets",
    "force_sources",
    "element_blocks",
    "contact_inputs",
    "slot_rows",
    "body_ranges",
    "joint_offsets",
    "joint_entries",
    "body_partial",
    "joint_partial",
    "block_targets",
    "block_bounds",
    "block_offsets",
    "block_sources",
    "native_args",
    "resident_offsets",
    "resident_elements",
    "resident_inc",
    "contact_sources",
    "contact_ends",
]


ints = [
    "membrane_elements",
    "native_nf",
    "native_ni",
    "element_block_count",
    "joints",
    "soft",
    "cap",
    "body_offset",
    "mass_offset",
    "inertia_offset",
    "old_offset",
    "area_offset",
    "planes",
    "geometry_n",
]


class Assembly(ctypes.Structure):
    _fields_ = (
        [(x, ctypes.c_void_p) for x in ptrs]
        + [(x, ctypes.c_int) for x in ints]
        + [("dt", ctypes.c_float), ("length_scale", ctypes.c_float)]
    )


class ContactIndex(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "keys",
            "rows",
            "counts",
            "control",
            "seen",
            "plane_counts",
            "corner_counts",
            "free",
            "free_count",
            "previous",
            "rank",
            "cursor",
            "corner_work",
            "old_offsets",
            "bits",
            "degrees",
            "material_rows",
            "material_cols",
            "reserve",
            "arena",
        )
    ] + [(name, ctypes.c_int) for name in ("nodes", "words", "pool")]


def material_plan(local, soft):
    # Only topology/material input is read on the host. No contact snapshot.
    local._run("tables")
    state = {
        k: v.detach().cpu()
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
    GS = state["GeometryScale"].numpy()
    MS = state["MaterialScale"].numpy()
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
                x["rest"] = state["Geo0"][g, 0].numpy() * GS[0]
                x["c"][:4] = state["Mat0"][m, 0].numpy() * MS[0, :4]
                x["c"][4] = 1 + float(state["Mat0Tail"][m, 0, 0]) * MS[0, 4]
                x["flags"] = int(state["Mat0Tail"][m, 0, 1].numpy().view(np.uint32))
                x["measure"] = float(state["Geo0Tail"][g, 0]) * GS[1]
            else:
                x["rest"][:2] = state["Geo1"][g, 0].numpy() * GS[2:4]
                x["c"][:2] = state["Mat1"][m, 0].numpy() * MS[1, :2]
                x["flags"] = int(state["Mat1Tail"][m, 0, 0].numpy().view(np.uint32))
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
