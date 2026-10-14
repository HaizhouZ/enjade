"""Static material plan and native ABI for the direct-contact BSR owner."""

import ctypes
from collections import defaultdict
import numpy as np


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
