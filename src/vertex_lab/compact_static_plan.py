"""Topology-only compilation of fixed incidence/alias programs; no solver imports."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import math
import time

import numpy as np

from .packing import incidence
from .storage_plan import build_storage_plan, MATERIALS


@dataclass
class StaticGroup:
    program: tuple | None
    arrays: dict
    counts: tuple
    blocks: int
    active_blocks: tuple


def alias_schedule(program, capacity=8):
    """Compile replacement offline; slot numbers/loads become source constants."""
    live, result = {}, []
    for step, op in enumerate(program):
        aliases = op[4]
        needed = set(aliases)
        loads = []
        for alias in aliases:
            if alias in live:
                continue
            if len(live) == capacity:
                choices = [a for a in live if a not in needed]

                def distance(a):
                    return next(
                        (
                            j
                            for j in range(step + 1, len(program))
                            if a in program[j][4]
                        ),
                        len(program),
                    )

                victim = max(choices, key=distance)
                slot = live.pop(victim)
            else:
                slot = next(i for i in range(capacity) if i not in live.values())
            live[alias] = slot
            loads.append((alias, slot))
        result.append((tuple(loads), tuple(live[a] for a in aliases)))
    return tuple(result)


def build_compact_static_plan(payloads, top=32, vertices=16):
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
                        .astype(np.float16)
                        .view(np.uint16)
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
    csrs = [incidence(row, n) for row in rows]
    seq, programs, bindings = [], [], []
    for v in range(n):
        ops, records, grow, mrow, aliases = [], [], [], [], {v: 0}
        for kind, (row, (offset, inc)) in enumerate(zip(rows, csrs)):
            gm, mm = {}, {}
            for item in inc[offset[v] : offset[v + 1]]:
                e, corner = divmod(int(item), row.shape[1])
                if np.any(row[e] < 0):
                    continue  # same skipped invalid association as original kernel
                g, m = int(gi[kind][e]), int(mi[kind][e])
                if g not in gm:
                    gm[g] = len(grow)
                    grow.append((kind, g))
                if m not in mm:
                    mm[m] = len(mrow)
                    mrow.append((kind, m))
                for x in row[e]:
                    aliases.setdefault(int(x), len(aliases))
                ops.append(
                    (kind, corner, gm[g], mm[m], tuple(aliases[int(x)] for x in row[e]))
                )
                records.append(
                    (e, corner, g, m, *map(int, row[e]), *([0] if kind == 0 else []))
                )
        programs.append(tuple(ops))
        seq.append(records)
        bindings.append((tuple(grow), tuple(mrow), tuple(aliases)))
    counts = Counter()
    for pr in programs:
        counts[pr] += len(pr)
    selected = [pr for pr, _ in counts.most_common(top) if pr]
    colors = p["particle_colors"]
    nc = int(colors.max()) + 1
    limit = max(
        n, *(len(r) for r in rows), *(len(r) for r in greps), *(len(r) for r in mreps)
    )
    dtype = "uint16" if limit < 65535 else "uint32"
    sentinel = int(np.iinfo(dtype).max)
    groups = []
    for pr in [*selected, None]:
        buckets = [defaultdict(list) for _ in range(nc)]
        for v, actual in enumerate(programs):
            if (actual == pr) if pr is not None else (actual not in selected):
                key = bindings[v][:2] if pr is not None else ()
                buckets[int(colors[v])][key].append(v)
        tiles = []
        for bykey in buckets:
            tiles.append(
                [
                    vs[start : start + vertices]
                    for vs in bykey.values()
                    for start in range(0, len(vs), vertices)
                ]
            )
        blocks = max(map(len, tiles), default=0)
        if not blocks:
            continue
        jobs = np.full((nc, blocks, vertices), -1, np.int32)
        steps = (
            len(pr)
            if pr is not None
            else max(
                (len(seq[v]) for tile in tiles for vs in tile for v in vs), default=0
            )
        )
        elements = np.full((nc, blocks, max(1, steps), vertices), sentinel, dtype)
        if pr is not None:
            na = max(a for op in pr for a in op[4]) + 1
            ng = max(op[2] for op in pr) + 1
            nm = max(op[3] for op in pr) + 1
        else:
            na, ng, nm = 1, 1, 1
        aliases = np.zeros((nc, blocks, na, vertices), dtype)
        gb = np.zeros((nc, blocks, ng), dtype)
        mb = np.zeros((nc, blocks, nm), dtype)
        generic = np.full((nc, blocks, max(1, steps), vertices, 9), sentinel, dtype)
        for c, tile in enumerate(tiles):
            for b, vs in enumerate(tile):
                jobs[c, b, : len(vs)] = vs
                for j, v in enumerate(vs):
                    for s, record in enumerate(seq[v]):
                        elements[c, b, s, j] = record[0]
                        if pr is None:
                            generic[c, b, s, j] = (programs[v][s][0], *record)
                    if pr is not None:
                        aliases[c, b, :, j] = bindings[v][2]
                if pr is not None:
                    gb[c, b] = [row for _, row in bindings[vs[0]][0]]
                    mb[c, b] = [row for _, row in bindings[vs[0]][1]]
        arrays = dict(
            Jobs=jobs, Elements=elements, Aliases=aliases, GeoBinding=gb, MatBinding=mb
        )
        if pr is None:
            arrays["Generic"] = generic
        groups.append(
            StaticGroup(pr, arrays, (steps, na, ng, nm), blocks, tuple(map(len, tiles)))
        )
    # Coverage/association identity checks, no numerical integration.
    seen = [int(v) for group in groups for v in group.arrays["Jobs"].ravel() if v >= 0]
    if sorted(seen) != list(range(n)):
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
        static_programs=sum(g.program is not None for g in groups),
        static_vertices=sum(
            np.count_nonzero(g.arrays["Jobs"] >= 0)
            for g in groups
            if g.program is not None
        ),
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


def merge_static_groups(plan):
    """Pack matching programs; per-block dictionaries allow heterogeneous bindings."""
    groups = [g for g in plan["groups"] if g.program is not None]
    if not groups:
        return None
    m = plan["metadata"]
    nc, nv, dtype, sentinel = m["colors"], m["vertices"], m["id_dtype"], m["sentinel"]
    steps, aliases, gslots, mslots = (
        max(g.counts[j] for g in groups) for j in range(4)
    )
    tiles = [[] for _ in range(nc)]
    max_loads = max(
        len(loads) for g in groups for loads, _ in alias_schedule(g.program)
    )
    ops = np.full((len(groups), steps, 13 + 2 * max_loads), sentinel, dtype)
    for program, group in enumerate(groups):
        gk, mk = {}, {}
        for step, (op, (loads, slots)) in enumerate(
            zip(group.program, alias_schedule(group.program))
        ):
            kind, corner, g, mat, ids = op
            ops[program, step, :4] = kind, corner, g, mat
            ops[program, step, 4 : 4 + len(ids)] = ids
            ops[program, step, 8 : 8 + len(slots)] = slots
            ops[program, step, 12] = len(loads)
            for load, (alias, slot) in enumerate(loads):
                ops[program, step, 13 + 2 * load : 15 + 2 * load] = alias, slot
            gk[g], mk[mat] = kind, kind
        for color in range(nc):
            indices = np.argwhere(group.arrays["Jobs"][color] >= 0)
            for begin in range(0, len(indices), nv):
                owned = indices[begin : begin + nv]
                gd, md = {}, {}
                for b, _ in owned:
                    for k, kind in gk.items():
                        value = (kind, int(group.arrays["GeoBinding"][color, b, k]))
                        gd.setdefault(value, len(gd))
                    for k, kind in mk.items():
                        value = (kind, int(group.arrays["MatBinding"][color, b, k]))
                        md.setdefault(value, len(md))
                tiles[color].append((program, owned, gd, md, gk, mk))
    active = tuple(map(len, tiles))
    blocks = max(active)
    geos = max(len(t[2]) for row in tiles for t in row)
    mats = max(len(t[3]) for row in tiles for t in row)
    arrays = dict(
        Jobs=np.full((nc, blocks, nv), -1, np.int32),
        BlockProgram=np.zeros((nc, blocks), np.int32),
        Elements=np.zeros((nc, blocks, steps, nv), dtype),
        Aliases=np.zeros((nc, blocks, aliases, nv), dtype),
        GeoBinding=np.zeros((nc, blocks, geos), dtype),
        MatBinding=np.zeros((nc, blocks, mats), dtype),
        GeoKinds=np.full((nc, blocks, geos), sentinel, dtype),
        MatKinds=np.full((nc, blocks, mats), sentinel, dtype),
        GSlots=np.zeros((nc, blocks, gslots, nv), dtype),
        MSlots=np.zeros((nc, blocks, mslots, nv), dtype),
        Ops=ops,
        Steps=np.array([len(g.program) for g in groups], np.int32),
    )
    for color, row in enumerate(tiles):
        for block, (program, owned, gd, md, gk, mk) in enumerate(row):
            group = groups[program]
            arrays["BlockProgram"][color, block] = program
            for name, dictionary in (("Geo", gd), ("Mat", md)):
                for (kind, binding), slot in dictionary.items():
                    arrays[name + "Kinds"][color, block, slot] = kind
                    arrays[name + "Binding"][color, block, slot] = binding
            for vertex_slot, (b, v) in enumerate(owned):
                arrays["Jobs"][color, block, vertex_slot] = group.arrays["Jobs"][
                    color, b, v
                ]
                for name in ("Elements", "Aliases"):
                    src = group.arrays[name][color, b, :, v]
                    arrays[name][color, block, : len(src), vertex_slot] = src
                for name, kinds, dictionary, key in (
                    ("Geo", gk, gd, "GSlots"),
                    ("Mat", mk, md, "MSlots"),
                ):
                    for slot, kind in kinds.items():
                        binding = int(group.arrays[name + "Binding"][color, b, slot])
                        arrays[key][color, block, slot, vertex_slot] = dictionary[
                            kind, binding
                        ]
    seen = sorted(int(v) for v in arrays["Jobs"].ravel() if v >= 0)
    expected = sorted(
        int(v) for g in groups for v in g.arrays["Jobs"].ravel() if v >= 0
    )
    if seen != expected:
        raise AssertionError("Merged program jobs changed coverage")
    return StaticGroup((), arrays, (steps, aliases, geos, mats), blocks, active)
