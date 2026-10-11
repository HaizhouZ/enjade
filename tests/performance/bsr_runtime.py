"""Compiler-free host owner for the isolated material BSR experiment."""

from collections import defaultdict
import numpy as np
import torch
from vertex_lab.aot.dispatch import runtime_library
from vertex_lab.kernel_binding import bind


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


def topology(plan, soft_n):
    arrays = element_records(plan, soft_n)
    links = defaultdict(list)
    offset = 0
    kind_offsets = []
    for k, rows in enumerate(arrays):
        kind_offsets.append(offset)
        arity = 3 if k == 0 else 4
        for e, row in enumerate(rows):
            pair = 0
            ids = row[3 : 3 + arity]
            for a in range(arity):
                for b in range(a, arity):
                    i, j = int(ids[a]), int(ids[b])
                    links[min(i, j), max(i, j)].append(
                        2 * (kind_offsets[-1] + pair * len(rows) + e) + int(i > j)
                    )
                    pair += 1
                    offset += 1
    for v in range(soft_n):
        links.setdefault((v, v), [])
    upper = sorted(links)
    upper_index = {pair: i for i, pair in enumerate(upper)}
    full = sorted(set(upper) | {(j, i) for i, j in upper})
    output = dict(records=arrays, kind_offsets=kind_offsets, element_blocks=offset)
    for symmetric in (False, True):
        pairs = upper if symmetric else full
        offsets = [0]
        contributors = []
        for i, j in pairs:
            contributors.extend(
                code ^ int(i > j) for code in links[min(i, j), max(i, j)]
            )
            offsets.append(len(contributors))
        rowptr = [0]
        columns = []
        block_codes = []
        rows = defaultdict(list)
        for index, (i, j) in enumerate(full):
            rows[i].append(
                (
                    j,
                    2 * upper_index[min(i, j), max(i, j)] + int(i > j)
                    if symmetric
                    else 2 * index,
                )
            )
        for i in range(soft_n):
            for j, b in rows[i]:
                columns.append(j)
                block_codes.append(b)
            rowptr.append(len(columns))
        output["upper" if symmetric else "full"] = dict(
            offsets=np.array(offsets, np.int32),
            contributors=np.array(contributors, np.int32),
            rows=np.array(rowptr, np.int32),
            columns=np.array(columns, np.int32),
            codes=np.array(block_codes, np.int32),
            block_count=len(pairs),
        )
    return output


class MaterialBSR:
    def __init__(self, base, library):
        self.base, self.local, self.library = base, base.local, library
        self.soft_n = base.pcg_group[0].model.soft_vertex_count
        self.plan = topology(self.local.plan, self.soft_n)
        self.records = [torch.as_tensor(x, device="cuda") for x in self.plan["records"]]
        self.elements = torch.empty(
            (9, self.plan["element_blocks"], base.worlds), device="cuda"
        )
        self.packed_direction = torch.empty((base.n, base.worlds, 4), device="cuda")
        self.layouts = {}
        for storage in ("full", "upper"):
            desc = self.plan[storage]
            for packed in (False, True):
                key = storage + ("_packed" if packed else "")
                gpu = {
                    name: torch.as_tensor(desc[name], device="cuda")
                    for name in ("offsets", "contributors", "rows", "columns", "codes")
                }
                gpu["values"] = torch.empty(
                    (desc["block_count"], base.worlds, 12)
                    if packed
                    else (desc["block_count"], 9, base.worlds),
                    device="cuda",
                )
                self.layouts[key] = gpu
        self.bending_prepared = torch.zeros(
            (16, len(self.records[1]), base.worlds), device="cuda"
        )
        self.cached_bending = False
        self.prepared_states = None
        self.original = {
            name: value
            for name, value in self.local.kernels.items()
            if name.endswith(("_action", "_rf_action")) and name.startswith("generic_")
        }
        lib = runtime_library()
        byhash = {
            entry["input_sha256"]: name
            for name, entry in lib.manifest["kernels"].items()
        }
        self.tails = {}
        for name, (old, _) in self.original.items():
            target = "tail_" + byhash[old.get_kernel_source()]
            new = bind(library[target], views=dict(old.views), scalars=old.scalars)
            self.tails[name] = new
        self.kind = "full"
        self.vectorized = False
        self.direction_packed = True

    def assemble(self):
        v = self.local.values
        for k, records in enumerate(self.records):
            if len(records) == 0:
                continue
            tail = v[f"Geo{k}Tail"] if k != 1 else self.bending_tail
            self.library[f"element{k}"](
                v["AllI"],
                v["AllF"],
                v["Q32"],
                records,
                v[f"Geo{k}"],
                tail,
                v[f"Mat{k}"],
                v[f"Mat{k}Tail"],
                v[f"Prior{k}"],
                v["GeometryScale"],
                v["MaterialScale"],
                self.elements,
                self.plan["kind_offsets"][k],
            )
        self.merge()

    def prepare(self):
        self.bending_tail = torch.empty(
            (self.local.values["Geo1"].shape[0], self.base.worlds), device="cuda"
        )

    def merge(self):
        d = self.layouts[self.kind]
        self.library["merge_packed" if self.kind.endswith("_packed") else "merge"](
            d["offsets"], d["contributors"], self.elements, d["values"]
        )

    def apply(self):
        d = self.layouts[self.kind]
        packed = self.kind.endswith("_packed")
        p = self.base.direction
        if packed and self.direction_packed:
            self.library["pack"](p, self.packed_direction)
            p = self.packed_direction
        name = "apply_vector_packed" if self.vectorized else "apply_scalar_packed"
        if not self.direction_packed:
            name = "apply_coeff_vector"
        self.library[name if packed else "apply"](
            d["rows"], d["columns"], d["codes"], d["values"], p, self.base.action
        )

    def select(self, kind=None, vectorized=False, direction_packed=True):
        self.local.kernels.update(self.original)
        if kind is None:
            return
        self.kind, self.vectorized = kind, vectorized
        self.direction_packed = direction_packed
        for name, kernel in self.tails.items():
            self.local._register(name, kernel)

    def prepare_direct(self):
        upper_pairs = {}
        desc = self.plan["upper"]
        for row in range(self.soft_n):
            for at in range(desc["rows"][row], desc["rows"][row + 1]):
                col = int(desc["columns"][at])
                if row <= col:
                    upper_pairs[row, col] = int(desc["codes"][at]) // 2
        used = set()
        self.direct_plans = []
        for k, records in enumerate(self.plan["records"]):
            contributors = defaultdict(list)
            arity = 3 if k == 0 else 4
            for e, rec in enumerate(records):
                ids = rec[3 : 3 + arity]
                for a in range(arity):
                    for b in range(a, arity):
                        i, j = int(ids[a]), int(ids[b])
                        block = upper_pairs[min(i, j), max(i, j)]
                        contributors[block].append((e, b, a) if i > j else (e, a, b))
            blocks = []
            offsets = [0]
            links = []
            for block, entries in sorted(contributors.items()):
                blocks.append((block, int(block not in used)))
                used.add(block)
                links.extend(entries)
                offsets.append(len(links))
            self.direct_plans.append(
                tuple(
                    torch.as_tensor(
                        np.asarray(data, np.int32).reshape(shape), device="cuda"
                    )
                    for data, shape in (
                        (blocks, (-1, 2)),
                        (offsets, (-1,)),
                        (links, (-1, 3)),
                    )
                )
            )
        # Material-free diagonals are invariant zeros, initialized once.
        for key in ("upper", "upper_packed"):
            self.layouts[key]["values"].zero_()
        jobs = np.full(((self.soft_n + 15) // 16) * 16, -1, np.int32)
        jobs[: self.soft_n] = np.arange(self.soft_n, dtype=np.int32)
        self.jobs = torch.as_tensor(jobs.reshape(1, -1, 16), device="cuda")
        self.direct = False
        self.fused = False

    def assemble_direct(self):
        v = self.local.values
        packed = self.kind.endswith("_packed")
        for k, (ids, offsets, links) in enumerate(self.direct_plans):
            if not len(ids):
                continue
            if k == 1 and self.cached_bending:
                self.library["prepare_bending"](
                    v["AllI"],
                    v["AllF"],
                    v["Q32"],
                    self.records[k],
                    v["Geo1"],
                    self.bending_tail,
                    v["Mat1"],
                    v["Mat1Tail"],
                    v["Prior1"],
                    v["GeometryScale"],
                    v["MaterialScale"],
                    self.bending_prepared,
                    0,
                )
                self.library[f"cached_bending_{int(packed)}"](
                    self.bending_prepared,
                    ids,
                    offsets,
                    links,
                    self.layouts[self.kind]["values"],
                )
                continue
            self.library[
                f"prepared_direct_{k}_{int(packed)}"
                if self.prepared_states is not None
                else f"direct_{k}_{int(packed)}"
            ](
                v["AllI"],
                v["AllF"],
                v["Q32"],
                self.records[k],
                v[f"Geo{k}"],
                v[f"Geo{k}Tail"] if k != 1 else self.bending_tail,
                v[f"Mat{k}"],
                v[f"Mat{k}Tail"],
                self.prepared_states[k]
                if self.prepared_states is not None
                else v[f"Prior{k}"],
                v["GeometryScale"],
                v["MaterialScale"],
                ids,
                offsets,
                links,
                self.layouts[self.kind]["values"],
            )

    def coupled(self, rf=False):
        b = self.base
        v = self.local.values
        d = self.layouts[self.kind]
        wt = 1 if b.worlds == 1 else 8
        centers = 16 if wt == 1 else 8
        self.library[f"coupled_{wt}_{int(rf)}_{int(self.kind.endswith('_packed'))}"](
            v["AllI"],
            v["AllF"],
            v["AllQ"],
            v["AllD"],
            v["ContactData"],
            v["ContactResponse"],
            v["ContactH"],
            v["SlotWeights"],
            v["SlotIds"],
            v["PlaneState"],
            v["PlaneActive"],
            v["PlaneDepth"],
            v["PlaneTable"],
            b.direction,
            b.action,
            b.residual,
            b.products,
            self.local.pcg.image,
            self.local.pcg.seed_parts,
            d["rows"],
            d["columns"],
            d["codes"],
            d["values"],
            self.jobs,
            (self.soft_n + centers - 1) // centers,
            b.body_product_offset,
            len(b.pcg_group[0].model.planes),
        )
