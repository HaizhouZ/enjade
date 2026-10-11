"""Per-outer cloth derivative reuse for the strided material layout."""

import numpy as np
import torch
from .kernel_api import _programs
from .kernel_binding import bind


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


class PreparedMaterial:
    """Owned by the dual-state wrapper; production starts at trial publication."""

    @staticmethod
    def supported(base):
        return (
            base.material_world_tile == 8
            and all(g.material_kinds in (0, 3) for g in base.patch_groups)
            and any(
                g.material_kinds == 3 and "PatchVertices" in g.arrays
                for g in base.patch_groups
            )
        )

    def __init__(self, dual):
        self.dual = dual
        self.base = base = getattr(
            dual.batch.compact_local.pcg, "base", dual.batch.compact_local.pcg
        )
        self.local = local = base.local
        records = element_records(local.plan, base.pcg_group[0].model.soft_vertex_count)
        self.records = [torch.as_tensor(r, device="cuda") for r in records[:2]]
        counts = [local.values[f"Prior{k}"].shape[0] for k in (0, 1)]
        name = "generic_3"
        prerequisite = getattr(local, "init_prerequisites", {}).get(name)
        state_size = 32 * sum(counts)
        partial_size = base.geometry_n * 24 if prerequisite else 0
        self.storage = torch.zeros(
            (state_size + partial_size, 1, 1, base.worlds), device="cuda"
        )
        self.states = self.storage[:state_size].split([32 * n for n in counts])
        self.partials = self.storage[state_size:].view(-1, 12, 2, base.worlds)
        self.bending_tail = torch.empty_like(local.values["Geo1"][:, :, 0])
        self.prior_tail = [
            torch.zeros((n, base.worlds, 2), device="cuda") for n in counts
        ]
        self.producers = [
            _programs["tile_prepared_material.material_state_program"](k)
            for k in (0, 1)
        ]
        group = next(g for g in base.patch_groups if g.material_kinds == 3)
        generic = group.arrays["Generic"].copy()
        vertices = group.arrays["PatchVertices"]
        sentinel = local.plan["metadata"]["sentinel"]
        for block in range(group.blocks):
            for lane in range(16):
                for row in generic[0, block, :, lane]:
                    if row[0] != sentinel:
                        arity = 3 if row[0] == 0 else 4
                        row[5 : 5 + arity] = vertices[
                            0, block, lane // 8, row[5 : 5 + arity].astype(np.int64)
                        ]
        self.generic = torch.as_tensor(generic, device="cuda")
        self.original = {}
        self.bindings = {}
        for suffix in ("", "_action", "_rf_action"):
            target = name + suffix
            if target not in local.kernels:
                continue
            cfg = dict(base.material_configs[name])
            cfg["pcg"] = "action" if suffix else "init"
            cfg["rf"] = suffix == "_rf_action" or (
                not suffix and hasattr(base, "rf_owner")
            )
            if suffix:
                cfg.update(base.action_layouts[name])
            elif prerequisite:
                target = prerequisite
                cfg.update(centers=8, patch_capacity=0, rf=False, init_phase="material")
                self.bindings[name] = dict(local.bindings[name])
                local.bindings[name] = local.bindings[name] | {
                    "InitMaterial": self.partials
                }
            cfg["bodies"] = bool(cfg["bodies"])
            cfg["patch"] = bool(cfg["patch_capacity"])
            cfg["cached_contacts"] = cfg["cached_contacts"] and bool(suffix)
            program = _programs["tile_prepared_material.prepared_local_program"]
            choices = {key: cfg[key] for key in program.parameters if key in cfg}
            old = local.kernels[target][0]
            kernel = bind(
                program(**choices), views=dict(old.views), scalars=old.scalars
            )
            self.original[target] = local.kernels[target]
            self.bindings[target] = dict(local.bindings[target])
            local._register(target, kernel)
            local.bindings[target] = local.bindings[target] | {
                "Generic": self.generic,
                "InitMaterial": self.storage,
            }
        self.prepared = {name: local.kernels[name] for name in self.original}
        self.prepared_bindings = {
            name: dict(local.bindings[name]) for name in self.bindings
        }
        # Runtime snapshots must include every mutable prepared buffer.
        dual.batch.storage["dual_state_prepared_material"] = self.storage

    def publish_trial(self):
        v, dual = self.local.values, self.dual
        w = dual.batch.worlds[0]
        W = self.base.worlds
        for k in (0, 1):
            with torch.cuda.nvtx.range(f"stage/local_pcg/material_prepare_{k}"):
                self.producers[k](
                    v["AllI"].view(W, w.ni),
                    v["AllF"].view(W, w.nf),
                    v["Q32"],
                    self.records[k],
                    v[f"Geo{k}"],
                    v["Geo0Tail"] if k == 0 else self.bending_tail,
                    v[f"Mat{k}"],
                    v[f"Mat{k}Tail"],
                    v[f"Prior{k}"],
                    self.prior_tail[k],
                    v["GeometryScale"],
                    v["MaterialScale"],
                    self.states[k],
                    dual.q,
                    dual.state_args[3],
                    dual.state_args[4],
                    dual.trial,
                    dual.batch.storage["count"],
                )
