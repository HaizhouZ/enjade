"""Explicit native shared material-state experiment; no runtime compilation."""

import numpy as np
import torch
from vertex_lab.aot.dispatch import runtime_library
from vertex_lab.kernel_binding import bind


class PreparedAssembly:
    def __init__(self, base, library, records=None, kinds=7):
        self.local, self.base, self.library = base.local, base, library
        self.kinds = kinds
        local = self.local
        if records is None:
            from bsr_runtime import element_records

            records = [
                torch.as_tensor(x, device="cuda")
                for x in element_records(
                    local.plan, base.pcg_group[0].model.soft_vertex_count
                )
            ]
        self.records = records
        self.bending_tail = torch.empty(
            (local.values["Geo1"].shape[0], base.worlds), device="cuda"
        )
        self.enabled = False
        counts = [local.values[f"Prior{k}"].shape[0] for k in range(3)]
        self.prerequisites = dict(getattr(local, "init_prerequisites", {}))
        state_counts = [n if kinds & (1 << k) else 0 for k, n in enumerate(counts)]
        state_values = 32 * sum(state_counts)
        partial_values = base.geometry_n * 24 if self.prerequisites else 0
        self.storage = torch.zeros(
            (state_values + partial_values, 1, 1, base.worlds), device="cuda"
        )
        self.state = self.storage[:state_values]
        self.partials = self.storage[state_values:].view(-1, 12, 2, base.worlds)
        self.states = list(self.state.split([32 * n for n in state_counts]))
        self.prior_tail = [
            torch.zeros((n, self.base.worlds, 2), device="cuda") for n in counts[:2]
        ] + [local.values["Prior2Tail"]]
        self.names = [
            name + suffix
            for name in self.base.material_configs
            for suffix in ("", "_action", "_rf_action")
        ]
        self.names += list(self.prerequisites.values())
        self.original = {name: local.kernels[name] for name in self.names}
        self.bindings = {name: dict(local.bindings[name]) for name in self.names}
        lib = runtime_library()
        byhash = {
            e["input_sha256"]: name for name, e in lib.manifest["kernels"].items()
        }
        self.kernels = {}
        self.prefetched = {}
        self.paired = {}
        self.prepared_paired = {}
        self.prepared_bindings = {}
        self.topology_copies = []
        for group in self.base.patch_groups:
            name = f"generic_{group.material_kinds}"
            if not group.material_kinds & kinds:
                continue
            if "PatchVertices" in group.arrays:
                generic = group.arrays["Generic"].copy()
                vertices = group.arrays["PatchVertices"]
                sentinel = self.local.plan["metadata"]["sentinel"]
                for block in range(group.blocks):
                    for lane in range(16):
                        for row in generic[0, block, :, lane]:
                            if row[0] == sentinel:
                                continue
                            arity = 3 if row[0] == 0 else 4
                            row[5 : 5 + arity] = vertices[
                                0, block, lane // 8, row[5 : 5 + arity].astype(np.int64)
                            ]
                generic = torch.as_tensor(generic, device="cuda")
                self.topology_copies.append(generic)
            else:
                generic = self.bindings[name]["Generic"]
            for suffix in ("", "_action", "_rf_action"):
                target = name + suffix
                if not suffix and name in self.prerequisites:
                    target = self.prerequisites[name]
                    # Keep the original contact kernel, register budget and
                    # partial reduction order. Only replace its prerequisite.
                    self.prepared_bindings[name] = self.bindings[name] | dict(
                        InitMaterial=self.partials
                    )
                old = self.original[target][0]
                paired_name = "paired_" + byhash[old.get_kernel_source()]
                if paired_name in library.functions:
                    self.paired[target] = bind(
                        library[paired_name], views=dict(old.views), scalars=old.scalars
                    )
                prefix = "prepared_bending_" if kinds == 2 else "prepared_"
                native = library[prefix + byhash[old.get_kernel_source()]]
                self.kernels[target] = bind(
                    native, views=dict(old.views), scalars=old.scalars
                )
                prefetch_name = "prepared_prefetch_" + byhash[old.get_kernel_source()]
                if prefetch_name in library.functions and kinds == 7:
                    self.prefetched[target] = bind(
                        library[prefetch_name],
                        views=dict(old.views),
                        scalars=old.scalars,
                    )
                paired_prepared = (
                    "prepared_bending_paired_" + byhash[old.get_kernel_source()]
                )
                if kinds == 2 and paired_prepared in library.functions:
                    self.prepared_paired[target] = bind(
                        library[paired_prepared],
                        views=dict(old.views),
                        scalars=old.scalars,
                    )
                self.prepared_bindings[target] = self.bindings[target] | dict(
                    Generic=generic, InitMaterial=self.storage
                )

    @property
    def bytes(self):
        """Explicit allocation cost, excluding aliases and library code."""
        arrays = [
            self.storage,
            self.bending_tail,
            *self.prior_tail[:2],
            *self.records,
            *self.topology_copies,
        ]
        return sum(x.numel() * x.element_size() for x in arrays)

    def select(self, enabled, initialization=True, prefetch=False):
        self.enabled = enabled
        self.local.kernels.update(self.original)
        self.local.bindings.update(self.bindings)
        self.local.init_prerequisites = dict(self.prerequisites)
        if enabled:
            if initialization:
                self.local.bindings.update(self.prepared_bindings)
            for name, kernel in self.kernels.items():
                if not initialization and not name.endswith(("_action", "_rf_action")):
                    continue
                self.local._register(
                    name, self.prefetched.get(name, kernel) if prefetch else kernel
                )
                self.local.bindings[name] = self.prepared_bindings[name]

    def prepare(self):
        v = self.local.values
        for k, records in enumerate(self.records):
            if not len(records) or not self.kinds & (1 << k):
                continue
            self.library[f"state{k}"](
                v["AllI"],
                v["AllF"],
                v["Q32"],
                records,
                v[f"Geo{k}"],
                v[f"Geo{k}Tail"] if k != 1 else self.bending_tail,
                v[f"Mat{k}"],
                v[f"Mat{k}Tail"],
                v[f"Prior{k}"],
                self.prior_tail[k],
                v["GeometryScale"],
                v["MaterialScale"],
                self.states[k],
            )

    def pair_centers(self, prepared=False):
        self.select(prepared)
        for name, kernel in (self.prepared_paired if prepared else self.paired).items():
            self.local._register(name, kernel)


def install(sim, library, initialization=True):
    """Explicit experiment: prepare once before each frozen local system."""
    owners = []
    for batch in sim.runtime_batches:
        rf = batch.compact_local.pcg
        owner = PreparedAssembly(rf.base, library)
        owner.select(True, initialization=initialization)
        initialize = rf.initialize

        def prepared_initialize(*args, owner=owner, initialize=initialize):
            if owner.enabled:
                owner.prepare()
            initialize(*args)

        rf.initialize = prepared_initialize
        owners.append(owner)
    return owners


def install_paired_centers(sim, library):
    """Pair contiguous action blocks without state buffers or initializer hooks."""
    native = runtime_library()
    byhash = {e["input_sha256"]: n for n, e in native.manifest["kernels"].items()}
    replaced = []
    for batch in sim.runtime_batches:
        base = batch.compact_local.pcg.base
        if base.material_world_tile != 1:
            continue
        for name, config in base.material_configs.items():
            if config["centers"] != 8:
                continue
            for suffix in ("_action", "_rf_action"):
                target = name + suffix
                old = base.local.kernels[target][0]
                kernel = library["paired_" + byhash[old.get_kernel_source()]]
                base.local._register(
                    target, bind(kernel, views=dict(old.views), scalars=old.scalars)
                )
                replaced.append(target)
    return replaced
