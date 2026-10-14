# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Contact slot/history ownership, physical response and ordered incidence publication."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field

import torch
import numpy as np
from dataclasses import fields
from vertex_lab.common.types import ContactSlots as SlotFields


class ContactSlots:
    def __init__(self, batch):
        self.batch = batch
        for world in batch.worlds:
            world.direct_contacts = True
        w = batch.worlds[0]
        self.layout = tuple(map(int, w.header))
        self.cap = w.cap
        shapes = dict(
            keys=(2, w.cap),
            ids=(4, w.cap),
            weights=(4, w.cap),
            data=(32 if w.model.analytic_collision else 16, w.cap),
            state=(w.cap, 8),
            seen=(w.cap,),
            free=(w.cap,),
            free_count=(),
            previous=(w.cap,),
            control=(4,),
            rows=(w.cap,),
            births=(w.cap,),
            order_rank=(4 * w.cap,),
            order_work=(8 * w.cap,),
            order_offsets=(2, w.n + 1),
            mask=((w.nc + 31) // 32, w.cap),
            response_heads=(4 * w.cap + 2,),
            response_geometry=(w.cap, 24 if w.model.analytic_collision else 12),
        )
        self.tensors = {}
        for name, shape in shapes.items():
            key = "contact_slot_" + name
            dtype = (
                torch.float32
                if name in ("weights", "data", "state", "response_geometry")
                else torch.uint32
                if name == "mask"
                else torch.int32
            )
            values = []
            for world in batch.worlds:
                if not hasattr(world, key):
                    value = torch.zeros(shape, dtype=dtype, device="cuda")
                    if name == "response_heads":
                        value[: 3 * w.cap].fill_(-1)
                        value[3 * w.cap : 4 * w.cap].copy_(
                            torch.arange(w.cap, dtype=torch.int32, device="cuda")
                        )
                    elif name == "response_geometry":
                        value.view(torch.int32)[:, 8:10].fill_(-1)
                    elif name == "free":
                        value.copy_(
                            torch.arange(
                                w.cap - 1, -1, -1, device="cuda", dtype=torch.int32
                            )
                        )
                    elif name == "free_count":
                        value.fill_(w.cap)
                    elif name in ("ids", "rows"):
                        value.fill_(-1)
                    elif name == "order_rank":
                        value.fill_(-1)
                    setattr(world, key, value)
                values.append(getattr(world, key))
            axis = -1 if name == "mask" else 0
            combined = torch.stack(values, dim=axis)
            batch.storage[key] = combined
            self.tensors[name] = combined
            for wi, world in enumerate(batch.worlds):
                setattr(
                    world,
                    key,
                    combined.select(combined.ndim - 1 if axis == -1 else 0, wi),
                )
        self.response = torch.zeros((batch.size, 5, w.cap), device="cuda")
        batch.storage["contact_slot_response"] = self.response
        self.inputs = torch.empty((batch.size, w.cap, 20), device="cuda")
        batch.storage["contact_slot_inputs"] = self.inputs
        self.kernels = {
            mode: bind(
                load_kernel(
                    "contact.contact_slots.slot_stage_program",
                    mode,
                    128,
                    bool(self.layout[Field.shape_geometry]),
                ),
                scalars=(
                    max(
                        max(1, (w.n + 128 - 1) // 128),
                        min((w.cap + 128 - 1) // 128, max(1, 128 // batch.size)),
                    ),
                ),
            )
            for mode in ("clear", "retire", "birth", "finish")
        }

    def bind(self, local):
        local.values.update(
            ContactData=self.tensors["data"],
            ContactResponse=self.response,
            ContactInputs=self.inputs,
            ColorMask=self.tensors["mask"],
            SlotRows=self.tensors["rows"],
            SlotIds=self.tensors["ids"],
            SlotWeights=self.tensors["weights"],
            SlotState=self.tensors["state"],
            ContactCounts=self.batch.storage["count"],
        )

    def attach(self, local):
        b = self.batch
        self.local = local
        w = b.worlds[0]
        self.args = [
            b.args[0].view(b.size, w.ni),
            b.args[1].view(b.size, w.nf),
            b.args[2].view(b.size, w.n, 3),
            b.args[3].view(b.size, w.n, 3),
            b.args[4].view(b.size, w.n),
            b.storage["count"],
            b.storage["keys"],
            b.storage["settings"],
        ]
        self.args += [
            self.tensors[name]
            for name in (
                "keys",
                "ids",
                "weights",
                "data",
                "state",
                "seen",
                "free",
                "free_count",
                "previous",
                "control",
                "rows",
                "births",
                "mask",
            )
        ]
        self.args += [
            b.storage["degrees"],
            b.storage["cursor"],
            local.values["ContactH"],
            local.values["ContactPrevious"],
            self.tensors["order_rank"],
            self.tensors["response_heads"],
            self.tensors["response_geometry"],
        ]
        self.geometry = None
        if b.search_cache is not None:
            if b.search_cache.grouped is not None:
                self.geometry = b.search_cache.grouped
                return

    def retain(self, first, *, geometry=None):
        """Publish previous live identities before discovering new contacts."""
        from dataclasses import fields
        from vertex_lab.common.types import ContactSlots as Views

        b, w = self.batch, self.batch.worlds[0]
        if not hasattr(self, "retained_kernel"):
            self.retained_kernel = bind(
                load_kernel(
                    "contact.contact_geometry.persistent_geometry_program",
                    bool(self.layout[Field.shape_geometry]),
                ),
                scalars=(max(1, min((w.cap + 127) // 128, 128 // b.size)),),
            )
        with torch.cuda.nvtx.range("stage/contact_refresh/persistent_geometry"):
            self.retained_kernel(
                b.args[0].view(b.size, w.ni),
                b.args[1].view(b.size, w.nf),
                b.args[2].view(b.size, w.n, 3),
                b.storage["count"],
                b.storage["keys"],
                b.storage["settings"],
                *(
                    b.storage["degrees"]
                    if f.name == "degrees"
                    else self.tensors[f.name]
                    for f in fields(Views)
                ),
                self.tensors["previous"],
                geometry,
                self.tensors["response_heads"],
                int(first),
                b.body_pose
                if hasattr(b, "body_pose")
                else self.local.values["BodyPose"],
                self.local.values["BodyPrior"],
            )

    def begin(self, first, prediction):
        if self.geometry is not None:
            self.geometry.first = first
            self.geometry.prediction = prediction
            if not prediction and (
                not getattr(self.batch.search_cache, "prepared", False)
            ):
                self.run("clear")

    def run(self, mode, first=False, reference=False):
        self.kernels[mode](
            *self.args,
            self.local.values["BodyPose"],
            self.local.values["BodyPrior"],
            int(first),
            int(reference),
        )

    def finish(self, reference=False, *, positions=None):
        if positions is None:
            self.run("finish", reference=reference)
        else:
            if reference:
                raise ValueError("Separate AL positions cannot publish a reference")
            args = [*self.args]
            args[2] = positions
            self.kernels["finish"](
                *args,
                self.local.values["BodyPose"],
                self.local.values["BodyPrior"],
                0,
                0,
            )


def build_contact_areas(model):
    if len(model.data["tet_indices"]):
        raise ValueError(
            "Area-weighted contact currently supports shells and rigid bodies"
        )
    if model.contact.reference_area <= 0:
        raise ValueError("A positive fixed contact reference area is required")
    n = len(model.rest)
    soft = model.soft_vertex_count
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    area = np.zeros(n, dtype=np.float64)
    for tri, measure in zip(model.data["tri_indices"], model.data["tri_areas"]):
        if np.any(tri >= soft):
            raise ValueError("Shell triangle crosses rigid ownership")
        area[tri] += float(measure) / 3
        for i in tri[1:]:
            parent[find(int(i))] = find(int(tri[0]))
    roots = [find(i) for i in range(soft)]
    _, component = np.unique(roots, return_inverse=True)
    labels = np.empty(n, np.int32)
    labels[:soft] = component
    base = int(component.max() + 1) if soft else 0
    begin = soft
    for j, body in enumerate(model.bodies):
        labels[begin : begin + len(body.points)] = base + j
        begin += len(body.points)
    if soft and np.any(area[:soft] <= 0):
        raise ValueError("Area-weighted soft vertices must belong to a shell surface")
    area[:soft] /= model.contact.reference_area
    area[soft:] = 1  # rigid-plane and rigid-rigid retain their current law
    return area.astype(np.float32), labels


class ContactArea:
    def __init__(self, dual):
        import torch
        from vertex_lab.common.fields import Field

        b = dual.batch
        w = b.worlds[0]
        s = b.contact_slots
        self.enabled = bool(s.layout[Field.contact_area_enabled])
        if not self.enabled:
            return
        self.weight = torch.ones((b.size, w.cap), device="cuda")
        b.storage["contact_slot_area_weight"] = self.weight
        for i, world in enumerate(b.worlds):
            world.contact_slot_area_weight = self.weight[i]
        self.kernel = bind(
            load_kernel("contact.contact_area.contact_area_program"),
            scalars=(max(1, min((w.cap + 127) // 128, (w.n + 127) // 128)),),
        )
        self.args = (
            b.args[0].view(b.size, w.ni),
            b.args[1].view(b.size, w.nf),
            dual.anchor,
            s.tensors["ids"],
            s.tensors["weights"],
            s.tensors["state"],
            s.tensors["rows"],
            b.storage["count"],
            b.contact_slots.response,
            self.weight,
            s.inputs,
            b.compact_local.values["ContactSources"],
            b.compact_local.values["ContactEnds"],
        )

    def apply(self):
        if self.enabled:
            import torch

            with torch.cuda.nvtx.range("stage/contact_refresh/area_partition"):
                self.kernel(*self.args)


class ResponseDedup:
    def __init__(self, batch, dat_geometry=None):
        self.batch = batch
        self.dat_geometry = dat_geometry
        w, W = batch.worlds[0], batch.size
        self.geometry = batch.contact_slots.tensors["response_geometry"]
        self.heads = batch.contact_slots.tensors["response_heads"]
        self.produce = bind(
            load_kernel(
                "contact.contact_identity.response_geometry_program",
                -1,
                w.model.analytic_collision,
                dat_geometry is not None,
            ),
            views={
                0: (W, w.ni),
                1: (W, w.nf),
                2: (W, w.n, 3),
                3: (W, 3),
                4: (W, w.cap, 2),
                5: (W, 14),
            },
            scalars=(max(1, 128 // W),),
        )
        self.publish = bind(
            load_kernel(
                "contact.contact_identity.response_publish_program",
                bool(batch.contact_slots.layout[Field.shape_geometry]),
            ),
            scalars=(min((w.cap + 127) // 128, max(1, 128 // W)),),
        )

    def bind_trial(self, trial, trial_pose):
        """Publish frozen responses alongside survivor/birth geometry and history."""

        b = self.batch
        w = b.worlds[0]
        slots = b.contact_slots
        publish = bind(
            load_kernel(
                "contact.contact_identity.response_publish_fused_program",
                bool(slots.layout[Field.shape_geometry]),
            ),
            scalars=(min((w.cap + 127) // 128, max(1, 128 // b.size)),),
        )
        birth = bind(
            load_kernel(
                "contact.contact_slots.response_birth_program",
                bool(slots.layout[Field.shape_geometry]),
            ),
            scalars=(
                max(
                    (w.n + 127) // 128, min((w.cap + 127) // 128, max(1, 128 // b.size))
                ),
            ),
        )

        def publish_response(*args):
            return publish(
                *args,
                trial,
                slots.response,
                slots.inputs,
                trial_pose,
            )

        def publish_birth(*args):
            return birth(*args, trial, slots.response, slots.inputs)

        self.publish = publish_response
        slots.kernels["birth"] = publish_birth

    def refresh(self, first):
        b, g = self.batch, self.batch.search_cache.grouped
        w, W = b.worlds[0], b.size
        b.contact_slots.retain(first, geometry=self.geometry)
        with torch.cuda.nvtx.range("stage/contact_refresh/geometry"):
            self.produce(
                b.args[0],
                b.args[1],
                b.args[2],
                b.count,
                b.keys,
                b.settings,
                g.queue,
                g.sizes,
                self.geometry,
                self.heads,
                b.body_pose
                if hasattr(b, "body_pose")
                else b.contact_slots.local.values["BodyPose"],
                self.dat_geometry if self.dat_geometry is not None else self.geometry,
            )
        with torch.cuda.nvtx.range("stage/contact_refresh/response_publish"):
            self.publish(
                b.args[0].view(W, w.ni),
                b.args[1].view(W, w.nf),
                b.args[2].view(W, w.n, 3),
                b.storage["count"],
                b.keys.view(W, w.cap, 2),
                b.settings.view(W, 14),
                self.geometry,
                self.heads,
                *(getattr(g.slots, f.name) for f in fields(SlotFields)),
                int(first),
                b.contact_slots.local.values["BodyPrior"],
            )


class NonlocalRefresh:
    def __init__(self, batch, preserve_csr=False):
        self.batch = batch
        store = batch.contact_slots
        w, W = (batch.worlds[0], batch.size)
        prefix = batch.contacts["prefix"]
        if not hasattr(prefix, "bases"):
            prefix = ContactPrefix(W, w.n, w.ni, w.cap)
            batch.contacts["prefix"] = prefix
            batch.storage.update(prefix_totals=prefix.totals, prefix_bases=prefix.bases)
        self.plane = batch.nonlocal_step.complete.plane
        self.prefix = prefix
        self.tiles = make_refresh_tiles(
            cap=w.cap, n=w.n, ni=w.ni, tile=256, worlds=W, preserve_csr=preserve_csr
        )
        scan = bind(
            load_kernel(
                "contact.contact_index."
                + ("reuse_" if preserve_csr else "")
                + "refresh_scan_program"
            ),
            views={0: (W, w.ni), 1: (W, 3)},
            scalars=(w.cap,),
        )

        def scan_with_planes(*args):
            scan(
                *args,
                self.plane.counts,
                store.tensors["control"],
            )

        prefix.scan = scan_with_planes
        self.scatter = make_refresh_scatter(
            cap=w.cap, n=w.n, tile=128, worlds=W, preserve_csr=preserve_csr
        )
        self.order = make_contact_order(n=w.n, tile=128, preserve_csr=preserve_csr)

    def publish(self):
        b, p = (self.batch, self.prefix)
        s = b.contact_slots
        with torch.cuda.nvtx.range("stage/contact_refresh/csr_degrees"):
            self.tiles(
                b.args[0],
                b.degrees,
                p.totals,
                s.tensors["control"],
                s.tensors["order_offsets"],
                s.tensors["order_work"],
            )
        with torch.cuda.nvtx.range("stage/contact_refresh/csr_prefix"):
            p.scan(b.args[0], b.count, p.totals, p.bases)
        with torch.cuda.nvtx.range("stage/contact_refresh/csr_scatter"):
            self.scatter(
                b.args[0].view(b.size, -1),
                b.storage["count"],
                s.tensors["keys"],
                s.tensors["ids"],
                s.tensors["control"],
                s.tensors["rows"],
                b.storage["degrees"],
                b.storage["cursor"],
                b.compact_local.values["ContactPrevious"],
                p.bases,
                self.plane.counts,
                s.tensors["order_rank"],
                s.tensors["order_work"],
            )
        with torch.cuda.nvtx.range("stage/contact_refresh/csr_order"):
            self.order(
                b.args[0].view(b.size, -1),
                s.tensors["keys"],
                s.tensors["control"],
                s.tensors["order_offsets"],
                s.tensors["order_rank"],
                s.tensors["order_work"],
                b.storage["cursor"],
            )


class ContactPrefix:
    def __init__(self, worlds, n, ni, cap):
        blocks = (n + 256) // 256
        self.totals = torch.empty((worlds, blocks), dtype=torch.int32, device="cuda")
        self.bases = torch.empty_like(self.totals)
        self.tiles = bind(
            load_kernel("contact.contact_index.prefix_tiles_program", 256),
            views={0: (worlds, ni), 1: (worlds, n + 1)},
        )
        self.scan = bind(
            load_kernel("contact.contact_index.prefix_totals_program"),
            views={0: (worlds, ni), 1: (worlds, 3)},
            scalars=(cap,),
        )
        self.add = bind(
            load_kernel("contact.contact_index.prefix_add_program", 256),
            views={0: (worlds, ni)},
            scalars=(n,),
        )

    def __call__(self, *args):
        self.tiles(args[0], args[11], self.totals)
        self.scan(args[0], args[2], self.totals, self.bases)
        self.add(args[0], self.bases)


def make_contact_order(n, tile=128, preserve_csr=False):
    if n <= 1024:
        stage = load_kernel("contact.contact_index.stage_survivors_program")
        parallel = load_kernel(
            "contact.contact_index."
            + ("reuse_" if preserve_csr else "")
            + "parallel_contact_order_program"
        )

        def order(integers, keys, control, old_offsets, rank, work, births):
            stage(integers, control, old_offsets, work)
            parallel(integers, keys, control, old_offsets, rank, work, births)

        return order
    return load_kernel(
        "contact.contact_index."
        + ("reuse_" if preserve_csr else "")
        + "serial_contact_order_program",
        tile,
    )


def make_refresh_scatter(cap, n, tile, worlds, preserve_csr=False):
    jobs = max(1, (n + tile - 1) // tile)
    if n <= 1024 or preserve_csr:
        jobs = max(jobs, min((cap + tile - 1) // tile, max(1, 128 // worlds)))
    return bind(
        load_kernel(
            "contact.contact_index."
            + ("reuse_" if preserve_csr else "")
            + "refresh_scatter_program",
            tile,
        ),
        scalars=(jobs,),
    )


def make_refresh_tiles(cap, n, ni, tile, worlds, preserve_csr=False):
    size = 1 << (2 * cap - 1).bit_length()
    jobs = (n + tile) // tile
    if n <= 1024 or preserve_csr:
        jobs = max(jobs, min((size + tile - 1) // tile, max(1, 128 // worlds)))
    return bind(
        load_kernel(
            "contact.contact_index."
            + ("reuse_" if preserve_csr else "")
            + "refresh_tiles_program",
            tile,
        ),
        views={0: (worlds, ni), 1: (worlds, n + 1)},
        scalars=(jobs,),
    )
