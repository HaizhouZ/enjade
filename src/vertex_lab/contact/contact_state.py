# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Contact slot/history ownership, physical response and ordered incidence publication."""

import torch
from vertex_lab.aot.kernel_api import make_slot_stage
import numpy as np
from dataclasses import fields
from vertex_lab.common.tile_types import ContactSlots as SlotFields
from vertex_lab.aot.kernel_api import make_response_geometry, make_response_publish
from vertex_lab.aot.kernel_api import (
    make_refresh_tiles,
    make_refresh_scan,
    make_refresh_scatter,
)
from vertex_lab.aot.kernel_api import make_contact_order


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
            mode: make_slot_stage(
                batch.size, w.n, w.ni, w.nf, w.cap, w.nc, self.layout, mode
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
        from vertex_lab.common.tile_types import ContactSlots as Views
        from vertex_lab.aot.kernel_api import make_persistent_geometry

        b, w = self.batch, self.batch.worlds[0]
        if not hasattr(self, "retained_kernel"):
            self.retained_kernel = make_persistent_geometry(
                b.size, w.n, w.ni, w.nf, w.cap, w.nc, self.layout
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
        from vertex_lab.aot.kernel_api import make_contact_area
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
        self.kernel = make_contact_area(b.size, w.n, w.ni, w.nf, w.cap, s.layout)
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
        self.produce = make_response_geometry(
            W,
            w.n,
            w.ni,
            w.nf,
            w.cap,
            batch.search_cache.capacity,
            -1,
            w.model.analytic_collision,
            dat_geometry is not None,
        )
        self.publish = make_response_publish(
            W, w.n, w.ni, w.nf, w.cap, w.nc, batch.contact_slots.layout
        )

    def bind_trial(self, trial, trial_pose):
        """Publish frozen responses alongside survivor/birth geometry and history."""
        from vertex_lab.aot.kernel_api import make_response_birth

        b = self.batch
        w = b.worlds[0]
        slots = b.contact_slots
        publish = make_response_publish(
            b.size, w.n, w.ni, w.nf, w.cap, w.nc, slots.layout, fused=True
        )
        birth = make_response_birth(b.size, w.n, w.cap, slots.layout)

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
            from vertex_lab.aot.kernel_api import ContactPrefix

            prefix = ContactPrefix(W, w.n, w.ni, w.cap)
            batch.contacts["prefix"] = prefix
            batch.storage.update(prefix_totals=prefix.totals, prefix_bases=prefix.bases)
        self.plane = batch.nonlocal_step.complete.plane
        self.prefix = prefix
        self.tiles = make_refresh_tiles(
            worlds=W,
            n=w.n,
            ni=w.ni,
            cap=w.cap,
            layout=store.layout,
            tile=256,
            preserve_csr=preserve_csr,
        )
        scan = make_refresh_scan(
            worlds=W, n=w.n, ni=w.ni, cap=w.cap, tile=256, preserve_csr=preserve_csr
        )

        def scan_with_planes(*args):
            scan(
                *args,
                self.plane.counts,
                store.tensors["control"],
            )

        prefix.scan = scan_with_planes
        self.scatter = make_refresh_scatter(
            worlds=W,
            n=w.n,
            ni=w.ni,
            cap=w.cap,
            layout=store.layout,
            tile=128,
            preserve_csr=preserve_csr,
        )
        self.order = make_contact_order(
            W, w.n, w.ni, w.cap, store.layout, preserve_csr=preserve_csr
        )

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
