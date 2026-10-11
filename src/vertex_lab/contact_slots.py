# ruff: noqa: E741
"""Canonical self-contact state and compact consumer bindings."""

import torch
from vertex_lab.kernel_api import make_slot_stage


class ContactSlots:
    def __init__(self, batch):
        self.batch = batch
        for world in batch.worlds:
            world.direct_contacts = True
        w = batch.worlds[0]
        self.layout = tuple(map(int, w.header))
        self.cap = w.cap
        size = 1 << (2 * w.cap - 1).bit_length()
        shapes = dict(
            keys=(3, w.cap),
            ids=(4, w.cap),
            weights=(4, w.cap),
            data=(16, w.cap),
            state=(4, w.cap),
            seen=(w.cap,),
            episode=(w.cap,),
            free=(w.cap,),
            free_count=(),
            previous=(w.cap,),
            control=(4,),
            rows=(w.cap,),
            births=(w.cap,),
            table=(size,),
            table_entries=(w.cap + 1,),
            order_rank=(4 * w.cap,),
            order_work=(8 * w.cap,),
            order_offsets=(2, w.n + 1),
            mask=((w.nc + 31) // 32, w.cap),
            response_heads=(w.n + 1,),
        )
        self.tensors = {}
        for name, shape in shapes.items():
            key = "contact_slot_" + name
            dtype = (
                torch.float32
                if name in ("weights", "data", "state", "episode")
                else torch.uint32
                if name == "mask"
                else torch.int32
            )
            values = []
            for world in batch.worlds:
                if not hasattr(world, key):
                    value = torch.zeros(shape, dtype=dtype, device="cuda")
                    if name == "free":
                        value.copy_(
                            torch.arange(
                                w.cap - 1, -1, -1, device="cuda", dtype=torch.int32
                            )
                        )
                    elif name in ("table", "free_count"):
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
            ColorMask=self.tensors["mask"],
            SlotRows=self.tensors["rows"],
            SlotIds=self.tensors["ids"],
            SlotWeights=self.tensors["weights"],
            SlotState=self.tensors["state"],
            SlotEpisode=self.tensors["episode"],
            ContactCounts=self.batch.storage["count"],
        )

    def attach(self, local):
        b = self.batch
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
                "table",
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
            self.tensors["episode"],
        ]
        self.geometry = None
        if b.search_cache is not None:
            if b.search_cache.grouped is not None:
                self.geometry = b.search_cache.grouped
                return

    def retain(self, first, *, geometry=None, raw=None):
        """Publish previous live identities before discovering new contacts."""
        from dataclasses import fields
        from .tile_types import ContactSlots as Views
        from vertex_lab.kernel_api import make_persistent_geometry

        b, w = self.batch, self.batch.worlds[0]
        dedup = raw is not None
        if not hasattr(self, "retained_kernels"):
            self.retained_kernels = {}
            self.retained_geometry = torch.empty((b.size, 1, 10), device="cuda")
            self.retained_raw = torch.empty(
                (b.size, 1, 4), device="cuda", dtype=torch.int32
            )
        if dedup not in self.retained_kernels:
            self.retained_kernels[dedup] = make_persistent_geometry(
                b.size, w.n, w.ni, w.nf, w.cap, w.nc, self.layout, dedup
            )
        with torch.cuda.nvtx.range("stage/contact_refresh/persistent_geometry"):
            self.retained_kernels[dedup](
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
                self.tensors["episode"],
                geometry if dedup else self.retained_geometry,
                self.tensors["response_heads"],
                raw if dedup else self.retained_raw,
                int(first),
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
        self.kernels[mode](*self.args, int(first), int(reference))

    def finish(self, reference=False, *, positions=None):
        if positions is None:
            self.run("finish", reference=reference)
        else:
            if reference:
                raise ValueError("Separate AL positions cannot publish a reference")
            args = [*self.args]
            args[2] = positions
            self.kernels["finish"](*args, 0, 0)
