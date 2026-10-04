"""Physical response filtering between geometry production and slot matching."""

from dataclasses import fields
import torch
from .tile_types import ContactSlots
from .tile_contact_dedup import (
    make_response_geometry,
    make_response_publish,
)


class ResponseDedup:
    def __init__(self, batch, geometry):
        self.batch, self.geometry = batch, geometry
        w, W = batch.worlds[0], batch.size
        self.heads = batch.contact_slots.tensors["response_heads"]
        self.raw = torch.empty((W, w.cap, 4), dtype=torch.int32, device="cuda")
        batch.storage.update(response_heads=self.heads, response_raw=self.raw)
        self.produce = make_response_geometry(
            W, w.n, w.ni, w.nf, w.cap, batch.search_cache.capacity, -1
        )
        self.publish = make_response_publish(
            W, w.n, w.ni, w.nf, w.cap, w.nc, batch.contact_slots.layout
        )

    def refresh(self, first):
        b, g = self.batch, self.batch.search_cache.grouped
        w, W = b.worlds[0], b.size
        b.contact_slots.retain(first, geometry=self.geometry, raw=self.raw)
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
                self.raw,
                b.contact_slots.tensors["keys"],
                b.contact_slots.tensors["table"],
            )
        with torch.cuda.nvtx.range("stage/contact_refresh/response_publish"):
            self.publish(
                b.args[0].view(W, w.ni),
                b.args[1].view(W, w.nf),
                b.args[2].view(W, w.n, 3),
                b.storage["count"],
                b.keys.view(W, w.cap, 3),
                b.settings.view(W, 14),
                self.geometry,
                self.heads,
                self.raw,
                *(getattr(g.slots, f.name) for f in fields(ContactSlots)),
                int(first),
            )
