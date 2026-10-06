"""Resource-qualified owner for the complete contact refresh transaction."""

import torch
from .tile_contact_refresh_resident import make_resident_refresh


class ResidentContactRefresh:
    def __init__(self, dual):
        owner = dual.retained_dat
        b, cache = owner.batch, owner.batch.search_cache
        w = b.worlds[0]
        extent = 1 << w.n.bit_length()
        device = torch.cuda.get_device_properties(b.args[2].device)
        remaining = max(1, device.shared_memory_per_block // 4 - 3 * w.n - extent)
        lookup_size = min(
            1 << (remaining.bit_length() - 1), 1 << (2 * w.cap - 1).bit_length()
        )
        self.shared_bytes = 4 * (3 * w.n + extent + lookup_size)
        self.eligible = bool(
            owner.response_dedup is not None
            and owner.mesh_contacts
            and self.shared_bytes <= device.shared_memory_per_block
            and device.max_threads_per_block >= 512
            and w.nc == 1
        )
        if not self.eligible:
            return
        slots = b.contact_slots
        self.kernel = make_resident_refresh(
            b.size,
            w.n,
            w.ni,
            w.nf,
            w.cap,
            cache.capacity,
            w.nc,
            slots.layout,
            lookup_size,
        )
        self.args = (
            *slots.args[:3],
            *slots.args[5:],
            owner.contact_geometry,
            owner.response_dedup.raw,
            cache.grouped.queue,
            cache.grouped.sizes,
            slots.tensors["order_offsets"],
            slots.tensors["order_work"],
            slots.tensors["table_entries"],
            dual.complete.plane.counts,
            *dual.state_args[3:7],
            b.contact_slots.response,
        )

    def __call__(self, first):
        if not self.eligible:
            raise RuntimeError("Contact refresh working set does not fit a block")
        with torch.cuda.nvtx.range("stage/contact_refresh/resident"):
            self.kernel(*self.args, int(first))
