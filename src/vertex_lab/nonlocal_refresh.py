# ruff: noqa: E741
"""Contact prefix publication without an extra offset-add or hash-clear dispatch."""

import torch

from vertex_lab.kernel_api import (
    make_refresh_tiles,
    make_refresh_scan,
    make_refresh_scatter,
)
from vertex_lab.kernel_api import make_contact_order


class NonlocalRefresh:
    def __init__(self, batch, preserve_csr=False):
        self.batch = batch
        store = batch.contact_slots
        w, W = (batch.worlds[0], batch.size)
        prefix = batch.contacts["prefix"]
        if not hasattr(prefix, "bases"):
            from vertex_lab.kernel_api import ContactPrefix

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
                store.tensors["table_entries"],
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
                s.tensors["table"],
                s.tensors["control"],
                s.tensors["order_offsets"],
                s.tensors["order_work"],
                s.tensors["table_entries"],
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
                s.tensors["table"],
                b.storage["degrees"],
                b.storage["cursor"],
                b.compact_local.values["ContactPrevious"],
                p.bases,
                self.plane.counts,
                s.tensors["order_rank"],
                s.tensors["order_work"],
                s.tensors["table_entries"],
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
