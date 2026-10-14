"""Physical response filtering between geometry production and slot matching."""

from dataclasses import fields
import torch
from vertex_lab.common.tile_types import ContactSlots
from vertex_lab.aot.kernel_api import make_response_geometry, make_response_publish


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
                *(getattr(g.slots, f.name) for f in fields(ContactSlots)),
                int(first),
                b.contact_slots.local.values["BodyPrior"],
            )
