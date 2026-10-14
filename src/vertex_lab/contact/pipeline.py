# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""VBD contact scheduling and per-color DAT ownership."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind

import torch
from vertex_lab.solver.vertex_complete import VertexComplete


class LocalDAT:
    def __init__(self, worlds, n, ni, nf, cap):
        self.geometry = torch.zeros((worlds, cap, 10), device="cuda")
        self.prepared = False
        self.first_kernel = load_kernel(
            "contact.vbd_dat.parallel_dat_program", True, 32
        )
        self.later_kernel = load_kernel(
            "contact.vbd_dat.parallel_dat_program", False, 32
        )

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        kernel = (
            self.first_kernel if color == 0 and not self.prepared else self.later_kernel
        )
        kernel(i, f, d, factors, self.geometry, color)

    @property
    def bytes(self):
        return self.geometry.numel() * self.geometry.element_size()


class NonlocalPipeline:
    def __init__(self, batch, stages):
        self.batch, self.stages = (batch, stages)
        cache, store = (batch.search_cache, batch.contact_slots)
        w, W = (batch.worlds[0], batch.size)
        cache.prepared = False
        self.complete = VertexComplete(batch, stages["local"], stages["dat"])
        for force, guard in cache.guards.items():
            kernel = bind(
                load_kernel("contact.search_guard.coverage_publish_program"),
                views={0: (W, 14)},
                scalars=(int(force),),
            )
            extra = [
                cache.grouped.counts,
                store.tensors["control"],
                batch.storage["count"],
                batch.args[0].view(W, w.ni),
            ]

            def publish(*args, _kernel=kernel, _extra=extra):
                _kernel(*args, *_extra, int(cache.prepared))

            guard.publish = publish
        batch.in_nonlocal_step = False

    def advance(self, args, nc, sweeps):
        b, stages = (self.batch, self.stages)
        b.in_nonlocal_step = True
        self.complete.predict()
        stages["material_prepare"](*args)
        b.refresh(predict=True)
        self.complete.finish("prediction", 0)
        b.search_cache.prepared = True
        for sweep in range(sweeps):
            b.refresh(first=sweep == 0)
            if "contact_prepare" in stages:
                stages["contact_prepare"](*args)
            for color in range(nc):
                stages["local"](*args, color)
                if color + 1 < nc:
                    stages["dat"](*args, color)
                    stages["apply"](*args, color)
                else:
                    self.complete.finish(
                        "continue" if sweep + 1 < sweeps else "final", color
                    )
            b.contact_slots.finish(False)
            if sweep + 1 < sweeps:
                b.search_cache.prepared = True
        b.health()
        b.publish_contact_count()
        b.in_nonlocal_step = False
