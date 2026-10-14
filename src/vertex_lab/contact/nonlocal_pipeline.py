# ruff: noqa: E741
"""Complete nonlocal phase owner; local equations and per-color DAT are unchanged."""

from vertex_lab.aot.kernel_api import make_coverage_publish
from vertex_lab.solver.vertex_complete import VertexComplete


class NonlocalPipeline:
    def __init__(self, batch, stages):
        self.batch, self.stages = (batch, stages)
        cache, store = (batch.search_cache, batch.contact_slots)
        w, W, G = (batch.worlds[0], batch.size, cache.grouped.groups)
        cache.prepared = False
        self.complete = VertexComplete(batch, stages["local"], stages["dat"])
        for force, guard in cache.guards.items():
            kernel = make_coverage_publish(
                worlds=W,
                n=w.n,
                ni=w.ni,
                force=force,
                tile=cache.completion_tile,
                groups=G,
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
