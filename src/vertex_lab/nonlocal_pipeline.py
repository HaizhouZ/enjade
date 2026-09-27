"""Complete nonlocal phase owner; local equations and per-color DAT are unchanged."""

import ast
from .grouped_cache import function, factory_for, tensor_arg
from .compact_local import compile_source
from .vertex_complete import VertexComplete


class NonlocalPipeline:
    def __init__(self, batch, stages):
        self.batch, self.stages = batch, stages
        cache, store = batch.search_cache, batch.contact_slots
        w, W, G = batch.worlds[0], batch.size, cache.grouped.groups
        cache.prepared = False
        self.complete = VertexComplete(batch, stages["local"], stages["dat"])
        for force, guard in cache.guards.items():
            fn = function("tile_search_guard.py", "make_guard_publish")
            main = factory_for(
                fn, dict(worlds=W, n=w.n, force=force, tile=cache.completion_tile)
            )
            main.args.args += [
                tensor_arg("GroupCounts", (W, G)),
                tensor_arg("SlotControl", (W, 4)),
                tensor_arg("Count", (W, 3)),
                tensor_arg("I", (W, w.ni)),
                ast.arg(
                    arg="prepared", annotation=ast.Name(id="T.int32", ctx=ast.Load())
                ),
            ]
            # Use an expression, not a dotted Name, for TVMScript annotations.
            main.args.args[-1].annotation = ast.parse("T.int32", mode="eval").body
            main.body[0].body += ast.parse(f"""
if any_changed[0] != 0:
    for chunk in T.serial(T.ceildiv({G}, 256)):
        for j in T.Parallel(256):
            g = chunk * 256 + j
            if g < {G}:
                GroupCounts[world, g] = 0
for owner in T.Parallel(1):
    if prepared != 0:
        Count[world, 0] = 0
        Count[world, 1] = 0
        if SlotControl[world, 0] < 2147483647:
            SlotControl[world, 0] += 1
        else:
            T.atomic_or(Count[world, 2], 2)
        SlotControl[world, 2] = 0
        SlotControl[world, 3] = 0
        I[world, Field.dat_vertex_count] = 0
""").body
            imports = "import tilelang.language.common as T\nfrom vertex_lab.tile_backend import jit\nfrom vertex_lab.fields import Field\n"
            kernel = compile_source(
                imports + ast.unparse(ast.fix_missing_locations(fn))
            )[0]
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
        b, stages = self.batch, self.stages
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
