"""Contact prefix publication without an extra offset-add or hash-clear dispatch."""

import ast
from .grouped_cache import function, factory_for, tensor_arg, expr
from .compact_local import compile_source


class NonlocalRefresh:
    def __init__(self, batch):
        self.batch = batch
        store = batch.contact_slots
        w, W = batch.worlds[0], batch.size
        prefix = batch.contacts["prefix"]
        if not hasattr(prefix, "bases"):
            from .tile_contact_prefix import ContactPrefix

            prefix = ContactPrefix(W, w.n, w.ni, w.cap)
            batch.contacts["prefix"] = prefix
            batch.storage.update(prefix_totals=prefix.totals, prefix_bases=prefix.bases)
        self.plane = batch.nonlocal_step.complete.plane
        self.prefix = prefix
        blocks = (w.n + 256) // 256
        size = store.tensors["table"].shape[1]
        fn = function("tile_contact_prefix.py", "make_prefix_tiles")
        main = factory_for(fn, dict(worlds=W, n=w.n, ni=w.ni, tile=256, blocks=blocks))
        main.args.args += [
            tensor_arg("Table", (W, size)),
            tensor_arg("Control", (W, 4)),
        ]

        class Prefix(ast.NodeTransformer):
            def visit_Assign(self, node):
                if ast.unparse(node.targets[0]).startswith("AllI["):
                    node.targets[0] = expr("Degrees[world * (n + 1) + v]")
                    node.targets[0].ctx = ast.Store()
                return self.generic_visit(node)

        fn = Prefix().visit(fn)
        main.body[0].body += ast.parse(f"""
if Control[world, 3] != 0:
    for step in T.serial(T.ceildiv({size}, blocks * tile)):
        for j in T.Parallel(tile):
            entry = (step * blocks + block) * tile + j
            if entry < {size}:
                Table[world, entry] = {w.cap}
""").body
        imports = "import tilelang.language.common as T\nfrom vertex_lab.tile_backend import jit\nfrom vertex_lab.fields import Field\n"
        self.tiles = compile_source(
            imports + ast.unparse(ast.fix_missing_locations(fn))
        )[0]
        fn = function("tile_contact_prefix.py", "make_prefix_totals")
        main = factory_for(fn, dict(worlds=W, n=w.n, ni=w.ni, cap=w.cap, tile=256))
        main.args.args += [tensor_arg("PlaneCounts", (W,))]
        main.body[0].body += ast.parse(
            "if Count[world * 3 + 1] + PlaneCounts[world] > cap:\n    T.atomic_or(Count[world * 3 + 2], 1)"
        ).body
        scan = compile_source(imports + ast.unparse(ast.fix_missing_locations(fn)))[0]

        def scan_with_planes(*args):
            scan(*args, self.plane.counts)

        prefix.scan = scan_with_planes
        fn = function("tile_contact_slots.py", "make_slot_stage")
        main = factory_for(
            fn,
            dict(
                worlds=W,
                n=w.n,
                ni=w.ni,
                nf=w.nf,
                cap=w.cap,
                colors=w.nc,
                layout=store.layout,
                mode="scatter",
                tile=128,
                size=size,
                jobs=max(1, (w.n + 127) // 128),
            ),
        )
        main.args.args += [tensor_arg("Bases", (W, blocks))]
        main.args.args += [tensor_arg("PlaneCounts", (W,))]

        class Scatter(ast.NodeTransformer):
            def visit_Subscript(self, node):
                if (
                    ast.unparse(node)
                    == "I[world, layout[Field.contact_offsets] + vertex]"
                ):
                    return expr("Degrees[world, vertex] + Bases[world, vertex // 256]")
                return self.generic_visit(node)

        fn = Scatter().visit(fn)
        main.body[0].body += ast.parse("""
if bx == 0 and Counts[world, 1] + PlaneCounts[world] > cap:
    T.atomic_or(Counts[world, 2], 1)
for offset_step in T.serial(T.ceildiv(n + 1, jobs * tile)):
    for j in T.Parallel(tile):
        vertex = (offset_step * jobs + bx) * tile + j
        if vertex <= n:
            I[world, layout[Field.contact_offsets] + vertex] = Degrees[world, vertex] + Bases[world, vertex // 256]
""").body
        imports += "from vertex_lab.tile_contact_slots import slot_hash, publish_slot\nfrom vertex_lab.tile_math import dot\n"
        self.scatter = compile_source(
            imports + ast.unparse(ast.fix_missing_locations(fn))
        )[0]

    def publish(self, contact_args):
        b, p = self.batch, self.prefix
        s = b.contact_slots
        self.tiles(
            b.args[0], b.degrees, p.totals, s.tensors["table"], s.tensors["control"]
        )
        p.scan(b.args[0], b.count, p.totals, p.bases)
        self.scatter(*s.args, 0, 0, p.bases, self.plane.counts)
