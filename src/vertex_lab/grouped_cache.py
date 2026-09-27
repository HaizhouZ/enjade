"""Single authoritative grouped cache, using the original query/geometry algebra."""

import ast
import copy
from pathlib import Path
import torch
from .compact_local import compile_source
from .tile_queued_query import traversal_source
from .tile_grouped_cache import (
    make_group_commit,
    make_group_prefix,
    make_group_scatter,
    make_group_filter,
)

ROOT = Path(__file__).parent


def function(file, name):
    return copy.deepcopy(
        next(
            x
            for x in ast.parse((ROOT / file).read_text()).body
            if isinstance(x, ast.FunctionDef) and x.name == name
        )
    )


def expr(value):
    return ast.parse(value, mode="eval").body


def tensor_arg(name, shape, dtype="int32"):
    return ast.arg(arg=name, annotation=expr(f"T.Tensor({shape!r}, {dtype!r})"))


def factory_for(fn, constants):
    fn.name = "factory"
    fn.args = ast.arguments(
        posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
    )
    fn.body[:0] = ast.parse("\n".join(f"{k}={v!r}" for k, v in constants.items())).body
    return next(x for x in fn.body if isinstance(x, ast.FunctionDef))


def packed_arguments(tree, worlds, capacity, width=4):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.arg)
            and node.arg in ("Cache", "Axes")
            and node.annotation is not None
        ):
            node.annotation = expr(
                f"T.Tensor(({worlds},{capacity},{width}), {'int32' if node.arg == 'Cache' else 'float32'!r})"
            )
    return tree


class GroupedCache:
    """Storage/dispatch adapter owned by SearchCache; all tensors enter snapshots."""

    def __init__(self, batch, cache):
        self.batch, self.cache = batch, cache
        w = batch.worlds[0]
        self.triangles = len(w.model.data["tri_indices"])
        self.groups = self.triangles + len(w.model.data["edge_indices"])
        self.wide = max(w.n, len(w.model.data["edge_indices"])) >= 1 << 25
        W, P, G = batch.size, cache.capacity, self.groups
        B = (P + 127) // 128
        self.raw = torch.empty((W, P, 4), dtype=torch.int32, device="cuda")
        self.canonical = torch.empty(
            (W, P, 5 if self.wide else 4), dtype=torch.int32, device="cuda"
        )
        self.queue = torch.empty((W, P, 2), dtype=torch.int32, device="cuda")
        self.counts = torch.empty((W, G), dtype=torch.int32, device="cuda")
        self.offsets = torch.empty((W, G + 1), dtype=torch.int32, device="cuda")
        self.ordinals = torch.empty_like(self.counts)
        self.headers = torch.empty((W, G + B), dtype=torch.int32, device="cuda")
        self.tiles = torch.empty((W, B, 2), dtype=torch.int32, device="cuda")
        self.sizes = torch.zeros((W, 2), dtype=torch.int32, device="cuda")
        self.commit = make_group_commit(
            W,
            w.n,
            w.ni,
            P,
            G,
            self.triangles,
            sum(x[1] for x in w.tree_specs),
            self.wide,
        )
        self.prefix = make_group_prefix(W, G)
        self.scatter = make_group_scatter(W, w.n, P, G, self.wide)
        self.filter_kernel = make_group_filter(
            W, w.n, w.ni, P, G, self.triangles, self.wide
        )
        self.prediction = True
        self.first = False
        self.store = None
        self.geometry = None
        for name in (
            "raw",
            "canonical",
            "queue",
            "counts",
            "offsets",
            "ordinals",
            "headers",
            "tiles",
            "sizes",
        ):
            batch.storage["grouped_" + name] = getattr(self, name)

    def query(self, index, rows=None, sizes=None):
        b, c = self.batch, self.cache
        w = b.worlds[0]
        kind, nn, _ = w.tree_specs[index]
        total = sum(x[1] for x in w.tree_specs)
        offset = sum(x[1] for x in w.tree_specs[:index])
        ne = len(w.model.data["edge_indices"])
        source = traversal_source(
            b.size, w.n, ne, w.ni, w.nf, nn, w.cap, kind, c.capacity, total, offset
        )
        traverse = compile_source(
            ast.unparse(packed_arguments(ast.parse(source), b.size, c.capacity))
        )[0]
        pair = function("tile_search_cache.py", "cache_pair")
        pair.args.args += [ast.arg(arg=x) for x in ("GroupOfRaw", "GroupCounts")]
        row = next(
            x
            for x in ast.walk(pair)
            if isinstance(x, ast.If) and ast.unparse(x.test) == "row < cap"
        )
        row.body = ast.parse(f"""
primary = T.if_then_else(kind == 0, right, {self.triangles} + left)
Cache[world, row, 3] = T.if_then_else(kind == 0, left, right)
GroupOfRaw[world, row, 0] = primary
GroupOfRaw[world, row, 1] = T.atomic_add(GroupCounts[world, primary], 1, return_prev=True)
for k in T.unroll(3):
    Cache[world, row, k] = T.reinterpret(axis[k], "int32")
""").body
        fn = function("tile_queued_query.py", "make_query_filter")
        main = factory_for(
            fn,
            dict(
                worlds=b.size,
                n=w.n,
                ne=ne,
                ni=w.ni,
                nf=w.nf,
                nn=nn,
                cap=w.cap,
                kind=kind,
                cache_cap=c.capacity,
                total_nodes=total,
                tile=128,
            ),
        )
        main.args.args += [
            tensor_arg("GroupOfRaw", (b.size, c.capacity, 2)),
            tensor_arg("GroupCounts", (b.size, self.groups)),
        ]
        for node in ast.walk(main):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "cache_pair":
                node.args += [expr("GroupOfRaw"), expr("GroupCounts")]
        packed_arguments(fn, b.size, c.capacity)
        imports = "import tilelang.language.common as T\nfrom vertex_lab.tile_backend import jit\nfrom vertex_lab.tile_runtime import pair_geometry\nfrom vertex_lab.tile_search_cache import separating_gap\nfrom vertex_lab.fields import Field\n"
        filt = compile_source(
            imports
            + ast.unparse(ast.fix_missing_locations(pair))
            + "\n"
            + ast.unparse(ast.fix_missing_locations(fn))
        )[0]
        owner = self

        class Query:
            def __init__(self):
                self.rows = (
                    rows
                    if rows is not None
                    else torch.empty(
                        (b.size, c.capacity, 2), dtype=torch.int32, device="cuda"
                    )
                )
                self.sizes = (
                    sizes
                    if sizes is not None
                    else torch.zeros((b.size,), dtype=torch.int32, device="cuda")
                )

            def __call__(self, *args):
                traverse(*args, self.rows, self.sizes)
                filt(*args, self.rows, self.sizes, owner.queue, owner.counts)

        return Query()

    def query_initializer(self, file, name, constants, sizes):
        fn = function(file, name)
        main = factory_for(fn, constants)
        main.args.args += [tensor_arg("QuerySizes", (self.batch.size,))]
        main.body[0].body[:0] = ast.parse("if bx == 0:\n    QuerySizes[world] = 0").body
        imports = "import tilelang.language.common as T\nfrom vertex_lab.tile_backend import jit\nfrom vertex_lab.fields import Field\n"
        kernel = compile_source(imports + ast.unparse(ast.fix_missing_locations(fn)))[0]

        def run(*args):
            kernel(*args, sizes)

        return run

    def build_geometry(self, dat_geometry, store):
        self.geometry, self.store = dat_geometry, store
        self.kernels = {}
        from .slot_geometry import source_for

        for prediction in (True, False):
            for kind in (0, 1):
                if prediction:
                    fn = function(
                        "tile_compacted_geometry.py", "make_compacted_geometry"
                    )
                    factory_for(
                        fn,
                        dict(
                            worlds=self.batch.size,
                            n=self.batch.worlds[0].n,
                            ni=self.batch.worlds[0].ni,
                            nf=self.batch.worlds[0].nf,
                            cap=self.batch.worlds[0].cap,
                            cache_cap=self.cache.capacity,
                            kind=kind,
                            tile=128,
                        ),
                    )
                    pair = function("tile_runtime.py", "emit_pair")
                    source = (
                        "import tilelang.language.common as T\nfrom vertex_lab.tile_backend import jit\nfrom vertex_lab.tile_runtime import pair_geometry\nfrom vertex_lab.fields import Field\n"
                        + ast.unparse(pair)
                        + "\n"
                        + ast.unparse(fn)
                    )
                else:
                    source = source_for(store, kind)
                self.kernels[prediction, kind] = compile_source(
                    self.adapt_geometry(source, prediction)
                )[0]

    def adapt_geometry(self, source, prediction):
        tree = ast.parse(source)
        w, W, P = self.batch.worlds[0], self.batch.size, self.cache.capacity
        packed_arguments(tree, W, P)
        pair = next(
            x
            for x in tree.body
            if isinstance(x, ast.FunctionDef) and x.name == "emit_pair"
        )
        # The default rest_checked remains last; callers use its keyword.
        pair.args.args.insert(len(pair.args.args) - 1, ast.arg(arg="DATGeometry"))
        if prediction:
            pair.args.args.insert(len(pair.args.args) - 2, ast.arg(arg="world"))
        row = next(
            x
            for x in ast.walk(pair)
            if isinstance(x, ast.If) and ast.unparse(x.test) == "row < cap"
        )
        row.body += ast.parse("""
prepared = T.alloc_local((10,), "float32")
reference_geometry(row, I, F, prepared)
for component in T.unroll(10):
    DATGeometry[world, row, component] = prepared[component]
""").body
        factory = next(
            x
            for x in tree.body
            if isinstance(x, ast.FunctionDef) and x.name == "factory"
        )
        main = next(x for x in factory.body if isinstance(x, ast.FunctionDef))
        main.args.args += [tensor_arg("DATGeometry", (W, w.cap, 10), "float32")]
        for arg in main.args.args:
            if arg.arg == "Queue":
                arg.annotation = tensor_arg("Queue", (W, P, 2)).annotation

        class Change(ast.NodeTransformer):
            def visit_Assign(self, node):
                if ast.unparse(node.targets[0]) == "source":
                    node.value = expr("slot if kind == 0 else cache_cap - 1 - slot")
                return self.generic_visit(node)

            def visit_Call(self, node):
                if ast.unparse(node.func) == "emit_pair":
                    node.args[1:3] = [
                        expr("Queue[world, source, 0]"),
                        expr("Queue[world, source, 1]"),
                    ]
                    if prediction:
                        node.args.append(expr("world"))
                    node.args.append(expr("DATGeometry"))
                return self.generic_visit(node)

        main = Change().visit(main)
        tree.body[:0] = ast.parse(
            "from vertex_lab.tile_dat_geometry import reference_geometry\n"
        ).body
        return ast.unparse(ast.fix_missing_locations(tree)) + "\n"

    def retain(self):
        b, c = self.batch, self.cache
        self.commit(
            b.args[0],
            c.vertex_dirty,
            c.node_dirty,
            self.canonical,
            self.headers,
            self.tiles,
            self.raw,
            self.queue,
            self.counts,
            c.control,
        )

    def __call__(self, *args):
        c = self.cache
        self.prefix(c.control, self.counts, self.offsets, self.ordinals)
        self.scatter(
            c.control,
            self.raw,
            self.queue,
            self.offsets,
            self.ordinals,
            self.canonical,
            self.headers,
            self.tiles,
            self.sizes,
        )
        self.filter_kernel(
            args[0],
            args[2],
            args[6],
            c.control,
            self.canonical,
            self.headers,
            self.tiles,
            self.queue,
            self.sizes,
            args[10],
        )
        extra = [] if self.prediction else self.store.geometry.extra + [int(self.first)]
        for kind in (0, 1):
            self.kernels[self.prediction, kind](
                *args, self.queue, self.sizes, *extra, self.geometry
            )

    @property
    def bytes(self):
        return sum(
            getattr(self, name).numel() * 4
            for name in (
                "raw",
                "canonical",
                "queue",
                "counts",
                "offsets",
                "ordinals",
                "headers",
                "tiles",
                "sizes",
            )
        )
