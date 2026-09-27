"""Generate fused vertex work from the original plane equations, without copies."""

import ast
from types import SimpleNamespace
import torch
from .grouped_cache import function, expr, factory_for, tensor_arg
from .compact_local import compile_source


def plane_macro(dual):
    fn = function(
        "tile_plane_store.py", "make_plane_dual" if dual else "make_plane_refresh"
    )
    loop = next(
        x
        for x in ast.walk(fn)
        if isinstance(x, ast.For)
        and ast.unparse(x.target) == ("p" if dual else "plane")
    )
    args = (
        "vertex world plane position st F Active Depth Table PreviousNormals Status layout"
        if dual
        else "vertex world plane position st I F Active Depth Table Counts layout first"
    ).split()
    macro = ast.FunctionDef(
        name="plane_dual_point" if dual else "plane_refresh_point",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=x) for x in args],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=loop.body,
        decorator_list=[expr("T.macro")],
    )

    class Rewrite(ast.NodeTransformer):
        def visit_Assign(self, node):
            if not dual and ast.unparse(node.targets[0]) == "previous":
                return ast.parse("Counts[0] += 1").body[0]
            return self.generic_visit(node)

        def visit_Name(self, node):
            if dual and node.id in ("v", "p"):
                node.id = {"v": "vertex", "p": "plane"}[node.id]
            if not dual and node.id in ("predict", "swept"):
                return ast.Constant(0)
            return node

        def visit_Subscript(self, node):
            node = self.generic_visit(node)
            name = ast.unparse(node.value)
            if name == "Q":
                return expr(f"position[{ast.unparse(node.slice.elts[2])}]")
            if name == "State":
                result = expr(f"st[{ast.unparse(node.slice.elts[2])}]")
                result.ctx = node.ctx
                return result
            if (
                not dual
                and name == "Table"
                and ast.unparse(node.slice.elts[2]) == "4 + k"
            ):
                return expr(
                    "T.if_then_else(first, Table[world, plane, 4 + k], Table[world, plane, k])"
                )
            return node

        def visit_If(self, node):
            if (
                not dual
                and ast.unparse(node.test) == "Status[world, 1] + previous + 1 > cap"
            ):
                return []
            return self.generic_visit(node)

    return ast.unparse(ast.fix_missing_locations(Rewrite().visit(macro)))


def prediction_macro():
    fn = function("tile_plane_store.py", "make_plane_refresh")
    loop = next(
        x
        for x in ast.walk(fn)
        if isinstance(x, ast.For) and ast.unparse(x.target) == "plane"
    )
    loop.body = [
        x
        for x in loop.body
        if not (isinstance(x, ast.If) and ast.unparse(x.test) == "predict == 0")
    ]

    class Rewrite(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test) == "Status[world, 1] + previous + 1 > cap":
                return []
            return self.generic_visit(node)

        def visit_Subscript(self, node):
            if ast.unparse(node.value) == "Q":
                return expr("position[k]")
            return self.generic_visit(node)

    args = "vertex world position I F Table Counts layout planes swept".split()
    macro = ast.FunctionDef(
        name="plane_prediction_point",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=x) for x in args],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[loop],
        decorator_list=[expr("T.macro")],
    )
    return ast.unparse(ast.fix_missing_locations(Rewrite().visit(macro)))


class VertexComplete:
    def __init__(self, batch, local, dat):
        self.batch, self.local = batch, local
        w, W = batch.worlds[0], batch.size
        plane, cache = batch.plane_store, batch.search_cache
        if plane is None:
            plane = SimpleNamespace(planes=0)
            for name, shape, dtype in (
                ("plane_state", (0, w.n, 4, W), torch.float32),
                ("plane_active", (0, w.n, W), torch.int32),
                ("plane_depth", (0, w.n, W), torch.float32),
                ("table", (W, 0, 22), torch.float32),
                ("plane_old_normals", (W, 0, 3), torch.float32),
                ("counts", (W,), torch.int32),
            ):
                value = torch.zeros(shape, dtype=dtype, device="cuda")
                setattr(plane, name, value)
                batch.storage["plane_empty_" + name] = value
        self.plane = plane
        imports = "import tilelang.language.common as T\nfrom vertex_lab.tile_backend import jit\nfrom vertex_lab.fields import Field\nfrom vertex_lab.tile_math import dot\n"
        macros = plane_macro(True) + "\n" + plane_macro(False) + "\n"
        self.kernels = {}
        for mode in ("prediction", "continue", "final"):
            fn = function("tile_vertex_complete.py", "make_vertex_complete")
            factory_for(
                fn,
                dict(
                    worlds=W,
                    n=w.n,
                    ni=w.ni,
                    nf=w.nf,
                    planes=plane.planes,
                    layout=local.layout,
                    mode=mode,
                    tile=cache.completion_tile,
                    blocks=(w.n + cache.completion_tile - 1) // cache.completion_tile,
                ),
            )
            self.kernels[mode] = compile_source(
                imports + macros + ast.unparse(ast.fix_missing_locations(fn))
            )[0]
        self.args = [
            batch.args[0].view(W, w.ni),
            batch.args[1].view(W, w.nf),
            batch.args[2].view(W, w.n, 3),
            batch.args[3].view(W, w.n, 3),
            batch.args[4].view(W, w.n),
            local.values["Q16"],
            local.values["Error"],
            batch.storage["count"],
            batch.storage["velocity"],
            plane.plane_state,
            plane.plane_active,
            plane.plane_depth,
            plane.table,
            plane.plane_old_normals,
            plane.counts,
            local.values["ContactH"],
            batch.storage["degrees"],
            batch.storage["cursor"],
            cache.anchor,
            batch.settings,
            cache.saved_settings,
            cache.vertex_dirty,
            cache.control,
            cache.guard_partial,
            cache.slack,
        ]
        # Candidate work never consumes plane count. Clear it in the preceding
        # DAT dispatch, including worlds with an empty candidate queue.
        fn = function("tile_parallel_dat.py", "make_parallel_dat")
        main = factory_for(
            fn,
            dict(
                worlds=W,
                n=w.n,
                ni=w.ni,
                nf=w.nf,
                cap=w.cap,
                prepare=False,
                pairs=32,
                jobs=min((w.cap + 31) // 32, 8),
            ),
        )
        main.args.args += [
            tensor_arg("PlaneCounts", (W,)),
            ast.arg(arg="reset_plane", annotation=expr("T.int32")),
        ]
        main.body[0].body[:0] = ast.parse(
            "if bx == 0 and reset_plane != 0:\n    PlaneCounts[world] = 0"
        ).body
        dat_imports = (
            imports
            + "from vertex_lab.tile_parallel_dat import displaced_plane\nfrom vertex_lab.tile_dat_geometry import reference_geometry\nfrom vertex_lab.tile_contact import hit, factor\n"
        )
        self.last_dat = compile_source(
            dat_imports + ast.unparse(ast.fix_missing_locations(fn))
        )[0]
        self.dat_args = [
            batch.args[0].view(W, w.ni),
            batch.args[1].view(W, w.nf),
            batch.args[3].view(W, w.n, 3),
            batch.args[4].view(W, w.n),
            dat.geometry,
        ]
        fn = function("tile_runtime.py", "make_state")
        main = factory_for(
            fn, dict(worlds=W, n=w.n, ni=w.ni, nf=w.nf, mode="predict", tile=256)
        )
        main.args.args += [
            tensor_arg("Table", (W, plane.planes, 22), "float32"),
            tensor_arg("PlaneCounts", (W,)),
        ]
        main.body[0].body[:0] = ast.parse(
            f'BI=T.make_tensor(AllI.access_ptr("rw"),({W},{w.ni}),"int32")\nBF=T.make_tensor(AllF.access_ptr("rw"),({W},{w.nf}),"float32")'
        ).body
        body = next(
            x
            for x in ast.walk(main)
            if isinstance(x, ast.If) and ast.unparse(x.test) == "v < n"
        )
        body.body += ast.parse(f"""
point = T.alloc_local((3,), "float32")
for axis in T.unroll(3):
    point[axis] = Q[v, axis]
plane_prediction_point(v, world, point, BI, BF, Table, PlaneCounts, {local.layout!r}, {plane.planes}, {int(batch.swept_prediction)})
""").body
        self.predict_kernel = compile_source(
            imports
            + prediction_macro()
            + "\n"
            + ast.unparse(ast.fix_missing_locations(fn))
        )[0]

    def predict(self):
        b, p = self.batch, self.plane
        if p.planes:
            p.prepare_table(
                p.f,
                b.storage["planes"],
                b.storage["settings"],
                p.plane_old_normals,
                p.table,
                p.counts,
            )
        i, f, q, d, factors, _, _ = b.args
        self.predict_kernel(
            i,
            f,
            q,
            d,
            b.velocity,
            b.force,
            b.target,
            factors,
            b.gravity,
            p.table,
            p.counts,
        )

    def finish(self, mode, color):
        self.last_dat(*self.dat_args, color, self.plane.counts, int(mode != "final"))
        self.kernels[mode](*self.args, color)
