"""Runtime layout/contact adapters for the selected compact TileLang operator."""

import ast
from pathlib import Path

from .fields import Field

CORE = ("AllI", "AllF", "AllQ", "AllD", "Factors", "AllLam", "AllKs")


def local_residency(source):
    """Attach the selected backend policy using TileLang's official annotation."""
    tree = ast.parse(source)
    tree.body.insert(
        0,
        ast.parse("from vertex_lab.tile_backend import compact_local_residency").body[
            0
        ],
    )
    factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    main = next(n for n in factory.body if isinstance(n, ast.FunctionDef))
    main.body[0].body.insert(0, ast.parse("compact_local_residency()").body[0])
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def world_major(source, worlds):
    """Bind primary runtime arrays directly; compact auxiliary arrays stay SoA."""
    tree = ast.parse(source)
    shapes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.arg in CORE:
            shape = ast.literal_eval(node.annotation.args[0])
            size = shape[-2]
            shapes[node.arg] = size
            node.annotation.args[0] = ast.parse(repr((worlds, size)), mode="eval").body

    class Layout(ast.NodeTransformer):
        def visit_Subscript(self, node):
            self.generic_visit(node)
            if isinstance(node.value, ast.Name) and node.value.id in CORE:
                idx = node.slice.elts
                node.slice.elts = [idx[-1], idx[-2]]
            return node

        def visit_Call(self, node):
            self.generic_visit(node)
            if ast.unparse(node.func) == "T.make_tensor":
                ptr = node.args[0]
                if isinstance(ptr, ast.Call) and isinstance(ptr.func, ast.Attribute):
                    owner = ast.unparse(ptr.func.value)
                    if owner in CORE:
                        for kw in ptr.keywords:
                            if kw.arg == "offset":
                                kw.value = ast.parse(
                                    f"w*{shapes[owner]}", mode="eval"
                                ).body
                        for kw in node.keywords:
                            if kw.arg == "strides":
                                shape = ast.literal_eval(node.args[1])
                                strides = (3, 1) if len(shape) == 2 else (1,)
                                kw.value = ast.parse(repr(strides), mode="eval").body
            return node

    return ast.unparse(ast.fix_missing_locations(Layout().visit(tree))) + "\n"


def apply_status(source, worlds):
    tree = ast.parse(source)
    factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    main = next(n for n in factory.body if isinstance(n, ast.FunctionDef))
    main.args.args.append(
        ast.arg(
            arg="Status",
            annotation=ast.parse(f'T.Tensor(({worlds},3), "int32")', mode="eval").body,
        )
    )
    # Same owner as the compact apply. No extra launch or host readback.
    valid = main.body[0].body[0].body[1]
    assert isinstance(valid, ast.If)
    valid.body += ast.parse(
        "if v == 0 and Error[0] != 0:\n    T.atomic_or(Status[w,2],2)"
    ).body
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def contact_source(worlds, n, ni, nf, cap, colors, layout, stage, live=False):
    """Reuse contact arithmetic; generate current GPU-counted incidence metadata."""
    tree = ast.parse(Path(__file__).with_name("contact_cache.py").read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "make_contact_cache"
    )
    fn.name = "factory"
    fn.args = ast.arguments(
        posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
    )
    constants = dict(
        worlds=worlds,
        n=n,
        ni=ni,
        nf=nf,
        cap=cap,
        incidences=cap * 4,
        nc=colors,
        jobs=cap,
        layout=layout,
        stage=stage,
        storage_pack=worlds,
    )
    fn.body[:0] = ast.parse(
        "\n".join(f"{k} = {v!r}" for k, v in constants.items())
    ).body
    main = next(node for node in fn.body if isinstance(node, ast.FunctionDef))
    main.args.args = [
        a for a in main.args.args if a.arg not in ("ContactJobs", "ContactBranches")
    ]
    main.args.args.insert(
        -1,
        ast.arg(
            arg="ColorMask",
            annotation=ast.parse(
                f'T.Tensor(({(colors + 31) // 32},{cap},{worlds}), "uint32")',
                mode="eval",
            ).body,
        ),
    )

    class Dynamic(ast.NodeTransformer):
        def visit_Assign(self, node):
            if (
                isinstance(node.targets[0], ast.Subscript)
                and ast.unparse(node.targets[0].value) == "ContactBranches"
            ):
                return None
            if ast.unparse(node.targets[0]) == "e" and ast.unparse(
                node.value
            ).startswith("ContactJobs["):
                node.value = ast.Name(id="idx", ctx=ast.Load())
            return self.generic_visit(node)

        def visit_If(self, node):
            expr = ast.unparse(node.test)
            if expr in ("idx < cap", "idx < jobs"):
                node.test = ast.parse(
                    f"idx < AllI[wp,{int(Field.contact_count)},w]", mode="eval"
                ).body
                if expr == "idx < cap":
                    node.body += ast.parse(f"""for word in T.unroll({(colors + 31) // 32}):
    mask = T.alloc_var("uint32", init=0)
    for corner in T.unroll(4):
        vertex = AllI[wp,{layout[Field.contact_ids]}+4*idx+corner,w]
        if vertex >= 0:
            pc = AllI[wp,{layout[Field.particle_colors]}+vertex,w]
            if pc // 32 == word:
                mask = mask | (T.uint32(1) << (pc % 32))
    ColorMask[word,idx,w] = mask
""").body
            elif expr == "idx < incidences":
                node.test = ast.parse(
                    f"idx < AllI[wp,{layout[Field.contact_offsets] + n},w]", mode="eval"
                ).body
            elif expr == "e >= 0":
                node.test = ast.parse(
                    "(ColorMask[color//32,e,w] & (T.uint32(1) << (color%32))) != 0",
                    mode="eval",
                ).body
            return self.generic_visit(node)

    fn = Dynamic().visit(fn)
    if live:
        blocks = max(
            1,
            (n + (15 if stage == "prepare" else 127))
            // (16 if stage == "prepare" else 128),
        )
        launch = main.body[0]
        launch.items[0].context_expr.args[0] = ast.Constant(blocks)
        lane = launch.body[-1]
        assert isinstance(lane, ast.For)
        assert ast.unparse(lane.body[0].targets[0]) == "idx"
        lane.body[0].value = ast.parse(
            f"(iteration*{blocks}+bx)*16+v", mode="eval"
        ).body
        prefix = ast.parse(f"""live_extent = T.alloc_var("int32", init={n if stage == "prepare" else 0})
for scan_world in T.unroll({worlds}):
    live_extent = T.max(live_extent, AllI[0,{int(Field.contact_count)},scan_world])
""").body
        if stage == "prepare":
            prefix[-1].body += ast.parse(
                f"live_extent = T.max(live_extent, AllI[0,{layout[Field.contact_offsets] + n},scan_world])"
            ).body
        loop = ast.parse(
            f"for iteration in T.serial(T.ceildiv(live_extent,{blocks * 16})):\n    pass"
        ).body[0]
        loop.body = [lane]
        launch.body = launch.body[:-1] + prefix + [loop]
    # Evaluate only shape expressions against explicit integer specialization values.
    env = dict(
        constants,
        packs=1,
        T=type("Shape", (), {"ceildiv": staticmethod(lambda a, b: (a + b - 1) // b)})(),
    )
    for arg in main.args.args:
        if isinstance(arg.annotation, ast.Call):
            shape = eval(
                compile(ast.Expression(arg.annotation.args[0]), "<shape>", "eval"),
                {"__builtins__": {}},
                env,
            )
            arg.annotation.args[0] = ast.parse(repr(shape), mode="eval").body
    source = "import tilelang.language.common as T\nfrom vertex_lab.tile_backend import jit\nfrom vertex_lab.tile_math import dot\nfrom vertex_lab.fields import Field\nfrom vertex_lab.precompute_math import sym_index\n"
    source += ast.unparse(ast.fix_missing_locations(fn)) + "\n"
    return world_major(source, worlds)
