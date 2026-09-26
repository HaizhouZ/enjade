"""Two disjoint incidence workers per vertex/world with compact tables."""

import ast
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/compact-static")
manifest = json.loads((ROOT / "manifest.json").read_text())


def nodes(s):
    return ast.parse(s).body


def target(n, name):
    return isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == name for t in n.targets
    )


for base in ("uniform", "local-generic"):
    original = (ROOT / f"scale-{base}.py").read_text()
    info = manifest["kernels"]["scale-" + base]
    assert hashlib.sha256(original.encode()).hexdigest() == info["source_sha256"]
    tree = ast.parse(original)
    factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    main = next(n for n in factory.body if isinstance(n, ast.FunctionDef))
    kernel = main.body[0]
    kernel.items[0].optional_vars = ast.parse(
        "(physical_bx, component)", mode="eval"
    ).body
    kernel.items[0].context_expr.args[0] = ast.Constant(
        kernel.items[0].context_expr.args[0].value * 2
    )
    prefix = kernel.body[:-1]
    outer = kernel.body[-1]
    assert isinstance(outer, ast.For)
    valid = outer.body[1].body[0]
    assert isinstance(valid, ast.If)
    body = valid.body
    mat_loop = next(
        i
        for i, n in enumerate(body)
        if isinstance(n, ast.For) and ast.unparse(n.target) == "step"
    )
    cf_start = next(i for i, n in enumerate(body) if target(n, "cf"))
    contact_loop = next(
        i
        for i, n in enumerate(body)
        if isinstance(n, ast.For) and ast.unparse(n.target) == "p"
    )
    mass_start = next(i for i, n in enumerate(body) if target(n, "mass"))
    views = body[:5]
    material_init = copy.deepcopy(body[5:mat_loop])
    material = copy.deepcopy(body[mat_loop])
    material.iter = ast.parse(
        "T.serial(T.ceildiv(Steps[program],2))"
        if base == "uniform"
        else "T.serial(17)",
        mode="eval",
    ).body
    material.target = ast.Name(id="batch", ctx=ast.Store())
    material.body = nodes("step = batch*2+part") + [
        ast.If(
            test=ast.parse(
                "step < Steps[program]" if base == "uniform" else "step < 34",
                mode="eval",
            ).body,
            body=material.body,
            orelse=[],
        )
    ]
    contact = copy.deepcopy(body[contact_loop])
    contact.target = ast.Name(id="batch_contact", ctx=ast.Store())
    contact.iter = ast.parse(
        "T.serial(T.ceildiv(I[311322+vertex+1]-I[311322+vertex],2))", mode="eval"
    ).body
    contact.body = nodes("p = I[311322+vertex]+batch_contact*2+part") + [
        ast.If(
            test=ast.parse("p < I[311322+vertex+1]", mode="eval").body,
            body=contact.body,
            orelse=[],
        )
    ]
    # Dynamic values never shared across worlds; prefetch only the owned subgroup.
    extra_prefix = nodes('partial = T.alloc_shared((24,8,2,8), "float32")')
    if base == "uniform":
        prefix = [n for n in prefix if not target(n, "qs")]
        extra_prefix += nodes("""qs = T.alloc_shared((13,8,8,4), "float16")
for alias,local_v,w in T.Parallel(13,8,8):
    vv = local_v + subgroup*8
    if alias < AliasCounts[program] and Jobs[color,bx,vv] >= 0:
        for j in T.vectorized(4):
            qs[alias,local_v,w,j] = Q16[T.int32(Aliases[color,bx,alias,vv]),w,j]
""")
        # Replace cache-refill loop and slot reads, keeping material bodies verbatim.
        inner = material.body[1].body
        inner = [
            n
            for n in inner
            if not target(n, "load_count")
            and not (isinstance(n, ast.For) and ast.unparse(n.target) == "load")
        ]
        material.body[1].body = inner

        class Cache(ast.NodeTransformer):
            def visit_Subscript(self, n):
                self.generic_visit(n)
                if isinstance(n.value, ast.Name) and n.value.id == "qs":
                    idx = n.slice.elts
                    idx[0].args[0].slice.elts[1].value -= 4
                    idx[1] = ast.Name(id="local_v", ctx=ast.Load())
                return n

        material = Cache().visit(material)
        main.args.args.insert(
            -1,
            ast.arg(
                arg="AliasCounts",
                annotation=ast.parse('T.Tensor((32,), "int32")', mode="eval").body,
            ),
        )
        arrays = np.load(ROOT / info["metadata"]["bindings"])
        counts = [
            max(
                int(row[4 : 7 if row[0] == 0 else 8].max())
                for row in arrays["Ops"][p, : int(s)]
            )
            + 1
            for p, s in enumerate(arrays["Steps"])
        ]
        assert max(counts) <= 13
        info = dict(info, alias_counts=counts)
    else:
        extra_prefix += nodes("""center = T.alloc_shared((8,8,4), "float16")
for local_v,w in T.Parallel(8,8):
    vv = local_v + subgroup*8
    vertex = Jobs[color,bx,vv]
    if vertex >= 0:
        for j in T.vectorized(4):
            center[local_v,w,j] = Q16[vertex,w,j]
""")

        class Center(ast.NodeTransformer):
            def visit_Subscript(self, n):
                self.generic_visit(n)
                if isinstance(n.value, ast.Name) and n.value.id == "Q16":
                    if ast.unparse(n.slice.elts[0]) == "vertex":
                        return ast.parse("center[local_v,w,vc]", mode="eval").body
                return n

        material_init = [Center().visit(n) for n in material_init]
    # Initialize all workers, including masked lanes, before the final shared write.
    allocs = [
        n
        for n in material_init
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "T.alloc_local"
    ]
    init_rest = [n for n in material_init if n not in allocs]
    worker = nodes("""for local_v,part,w in T.Parallel(8,2,8):
    vv = local_v + subgroup*8
    vertex = Jobs[color,bx,vv]
""")[0]
    worker.body += (
        copy.deepcopy(views)
        + allocs
        + nodes("""cf = T.alloc_local((3,), "float32")
ch = T.alloc_local((3,3), "float32")
for j in T.unroll(3):
    ff[j] = 0.0
    cf[j] = 0.0
    for k in T.unroll(3):
        hh[j,k] = 0.0
        ch[j,k] = 0.0
""")
    )
    # Original init_rest includes ff/hh clearing and (generic) center load.
    worker.body += [
        ast.If(
            test=ast.parse("vertex >= 0", mode="eval").body,
            body=[
                ast.If(
                    test=copy.deepcopy(valid.test),
                    body=init_rest + [material, contact],
                    orelse=[],
                )
            ],
            orelse=[],
        )
    ]
    worker.body += nodes("""for j in T.unroll(3):
    partial[j,local_v,part,w] = ff[j]
    partial[12+j,local_v,part,w] = cf[j]
    for k in T.unroll(3):
        partial[3+j*3+k,local_v,part,w] = hh[j,k]
        partial[15+j*3+k,local_v,part,w] = ch[j,k]
""")
    owner = nodes("""for local_v,w in T.Parallel(8,8):
    vv = local_v + subgroup*8
    vertex = Jobs[color,bx,vv]
""")[0]
    ownerbody = copy.deepcopy(views) + nodes("""ff = T.alloc_local((3,), "float32")
hh = T.alloc_local((3,3), "float32")
cf = T.alloc_local((3,), "float32")
ch = T.alloc_local((3,3), "float32")
for j in T.unroll(3):
    ff[j] = 0.0
    cf[j] = 0.0
    for k in T.unroll(3):
        hh[j,k] = 0.0
        ch[j,k] = ContactH[0,vertex,sym_index(j,k,3),w]
for part in T.unroll(2):
    for j in T.unroll(3):
        ff[j] += partial[j,local_v,part,w]
        cf[j] += partial[12+j,local_v,part,w]
        for k in T.unroll(3):
            hh[j,k] += partial[3+j*3+k,local_v,part,w]
            ch[j,k] += partial[15+j*3+k,local_v,part,w]
""")
    ownerbody += copy.deepcopy(body[contact_loop + 1 :])
    owner.body += [
        ast.If(
            test=ast.parse("vertex >= 0", mode="eval").body,
            body=[
                ast.If(
                    test=copy.deepcopy(valid.test),
                    body=ownerbody,
                    orelse=copy.deepcopy(valid.orelse),
                )
            ],
            orelse=[],
        )
    ]
    kernel.body = (
        nodes("bx = physical_bx // 2\nsubgroup = physical_bx % 2")
        + prefix
        + extra_prefix
        + nodes("T.sync_threads()")
        + [worker]
        + nodes("T.sync_threads()")
        + [owner]
    )
    source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    name = "coop2-" + base
    (ROOT / f"{name}.py").write_text(source)
    manifest["kernels"][name] = dict(
        info,
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        split=2,
        workers_per_vertex_world=2,
    )
(ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
