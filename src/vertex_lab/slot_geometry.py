"""Exact geometry publishes persistent contacts directly; only births are staged."""

import ast
from pathlib import Path


def source_for(store, kind):
    b = store.batch
    w = b.worlds[0]
    root = Path(__file__).parent
    pair_tree = ast.parse((root / "tile_runtime.py").read_text())
    pair = next(
        x
        for x in pair_tree.body
        if isinstance(x, ast.FunctionDef) and x.name == "emit_pair"
    )
    extra = {
        "SlotKeys": ((b.size, 3, w.cap), "int32"),
        "SlotIds": ((b.size, 4, w.cap), "int32"),
        "SlotWeights": ((b.size, 4, w.cap), "float32"),
        "SlotData": ((b.size, 16, w.cap), "float32"),
        "SlotState": ((b.size, 4, w.cap), "float32"),
        "SlotSeen": ((b.size, w.cap), "int32"),
        "SlotControl": ((b.size, 4), "int32"),
        "SlotRows": ((b.size, w.cap), "int32"),
        "SlotBirths": ((b.size, w.cap), "int32"),
        "SlotTable": ((b.size, 1 << (2 * w.cap - 1).bit_length()), "int32"),
        "SlotMask": (((w.nc + 31) // 32, w.cap, b.size), "uint32"),
        "SlotDegrees": ((b.size, w.n + 1), "int32"),
    }
    names = list(extra)
    pair.args.args[-1:-1] = [
        ast.arg(arg=x) for x in ["world", "AI", "AF", "AS", "first"] + names
    ]
    row = next(
        x
        for x in ast.walk(pair)
        if isinstance(x, ast.If) and ast.unparse(x.test) == "contact < cap"
    )
    original = row.body
    size = 1 << (2 * w.cap - 1).bit_length()
    lookup = ast.parse(f"""location=T.alloc_var("int32",init=slot_hash(kind,left,right,{size}))
slot=T.alloc_var("int32",init=-1)
searching=T.alloc_var("int32",init=1)
attempts=T.alloc_var("int32",init=0)
while searching != 0 and attempts < {size}:
    found=SlotTable[world,location]
    if found >= cap:
        searching=0
    else:
        if SlotKeys[world,0,found]==kind and SlotKeys[world,1,found]==left and SlotKeys[world,2,found]==right:
            slot=found
            searching=0
    location=(location+1)&({size}-1)
    attempts+=1
SlotRows[world,contact]=slot
if slot>=0:
    SlotSeen[world,slot]=SlotControl[world,0]
    out_ids=T.alloc_local((4,),"int32")
    out_weights=T.alloc_local((4,),"float32")
    for h in T.unroll(4):
        out_ids[h]=ids[(h+1)%4 if kind==0 else h]
        out_weights[h]=weights[(h+1)%4 if kind==0 else h]
    publish_geometry(world,normal,out_ids,out_weights,Settings[0],slot,0,first,AI,AF,AS,SlotKeys,SlotIds,SlotWeights,SlotData,SlotState,SlotMask,SlotDegrees,{w.nc},{store.layout!r})
else:
    birth=T.atomic_add(SlotControl[world,2],1,return_prev=True)
    SlotBirths[world,birth]=contact
    T.atomic_or(SlotControl[world,3],1)
""").body
    lookup[-1].orelse += original
    row.body = lookup
    tree = ast.parse((root / "tile_compacted_geometry.py").read_text())
    factory = next(
        x
        for x in tree.body
        if isinstance(x, ast.FunctionDef) and x.name == "make_compacted_geometry"
    )
    factory.name = "factory"
    factory.args = ast.arguments(
        posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
    )
    const = dict(
        worlds=b.size,
        n=w.n,
        ni=w.ni,
        nf=w.nf,
        cap=w.cap,
        cache_cap=b.search_cache.capacity,
        kind=kind,
        tile=128,
    )
    factory.body[:0] = ast.parse("\n".join(f"{k}={v!r}" for k, v in const.items())).body
    main = next(x for x in factory.body if isinstance(x, ast.FunctionDef))
    for name, (shape, dtype) in extra.items():
        main.args.args.append(
            ast.arg(
                arg=name,
                annotation=ast.parse(
                    f'T.Tensor({shape!r},"{dtype}")', mode="eval"
                ).body,
            )
        )
    main.args.args.append(
        ast.arg(arg="first", annotation=ast.parse("T.int32", mode="eval").body)
    )
    launch = main.body[0]
    launch.body[:0] = (
        ast.parse(f"""AI=T.make_tensor(AllI.access_ptr("rw"),({b.size},{w.ni}),"int32")
AF=T.make_tensor(AllF.access_ptr("rw"),({b.size},{w.nf}),"float32")
AS=T.make_tensor(AllSettings.access_ptr("r"),({b.size},14),"float32")
""").body
    )
    calls = [
        x
        for x in ast.walk(main)
        if isinstance(x, ast.Call) and ast.unparse(x.func) == "emit_pair"
    ]
    assert len(calls) == 1
    calls[0].args += [
        ast.Name(id=x, ctx=ast.Load())
        for x in ["world", "AI", "AF", "AS", "first"] + names
    ]
    imports = """import tilelang.language.common as T
from vertex_lab.tile_backend import jit
from vertex_lab.tile_runtime import pair_geometry
from vertex_lab.fields import Field
from vertex_lab.tile_contact_slots import publish_geometry, slot_hash
"""
    return (
        imports
        + ast.unparse(ast.fix_missing_locations(pair))
        + "\n"
        + ast.unparse(ast.fix_missing_locations(factory))
        + "\n"
    )

