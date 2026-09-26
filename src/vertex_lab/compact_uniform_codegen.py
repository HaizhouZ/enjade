"""Block-uniform static plans with one shared material arithmetic body."""

from textwrap import indent

from .compact_static_codegen import (
    arguments,
    tensor,
    views,
    decode_record,
    material_call,
    finish_local,
    function_source,
)
from .fields import Field


def uniform_source(plan, group, ni, nf, cap, layout):
    m = plan["metadata"]
    n, worlds, vertices = m["n"], m["worlds"], m["vertices"]
    steps, _, geos, mats = group.counts
    args = arguments(plan, ni, nf, cap)
    args += [tensor(name, a.shape, str(a.dtype)) for name, a in group.arrays.items()]
    args.append("color: T.int32")
    prefix = f'''program = BlockProgram[color,bx]
schedule = T.alloc_shared(({steps},{group.arrays["Ops"].shape[2]}), "{m["id_dtype"]}")
T.copy(Ops[program,0:{steps},0:{group.arrays["Ops"].shape[2]}], schedule)
cg = T.alloc_shared(({geos},{worlds},8), "float16")
cgt = T.alloc_shared(({geos},{worlds}), "float16")
cm = T.alloc_shared(({mats},{worlds},4), "float16")
cmt = T.alloc_shared(({mats},{worlds},2), "float16")
qs = T.alloc_shared((8,{vertices},{worlds},4), "float16")
gs = T.alloc_shared(({group.arrays["GSlots"].shape[2]},{vertices}), "{m["id_dtype"]}")
ms = T.alloc_shared(({group.arrays["MSlots"].shape[2]},{vertices}), "{m["id_dtype"]}")
T.copy(GSlots[color,bx,0:{group.arrays["GSlots"].shape[2]},0:{vertices}],gs)
T.copy(MSlots[color,bx,0:{group.arrays["MSlots"].shape[2]},0:{vertices}],ms)
'''
    for table, count in (("g", geos), ("m", mats)):
        prefix += f"for slot,w in T.Parallel({count},{worlds}):\n"
        inner = f"kind = T.int32({'Geo' if table == 'g' else 'Mat'}Kinds[color,bx,slot])\nrow = T.int32({'Geo' if table == 'g' else 'Mat'}Binding[color,bx,slot])\n"
        for kind in range(3):
            code = ""
            if table == "g":
                width = (4, 2, 8)[kind]
                code += f"for j in T.vectorized({width}):\n    cg[slot,w,j] = Geo{kind}[row,w,j]\n"
                if kind != 1:
                    code += f"cgt[slot,w] = Geo{kind}Tail[row,w]\n"
            else:
                width = 2 if kind == 1 else 4
                code += f"for j in T.vectorized({width}):\n    cm[slot,w,j] = Mat{kind}[row,w,j]\n"
                if kind == 1:
                    code += (
                        'cmt[slot,w,0] = T.reinterpret(Mat1Tail[row,w,0], "float16")\n'
                    )
                else:
                    code += f"for j in T.vectorized(2):\n    cmt[slot,w,j] = Mat{kind}Tail[row,w,j]\n"
            inner += f"{'if' if kind == 0 else 'elif'} kind == {kind}:\n" + indent(
                code, "    "
            )
        prefix += indent(inner, "    ")
    lane = views(ni, nf, n, cap, worlds)
    lane += """ff = T.alloc_local((3,), "float32")
hh = T.alloc_local((3,3), "float32")
x = T.alloc_local((4,3), "float32")
corners = T.alloc_local((4,1), "int32")
numbers = T.alloc_local((21,1), "float32")
prior4 = T.alloc_local((4,), "float16")
prior2 = T.alloc_local((2,), "float16")
qtmp = T.alloc_local((4,), "float16")
for j in T.unroll(3):
    ff[j] = 0.0
    for k in T.unroll(3):
        hh[j,k] = 0.0
"""
    body = """kind = T.int32(schedule[step,0])
order = T.int32(schedule[step,1])
g = T.int32(gs[T.int32(schedule[step,2]),vv])
mat = T.int32(ms[T.int32(schedule[step,3]),vv])
e = T.int32(Elements[color,bx,step,vv])
"""
    body += """load_count = T.alloc_var("int32", init=T.int32(schedule[step,12]))
for load in T.serial(load_count):
    T.copy(Q16[T.int32(Aliases[color,bx,T.int32(schedule[step,13+2*load]),vv]),w,0:4], qtmp)
    for j in T.vectorized(4):
        qs[T.int32(schedule[step,14+2*load]),vv,w,j] = qtmp[j]
"""
    # Each vertex/world owns its slots; no cross-lane communication is needed.
    for corner in range(4):
        code = f"corners[{corner},0] = T.int32(Aliases[color,bx,T.int32(schedule[step,{4 + corner}]),vv])\n"
        code += f"for j in T.vectorized(4):\n    qtmp[j] = qs[T.int32(schedule[step,{8 + corner}]),vv,w,j]\nfor k in T.unroll(3):\n    x[{corner},k] = T.float32(qtmp[k])\n"
        body += ("if kind != 0:\n" + indent(code, "    ")) if corner == 3 else code
    for kind in range(3):
        code = decode_record(
            plan, kind, "g", "mat", layout, cached="uniform"
        ) + material_call(kind, "order", layout)
        body += f"{'if' if kind == 0 else 'elif'} kind == {kind}:\n" + indent(
            code, "    "
        )
    lane += "for step in T.serial(Steps[program]):\n" + indent(body, "    ")
    lane += finish_local(layout)
    body = f"with T.Kernel({group.blocks}, threads=128) as bx:\n" + indent(
        prefix, "    "
    )
    body += f"    for vv,w in T.Parallel({vertices},{worlds}):\n        vertex = Jobs[color,bx,vv]\n        if vertex >= 0:\n            if (AllI[{layout[Field.particle_flags]}+vertex,w]&1)!=0 and AllF[{layout[Field.particle_mass]}+vertex,w]!=0:\n"
    body += indent(lane, "                ")
    body += "            else:\n                for k in T.unroll(3):\n                    AllD[3*vertex+k,w] = 0.0\n"
    return function_source(args, body)
