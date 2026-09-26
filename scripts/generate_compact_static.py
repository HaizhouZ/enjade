"""Emit bounded static TileLang specializations and topology arrays, no GPU/JIT."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from vertex_lab.compact_static_plan import (
    build_compact_static_plan,
    merge_static_groups,
)
from vertex_lab.compact_static_codegen import local_source, stage_source
from vertex_lab.compact_uniform_codegen import uniform_source
from vertex_lab.packing import pack
from vertex_lab.storage_plan import MATERIALS


def main():
    p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    worlds = []
    for w in range(8):
        q = dict(p)
        for key, _ in MATERIALS:
            q[key] = p[key].copy()
            q[key][:, :3] *= np.float32(1 + w / 1024)
        worlds.append(q)
    plan = build_compact_static_plan(worlds)
    i, f = pack(p)
    layout = tuple(map(int, i[:64]))
    out = Path("results/compact-static")
    out.mkdir(exist_ok=True)
    kernels = {}

    def write(name, source, grid, metadata=None):
        ast.parse(source)
        path = out / (name + ".py")
        if not path.exists() or path.read_text() != source:
            temporary = path.with_suffix(".py.tmp")
            temporary.write_text(source)
            temporary.replace(path)
        kernels[name] = dict(
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            grid=grid,
            metadata=metadata,
        )

    nt, ne, nz = plan["spec"].nt, plan["spec"].ne, plan["spec"].nz
    ng = [len(x) for x in plan["greps"]]
    nm = [len(x) for x in plan["mreps"]]
    for stage in ("tables", "prior", "mirror", "apply"):
        work = (
            max(*ng, *nm)
            if stage == "tables"
            else max(nt, ne, nz)
            if stage == "prior"
            else len(p["reference"])
        )
        write(
            stage,
            stage_source(plan, len(i), len(f), len(p["contact_ids"]), layout, stage),
            (work + 15) // 16,
        )
    group = next(g for g in plan["groups"] if g.program is None)
    np.savez(out / "local-generic-bindings.npz", **group.arrays)
    write(
        "local-generic",
        local_source(plan, group, len(i), len(f), len(p["contact_ids"]), layout),
        group.blocks,
        dict(
            active_blocks=group.active_blocks,
            static=False,
            steps=group.counts[0],
            bindings="local-generic-bindings.npz",
        ),
    )
    merged = merge_static_groups(plan)
    np.savez(out / "uniform-bindings.npz", **merged.arrays)
    write(
        "uniform",
        uniform_source(plan, merged, len(i), len(f), len(p["contact_ids"]), layout),
        merged.blocks,
        dict(
            active_blocks=merged.active_blocks,
            static=True,
            steps=merged.counts[0],
            bindings="uniform-bindings.npz",
        ),
    )
    reps = {f"GRep{k}": x for k, x in enumerate(plan["greps"])}
    reps.update({f"MRep{k}": x for k, x in enumerate(plan["mreps"])})
    reps["BendGeoIds"] = plan["gi"][1].astype(plan["metadata"]["id_dtype"])
    np.savez(out / "representatives.npz", **reps)
    meta = plan["metadata"]
    meta.update(
        kernels=kernels,
        geometry_counts=ng,
        material_counts=nm,
        element_counts=[nt, ne, nz],
        scales=plan["spec"].scales,
        material_scales=plan["mat_scales"],
        encoding_origin=[0, 0, 0],
        encoding_scale=1,
        status="source generated; not compiled or GPU validated",
    )
    # Convert topology counters, not physics results.
    (out / "manifest.json.tmp").write_text(
        json.dumps(meta, indent=2, default=lambda x: int(x)) + "\n"
    )
    (out / "manifest.json.tmp").replace(out / "manifest.json")
    print(
        json.dumps(
            {k: v for k, v in meta.items() if k not in ("kernels", "storage")},
            default=lambda x: int(x),
        )
    )


if __name__ == "__main__":
    main()
