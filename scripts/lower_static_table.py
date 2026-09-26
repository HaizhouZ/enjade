"""Source-only lowering for the exact joint static table experiment."""

import argparse
import ctypes
import gc
import json
from pathlib import Path
import numpy as np
import tilelang
import tvm
from vertex_lab.packing import pack
from vertex_lab.storage_plan import build_storage_plan, MATERIALS
from vertex_lab.world_pack_plan import topology_plan
from vertex_lab.static_table_plan import static_table_plan
from vertex_lab.static_table_prepare import make_static_table_prepare
from vertex_lab.world_pack_static_table import make_static_table_local

parser = argparse.ArgumentParser()
parser.add_argument("stage", choices=("local", "prepare"))
args = parser.parse_args()
p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
worlds = []
for w in range(8):
    q = dict(p)
    for name, _ in MATERIALS:
        q[name] = p[name].copy()
        q[name][:, :3] *= np.float32(1 + w / 1024)
    worlds.append(q)
i, f = pack(p)
spec, _, _, _ = build_storage_plan(worlds, storage_pack=8)
plan = topology_plan(p, vertices=16)
arrays, metadata = static_table_plan(worlds, plan)
if args.stage == "prepare":
    factory = make_static_table_prepare
    fn = factory.get_tir(8, len(arrays["Representatives"]), spec.constants(), 8)
else:
    factory = make_static_table_local
    fn = factory.get_tir(
        8,
        len(p["reference"]),
        len(i),
        len(f),
        len(p["contact_ids"]),
        *plan[0].shape[:2],
        len(plan[2]),
        tuple(map(int, i[:64])),
        spec.constants(),
        False,
        8,
        16,
        128,
        8,
        len(arrays["Representatives"]),
        len(arrays["TemplateWindows"]),
        len(arrays["TemplateRows"]),
        64,
    )
del p, q, worlds, arrays, plan, i, f
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
print("STATIC_TABLE_LOWER", args.stage, flush=True)
target = {"kind": "cuda", "arch": "sm_89"}
with (
    tvm.transform.PassContext(opt_level=3, config=factory.pass_configs),
    tvm.target.Target(target),
):
    artifact = tilelang.lower(
        fn, target=target, enable_host_codegen=False, enable_device_compile=False
    )
prefix = Path("results/static-table-" + args.stage)
prefix.with_suffix(".cu").write_text(artifact.kernel_source)
prefix.with_suffix(".tir").write_text(artifact.device_mod.script())
prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
print("STATIC_TABLE_SOURCE_SAVED", args.stage, flush=True)
