"""Device-source-only TileLang lowering; no simulation or host wrapper build."""

import ctypes
import gc
import json
from pathlib import Path
import time

import numpy as np
import tilelang
import tvm

from vertex_lab.compact_plan import locality_order, permute_payload, compact_plan
from vertex_lab.packing import pack
from vertex_lab.world_pack_compact import make_compact_local

p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
t = time.perf_counter()
order = locality_order(p)
p, inverse = permute_payload(p, order)
plan, stats = compact_plan(p)
i, f = pack(p)
print("COMPACT_FRONTEND", stats, flush=True)
fn = make_compact_local.get_tir(
    256,
    len(p["reference"]),
    len(i),
    len(f),
    len(p["contact_ids"]),
    *plan[0].shape[:2],
    len(plan[2]),
    tuple(int(v) for v in i[:64]),
    len(plan[4]),
)
del p, plan, i, f
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
print("COMPACT_LOWER", flush=True)
target = {"kind": "cuda", "arch": "sm_89"}
with (
    tvm.transform.PassContext(opt_level=3, config=make_compact_local.pass_configs),
    tvm.target.Target(target),
):
    artifact = tilelang.lower(
        fn, target=target, enable_host_codegen=False, enable_device_compile=False
    )
Path("results/world-pack-compact.cu").write_text(artifact.kernel_source)
Path("results/world-pack-compact-lower.json").write_text(
    json.dumps(
        {
            "worlds": 256,
            "seconds": time.perf_counter() - t,
            "plan": stats,
            "scope": "generated device source only; no GPU numerical validation",
        },
        indent=2,
    )
    + "\n"
)
print("COMPACT_SOURCE_SAVED", flush=True)
