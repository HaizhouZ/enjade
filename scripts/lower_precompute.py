"""Source-only compiler entry for the authorized compact-input experiment."""

import argparse
import ctypes
import gc
import resource
import json
from pathlib import Path
import time
import numpy as np
import tilelang
import tvm
from vertex_lab.packing import pack
from vertex_lab.storage_plan import build_storage_plan
from vertex_lab.world_pack_plan import topology_plan
from vertex_lab.precompute_plan import precompute_plan
from vertex_lab.precompute_prepare import make_precompute_prepare, make_precompute_base
from vertex_lab.precompute_local import make_precompute_local
from vertex_lab.world_pack_storage import make_storage_compare

p = argparse.ArgumentParser()
p.add_argument(
    "kind", choices=["prepare", "base", "local", "compare", "factor", "audit"]
)
p.add_argument("--neighborhood", action="store_true")
a = p.parse_args()
q = dict(np.load("data/native-probes/probe_110/sweep.npz"))
if a.neighborhood:
    from vertex_lab.compact_plan import locality_order, permute_payload

    q, _ = permute_payload(q, locality_order(q, vertices=16))
i, f = pack(q)
spec, *_ = build_storage_plan([q], storage_pack=8)
plan = topology_plan(q, vertices=16, preserve_order=a.neighborhood)
if a.neighborhood:
    from vertex_lab.precompute_plan import neighborhood_plan

    pp, stats = neighborhood_plan(plan)
else:
    pp, stats = precompute_plan(plan)
n = len(q["reference"])
nc, blocks = plan[0].shape[:2]
layout = tuple(int(v) for v in i[:64])
started = time.perf_counter()
if a.kind == "prepare":
    factory = make_precompute_prepare
    fn = factory.get_tir(
        8, n, len(i), len(f), len(q["contact_ids"]), spec.constants(), layout, 8
    )
elif a.kind == "base":
    factory = make_precompute_base
    fn = factory.get_tir(
        8, n, nc, blocks, len(plan[2]), spec.nt, spec.ne, spec.nz, 16, 8
    )
elif a.kind == "local":
    factory = make_precompute_local
    fn = factory.get_tir(
        8,
        n,
        len(i),
        len(f),
        len(q["contact_ids"]),
        nc,
        blocks,
        len(plan[2]),
        layout,
        spec.constants(),
        False,
        8,
        16,
        128,
        8,
        len(pp[3]),
        128 if a.neighborhood else 64,
        len(pp[4]) if a.neighborhood else 0,
    )
elif a.kind == "audit":
    from vertex_lab.precompute_audit import make_precompute_audit

    factory = make_precompute_audit
    fn = factory.get_tir(n, len(i), len(f), len(q["contact_ids"]), layout)
else:
    factory = make_storage_compare
    fn = factory.get_tir(8, n * (3 if a.kind == "compare" else 1), 8, 8)
del q, i, f, plan, pp
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
print(
    "PRECOMPUTE_LOWER",
    a.kind,
    "rss_kib",
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    flush=True,
)
target = {"kind": "cuda", "arch": "sm_89"}
with (
    tvm.transform.PassContext(opt_level=3, config=factory.pass_configs),
    tvm.target.Target(target),
):
    artifact = tilelang.lower(
        fn, target=target, enable_host_codegen=False, enable_device_compile=False
    )
prefix = Path(
    "results/precompute-" + ("neighborhood-" if a.neighborhood else "") + a.kind
)
prefix.with_suffix(".cu").write_text(artifact.kernel_source)
prefix.with_suffix(".tir").write_text(artifact.device_mod.script())
prefix.with_suffix(".json").write_text(
    json.dumps(
        dict(seconds=time.perf_counter() - started, plan=stats, spec=spec.constants()),
        indent=2,
    )
    + "\n"
)
print("PRECOMPUTE_SOURCE_SAVED", prefix, flush=True)
