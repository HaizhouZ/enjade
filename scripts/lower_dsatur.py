"""Source-only lowering for factored small tables with FP16 geometry."""

import argparse
import ctypes
import gc
import json
from pathlib import Path
import numpy as np
import tilelang
import tvm
from vertex_lab.storage_plan import build_storage_plan, MATERIALS
from vertex_lab.world_pack_plan import topology_plan
from vertex_lab.small_table_plan import small_table_plan
from vertex_lab.small_table_prepare import make_small_table_prepare
from vertex_lab.world_pack_small_table import make_small_table_local
from vertex_lab.contact_cache import make_contact_cache, make_contact_cache_verify
from vertex_lab.contact_cache_plan import contact_color_jobs
from vertex_lab.dsatur_plan import recolor_fixture
from vertex_lab.coloring_metrics import make_coloring_metrics

parser = argparse.ArgumentParser()
parser.add_argument(
    "stage",
    choices=(
        "local",
        "prepare",
        "round",
        "cache-local",
        "cache-prepare",
        "cache-response",
        "cache-verify",
        "metrics",
    ),
)
parser.add_argument("--variant", choices=("raw", "balanced", "original"), required=True)
args = parser.parse_args()
original = dict(np.load("data/native-probes/probe_110/sweep.npz"))
p, i, f = recolor_fixture(original, args.variant)
worlds = []
for w in range(8):
    q = dict(p)
    for name, _ in MATERIALS:
        q[name] = p[name].copy()
        q[name][:, :3] *= np.float32(1 + w / 1024)
    worlds.append(q)
spec, _, _, _ = build_storage_plan(worlds, storage_pack=8)
plan = topology_plan(p, vertices=16)
arrays, metadata = small_table_plan(worlds, plan, spec)
if args.stage == "metrics":
    factory = make_coloring_metrics
    fn = factory.get_tir(
        len(p["reference"]),
        len(i),
        len(f),
        len(p["contact_ids"]),
        spec.nz,
        tuple(map(int, i[:64])),
    )
elif args.stage == "cache-verify":
    factory = make_contact_cache_verify
    fn = factory.get_tir(
        8,
        len(p["reference"]),
        len(i),
        len(f),
        len(p["contact_ids"]),
        tuple(map(int, i[:64])),
        8,
    )
elif args.stage in ("cache-prepare", "cache-response"):
    factory = make_contact_cache
    fn = factory.get_tir(
        8,
        len(p["reference"]),
        len(i),
        len(f),
        len(p["contact_ids"]),
        int(np.sum(p["contact_ids"] >= 0)),
        plan[0].shape[0],
        contact_color_jobs(p).shape[1],
        tuple(map(int, i[:64])),
        args.stage.split("-")[1],
        8,
    )
elif args.stage not in ("local", "cache-local"):
    factory = make_small_table_prepare
    fn = factory.get_tir(
        8,
        len(arrays["GeometryReps"]),
        len(arrays["MaterialReps"]),
        spec.constants(),
        args.stage,
        8,
    )
else:
    factory = make_small_table_local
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
        len(arrays["GeometryReps"]),
        len(arrays["TemplateWindows"]),
        len(arrays["GeometryRows"]),
        64,
        len(arrays["MaterialReps"]),
        len(arrays["MaterialRows"]),
        args.stage == "cache-local",
        int(np.sum(p["contact_ids"] >= 0)),
    )
del p, q, worlds, arrays, plan, i, f, original
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
print("SMALL_TABLE_LOWER", args.stage, flush=True)
target = {"kind": "cuda", "arch": "sm_89"}
with (
    tvm.transform.PassContext(opt_level=3, config=factory.pass_configs),
    tvm.target.Target(target),
):
    artifact = tilelang.lower(
        fn, target=target, enable_host_codegen=False, enable_device_compile=False
    )
prefix = Path(f"results/dsatur-{args.variant}-{args.stage}")
prefix.with_suffix(".cu").write_text(artifact.kernel_source)
prefix.with_suffix(".tir").write_text(artifact.device_mod.script())
prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
print("SMALL_TABLE_SOURCE_SAVED", args.stage, flush=True)
