"""Source-only lowering for factored small tables with FP16 geometry."""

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
from vertex_lab.small_table_plan import small_table_plan
from vertex_lab.small_table_prepare import make_small_table_prepare
from vertex_lab.index_pipeline import (
    make_index_pipeline_local as make_small_table_local,
)
from vertex_lab.contact_cache import make_contact_cache, make_contact_cache_verify
from vertex_lab.contact_cache_plan import contact_color_jobs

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
    ),
)
parser.add_argument("--serial", action="store_true")
parser.add_argument(
    "--extension",
    choices=("boundary", "contact", "full", "response", "payload", "payload-early"),
)
args = parser.parse_args()
assert args.stage == (
    "cache-response" if args.extension == "response" else "cache-local"
)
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
arrays, metadata = small_table_plan(worlds, plan, spec)
# Boundary carry relies on contiguous windows per block, including empty kinds.
ranges = arrays["TemplateRanges"]
assert np.array_equal(ranges[:, :, :-1, 1], ranges[:, :, 1:, 0])
if args.stage == "cache-verify":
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
    if args.extension == "response":
        from vertex_lab.contact_response_pipeline import make_contact_response_pipeline

        factory = make_contact_response_pipeline
    else:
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
    if args.extension in ("payload", "payload-early"):
        from vertex_lab.payload_pipeline import make_private_payload_local

        factory = make_private_payload_local
    extra = (
        (args.extension == "payload",)
        if args.extension in ("payload", "payload-early")
        else ()
    )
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
        not args.serial,
        args.extension in ("boundary", "full"),
        args.extension in ("contact", "full"),
        *extra,
    )
del p, q, worlds, arrays, plan, i, f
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
prefix = Path(
    "results/index-pipeline-"
    + (args.extension or ("serial" if args.serial else "lookahead"))
)
prefix.with_suffix(".cu").write_text(artifact.kernel_source)
prefix.with_suffix(".tir").write_text(artifact.device_mod.script())
prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
print("SMALL_TABLE_SOURCE_SAVED", args.stage, flush=True)
