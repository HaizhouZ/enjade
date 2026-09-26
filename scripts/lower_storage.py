"""Source-only lower one storage experiment kernel under the external guard."""

import argparse
import ctypes
import gc
import json
from pathlib import Path
import time
import numpy as np
import tilelang
import tvm
from vertex_lab.storage_plan import build_storage_plan
from vertex_lab.packing import pack
from vertex_lab.world_pack_plan import topology_plan
from vertex_lab.world_pack_storage import (
    make_storage_local,
    make_storage_encode,
    make_storage_compare,
)
from vertex_lab.world_pack import make_packed_stage

parser = argparse.ArgumentParser()
parser.add_argument(
    "kind",
    choices=[
        "local",
        "streamline",
        "direct",
        "directaddress",
        "directrecords",
        "directprefetch",
        "directw16",
        "directw8",
        "directt64",
        "directt256",
        "material",
        "rest",
        "prior",
        "compare",
        "factor",
        "dat",
        "apply",
        "prepare",
        "dual",
    ],
)
parser.add_argument("precision", choices=["fp32", "fp16"])
parser.add_argument("--storage-pack", type=int, choices=(8, 32), default=32)
parser.add_argument("--worlds", type=int, default=256)
parser.add_argument("--material-cache", action="store_true")
a = parser.parse_args()
if a.material_cache and (a.kind != "directw8" or a.storage_pack != 8):
    parser.error("Material cache diagnostic requires directw8 with storage-pack8")
if a.worlds <= 0:
    parser.error("--worlds must be positive")
if a.storage_pack != 32 and a.kind not in (
    "directw8", "material", "rest", "prior", "prepare", "dual",
    "dat", "apply", "compare", "factor",
):
    parser.error("Dense8world storage is not implemented for this experiment")
p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
i, f = pack(p)
spec, _, _, meta = build_storage_plan([p], storage_pack=a.storage_pack)
world_tile = 16 if a.kind == "directw16" else 8 if a.kind == "directw8" else 32
block_threads = 64 if a.kind == "directt64" else 256 if a.kind == "directt256" else 128
plan = topology_plan(p, vertices=block_threads // world_tile)
layout = tuple(int(v) for v in i[:64])
started = time.perf_counter()
if a.kind in ("local", "streamline") or a.kind.startswith("direct"):
    if a.kind == "directprefetch":
        from vertex_lab.world_pack_prefetch import make_prefetch_local

        factory = make_prefetch_local
    elif a.kind == "directrecords":
        from vertex_lab.world_pack_records import make_records_local

        factory = make_records_local
    elif a.kind == "directaddress":
        from vertex_lab.world_pack_address import make_address_local

        factory = make_address_local
    elif a.kind.startswith("direct"):
        from vertex_lab.world_pack_direct import make_direct_local

        factory = make_direct_local
    elif a.kind == "streamline":
        from vertex_lab.world_pack_streamline import make_streamline_local

        factory = make_streamline_local
    else:
        factory = make_storage_local
    fn = factory.get_tir(
        a.worlds,
        len(p["reference"]),
        len(i),
        len(f),
        len(p["contact_ids"]),
        *plan[0].shape[:2],
        len(plan[2]),
        layout,
        spec.constants(),
        a.precision == "fp16",
        *(
            (world_tile, block_threads // world_tile, block_threads)
            if a.kind.startswith("direct")
            else ()
        ),
        *((a.storage_pack,) if a.storage_pack != 32 else ()),
        *((True,) if a.material_cache else ()),
    )
elif a.kind == "material":
    from vertex_lab.material_prepare import make_material_prepare

    factory = make_material_prepare
    fn = factory.get_tir(a.worlds, spec.constants(), a.storage_pack)
elif a.kind in ("rest", "prior"):
    factory = make_storage_encode
    fn = factory.get_tir(
        a.worlds, len(f), layout, spec.constants(), a.precision == "fp16", a.kind,
        a.storage_pack,
    )
elif a.kind in ("compare", "factor"):
    factory = make_storage_compare
    fn = factory.get_tir(a.worlds, len(p["reference"]) * (3 if a.kind == "compare" else 1), a.storage_pack, 32)
else:
    factory = make_packed_stage
    fn = factory.get_tir(
        a.worlds,
        len(p["reference"]),
        len(i),
        len(f),
        len(p["contact_ids"]),
        len(p["dat_candidates"]),
        spec.nt,
        spec.ne,
        spec.nz,
        a.kind,
        a.storage_pack,
    )
del p, plan, i, f
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
print("STORAGE_LOWER", a.kind, a.precision, flush=True)
target = {"kind": "cuda", "arch": "sm_89"}
with (
    tvm.transform.PassContext(opt_level=3, config=factory.pass_configs),
    tvm.target.Target(target),
):
    artifact = tilelang.lower(
        fn, target=target, enable_host_codegen=False, enable_device_compile=False
    )
pack_label = f"pack{a.storage_pack}-" if a.storage_pack != 32 else ""
prefix = Path(f"results/storage-{pack_label}{a.kind}-{a.precision}")
if a.material_cache:
    prefix = Path("results/shared-material-direct8")
prefix.with_suffix(".cu").write_text(artifact.kernel_source)
prefix.with_suffix(".tir").write_text(artifact.device_mod.script())
prefix.with_suffix(".json").write_text(
    json.dumps(
        dict(
            seconds=time.perf_counter() - started,
            spec=spec.constants(),
            metadata=meta,
            world_tile=world_tile,
            vertices=block_threads // world_tile,
            block_threads=block_threads,
            worlds=a.worlds,
            storage_pack=a.storage_pack,
        ),
        indent=2,
    )
    + "\n"
)
print("STORAGE_SOURCE_SAVED", str(prefix), flush=True)
