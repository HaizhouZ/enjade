"""Explicit build for the isolated BSR experiment; no scene inputs or JIT at run."""

# ruff: noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path[:0] = ["src", "tests/performance"]
import tilelang
from vertex_lab.tile_backend import _compile_flags, _pass_configs
from vertex_lab.tile_compact_material import generic_local_program
from bsr_kernels import (
    element_program,
    merge_program,
    pack_program,
    apply_program,
    coupled_program,
    direct_program,
    cached_bending_program,
)

from assembly_kernels import material_state_program

from vertex_lab.tile_body_local import body_chunks_program, body_reduce_program

p = argparse.ArgumentParser(__doc__)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--base", type=Path, required=True)
p.add_argument("--only", nargs="*")
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
manifest_path = a.output / "manifest.json"
manifest = (
    json.loads(manifest_path.read_text())
    if manifest_path.exists()
    else dict(abi_version=2, architecture="sm_89", runtime_libraries=[], kernels={})
)
entries = [
    ("robot_chunks32", body_chunks_program, ("init", False, False)),
    ("robot_reduce", body_reduce_program, ("init", True)),
]
entries += [
    ("prepare_bending", element_program, (1, True)),
    ("cached_bending_0", cached_bending_program, (False,)),
    ("cached_bending_1", cached_bending_program, (True,)),
]
entries += [(f"state{k}", material_state_program, (k,)) for k in range(3)]
entries += [(f"element{k}", element_program, (k,)) for k in range(3)]
entries += [
    ("merge", merge_program, (False,)),
    ("merge_packed", merge_program, (True,)),
    ("pack", pack_program, ()),
]
entries += [
    (name, apply_program, args)
    for name, args in [
        ("apply", (False, False)),
        ("apply_scalar_packed", (True, False)),
        ("apply_vector_packed", (True, True)),
        ("apply_coeff_vector", (True, True, False)),
    ]
]
entries += [
    (f"coupled_{w}_{int(rf)}_{int(packed)}", coupled_program, (w, rf, packed))
    for w in (1, 8)
    for rf in (False, True)
    for packed in (False, True)
]
entries += [
    (f"direct_{k}_{int(packed)}", direct_program, (k, packed))
    for k in range(3)
    for packed in (False, True)
]
entries += [
    (f"prepared_direct_{k}_{int(packed)}", direct_program, (k, packed, True))
    for k in range(3)
    for packed in (False, True)
]
base = json.loads((a.base / "manifest.json").read_text())
for name, meta in base["kernels"].items():
    c = meta.get("choices", [])
    if (
        meta.get("operation") == "tile_compact_material.generic_local_program"
        and len(c) == 12
        and c[2] == "action"
        and c[6]
        and c[11] in (1, 8)
    ):
        entries.append(("tail_" + name, generic_local_program, tuple(c) + (True,)))
        if c[11] == 1 and c[7] == 8 and not c[10]:
            entries.append(
                (
                    "paired_" + name,
                    generic_local_program,
                    tuple(c) + (False, False, False, True),
                )
            )
for name, meta in base["kernels"].items():
    c = meta.get("choices", [])
    if (
        meta.get("operation") == "tile_compact_material.generic_local_program"
        and len(c) == 12
        and c[2] in ("init", "action")
        and c[11] in (1, 8)
        and c[9] != "contact"
    ):
        if (c[2] == "action" and not c[6]) or (
            c[2] == "init" and not c[3] and c[9] != "material"
        ):
            continue
        prepared = list(c)
        entries.append(
            ("prepared_" + name, generic_local_program, tuple(prepared) + (False, True))
        )
        if c[11] == 8 and c[2] == "action" and c[10]:
            entries.append(
                (
                    "prepared_prefetch_" + name,
                    generic_local_program,
                    tuple(prepared) + (False, True, True),
                )
            )
        if c[11] == 1 and c[1] & 2:
            entries.append(
                (
                    "prepared_bending_" + name,
                    generic_local_program,
                    tuple(prepared) + (False, 2),
                )
            )
        if c[11] == 1 and c[1] & 2 and c[2] == "action" and c[7] == 8 and not c[10]:
            entries.append(
                (
                    "prepared_bending_paired_" + name,
                    generic_local_program,
                    tuple(prepared) + (False, 2, False, True),
                )
            )
for name, factory, args in entries:
    if a.only and not any(
        name == pattern or (pattern.endswith("*") and name.startswith(pattern[:-1]))
        for pattern in a.only
    ):
        continue
    start = time.perf_counter()
    fun = factory(*args)
    digest = hashlib.sha256(
        (fun.script() + str(_compile_flags) + str(_pass_configs)).encode()
    ).hexdigest()
    old = manifest["kernels"].get(name, {})
    if old.get("input_sha256") == digest and (a.output / old["file"]).exists():
        print(name, "cached", flush=True)
        continue
    k = tilelang.compile(
        fun,
        target={"kind": "cuda", "arch": "sm_89"},
        execution_backend="tvm_ffi",
        compile_flags=_compile_flags,
        pass_configs=_pass_configs,
    )
    file = a.output / (name + "-" + digest[:12] + ".so")
    k.export_library(str(file))
    (a.output / (name + ".cu")).write_text(k.get_kernel_source())
    entry = dict(
        file=file.name,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        input_sha256=digest,
        arguments=[
            v.name.removesuffix("_handle") if v in fun.buffer_map else v.name
            for v in fun.params
        ],
        entry="main",
        compile_seconds=time.perf_counter() - start,
    )
    manifest["kernels"][name] = entry
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(name, entry["compile_seconds"], flush=True)
