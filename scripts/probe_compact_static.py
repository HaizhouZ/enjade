"""Prepare compact storage for the retained two-worker local GPU check.

Called by probe_small_table after its original state preparation. No JIT during
device execution; all compiled source/binary hashes checked before launch.
"""

import ast
import ctypes as C
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from check_compact_cached import generated_kernel
from vertex_lab.contact_cache_plan import contact_color_jobs


def run(d, states, kernels, plan, reset, p, i, args):
    root = Path("results/compact-static")
    manifest = json.loads((root / "manifest.json").read_text())
    n, cap = len(p["reference"]), len(p["contact_ids"])
    active_inc = int(np.sum(p["contact_ids"] >= 0))
    candidate_names = ["uniform", "local-generic"]
    loaded, resources = {}, {}
    for name in ["tables", "prior", "mirror", *candidate_names]:
        for line in (root / (name + ".sha256")).read_text().splitlines():
            digest, path = line.split()
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Stale compiled artifact: {path}")
        source = root / (name + ".py")
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != manifest["kernels"][name]["source_sha256"]
        ):
            raise ValueError(f"Stale generated source: {name}")
        loaded[name], resources[name] = generated_kernel(d, str(root / name))
        if resources[name]["local_bytes"]:
            raise ValueError(f"Spill/local memory rejected: {name}: {resources[name]}")
    # Nonzero dynamic shared allocation comes from emitted source, not a guess.
    smem = {}
    for name in loaded:
        src = (root / (name + ".cu")).read_text()
        sizes = re.findall(r"(?:unsigned char|uchar|char)\s+buf_dyn_shmem\[\]", src)
        tir = (root / (name + ".tir")).read_text()
        # TVM carries the exact launch requirement in the function attribute.
        found = re.search(r'"dyn_shared_memory_buf":\s*(\d+)', tir)
        if sizes and not found:
            raise ValueError(f"Missing dynamic shared memory attribute: {name}")
        smem[name] = int(found[1]) if found else 0
    reps = dict(np.load(root / "representatives.npz"))
    source = (root / "tables.py").read_text()
    shapes = re.findall(r'(\w+): T.Tensor\((\([^\n]+?\)), "(\w+)"\)', source)
    contact_jobs = contact_color_jobs(p)
    prep, prep_res = generated_kernel(d, "results/contact-cache-prepare")
    response, resp_res = generated_kernel(d, "results/contact-cache-response")
    bindings = {}
    for name in candidate_names:
        path = manifest["kernels"][name]["metadata"]["bindings"]
        if path not in bindings:
            bindings[path] = {
                k: d.upload(v) for k, v in dict(np.load(root / path)).items()
            }
    for label, state in states.items():
        for name, shape, dtype in shapes:
            if name in state:
                continue
            shape = ast.literal_eval(shape)
            state[name] = d.upload(
                reps[name] if name in reps else np.zeros(shape, dtype)
            )
        state["ContactJobs"] = d.upload(contact_jobs)
        state["Ranges"] = state["TemplateRanges"]
        state["ContactBranches"] = d.upload(np.zeros((cap, 4, 8), np.int32))
        for name in ("tables", "prior", "mirror"):
            d.launch(
                loaded[name],
                state,
                manifest["kernels"][name]["grid"],
                smem=smem[name],
                packs=1,
            )
        d.launch(prep, state, (max(cap, n, active_inc) + 15) // 16, packs=1)
    encoding_error = np.zeros(1, np.int32)
    d.call("cuStreamSynchronize", d.stream)
    for label, state in states.items():
        d.call(
            "cuMemcpyDtoH_v2",
            C.c_void_p(encoding_error.ctypes.data),
            state["Error"],
            C.c_size_t(4),
        )
        if encoding_error[0]:
            raise ValueError(f"Nonfinite/overflow in FP16 encoding: {label}")
        reset(label)
        d.launch(
            loaded["mirror"], state, manifest["kernels"]["mirror"]["grid"], packs=1
        )
        d.launch(prep, state, (max(cap, n, active_inc) + 15) // 16, packs=1)
    from prepare_compact_cooperative import run as cooperative_run

    cooperative_run(
        d,
        states["table"],
        bindings,
        manifest,
        response,
        contact_jobs,
        root,
        coop_profile=args.coop_profile,
        coop_components=args.coop_components,
        check_only=args.coop_check_only,
        historical=(
            dict(
                state=states["table"],
                blocks=plan[0].shape[1],
                response=response,
                response_blocks=(contact_jobs.shape[1] + 15) // 16,
                profile=args.historical_profile,
                saturation=args.coop_saturation,
                double_vertices=args.double_vertices,
                saturation_profile=args.saturation_profile,
            )
            if args.coop_historical or args.coop_saturation
            else None
        ),
    )
