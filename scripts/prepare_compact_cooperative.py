"""Prepare independent components for the retained two-worker GPU check."""

import ctypes as C
import hashlib
import math
from pathlib import Path
import re

import numpy as np

from check_compact_cached import generated_kernel


def run(
    d,
    state,
    bindings,
    manifest,
    response,
    contact_jobs,
    root,
    *,
    coop_profile=None,
    coop_components=1,
    check_only=False,
    historical=None,
):
    names = ("uniform", "local-generic")
    for color in range(8):
        state["color"].value = color
        d.launch(response, state, (contact_jobs.shape[1] + 15) // 16, packs=1)
    d.call("cuStreamSynchronize", d.stream)
    scaled, values, sizes, resources = {}, {}, {}, {}
    allocations = {}
    for base in names:
        name = "scale-" + base
        info = manifest["kernels"][name]
        for line in (root / (name + ".sha256")).read_text().splitlines():
            digest, path = line.split()
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
        assert (
            hashlib.sha256((root / (name + ".py")).read_bytes()).hexdigest()
            == info["source_sha256"]
        )
        scaled[base], resources[base] = generated_kernel(d, str(root / name))
        assert resources[base]["local_bytes"] == 0
        found = re.search(
            r'"dyn_shared_memory_buf":\s*(\d+)', (root / (name + ".tir")).read_text()
        )
        sizes[base] = int(found[1]) if found else 0
        source = dict(state, **bindings[info["metadata"]["bindings"]])
        values[base] = {"color": C.c_int(0)}
        for buf, desc in info["component_buffers"].items():
            nbytes = math.prod(desc["shape"]) * np.dtype(desc["dtype"]).itemsize
            key = (source[buf].value, nbytes)
            if key not in allocations:
                pointer = C.c_uint64()
                d.call(
                    "cuMemAlloc_v2",
                    C.byref(pointer),
                    C.c_size_t(coop_components * nbytes),
                )
                for component in range(coop_components):
                    d.call(
                        "cuMemcpyDtoDAsync_v2",
                        C.c_uint64(pointer.value + component * nbytes),
                        source[buf],
                        C.c_size_t(nbytes),
                        d.stream,
                    )
                allocations[key] = pointer
            values[base]["Batch" + buf] = allocations[key]
    from probe_compact_cooperative import run as cooperative_run

    cooperative_run(
        d,
        values,
        scaled,
        resources,
        sizes,
        manifest,
        root,
        coop_profile,
        coop_components=coop_components,
        check_only=check_only,
        historical=historical,
    )
