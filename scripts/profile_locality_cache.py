"""One same-binary/color0 cache sample after an identical eight-color warmup."""

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np

from check_compact_cached import upload
from profile_world_pack_cached import Driver, LOCAL, PREPARE, CACHE
from vertex_lab.compact_plan import locality_order, permute_payload
from vertex_lab.world_pack_plan import topology_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("previous", "locality"))
    args = parser.parse_args()
    source = (CACHE / LOCAL / "device_kernel.cu").read_text()
    assert not re.search(r"\b31454\b", source)
    p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    if args.variant == "locality":
        p, _ = permute_payload(p, locality_order(p))
    plan = topology_plan(p, preserve_order=args.variant == "locality")
    assert plan[0].shape == (8, 219, 4)
    d = Driver()
    try:
        d.call("cuStreamCreate", C.byref(d.stream), C.c_uint(1))
        kernel, prepare = d.kernel(LOCAL), d.kernel(PREPARE)
        values = upload(d, p, plan, ("Jobs", "Ranges", "Entries", "Neighbors"))
        if os.environ.get("VERTEX_GPU_GUARD"):
            print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
        d.launch(prepare, values, 4528)
        for color in range(8):
            values["color"].value = color
            d.launch(kernel, values, 219, 9216)
        d.call("cuCtxSynchronize")
        values["color"].value = 0
        d.call("cuProfilerStart")
        d.launch(kernel, values, 219, 9216)
        d.call("cuCtxSynchronize")
        d.call("cuProfilerStop")
        if os.environ.get("VERTEX_GPU_GUARD"):
            print("VERTEX_GPU_EXECUTION_END", flush=True)
        metadata = dict(
            variant=args.variant,
            worlds=256,
            color=0,
            warmup_colors=list(range(8)),
            gpu_tensor_bytes=d.bytes,
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            padded_entries=int(plan[2].size),
            descriptor_bytes=sum(a.nbytes for a in plan),
            scope="fixed-Q replicated native110; no DAT/apply/search/integration",
        )
        Path(f"results/world-pack-cache-{args.variant}-input.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
    finally:
        d.call("cuCtxDestroy_v2", d.context)


if __name__ == "__main__":
    main()
