"""One GPU-only fixed-local comparison and paired timing; no JIT or profiler.

Loads TileLang-generated cubins through the existing low-memory diagnostic
adapter. This is not a hand-written CUDA solver or a dynamic runtime.
"""

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time
import numpy as np

from profile_world_pack_cached import Driver, LOCAL, PREPARE, CACHE
from vertex_lab.compact_plan import (
    locality_order,
    permute_payload,
    compact_plan,
    implementation_hash,
)
from vertex_lab.world_pack_plan import topology_plan
from vertex_lab.packing import pack


def generated_kernel(d, prefix):
    source = Path(prefix + ".cu").read_text()
    binary = Path(prefix + ".cubin").read_bytes()
    names = [
        v.strip().split()[-1]
        for v in re.search(r'extern "C" __global__ void main_kernel\((.*?)\);', source)[
            1
        ].split(",")
    ]
    threads = int(re.search(r"__launch_bounds__\((\d+),", source)[1])
    module, function = C.c_void_p(), C.c_void_p()
    blob = C.create_string_buffer(binary)
    d.call("cuModuleLoadData", C.byref(module), C.cast(blob, C.c_void_p))
    d.call("cuModuleGetFunction", C.byref(function), module, C.c_char_p(b"main_kernel"))
    resource = {}
    for key, attribute in (
        ("registers", 4),
        ("local_bytes", 3),
        ("static_shared_bytes", 1),
    ):
        value = C.c_int()
        d.call("cuFuncGetAttribute", C.byref(value), C.c_int(attribute), function)
        resource[key] = value.value
    resource.update(
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        cubin_sha256=hashlib.sha256(binary).hexdigest(),
        threads=threads,
    )
    return (function, names, threads, resource["registers"]), resource


def upload(d, p, plan, names):
    i, f = pack(p)
    assert (len(i), len(f), len(p["reference"])) == (345181, 552586, 6603)
    values = {}
    for name, value in zip(
        ("AllI", "AllF", "AllQ", "AllD", "AllFactors", "AllLam", "AllKs"),
        (
            i,
            f,
            p["reference"],
            np.zeros_like(p["reference"]),
            np.ones(6603, np.float32),
            p["contact_lam"],
            p["contact_params"][:, 0],
        ),
    ):
        values[name] = d.upload(np.repeat(value.reshape(-1, 1), 32, axis=1), 8)
    values["Factors"] = values["AllFactors"]
    for name, value in zip(names, plan):
        values[name] = d.upload(value)
    values["color"] = C.c_int(0)
    return values


def main(*, layout_only=False):
    p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    started = time.perf_counter()
    order = locality_order(p)
    q, inverse = permute_payload(p, order)
    if layout_only:
        plan = topology_plan(q, preserve_order=True)
        stats = dict(
            descriptor_bytes=sum(v.nbytes for v in plan),
            padded_entries=int(plan[2].size),
            construction_seconds=time.perf_counter() - started,
        )
        # Entries/Neighbors have a variable leading row count but constant inner
        # strides. The reused binary must not specialize bounds to old row count.
        old_source = (CACHE / LOCAL / "device_kernel.cu").read_text()
        assert not re.search(r"\b31454\b", old_source), (
            "Cached descriptor bound is specialized"
        )
        target_name, target_smem = "locality", 9216
    else:
        plan, stats = compact_plan(q)
        target_name, target_smem = "compact", 12288
    prefix = f"results/world-pack-{target_name}-local"
    d = Driver()
    try:
        d.call("cuStreamCreate", C.byref(d.stream), C.c_uint(1))
        original, prepare = d.kernel(LOCAL), d.kernel(PREPARE)
        if layout_only:
            compact = original
            value = C.c_int()
            d.call("cuFuncGetAttribute", C.byref(value), C.c_int(3), original[0])
            resource = dict(
                registers=original[3],
                local_bytes=value.value,
                threads=original[2],
                shared_bytes=9216,
                same_kernel_handle=True,
                source_sha256=hashlib.sha256(old_source.encode()).hexdigest(),
            )
        else:
            compact, resource = generated_kernel(d, "results/world-pack-compact")
        compare, _ = generated_kernel(d, "results/world-pack-compact-compare")
        assert resource["local_bytes"] == 0, resource
        assert "cp_async_wait<1>" in (
            old_source
            if layout_only
            else Path("results/world-pack-compact.cu").read_text()
        )
        old_plan = topology_plan(p)
        if layout_only:
            assert plan[0].shape == old_plan[0].shape == (8, 219, 4)
            stats["old_padded_entries"] = int(old_plan[2].size)
            stats["old_descriptor_bytes"] = sum(v.nbytes for v in old_plan)
        a = upload(d, p, old_plan, ("Jobs", "Ranges", "Entries", "Neighbors"))
        b = upload(
            d,
            q,
            plan,
            ("Jobs", "Ranges", "Entries", "Neighbors")
            if layout_only
            else ("Jobs", "Ranges", "Entries", "Slots", "Windows", "NeighborIds"),
        )
        error = d.upload(np.zeros(1, np.float32))
        comparison = {
            "A": a["AllD"],
            "B": b["AllD"],
            "Inverse": d.upload(inverse),
            "Error": error,
        }
        if os.environ.get("VERTEX_GPU_GUARD"):
            print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
        d.launch(prepare, a, 4528)
        d.launch(prepare, b, 4528)
        errors = []
        for color in range(8):
            a["color"].value = b["color"].value = color
            d.launch(original, a, 219, 9216)
            d.launch(compact, b, 219, target_smem)
            d.call("cuCtxSynchronize")
            d.call("cuMemsetD32Async", error, C.c_uint(0), C.c_size_t(1), d.stream)
            d.launch(compare, comparison, (6603 * 96 + 127) // 128)
            d.call("cuCtxSynchronize")
            host_error = np.empty(1, np.float32)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(host_error.ctypes.data),
                error,
                C.c_size_t(4),
            )
            errors.append(float(host_error[0]))
            print(f"color={color} GPU max proposal error={errors[-1]:.9g}m", flush=True)
            if not errors[-1] <= 1e-7:
                Path(prefix + "-failure.json").write_text(
                    json.dumps(
                        {
                            "errors_m": errors,
                            "resources": resource,
                            "implementation_sha256": implementation_hash(),
                            "timing_skipped": True,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                raise RuntimeError("GPU proposal comparison failed; no timing accepted")
        graphs = []
        for kernel, values, smem in ((original, a, 9216), (compact, b, target_smem)):
            graph, executable = C.c_void_p(), C.c_void_p()
            d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
            for color in range(8):
                values["color"].value = color
                d.launch(kernel, values, 219, smem)
            d.call("cuStreamEndCapture", d.stream, C.byref(graph))
            d.call(
                "cuGraphInstantiateWithFlags", C.byref(executable), graph, C.c_uint64(0)
            )
            d.call("cuGraphLaunch", executable, d.stream)
            graphs.append((graph, executable))
        d.call("cuCtxSynchronize")
        samples = [[], []]
        start, end = C.c_void_p(), C.c_void_p()
        d.call("cuEventCreate", C.byref(start), C.c_uint(0))
        d.call("cuEventCreate", C.byref(end), C.c_uint(0))
        for repeat in range(5):
            for index in (0, 1) if repeat % 2 == 0 else (1, 0):
                values = (a, b)[index]
                d.call(
                    "cuMemsetD32_v2",
                    values["AllD"],
                    C.c_uint(0),
                    C.c_size_t(256 * 6603 * 3),
                )
                d.call("cuCtxSynchronize")
                d.call("cuEventRecord", start, d.stream)
                d.call("cuGraphLaunch", graphs[index][1], d.stream)
                d.call("cuEventRecord", end, d.stream)
                d.call("cuEventSynchronize", end)
                elapsed = C.c_float()
                d.call("cuEventElapsedTime", C.byref(elapsed), start, end)
                samples[index].append(elapsed.value)
        if os.environ.get("VERTEX_GPU_GUARD"):
            print("VERTEX_GPU_EXECUTION_END", flush=True)
        result = dict(
            worlds=256,
            gpu_tensor_bytes=d.bytes,
            proposal_errors_m=errors,
            resources=resource,
            previous_registers=original[3],
            plan=stats,
            samples_ms={"previous": samples[0], target_name: samples[1]},
            median_ms={
                "previous": statistics.median(samples[0]),
                target_name: statistics.median(samples[1]),
            },
            implementation_sha256=implementation_hash(),
            scope="replicated native110, fixed incoming Q; eight locals only, no DAT/apply/search/integration; resource target still open",
        )
        Path(prefix + "-256.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        d.call("cuCtxDestroy_v2", d.context)


if __name__ == "__main__":
    main()
