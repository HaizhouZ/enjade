"""GPU-only verification and timing of the retained two-worker local operator."""

import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import numpy as np
from check_compact_cached import generated_kernel


def run(
    d,
    values,
    scaled,
    resources,
    sizes,
    manifest,
    root,
    profile,
    *,
    coop_components=1,
    check_only=False,
    historical=None,
):
    names = ("uniform", "local-generic")
    variants = (128, 2)
    components = coop_components

    def splits(variant):
        return 1 if variant == 128 else 2

    kernels, args, shared, res = ({128: scaled}, {}, {128: sizes}, {128: resources})
    for threads in variants:
        args[threads], copies = ({}, {})
        if threads != 128:
            kernels[threads], shared[threads], res[threads] = ({}, {}, {})
        for base in names:
            if threads != 128:
                name = f"coop{threads}-{base}"
                for line in (root / f"{name}.sha256").read_text().splitlines():
                    digest, path = line.split()
                    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
                assert (
                    hashlib.sha256((root / f"{name}.py").read_bytes()).hexdigest()
                    == manifest["kernels"][name]["source_sha256"]
                )
                kernels[threads][base], res[threads][base] = generated_kernel(
                    d, str(root / name)
                )
                match = re.search(
                    '"dyn_shared_memory_buf":\\s*(\\d+)',
                    (root / f"{name}.tir").read_text(),
                )
                shared[threads][base] = int(match[1]) if match else 0
            args[threads][base] = dict(values[base], color=C.c_int(0))
            for buf in ("AllD", "ContactH", "ContactPrevious", "Factors"):
                key = "Batch" + buf
                src = values[base][key]
                desc = manifest["kernels"]["scale-" + base]["component_buffers"][buf]
                nbytes = (
                    components
                    * math.prod(desc["shape"])
                    * np.dtype(desc["dtype"]).itemsize
                )
                if src.value not in copies:
                    ptr = C.c_uint64()
                    d.call("cuMemAlloc_v2", C.byref(ptr), C.c_size_t(nbytes))
                    d.call(
                        "cuMemcpyDtoDAsync_v2", ptr, src, C.c_size_t(nbytes), d.stream
                    )
                    copies[src.value] = ptr
                args[threads][base][key] = copies[src.value]
            if threads != 128 and base == "uniform":
                args[threads][base]["AliasCounts"] = d.upload(
                    np.asarray(
                        manifest["kernels"][f"coop{threads}-uniform"]["alias_counts"],
                        np.int32,
                    )
                )
            resource = res[threads][base]
            assert resource["local_bytes"] == 0
            resident = C.c_int()
            d.call(
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                C.byref(resident),
                kernels[threads][base][0],
                C.c_int(kernels[threads][base][2]),
                C.c_size_t(shared[threads][base]),
            )
            resource.update(
                max_blocks_per_sm=resident.value,
                max_warps_per_sm=resident.value * kernels[threads][base][2] // 32,
                dynamic_shared_bytes=shared[threads][base],
            )
    fork = C.c_void_p()
    d.call("cuEventCreate", C.byref(fork), C.c_uint(2))
    branches = {}
    for base in names:
        stream, done = (C.c_void_p(), C.c_void_p())
        d.call("cuStreamCreate", C.byref(stream), C.c_uint(1))
        d.call("cuEventCreate", C.byref(done), C.c_uint(2))
        branches[base] = (stream, done)

    def local_pass(
        threads,
        before=None,
        reverse=False,
        active_components=None,
        kernel_override=None,
    ):
        main = d.stream
        for color in range(8):
            if before is not None:
                before(color)
            d.call("cuEventRecord", fork, main)
            for base in names[::-1] if reverse else names:
                stream, done = branches[base]
                d.call("cuStreamWaitEvent", stream, fork, C.c_uint(0))
                d.stream = stream
                try:
                    args[threads][base]["color"].value = color
                    d.launch(
                        (kernel_override or kernels[threads])[base],
                        args[threads][base],
                        manifest["kernels"][base]["metadata"]["active_blocks"][color]
                        * splits(threads),
                        smem=shared[threads][base],
                        packs=components
                        if active_components is None
                        else active_components,
                    )
                    d.call("cuEventRecord", done, stream)
                finally:
                    d.stream = main
            for _, done in branches.values():
                d.call("cuStreamWaitEvent", main, done, C.c_uint(0))

    for threads in kernels:
        local_pass(threads)
    compare, _ = generated_kernel(d, "results/precompute-compare")
    error = d.upload(np.zeros(5, np.float32))
    host = np.zeros(5, np.float32)
    comparisons = []
    for threads in variants[1:]:
        for component in range(components):
            d.call("cuMemsetD32Async", error, C.c_uint(0), C.c_size_t(5), d.stream)
            offset = component * 6603 * 3 * 8 * 4
            d.launch(
                compare,
                dict(
                    A=C.c_uint64(args[128]["uniform"]["BatchAllD"].value + offset),
                    B=C.c_uint64(args[threads]["uniform"]["BatchAllD"].value + offset),
                    Error=error,
                ),
                (6603 * 3 * 8 + 127) // 128,
                smem=128,
                packs=1,
            )
            d.call("cuStreamSynchronize", d.stream)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(host.ctypes.data),
                error,
                C.c_size_t(host.nbytes),
            )
            assert (
                np.isfinite(host).all()
                and (not host[3])
                and (not host[4])
                and (host[0] <= 1e-06)
            ), (
                threads,
                component,
                host,
            )
            comparisons.append(
                dict(
                    threads=128,
                    workers_per_vertex_world=2,
                    variant="coop2",
                    component=component,
                    values=host.tolist(),
                )
            )
    cache_check = {}
    for buf in ("ContactH", "ContactPrevious"):
        desc = manifest["kernels"]["scale-uniform"]["component_buffers"][buf]
        count = components * math.prod(desc["shape"])
        pair = {}
        for variant in variants:
            out = np.empty(count, np.float32)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(out.ctypes.data),
                args[variant]["uniform"]["Batch" + buf],
                C.c_size_t(out.nbytes),
            )
            pair[variant] = out
        for variant in variants[1:]:
            delta = float(np.max(np.abs(pair[128] - pair[variant])))
            peak = float(np.max(np.abs(pair[128])))
            assert np.isfinite(pair[variant]).all()
            assert (
                delta == 0
                if buf == "ContactPrevious"
                else delta <= 1e-05 * max(peak, 1e-08)
            )
            cache_check[f"coop{variant}-{buf}"] = dict(
                max_abs=delta, reference_peak=peak
            )
    (root / f"coop2-c{components}-contact-check.json").write_text(
        json.dumps(cache_check, indent=2) + "\n"
    )
    print("COOP_CONTACT_CHECK", cache_check, flush=True)
    if historical is not None and historical.get("saturation"):
        from benchmark_compact_saturation import run as saturation_run

        saturation_run(
            d,
            historical,
            args[2]["uniform"],
            local_pass,
            manifest,
            root,
            components,
            shared[2],
            res[2],
        )
        for stream, done in branches.values():
            d.call("cuEventDestroy", done)
            d.call("cuStreamDestroy_v2", stream)
        d.call("cuEventDestroy", fork)
        print("VERTEX_GPU_EXECUTION_END", flush=True)
        return
    if historical is not None:
        if components != 1 or profile or check_only:
            raise ValueError(
                "Historical comparison requires one component and normal timing"
            )
        from benchmark_compact_history import run as compare_history

        historical["mutable_sizes"] = {
            "Batch" + buf: math.prod(desc["shape"]) * np.dtype(desc["dtype"]).itemsize
            for buf in ("AllD", "ContactH", "ContactPrevious", "Factors")
            for desc in [manifest["kernels"]["scale-uniform"]["component_buffers"][buf]]
        }
        compare_history(
            d,
            historical,
            {"compact_direct": args[128]["uniform"], "compact2": args[2]["uniform"]},
            lambda label, fn: local_pass(
                128 if label == "compact_direct" else 2,
                fn,
                reverse=label == "compact2_generic_first",
            ),
        )
        for stream, done in branches.values():
            d.call("cuEventDestroy", done)
            d.call("cuStreamDestroy_v2", stream)
        d.call("cuEventDestroy", fork)
        print("VERTEX_GPU_EXECUTION_END", flush=True)
        return
    if check_only:
        report = dict(
            scope="GPU same-state local check; not full dynamics",
            components=components,
            comparisons=comparisons,
            contact_check=cache_check,
            resources=res,
        )
        (root / f"coop2-c{components}-verification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        for stream, done in branches.values():
            d.call("cuEventDestroy", done)
            d.call("cuStreamDestroy_v2", stream)
        d.call("cuEventDestroy", fork)
        print("COOP2_VERIFIED", json.dumps(report), flush=True)
        print("VERTEX_GPU_EXECUTION_END", flush=True)
        return
    repeats, graphs = (10 if profile else 50, {})
    for threads in kernels:
        graph, exe = (C.c_void_p(), C.c_void_p())
        d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
        for _ in range(repeats):
            local_pass(threads)
        d.call("cuStreamEndCapture", d.stream, C.byref(graph))
        d.call("cuGraphInstantiateWithFlags", C.byref(exe), graph, C.c_uint64(0))
        graphs[threads] = (graph, exe)
    for _ in range(30):
        for _, exe in graphs.values():
            d.call("cuGraphLaunch", exe, d.stream)
    d.call("cuStreamSynchronize", d.stream)
    if profile:
        d.call("cuProfilerStart")
        d.call("cuGraphLaunch", graphs[profile][1], d.stream)
        d.call("cuStreamSynchronize", d.stream)
        d.call("cuProfilerStop")
    else:
        nvml = C.CDLL("libnvidia-ml.so.1")
        assert nvml.nvmlInit_v2() == 0
        device = C.c_void_p()
        assert nvml.nvmlDeviceGetHandleByIndex_v2(C.c_uint(0), C.byref(device)) == 0
        begin, end = (C.c_void_p(), C.c_void_p())
        d.call("cuEventCreate", C.byref(begin), C.c_uint(0))
        d.call("cuEventCreate", C.byref(end), C.c_uint(0))
        timings, clocks = ({k: [] for k in kernels}, {k: [] for k in kernels})
        orders = ((128, 2), (2, 128)) * 3
        for order in orders:
            for threads in order:
                d.call("cuEventRecord", begin, d.stream)
                d.call("cuGraphLaunch", graphs[threads][1], d.stream)
                d.call("cuEventRecord", end, d.stream)
                d.call("cuEventSynchronize", end)
                elapsed = C.c_float()
                d.call("cuEventElapsedTime", C.byref(elapsed), begin, end)
                timings[threads].append(elapsed.value * 1000 / repeats)
                clock = C.c_uint()
                assert (
                    nvml.nvmlDeviceGetClockInfo(device, C.c_uint(1), C.byref(clock))
                    == 0
                )
                clocks[threads].append(clock.value)
        report = dict(
            scope=f"fixed-state local-only eight-color pass, 8 worlds x {6603 * components} vertices/world; excludes response/DAT/apply",
            vertices_per_world=6603 * components,
            worlds=8,
            components=components,
            launches_per_pass=16,
            timed_passes_per_sample=repeats,
            comparisons=comparisons,
            resources=res,
            rows=[],
            default_changed=False,
        )
        for threads, samples in timings.items():
            report["rows"].append(
                dict(
                    threads=threads,
                    vertices_per_block=16 // splits(threads),
                    workers_per_vertex_world=threads if threads != 128 else 1,
                    blocks_per_color=[
                        sum(
                            (
                                manifest["kernels"][base]["metadata"]["active_blocks"][
                                    c
                                ]
                                for base in names
                            )
                        )
                        * components
                        * splits(threads)
                        for c in range(8)
                    ],
                    samples_us=samples,
                    median_us=statistics.median(samples),
                    clocks_mhz=clocks[threads],
                )
            )
        report["contact_check"] = cache_check
        for row in report["rows"]:
            row["variant"] = (
                "direct" if row["threads"] == 128 else f"coop{row['threads']}"
            )
            row["threads"] = 128
        for row in report["comparisons"]:
            row["relative_linf"] = row["values"][0] / row["values"][2]
        (root / f"coop2-c{components}-check.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report, indent=2), flush=True)
        nvml.nvmlShutdown()
    for graph, exe in graphs.values():
        d.call("cuGraphExecDestroy", exe)
        d.call("cuGraphDestroy", graph)
    for stream, done in branches.values():
        d.call("cuEventDestroy", done)
        d.call("cuStreamDestroy_v2", stream)
    d.call("cuEventDestroy", fork)
    print("VERTEX_GPU_EXECUTION_END", flush=True)
