"""Bounded GPU saturation/residency diagnosis; no production path changes."""

import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

from check_compact_cached import generated_kernel


def run(
    d, old, buffers, local_pass, manifest, root, components, shared, baseline_resource
):
    if components != 4:
        raise ValueError("Saturation diagnosis requires --coop-components 4")
    descs = manifest["kernels"]["scale-uniform"]["component_buffers"]
    strides = {
        key: math.prod(v["shape"]) * np.dtype(v["dtype"]).itemsize
        for key, v in descs.items()
    }
    candidate, resources = {}, {}
    for base in ("uniform", "local-generic"):
        prefix = root / ("resident6-" + base)
        for line in prefix.with_suffix(".sha256").read_text().splitlines():
            digest, path = line.split()
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
        assert prefix.with_suffix(".cu").read_text() == (
            root / ("coop2-" + base + ".cu")
        ).read_text().replace("__launch_bounds__(128, 1)", "__launch_bounds__(128, 6)")
        candidate[base], resources[base] = generated_kernel(d, str(prefix))
        resident = C.c_int()
        d.call(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            C.byref(resident),
            candidate[base][0],
            C.c_int(128),
            C.c_size_t(shared[base]),
        )
        resources[base].update(
            max_blocks_per_sm=resident.value,
            max_warps_per_sm=resident.value * 4,
            dynamic_shared_bytes=shared[base],
        )

    response_views = []
    for component in range(components):
        view = dict(old["state"], color=C.c_int(0))
        for key in (
            "AllI",
            "AllF",
            "AllQ",
            "AllLam",
            "AllKs",
            "ContactData",
            "ContactResponse",
        ):
            view[key] = C.c_uint64(
                buffers["Batch" + key].value + component * strides[key]
            )
        response_views.append(view)

    def response(groups, color):
        for view in response_views[:groups]:
            view["color"].value = color
            d.launch(old["response"], view, old["response_blocks"], packs=1)

    def sweep(groups, override):
        local_pass(
            2,
            lambda color: response(groups, color),
            reverse=True,
            active_components=groups,
            kernel_override=override,
        )

    # Same-state GPU comparison, using existing tolerances. Readback only compares
    # outputs; there is no CPU physics implementation.
    mutable = ("AllD", "ContactH", "ContactPrevious", "Factors")
    check_components = 2 if old.get("double_vertices") else 1
    backups = {}
    for key in mutable:
        ptr = C.c_uint64()
        d.call(
            "cuMemAlloc_v2", C.byref(ptr), C.c_size_t(strides[key] * check_components)
        )
        d.call(
            "cuMemcpyDtoDAsync_v2",
            ptr,
            buffers["Batch" + key],
            C.c_size_t(strides[key] * check_components),
            d.stream,
        )
        backups[key] = ptr

    def restore():
        for key, ptr in backups.items():
            d.call(
                "cuMemcpyDtoDAsync_v2",
                buffers["Batch" + key],
                ptr,
                C.c_size_t(strides[key] * check_components),
                d.stream,
            )

    outputs = {}
    for label, override in (("baseline", None), ("resident6", candidate)):
        restore()
        sweep(check_components, override)
        d.call("cuStreamSynchronize", d.stream)
        outputs[label] = {}
        for key in mutable:
            out = np.empty(strides[key] * check_components // 4, np.float32)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(out.ctypes.data),
                buffers["Batch" + key],
                C.c_size_t(out.nbytes),
            )
            outputs[label][key] = out
    checks = {}
    for key in mutable:
        a, b = outputs["baseline"][key], outputs["resident6"][key]
        assert np.isfinite(a).all() and np.isfinite(b).all(), key
        delta, peak = float(np.max(np.abs(a - b))), float(np.max(np.abs(a)))
        tolerance = (
            1e-6
            if key == "AllD"
            else (1e-5 * max(peak, 1e-8) if key == "ContactH" else 0)
        )
        assert delta <= tolerance, (key, delta, tolerance)
        checks[key] = dict(max_abs=delta, peak=peak, tolerance=tolerance)
    restore()
    d.call("cuStreamSynchronize", d.stream)
    for ptr in backups.values():
        d.call("cuMemFree_v2", ptr)
    print(
        "RESIDENCY_CHECK",
        json.dumps(dict(checks=checks, resources=resources)),
        flush=True,
    )

    variants = {
        "baseline1": (1, None),
        "baseline2": (2, None),
        "baseline4": (4, None),
        "resident1": (1, candidate),
    }
    if old.get("double_vertices"):
        variants = {
            "baseline1": (1, None),
            "baseline2": (2, None),
            "resident1": (1, candidate),
            "resident2": (2, candidate),
        }
    profile = old.get("saturation_profile")
    repeats = 10 if profile else 50
    graphs = {}
    for label, (groups, override) in variants.items():
        graph, exe = C.c_void_p(), C.c_void_p()
        d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
        for _ in range(repeats):
            sweep(groups, override)
        d.call("cuStreamEndCapture", d.stream, C.byref(graph))
        d.call("cuGraphInstantiateWithFlags", C.byref(exe), graph, C.c_uint64(0))
        graphs[label] = graph, exe
    for _ in range(8):
        for _, exe in graphs.values():
            d.call("cuGraphLaunch", exe, d.stream)
    d.call("cuStreamSynchronize", d.stream)
    if profile:
        d.call("cuProfilerStart")
        d.call("cuGraphLaunch", graphs[profile][1], d.stream)
        d.call("cuStreamSynchronize", d.stream)
        d.call("cuProfilerStop")
    else:
        start, end = C.c_void_p(), C.c_void_p()
        d.call("cuEventCreate", C.byref(start), C.c_uint(0))
        d.call("cuEventCreate", C.byref(end), C.c_uint(0))
        nvml = C.CDLL("libnvidia-ml.so.1")
        assert nvml.nvmlInit_v2() == 0
        device = C.c_void_p()
        assert nvml.nvmlDeviceGetHandleByIndex_v2(C.c_uint(0), C.byref(device)) == 0
        samples, clocks = {k: [] for k in variants}, {k: [] for k in variants}
        for repeat in range(6):
            for label in list(variants)[:: (-1 if repeat % 2 else 1)]:
                d.call("cuEventRecord", start, d.stream)
                d.call("cuGraphLaunch", graphs[label][1], d.stream)
                d.call("cuEventRecord", end, d.stream)
                d.call("cuEventSynchronize", end)
                elapsed, clock = C.c_float(), C.c_uint()
                d.call("cuEventElapsedTime", C.byref(elapsed), start, end)
                assert (
                    nvml.nvmlDeviceGetClockInfo(device, C.c_uint(1), C.byref(clock))
                    == 0
                )
                samples[label].append(elapsed.value * 1000 / repeats)
                clocks[label].append(clock.value)
        medians = {k: statistics.median(v) for k, v in samples.items()}
        scope = "fixed-state response+local, generic first; 1/2/4 independently allocated 8-world groups. Response launches scale per group; local grid.y scales with groups. No DAT/apply/dual/search/integration. resident1 keeps original 8 worlds and changes compiler residency hint only."
        if old.get("double_vertices"):
            scope = "8 worlds, 6603 versus 13206 vertices/world, using two disconnected copies per world to preserve eight colors and incidence-degree distribution. Independent state per component; no new cross-component contacts. Local grid.y grows; response runs once per component/color. Fixed-state response+local only; excludes DAT/apply/dual/search/integration. Same two workers and 128 threads/block."
        report = dict(
            scope=scope,
            worlds=8,
            vertices_per_world={k: 6603 * v[0] for k, v in variants.items()},
            checks=checks,
            baseline_resource=baseline_resource,
            resident_resource=resources,
            samples_us=samples,
            clocks_mhz=clocks,
            median_us=medians,
            vertex_updates_per_second={
                k: 6603 * 8 * variants[k][0] * 1e6 / v for k, v in medians.items()
            },
        )
        output = (
            "results/compact-double-vertices.json"
            if old.get("double_vertices")
            else "results/compact-saturation.json"
        )
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
        print("SATURATION_RESULT", json.dumps(report), flush=True)
        d.call("cuEventDestroy", start)
        d.call("cuEventDestroy", end)
        nvml.nvmlShutdown()
    for graph, exe in graphs.values():
        d.call("cuGraphExecDestroy", exe)
        d.call("cuGraphDestroy", graph)
