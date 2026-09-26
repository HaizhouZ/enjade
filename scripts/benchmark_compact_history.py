"""Matched old contact-cache versus selected coop2; no new compilation/physics."""

import ctypes as C
import hashlib
import json
from pathlib import Path
import statistics
import numpy as np

from check_compact_cached import generated_kernel


def run(d, old, new, local_pass):
    kernel, resource = generated_kernel(d, "results/contact-cache-local")
    recorded = json.loads(Path("results/contact-cache-check.json").read_text())
    for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
        assert (
            hashlib.sha256(
                Path(f"results/contact-cache-local.{ext}").read_bytes()
            ).hexdigest()
            == recorded["resources"]["local"][key]
        )
    state = old["state"]
    fresh = {}
    for label, buffers in new.items():
        fresh[label] = dict(state)
        for key in (
            "AllI",
            "AllF",
            "AllQ",
            "AllLam",
            "AllKs",
            "ContactData",
            "ContactResponse",
        ):
            fresh[label][key] = buffers["Batch" + key]
        fresh[label]["color"] = C.c_int(0)

    def response(values, color):
        values["color"].value = color
        d.launch(old["response"], values, old["response_blocks"], packs=1)

    def old_pass(with_response=True):
        for color in range(8):
            state["color"].value = color
            if with_response:
                response(state, color)
            d.launch(kernel, state, old["blocks"], packs=1, smem=20480)

    calls = dict(
        old_contact_cache=old_pass,
        compact_direct=lambda: local_pass(
            "compact_direct", lambda color: response(fresh["compact_direct"], color)
        ),
        compact2=lambda: local_pass(
            "compact2", lambda color: response(fresh["compact2"], color)
        ),
    )
    calls.update(
        old_local_only=lambda: old_pass(False),
        direct_local_only=lambda: local_pass("compact_direct", None),
        coop2_local_only=lambda: local_pass("compact2", None),
        compact2_generic_first=lambda: local_pass(
            "compact2_generic_first", lambda color: response(fresh["compact2"], color)
        ),
    )
    repeats = 10 if old.get("profile") else 50
    graphs = {}
    for label, fn in calls.items():
        graph, exe = C.c_void_p(), C.c_void_p()
        d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
        for _ in range(repeats):
            fn()
        d.call("cuStreamEndCapture", d.stream, C.byref(graph))
        d.call("cuGraphInstantiateWithFlags", C.byref(exe), graph, C.c_uint64(0))
        graphs[label] = graph, exe
    order_check = {}
    if not old.get("profile"):
        # Replay the captured graphs from identical mutable input on the GPU.
        backups = {}
        for key, size in old["mutable_sizes"].items():
            ptr = C.c_uint64()
            d.call("cuMemAlloc_v2", C.byref(ptr), C.c_size_t(size))
            d.call(
                "cuMemcpyDtoDAsync_v2",
                ptr,
                new["compact2"][key],
                C.c_size_t(size),
                d.stream,
            )
            backups[key] = ptr
        outputs = {}
        for label in ("compact2", "compact2_generic_first"):
            for key, ptr in backups.items():
                d.call(
                    "cuMemcpyDtoDAsync_v2",
                    new["compact2"][key],
                    ptr,
                    C.c_size_t(old["mutable_sizes"][key]),
                    d.stream,
                )
            d.call("cuGraphLaunch", graphs[label][1], d.stream)
            d.call("cuStreamSynchronize", d.stream)
            outputs[label] = {}
            for key, size in old["mutable_sizes"].items():
                out = np.empty(size // 4, np.float32)
                d.call(
                    "cuMemcpyDtoH_v2",
                    C.c_void_p(out.ctypes.data),
                    new["compact2"][key],
                    C.c_size_t(size),
                )
                outputs[label][key] = out
        for key, ptr in backups.items():
            a, b = (
                outputs[label][key] for label in ("compact2", "compact2_generic_first")
            )
            assert np.isfinite(a).all() and np.isfinite(b).all(), key
            assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), key
            order_check[key] = dict(
                bitwise_equal=True, max_abs=float(np.max(np.abs(a - b))), values=a.size
            )
            d.call(
                "cuMemcpyDtoDAsync_v2",
                new["compact2"][key],
                ptr,
                C.c_size_t(old["mutable_sizes"][key]),
                d.stream,
            )
        d.call("cuStreamSynchronize", d.stream)
        for ptr in backups.values():
            d.call("cuMemFree_v2", ptr)
        print("BRANCH_ORDER_CHECK", order_check, flush=True)
    for _ in range(8):
        for _, exe in graphs.values():
            d.call("cuGraphLaunch", exe, d.stream)
    if old.get("profile"):
        d.call("cuStreamSynchronize", d.stream)
        d.call("cuProfilerStart")
        selected = (
            ("compact_direct", "direct_local_only", "compact2", "coop2_local_only")
            if old["profile"] == "scheduling"
            else (old["profile"],)
        )
        for label in selected:
            d.call("cuGraphLaunch", graphs[label][1], d.stream)
            d.call("cuStreamSynchronize", d.stream)
        d.call("cuProfilerStop")
        for graph, exe in graphs.values():
            d.call("cuGraphExecDestroy", exe)
            d.call("cuGraphDestroy", graph)
        return
    begin, end = C.c_void_p(), C.c_void_p()
    d.call("cuEventCreate", C.byref(begin), C.c_uint(0))
    d.call("cuEventCreate", C.byref(end), C.c_uint(0))
    nvml = C.CDLL("libnvidia-ml.so.1")
    assert nvml.nvmlInit_v2() == 0
    device = C.c_void_p()
    assert nvml.nvmlDeviceGetHandleByIndex_v2(C.c_uint(0), C.byref(device)) == 0
    samples, clocks = {k: [] for k in calls}, {k: [] for k in calls}
    for repeat in range(6):
        for label in list(calls)[:: (-1 if repeat % 2 else 1)]:
            d.call("cuEventRecord", begin, d.stream)
            d.call("cuGraphLaunch", graphs[label][1], d.stream)
            d.call("cuEventRecord", end, d.stream)
            d.call("cuEventSynchronize", end)
            elapsed, clock = C.c_float(), C.c_uint()
            d.call("cuEventElapsedTime", C.byref(elapsed), begin, end)
            assert nvml.nvmlDeviceGetClockInfo(device, C.c_uint(1), C.byref(clock)) == 0
            samples[label].append(elapsed.value * 1000 / 50)
            clocks[label].append(clock.value)
    result = dict(
        scope="8worlds x6603, original8colors, fixedQ; variants include response+local unless named *_local_only. Preparation/DAT/apply/dual/search/integration excluded everywhere. Compact variants use their authorized FP16 state/parameter encoding; old version preserves its prior encoding. Not dynamic equivalence or complete substep timing.",
        branch_order_same_state_50_sweeps=order_check,
        samples_us=samples,
        clocks_mhz=clocks,
        median_us={k: statistics.median(v) for k, v in samples.items()},
        historical_binary_resource=resource,
    )
    Path("results/compact-history-three-way.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print("HISTORICAL_PAIRED", json.dumps(result), flush=True)
    for graph, exe in graphs.values():
        d.call("cuGraphExecDestroy", exe)
        d.call("cuGraphDestroy", graph)
    d.call("cuEventDestroy", begin)
    d.call("cuEventDestroy", end)
    nvml.nvmlShutdown()
