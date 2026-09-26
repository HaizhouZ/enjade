"""Matched old contact-cache versus selected coop2; no new compilation/physics."""

import ctypes as C
import hashlib
import json
from pathlib import Path
import statistics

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
    fresh = dict(state)
    for key in (
        "AllI",
        "AllF",
        "AllQ",
        "AllLam",
        "AllKs",
        "ContactData",
        "ContactResponse",
    ):
        fresh[key] = new["Batch" + key]
    fresh["color"] = C.c_int(0)

    def response(values, color):
        values["color"].value = color
        d.launch(old["response"], values, old["response_blocks"], packs=1)

    def old_pass():
        for color in range(8):
            response(state, color)
            d.launch(kernel, state, old["blocks"], packs=1, smem=20480)

    calls = dict(
        old_contact_cache=old_pass,
        compact2=lambda: local_pass(lambda color: response(fresh, color)),
    )
    graphs = {}
    for label, fn in calls.items():
        graph, exe = C.c_void_p(), C.c_void_p()
        d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
        for _ in range(50):
            fn()
        d.call("cuStreamEndCapture", d.stream, C.byref(graph))
        d.call("cuGraphInstantiateWithFlags", C.byref(exe), graph, C.c_uint64(0))
        graphs[label] = graph, exe
    for _ in range(8):
        for _, exe in graphs.values():
            d.call("cuGraphLaunch", exe, d.stream)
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
        scope="8worlds x6603, original8colors, fixedQ; response+local, preparation/DAT/apply/dual/search/integration excluded in BOTH variants. Compact2 uses its authorized FP16 state/parameter encoding; old version preserves its prior encoding. Not dynamic equivalence or complete substep timing.",
        samples_us=samples,
        clocks_mhz=clocks,
        median_us={k: statistics.median(v) for k, v in samples.items()},
        historical_binary_resource=resource,
    )
    Path("results/compact-history-paired.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print("HISTORICAL_PAIRED", json.dumps(result), flush=True)
    for graph, exe in graphs.values():
        d.call("cuGraphExecDestroy", exe)
        d.call("cuGraphDestroy", graph)
    d.call("cuEventDestroy", begin)
    d.call("cuEventDestroy", end)
    nvml.nvmlShutdown()
