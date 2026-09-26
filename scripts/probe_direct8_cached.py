"""Exactly eight active worlds, saved TileLang direct-w8 binary, no JIT.

One32-world storage pack retains original field strides; measured grid.y=1
selects worlds0..7 only. GPU comparison precedes ordinary timing. NCU replay
uses the same hashes/input and profiles eight warm fixed-Q local colors.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import statistics

import numpy as np

from check_compact_cached import generated_kernel
from profile_world_pack_cached import Driver, PREPARE
from vertex_lab.direct_plan import direct_descriptors
from vertex_lab.fields import Field
from vertex_lab.packing import FLOAT, pack
from vertex_lab.storage_plan import build_storage_plan, MATERIALS
from vertex_lab.world_pack_plan import topology_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-graph", action="store_true")
    args = parser.parse_args()
    if args.profile_graph and not args.profile:
        parser.error("--profile-graph requires --profile")
    p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    i, f = pack(p)
    n = len(p["reference"])
    worlds = []
    for w in range(8):
        q = dict(p)
        for name, _ in MATERIALS:
            q[name] = p[name].copy()
            q[name][:, :3] *= np.float32(1 + w / 1024)
        worlds.append(q)
    spec, ids, table, metadata = build_storage_plan(worlds)
    expected = json.loads(Path("results/storage-local-fp32.json").read_text())["spec"]
    assert tuple(expected) == spec.constants()
    old = json.loads(Path("results/world-tiles-check-256.json").read_text())
    for label, prefix in (
        ("direct-w8-fp32", "results/storage-directw8-fp32"),
        ("direct-fp32", "results/storage-direct-fp32"),
    ):
        for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
            assert hashlib.sha256(Path(prefix + "." + ext).read_bytes()).hexdigest() == old["resources"][label][key]
    plan8, plan32 = topology_plan(p, vertices=16), topology_plan(p)
    desc8, desc32 = direct_descriptors(plan8, spec), direct_descriptors(plan32, spec)
    d = Driver()
    try:
        d.call("cuStreamCreate", C.byref(d.stream), C.c_uint(1))
        target, resource = generated_kernel(d, "results/storage-directw8-fp32")
        control, _ = generated_kernel(d, "results/storage-direct-fp32")
        prepare = d.kernel(PREPARE)
        rest, _ = generated_kernel(d, "results/storage-rest-fp32")
        prior, _ = generated_kernel(d, "results/storage-prior-fp32")
        material, _ = generated_kernel(d, "results/storage-material-fp32")
        compare, _ = generated_kernel(d, "results/storage-compare-fp32")
        resident = C.c_int()
        d.call("cuOccupancyMaxActiveBlocksPerMultiprocessor", C.byref(resident), target[0], C.c_int(target[2]), C.c_size_t(0))
        resource["resident_blocks_per_sm"] = resident.value
        assert resource["local_bytes"] == resource["static_shared_bytes"] == 0
        iv = np.repeat(i[:, None], 32, axis=1)
        iv[int(i[Field.particle_flags]):int(i[Field.particle_flags]) + n, 8:] = 0
        fv = np.repeat(f[:, None], 32, axis=1)
        for w in range(8):
            for name, _ in MATERIALS:
                values = worlds[w][name].ravel()
                start = int(i[FLOAT[name]])
                fv[start:start + len(values), w] = values
        state = dict(AllI=d.upload(iv), AllF=d.upload(fv))
        for name, value in (
            ("AllQ", np.repeat(p["reference"].reshape(-1, 1), 32, axis=1)),
            ("AllD", np.zeros((n * 3, 32), np.float32)),
            ("Factors", np.ones((n, 32), np.float32)),
            ("AllLam", np.repeat(p["contact_lam"].reshape(-1, 1), 32, axis=1)),
            ("AllKs", np.repeat(p["contact_params"][:, :1], 32, axis=1)),
            ("Geometry", np.zeros((spec.geometry, 32), np.float32)),
            ("Prior", np.zeros((spec.prior, 32), np.float32)),
            ("Valid", np.zeros((spec.ne, 32), np.uint8)),
            ("Volumes", np.zeros((spec.nz, 32), np.float32)),
            ("MaterialIds", ids), ("MaterialTable", table),
            ("PreparedMaterials", np.zeros((sum(spec.capacities), 32, 8), np.float32)),
            ("Jobs", plan8[0]), ("Ranges", plan8[1]), ("Descriptors", desc8),
        ):
            state[name] = d.upload(value)
        state["AllFactors"] = state["Factors"]
        state["color"] = C.c_int(0)
        ref = dict(state)
        ref.update(
            AllD=d.upload(np.zeros((n * 3, 32), np.float32)),
            Factors=d.upload(np.ones((n, 32), np.float32)),
            Jobs=d.upload(plan32[0]), Ranges=d.upload(plan32[1]),
            Descriptors=d.upload(desc32), color=C.c_int(0),
        )
        error = d.upload(np.zeros(5, np.float32))
        host_error = np.zeros(5, np.float32)
        del iv, fv, worlds

        def local(color, reference=False):
            values = ref if reference else state
            values["color"].value = color
            d.launch(control if reference else target, values, plan32[0].shape[1] if reference else plan8[0].shape[1], packs=1)

        def reset():
            for values in (state, ref):
                d.call("cuMemsetD32Async", values["AllD"], C.c_uint(0), C.c_size_t(n * 3 * 32), d.stream)

        print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
        d.launch(prepare, state, 4528, packs=1)
        d.launch(rest, state, (spec.geometry + 3) // 4, packs=1)
        d.launch(prior, state, (max(spec.prior, spec.ne, spec.nz) + 3) // 4, packs=1)
        d.launch(material, state, (sum(spec.capacities) + 3) // 4, packs=1)
        errors = []
        if not args.profile:
            reset()
            for color in range(8):
                local(color, reference=True)
                local(color)
                d.call("cuMemsetD32Async", error, C.c_uint(0), C.c_size_t(5), d.stream)
                d.launch(compare, dict(A=ref["AllD"], B=state["AllD"], Error=error), (n * 3 * 32 + 127) // 128, smem=128, packs=1)
                d.call("cuStreamSynchronize", d.stream)
                d.call("cuMemcpyDtoH_v2", C.c_void_p(host_error.ctypes.data), error, C.c_size_t(host_error.nbytes))
                assert np.isfinite(host_error).all() and host_error[0] == 0 and host_error[3] == 0 and host_error[4] == 0, (color, host_error)
                errors.append(dict(color=color, max_abs=float(host_error[0]), nonfinite=int(host_error[3]), zero_pattern_differences=int(host_error[4])))

        graph, executable = C.c_void_p(), C.c_void_p()
        d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
        for _ in range(50):
            for color in range(8):
                local(color)
        d.call("cuStreamEndCapture", d.stream, C.byref(graph))
        d.call("cuGraphInstantiateWithFlags", C.byref(executable), graph, C.c_uint64(0))
        reset()
        d.call("cuGraphLaunch", executable, d.stream)
        d.call("cuStreamSynchronize", d.stream)
        info = dict(
            active_worlds=8, allocated_world_slots=32,
            grid=[plan8[0].shape[1], 1], resource=resource,
            metadata=metadata, descriptor_bytes=desc8.nbytes,
            topology_bytes=desc8.nbytes + plan8[0].nbytes + plan8[1].nbytes,
            gpu_allocated_bytes=d.bytes, fixed_local_errors=errors,
            warmup="50 eight-color fixed-Q local traversals, no cache flush afterwards",
            scope="No DAT/apply/dual/search/integration in measured work; original32world storage strides, exactly8active independent worlds. GPU output comparison is outside timing; no CPU physics.",
        )
        input_path = "results/direct8-cache-graph-input.json" if args.profile_graph else "results/direct8-cache-input.json"
        info["profile_graph"] = args.profile_graph
        Path(input_path).write_text(json.dumps(info, indent=2) + "\n")
        if args.profile:
            # Rewarm after metadata IO; graph mode profiles uninterrupted device
            # work rather than separately instrumenting each short color node.
            if args.profile_graph:
                d.call("cuGraphLaunch", executable, d.stream)
                d.call("cuStreamSynchronize", d.stream)
            d.call("cuProfilerStart")
            if args.profile_graph:
                d.call("cuGraphLaunch", executable, d.stream)
            else:
                for color in range(8):
                    local(color)
            d.call("cuStreamSynchronize", d.stream)
            d.call("cuProfilerStop")
        else:
            begin, end = C.c_void_p(), C.c_void_p()
            d.call("cuEventCreate", C.byref(begin), C.c_uint(0))
            d.call("cuEventCreate", C.byref(end), C.c_uint(0))
            samples = []
            for _ in range(5):
                d.call("cuEventRecord", begin, d.stream)
                d.call("cuGraphLaunch", executable, d.stream)
                d.call("cuEventRecord", end, d.stream)
                d.call("cuEventSynchronize", end)
                ms = C.c_float()
                d.call("cuEventElapsedTime", C.byref(ms), begin, end)
                samples.append(ms.value)
            median = statistics.median(samples)
            info.update(samples_50_traversals_ms=samples, median_50_traversals_ms=median, median_one_local_sweep_ms=median / 50, aggregate_world_local_sweeps_s=8 * 50 * 1000 / median, local_only_world_substep_equivalent_s=8 * 1000 / median)
            Path("results/direct8-check.json").write_text(json.dumps(info, indent=2) + "\n")
            print("DIRECT8_RESULT", json.dumps(info), flush=True)
        print("VERTEX_GPU_EXECUTION_END", flush=True)
    finally:
        d.call("cuCtxDestroy_v2", d.context)


if __name__ == "__main__":
    if os.environ.get("VERTEX_GPU_GUARD") != "1":
        raise SystemExit("Run through guard_gpu_check.py")
    main()
