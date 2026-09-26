"""Low-host-memory 256-world diagnostic using existing TileLang cubins.

No numerical CUDA implementation or JIT: complete packs have identical strides
and body code. Only grid.y changes from 32 to 8. This is not a dynamic runtime.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from vertex_lab.world_pack_plan import topology_plan

CACHE = Path("/home/harper/.tilelang/cache/0.1.14/linux-x86_64/kernels")
LOCAL = "ef016efcb788a82ecf22f7dca144c060502534f16792cee5df151fb1e01eff7d"
PREPARE = "c36beeaad62230bca3863762ec2e69b169c29caef0e58b634b58acc3f213930b"


def cubin(path):
    data = path.read_bytes()
    pos = 0
    while True:
        pos = data.find(b"\x7fELF", pos)
        if pos < 0:
            raise ValueError("Missing CUDA ELF")
        if struct.unpack_from("<H", data, pos + 18)[0] == 190:
            break
        pos += 4
    ph, sh = struct.unpack_from("<QQ", data, pos + 32)
    ps, pn, ss, sn = struct.unpack_from("<HHHH", data, pos + 54)
    return data[pos : pos + max(ph + ps * pn, sh + ss * sn)]


class Driver:
    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        self.call("cuInit", C.c_uint(0))
        self.context = C.c_void_p()
        self.stream = C.c_void_p()
        self.call("cuCtxCreate_v2", C.byref(self.context), C.c_uint(0), C.c_int(0))
        self.bytes = 0

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError((name, code))

    def upload(self, value, packs=1):
        value = np.ascontiguousarray(value)
        ptr = C.c_uint64()
        self.call("cuMemAlloc_v2", C.byref(ptr), C.c_size_t(value.nbytes * packs))
        self.bytes += value.nbytes * packs
        for wp in range(packs):
            self.call(
                "cuMemcpyHtoD_v2",
                C.c_uint64(ptr.value + wp * value.nbytes),
                C.c_void_p(value.ctypes.data),
                C.c_size_t(value.nbytes),
            )
        return ptr

    def kernel(self, key):
        path = CACHE / key
        manifest = json.loads((path / "manifest.json").read_text())
        for name in ("device_kernel.cu", "executable.so"):
            expected = manifest["files"][name]["sha256"]
            assert hashlib.sha256((path / name).read_bytes()).hexdigest() == expected
        source = (path / "device_kernel.cu").read_text()
        assert "blockIdx.z" not in source
        # The saved specialization is a full32-world pack; no runtime world tail.
        comparisons = source.replace(">>", "").replace("<<", "")
        assert not re.search(r"blockIdx.y[^\n;]*[<>]=?", comparisons)
        signature = re.search(
            r'extern "C" __global__ void main_kernel\((.*?)\);', source
        )[1]
        names = [arg.strip().split()[-1] for arg in signature.split(",")]
        threads = int(re.search(r"__launch_bounds__\((\d+),", source)[1])
        module, function = C.c_void_p(), C.c_void_p()
        blob = C.create_string_buffer(cubin(path / "executable.so"))
        self.call("cuModuleLoadData", C.byref(module), C.cast(blob, C.c_void_p))
        self.call(
            "cuModuleGetFunction", C.byref(function), module, C.c_char_p(b"main_kernel")
        )
        registers = C.c_int()
        self.call("cuFuncGetAttribute", C.byref(registers), C.c_int(4), function)
        return function, names, threads, registers.value

    def launch(self, kernel, values, bx, smem=0, packs=8):
        function, names, threads, _ = kernel
        args = (C.c_void_p * len(names))(
            *[C.cast(C.pointer(values[n]), C.c_void_p) for n in names]
        )
        self.call(
            "cuLaunchKernel",
            function,
            C.c_uint(bx),
            C.c_uint(packs),
            C.c_uint(1),
            C.c_uint(threads),
            C.c_uint(1),
            C.c_uint(1),
            C.c_uint(smem),
            self.stream,
            args,
            C.c_void_p(),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--color", type=int, choices=range(8), default=0)
    parser.add_argument("--compare-order", action="store_true")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if args.profile and (args.compare_order or args.graph):
        parser.error("Counter sampling and scheduling comparison are separate")
    p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    i, f = pack(p)
    assert (len(i), len(f), len(p["reference"])) == (345181, 552586, 6603)
    plan = topology_plan(p)
    assert plan[0].shape == (8, 219, 4) and len(plan[2]) == 31454
    d = Driver()
    try:
        if args.graph:
            d.call("cuStreamCreate", C.byref(d.stream), C.c_uint(1))
        values = {}
        strides = {}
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
            # One pack's host staging allocation, reused for all eight packs.
            values[name] = d.upload(np.repeat(value.reshape(-1, 1), 32, axis=1), 8)
            strides[name] = value.size * 32 * value.dtype.itemsize
        values["Factors"] = values["AllFactors"]
        strides["Factors"] = strides["AllFactors"]
        for name, value in zip(("Jobs", "Ranges", "Entries", "Neighbors"), plan):
            values[name] = d.upload(value)
        values["color"] = C.c_int(args.color)
        local, prepare = d.kernel(LOCAL), d.kernel(PREPARE)
        if os.environ.get("VERTEX_GPU_GUARD"):
            print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
        d.launch(prepare, values, 4528)
        d.launch(local, values, 219, 9216)
        d.call("cuCtxSynchronize")
        samples = []
        comparison = []
        if args.profile:
            d.call("cuProfilerStart")
            d.launch(local, values, 219, 9216)
            d.call("cuCtxSynchronize")
            d.call("cuProfilerStop")
        else:
            start, end = C.c_void_p(), C.c_void_p()
            d.call("cuEventCreate", C.byref(start), C.c_uint(0))
            d.call("cuEventCreate", C.byref(end), C.c_uint(0))
            hashes = []
            schedules = (
                ("all_packs_per_color", "all_colors_per_pack")
                if args.compare_order
                else ("all_packs_per_color",)
            )
            for schedule in schedules:
                samples = []

                def issue():
                    if schedule == "all_packs_per_color":
                        for color in range(8):
                            values["color"].value = color
                            d.launch(local, values, 219, 9216)
                    else:
                        for wp in range(8):
                            subset = dict(values)
                            for name, stride in strides.items():
                                subset[name] = C.c_uint64(
                                    values[name].value + wp * stride
                                )
                            for color in range(8):
                                subset["color"].value = color
                                d.launch(local, subset, 219, 9216, packs=1)

                graph, executable = C.c_void_p(), C.c_void_p()
                if args.graph:
                    d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
                    issue()
                    d.call("cuStreamEndCapture", d.stream, C.byref(graph))
                    d.call(
                        "cuGraphInstantiateWithFlags",
                        C.byref(executable),
                        graph,
                        C.c_uint64(0),
                    )
                    d.call("cuGraphLaunch", executable, d.stream)
                    d.call("cuCtxSynchronize")
                d.call(
                    "cuMemsetD32_v2",
                    values["AllD"],
                    C.c_uint(0),
                    C.c_size_t(256 * 6603 * 3),
                )
                d.call("cuCtxSynchronize")
                for _ in range(5):
                    d.call("cuEventRecord", start, d.stream)
                    if args.graph:
                        d.call("cuGraphLaunch", executable, d.stream)
                    else:
                        issue()
                    d.call("cuEventRecord", end, d.stream)
                    d.call("cuEventSynchronize", end)
                    ms = C.c_float()
                    d.call("cuEventElapsedTime", C.byref(ms), start, end)
                    samples.append(ms.value)
                if args.graph:
                    d.call("cuGraphExecDestroy", executable)
                    d.call("cuGraphDestroy", graph)
                output = np.empty((256, 6603, 3), np.float32)
                d.call(
                    "cuMemcpyDtoH_v2",
                    C.c_void_p(output.ctypes.data),
                    values["AllD"],
                    C.c_size_t(output.nbytes),
                )
                hashes.append(hashlib.sha256(output.tobytes()).hexdigest())
                comparison.append(
                    dict(
                        schedule=schedule,
                        samples_ms=samples,
                        median_ms=statistics.median(samples),
                        d_sha256=hashes[-1],
                    )
                )
            assert len(set(hashes)) == 1, "Scheduling changed GPU output"
        if os.environ.get("VERTEX_GPU_GUARD"):
            print("VERTEX_GPU_EXECUTION_END", flush=True)
        result = dict(
            worlds=256,
            registers=local[3],
            gpu_tensor_bytes=d.bytes,
            source_sha256=json.loads((CACHE / LOCAL / "manifest.json").read_text())[
                "files"
            ]["device_kernel.cu"]["sha256"],
            local_eight_colors_ms=samples,
            median_ms=statistics.median(samples) if samples else None,
            scheduling_comparison=comparison,
            graph_replay=args.graph,
            scope="cached TileLang local, fixed Q; no DAT/apply/search/integration",
        )
        print(json.dumps(result), flush=True)
        if not args.profile:
            path = (
                "results/world-pack-order-256.json"
                if args.compare_order
                else "results/world-pack-cached-256.json"
            )
            if args.graph:
                path = path.replace(".json", "-graph.json")
            Path(path).write_text(json.dumps(result, indent=2) + "\n")
    finally:
        d.call("cuCtxDestroy_v2", d.context)


if __name__ == "__main__":
    main()
