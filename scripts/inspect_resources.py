"""Compile exported sources and query actual register/local-memory residency."""

import argparse
import ctypes as C
import json
from pathlib import Path
import subprocess
import tilelang
import torch


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    tl = Path(tilelang.__file__).parent
    torch.empty(1, device="cuda")
    driver = C.CDLL("libcuda.so.1")

    def call(name, *values):
        code = getattr(driver, name)(*values)
        if code:
            raise RuntimeError(f"{name}: CUDA driver error {code}")

    call("cuInit", C.c_uint(0))
    device = torch.cuda.get_device_properties(0)
    rows = []
    for mode in args.modes:
        source = args.source / f"kernel-{mode}.cu"
        cubin = args.output / f"kernel-{mode}.cubin"
        command = [
            "nvcc",
            "-O3",
            "-std=c++20",
            "-arch=sm_89",
            "--fmad=true",
            "--ptxas-options=-v",
            "--cubin",
            f"-I{tl}/src",
            f"-I{tl}/3rdparty/cutlass/include",
            str(source),
            "-o",
            str(cubin),
        ]
        result = subprocess.run(command, text=True, capture_output=True)
        (args.output / f"kernel-{mode}.log").write_text(result.stdout + result.stderr)
        result.check_returncode()
        module = C.c_void_p()
        function = C.c_void_p()
        call("cuModuleLoad", C.byref(module), C.c_char_p(str(cubin.resolve()).encode()))
        call(
            "cuModuleGetFunction", C.byref(function), module, C.c_char_p(b"main_kernel")
        )
        row = {
            "mode": mode,
            "block_threads": args.threads,
            "grid_blocks": args.blocks,
            "dynamic_shared_bytes": args.dynamic_shared_bytes,
        }
        for name, index in [
            ("registers_per_thread", 4),
            ("local_bytes_per_thread", 3),
            ("static_shared_bytes", 1),
        ]:
            value = C.c_int()
            call("cuFuncGetAttribute", C.byref(value), C.c_int(index), function)
            row[name] = value.value
        value = C.c_int()
        call(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            C.byref(value),
            function,
            C.c_int(args.threads),
            C.c_size_t(args.dynamic_shared_bytes),
        )
        row["resident_blocks_per_SM"] = value.value
        row["cooperative_grid_capacity"] = value.value * device.multi_processor_count
        assert args.blocks <= row["cooperative_grid_capacity"]
        call("cuModuleUnload", module)
        rows.append(row)
    (args.output / "resources.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=256)
    p.add_argument("--modes", type=int, nargs="+", default=[0, 4])
    p.add_argument("--dynamic-shared-bytes", type=int, default=0)
    p.add_argument("--blocks", type=int, default=24)
    run(p.parse_args())
