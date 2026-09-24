"""Query generated tile and baseline kernels; ordinary grids may use waves."""

import argparse
import ctypes as C
import json
from pathlib import Path
import subprocess

import tilelang
import torch


def run(a):
    summary = json.loads((a.folder / "summary.json").read_text())
    if a.resident:
        configs = {
            name.replace("/", "-"): (
                r["threads"],
                r["blocks"],
                r["dynamic_shared_bytes"],
            )
            for name, r in summary["kernels"].items()
        }
    else:
        configs = {
            name: (threads, (summary["color_capacity"] + vertices - 1) // vertices)
            for name, (vertices, adjacency, threads) in summary["configs"].items()
        }
        configs = {
            name: (threads, blocks, 0) for name, (threads, blocks) in configs.items()
        }
        configs.update({"baseline-0": (320, 24, 0), "baseline-4": (320, 24, 0)})
    tl = Path(tilelang.__file__).parent
    torch.empty(1, device="cuda")
    driver = C.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(f"{name}: {status}")

    call("cuInit", C.c_uint(0))
    rows = {}
    for name, (threads, blocks, shared) in configs.items():
        source = a.folder / f"{name}.cu"
        cubin = a.folder / f"{name}.cubin"
        cmd = [
            "nvcc",
            "-O3",
            "-std=c++20",
            "-arch=sm_89",
            "--fmad=true",
            "-lineinfo",
            "--ptxas-options=-v",
            "--cubin",
            f"-I{tl}/src",
            f"-I{tl}/3rdparty/cutlass/include",
            str(source),
            "-o",
            str(cubin),
        ]
        if a.resident:
            info = summary["kernels"].get(
                name, summary["kernels"].get(name.replace("-", "/"), {})
            )
            level = info.get("ptxas_register_usage_level")
            if level is not None:
                cmd.insert(1, f"--ptxas-options=--register-usage-level={level}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        (a.folder / f"{name}.ptxas.log").write_text(result.stdout + result.stderr)
        result.check_returncode()
        module = C.c_void_p()
        function = C.c_void_p()
        call("cuModuleLoad", C.byref(module), C.c_char_p(str(cubin.resolve()).encode()))
        call(
            "cuModuleGetFunction", C.byref(function), module, C.c_char_p(b"main_kernel")
        )
        row = dict(threads=threads, blocks=blocks, dynamic_shared_bytes=shared)
        if shared == 0:
            assert "extern __shared__" not in source.read_text()
        for label, index in [
            ("registers_per_thread", 4),
            ("local_bytes_per_thread", 3),
            ("static_shared_bytes", 1),
        ]:
            value = C.c_int()
            call("cuFuncGetAttribute", C.byref(value), C.c_int(index), function)
            row[label] = value.value
        value = C.c_int()
        call(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            C.byref(value),
            function,
            C.c_int(threads),
            C.c_size_t(shared),
        )
        row["resident_blocks_per_SM"] = value.value
        if a.resident:
            assert (
                blocks
                <= value.value
                * torch.cuda.get_device_properties(0).multi_processor_count
            )
        call("cuModuleUnload", module)
        rows[name] = row
    (a.folder / "resources.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--resident", action="store_true")
    run(p.parse_args())
