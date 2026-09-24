"""Static CUDA compiler resources via driver attributes; no occupancy-counter claim."""

import ctypes
import hashlib
import json
from pathlib import Path
import re
import struct
import torch


def run():
    wanted = {}
    for name in ["original", "tile16", "contracted", "contiguous"]:
        p = Path(f"results/local-{name}-w8.cu")
        wanted[hashlib.sha256(p.read_bytes()).digest()] = (name, p.read_text())
    paths = {}
    root = Path.home() / ".tilelang/cache/0.1.14/linux-x86_64/kernels"
    for p in root.glob("*/device_kernel.cu"):
        key = hashlib.sha256(p.read_bytes()).digest()
        if key in wanted:
            paths[wanted[key][0]] = (p, wanted[key][1])
    assert len(paths) == len(wanted), (list(paths), len(wanted))
    torch.cuda.init()
    driver = ctypes.CDLL("libcuda.so.1")

    def call(name, *args):
        result = getattr(driver, name)(*args)
        if result:
            raise RuntimeError((name, result))

    call("cuInit", 0)
    context = ctypes.c_void_p()
    call("cuDevicePrimaryCtxRetain", ctypes.byref(context), 0)
    call("cuCtxSetCurrent", context)
    rows = []
    for name, (p, source) in paths.items():
        b = p.with_name("executable.so").read_bytes()
        pos = 0
        while True:
            pos = b.find(b"\x7fELF", pos)
            if pos < 0:
                raise ValueError("No embedded CUDA ELF")
            if struct.unpack_from("<H", b, pos + 18)[0] == 190:
                break
            pos += 4
        blob = ctypes.create_string_buffer(b[pos:])
        module = ctypes.c_void_p()
        function = ctypes.c_void_p()
        call(
            "cuModuleLoadData", ctypes.byref(module), ctypes.cast(blob, ctypes.c_void_p)
        )
        call(
            "cuModuleGetFunction",
            ctypes.byref(function),
            module,
            ctypes.c_char_p(b"main_kernel"),
        )
        attrs = {}
        for key, num in [
            ("max_threads_per_block", 0),
            ("shared_bytes", 1),
            ("local_bytes_per_thread", 3),
            ("registers_per_thread", 4),
        ]:
            value = ctypes.c_int()
            call("cuFuncGetAttribute", ctypes.byref(value), num, function)
            attrs[key] = value.value
        threads = int(re.search(r"__launch_bounds__\((\d+)", source).group(1))
        active = ctypes.c_int()
        call(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            ctypes.byref(active),
            function,
            threads,
            ctypes.c_size_t(0),
        )
        rows.append(
            dict(
                variant=name,
                compiler_threads_per_block=threads,
                max_resident_blocks_per_SM=active.value,
                **attrs,
                source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            )
        )
        call("cuModuleUnload", module)
    print(json.dumps(rows, indent=2))
    Path("results/engineering-resources.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
