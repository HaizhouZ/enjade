"""Offline native runtime build using TileLang's compiler utilities."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import tilelang
from tilelang.contrib import cc, nvcc
from tvm_ffi import libinfo


def write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("architecture")
    parser.add_argument("--toolkit", required=True)
    parser.add_argument("--include", action="append", default=[])
    args = parser.parse_args()

    includes = [
        libinfo.find_include_path(),
        str(Path(tilelang.__file__).parent / "3rdparty/tvm/include"),
        *args.include,
    ]
    libraries = nvcc.get_cuda_library_dirs(args.toolkit)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "runtime.so"
    temporary = target.with_suffix(".building.so")
    cc.create_shared(
        str(temporary),
        [str(Path(__file__).parents[1] / "common/runtime.cc")],
        options=[
            "-O2",
            "-std=c++17",
            *[f"-I{path}" for path in includes],
            libinfo.find_libtvm_ffi(),
            *[f"-L{path}" for path in libraries],
            "-l:libcudart_static.a",
            "-Wl,--exclude-libs,ALL",
            "-ldl",
            "-lpthread",
            "-lrt",
        ],
        cc=cc.get_cplus_compiler(),
    )
    os.replace(temporary, target)
    manifest = {
        "architecture": args.architecture,
        "kernels": {
            "runtime": {
                "file": target.name,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        },
    }
    write_manifest(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
