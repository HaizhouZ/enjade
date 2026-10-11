"""Build the recovered kernels offline; no scene dimensions enter compilation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="sm_89")
    parser.add_argument("--with-reference", action="store_true")
    args = parser.parse_args()
    import tilelang

    root = Path(__file__).resolve().parent
    out = root / "artifacts"
    out.mkdir(exist_ok=True)
    compiler = os.environ.get("NVCC") or shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("Set NVCC to the offline CUDA compiler.")
    include = Path(tilelang.__file__).parent
    command = [
        compiler,
        "-O3",
        "-std=c++17",
        f"-arch={args.arch}",
        "-shared",
        "-Xcompiler=-fPIC",
        "-Xptxas=-v",
        f"-I{root}",
        f"-I{include}/src",
        f"-I{include}/3rdparty/cutlass/include",
    ]
    sources = [
        ("burst", root / "bsr/burst.cu", ["-DTHREAD_COUNT=288", "-maxrregcount=72"]),
        ("assemble", root / "bsr/assemble.cu", []),
        ("indexed", root / "owner/indexed.cu", []),
    ]
    if args.with_reference:
        reference = root.parents[2] / "tests/performance/burst"
        sources += [
            (
                name,
                reference / "reference" / f"{name}.cu",
                ["-DTHREAD_COUNT=288", "-maxrregcount=64"]
                if name == "csr_burst"
                else [],
            )
            for name in ("reused_burst", "csr_burst", "publish", "direct")
        ]
        sources.append(("probe", reference / "probe.cu", []))
    manifest = {"architecture": args.arch, "kernels": {}}
    for name, source, flags in sources:
        target = out / f"{name}.so"
        with (out / f"{name}.log").open("w") as log:
            subprocess.run(
                command + flags + [str(source), "-o", str(target)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        manifest["kernels"][name] = {
            "file": target.name,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
        print("Built", name, flush=True)
    from vertex_lab.tile_backend import _compile_flags, _pass_configs
    from .body_transition import body_transition_program

    body = {}
    for mode in ("trial_step", "anchor_bind", "anchor_accept"):
        program = body_transition_program(mode, 128)
        kernel = tilelang.compile(
            program,
            target={"kind": "cuda", "arch": args.arch},
            execution_backend="tvm_ffi",
            compile_flags=_compile_flags,
            pass_configs=_pass_configs,
        )
        name = "body_fused_" + mode + ".so"
        kernel.export_library(str(out / name))
        body[mode] = {
            "file": name,
            "entry": "main",
            "input_sha256": hashlib.sha256(program.script().encode()).hexdigest(),
            "arguments": [x.name for x in program.params],
        }
    (out / "body-manifest.json").write_text(json.dumps(body, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
