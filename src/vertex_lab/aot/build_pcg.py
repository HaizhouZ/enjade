"""Build the production BSR kernels offline; scene dimensions remain runtime inputs."""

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
    parser.add_argument("--only", nargs="+", help="Build only named existing artifacts")
    args = parser.parse_args()
    import tilelang

    root = Path(__file__).resolve().parents[1]
    out = root / "aot/pcg_artifacts"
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
        ("live_assemble", root / "assembly/bsr/assemble.cu", []),
        (
            "live_assemble_analytic",
            root / "assembly/bsr/assemble.cu",
            ["-DVERTEX_ANALYTIC_CONTACT=1"],
        ),
        (
            "pcg",
            root / "solver/pcg.cu",
            ["-DTHREAD_COUNT=288", "-maxrregcount=72"],
        ),
    ]
    manifest_path = out / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if args.only and manifest_path.exists()
        else {"architecture": args.arch, "kernels": {}}
    )
    manifest["kernels"] = {
        name: entry
        for name, entry in manifest["kernels"].items()
        if name in {s[0] for s in sources}
    }
    if args.only:
        sources = [entry for entry in sources if entry[0] in args.only]
        if set(args.only) - {entry[0] for entry in sources}:
            parser.error("Unknown artifact in --only")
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
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
