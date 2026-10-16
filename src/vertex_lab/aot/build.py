"""Offline TileLang compilation, driven by CMake and device-local declarations."""

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from vertex_lab.aot.dispatch import dispatch_key


def write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, path)


def dependency_stamp():
    import tilelang
    from tilelang.contrib.cc import get_cplus_compiler
    from tilelang.contrib.nvcc import get_nvcc_compiler

    digest = hashlib.sha256(sys.version.encode())
    digest.update(tilelang.__version__.encode())
    for compiler in (get_nvcc_compiler(), get_cplus_compiler()):
        digest.update(str(Path(compiler).resolve()).encode())
        digest.update(subprocess.check_output([compiler, "--version"]))
    roots = (Path(__file__).resolve().parents[1], Path(tilelang.__file__).parent)
    for root in roots:
        for path in sorted(
            p for p in root.rglob("*") if p.suffix in (".h", ".hpp", ".cuh")
        ):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def initialize_worker(cold):
    if cold:
        import tilelang

        tilelang.disable_cache()


def compile_entry(entry, output, architecture, old, reuse):
    import tilelang

    from vertex_lab.aot.backend import _compile_flags, _pass_configs

    started = time.perf_counter()
    function = entry.factory(*entry.choices)
    policies = dict(_pass_configs)
    flags = list(_compile_flags)
    if entry.policy in ("grouped_jit", "pcg"):
        policies["tl.disable_thread_storage_sync"] = True
    if entry.policy == "pcg":
        flags.append("--maxrregcount=72")
    metadata = dict(
        operation=entry.operation,
        choices=entry.choices,
        arguments=[
            p.name.removesuffix("_handle") if p in function.buffer_map else p.name
            for p in function.params
        ],
        entry=str(function.attrs.get("global_symbol", "main")),
    )
    fingerprint = hashlib.sha256(
        (
            function.script()
            + str(flags)
            + str(policies)
            + architecture
            + tilelang.__version__
        ).encode()
    ).hexdigest()
    path = output / old.get("file", entry.name + ".so")
    if (
        reuse
        and old.get("input_sha256") == fingerprint
        and path.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest() == old.get("sha256")
    ):
        return (
            old
            | metadata
            | {"reused": True, "current_build_seconds": time.perf_counter() - started}
        )
    kernel = tilelang.compile(
        function,
        target={"kind": "cuda", "arch": architecture},
        execution_backend="tvm_ffi",
        compile_flags=flags,
        pass_configs=policies,
    )
    path = output / (entry.name + "-" + fingerprint[:16] + ".so")
    temporary = path.with_suffix(".building.so")
    kernel.export_library(str(temporary))
    os.replace(temporary, path)
    return metadata | dict(
        input_sha256=fingerprint,
        reused=False,
        file=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        current_build_seconds=time.perf_counter() - started,
    )


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", default="sm_89")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--only", nargs="+")
    parser.add_argument(
        "--jobs",
        type=int,
        default=int(os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or 4),
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    import tilelang

    from vertex_lab.aot.declarations import entries

    started = time.perf_counter()
    declared = entries()
    selected = [
        e
        for e in declared
        if not args.only or e.name in args.only or e.operation in args.only
    ]
    if not selected:
        parser.error("No matching kernel declarations")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "manifest.json"
    progress_path = args.output / "build-progress.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    stamp = dependency_stamp()
    cold = args.cold or (progress or previous).get("dependencies_sha256") != stamp
    # Both our reuse and TileLang's cache must honor transitive headers/toolchains.
    old_entries = previous.get("kernels", {}) | progress.get("kernels", {})
    old_entries = {
        dispatch_key(e["operation"], e["choices"]): e for e in old_entries.values()
    }
    manifest = dict(
        abi_version=2,
        architecture=args.architecture,
        dependencies_sha256=stamp,
        kernels=dict(previous.get("kernels", {})) if args.only else {},
        operations={},
        runtime_libraries=[],
    )
    for entry in declared:
        manifest["operations"].setdefault(
            entry.operation, entry.signature | {"variants": []}
        )["variants"].append(entry.choices)
    for name in (
        "libstub_cuda.so",
        "libstub_cudart.so",
        "libstub_hip.so",
        "libtvm_runtime.so",
    ):
        source = Path(tilelang.__file__).parent / "lib" / name
        target = args.output / name
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if (
            not target.exists()
            or hashlib.sha256(target.read_bytes()).hexdigest() != digest
        ):
            temporary = target.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
        manifest["runtime_libraries"].append(
            dict(file=name, bytes=target.stat().st_size, sha256=digest)
        )
    with ProcessPoolExecutor(
        max_workers=args.jobs,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_worker,
        initargs=(cold,),
    ) as pool:
        pending = {
            pool.submit(
                compile_entry,
                e,
                args.output,
                args.architecture,
                old_entries.get(dispatch_key(e.operation, e.choices), {}),
                not cold,
            ): e
            for e in selected
        }
        for future in as_completed(pending):
            entry = pending[future]
            result = future.result()
            manifest["kernels"][entry.name] = result
            print(entry.name, "unchanged" if result["reused"] else "built", flush=True)
            write_manifest(progress_path, manifest)
    manifest["kernels"] = dict(sorted(manifest["kernels"].items()))
    manifest["build_seconds"] = time.perf_counter() - started
    write_manifest(path, manifest)
    progress_path.unlink(missing_ok=True)
    print(
        f"Build complete: {len(selected)} variants, {manifest['build_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
