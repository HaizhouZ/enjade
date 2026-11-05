"""Offline TileLang compilation, driven by CMake and device-local declarations."""
from __future__ import annotations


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
from typing import TYPE_CHECKING

from vertex_lab.aot.declarations import dispatch_key
from vertex_lab.aot.install import ARTIFACT_ABI, RUNTIME_LIBRARIES
from vertex_lab.aot.build_runtime import write_manifest

if TYPE_CHECKING:
    from vertex_lab.aot.declarations import Entry

worker_entries: dict[str, Entry]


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
    from vertex_lab.aot.declarations import entries

    global worker_entries
    if cold:
        import tilelang

        tilelang.disable_cache()
    worker_entries = {entry.name: entry for entry in entries()}


def compile_entry(name, output, architecture, old, reuse, fingerprint_only=False):
    import tilelang

    from vertex_lab.aot.backend import _compile_flags, _pass_configs

    entry = worker_entries[name]
    started = time.perf_counter()
    function, operands = entry.lower()
    policies = dict(_pass_configs)
    flags = list(_compile_flags)
    if entry.policy in ("grouped_jit", "pcg"):
        policies["tl.disable_thread_storage_sync"] = True
    if entry.policy == "pcg":
        flags.append("--maxrregcount=72")
    metadata = dict(
        operation=entry.operation,
        choices=entry.choices,
        arguments=(
            list(operands)
            + [
                function.buffer_map[p].name if p in function.buffer_map else p.name
                for p in function.params[len(operands) :]
            ]
        )
        if operands is not None
        else [
            function.buffer_map[p].name if p in function.buffer_map else p.name
            for p in function.params
        ],
        runtime_arguments=(len(function.params) - len(operands))
        if operands is not None
        else 0,
        entry=str(function.attrs["global_symbol"]),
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
    if fingerprint_only:
        return fingerprint
    old_path = output / old["file"] if old is not None else None
    if (
        reuse
        and old is not None
        and old["input_sha256"] == fingerprint
        and old_path.is_file()
        and hashlib.sha256(old_path.read_bytes()).hexdigest() == old["sha256"]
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
        "--verify", action="store_true",
        help="Check current lowered programs against the manifest without writing artifacts",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=int(os.getenv("CMAKE_BUILD_PARALLEL_LEVEL") or 4),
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
    if args.verify:
        path = args.output / "manifest.json"
        if not path.is_file():
            parser.error(f"Missing manifest: {path}")
        manifest = json.loads(path.read_text())
        failures = []
        if manifest.get("architecture") != args.architecture:
            failures.append("architecture differs from manifest")
        if manifest.get("dependencies_sha256") != dependency_stamp():
            failures.append("compiler or header dependencies differ from manifest")
        kernels = manifest["kernels"]
        if not args.only:
            declared_names = {entry.name for entry in declared}
            failures.extend(f"obsolete {name}" for name in sorted(kernels.keys() - declared_names))
        mismatches = []
        with ProcessPoolExecutor(
            max_workers=args.jobs,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(False,),
        ) as pool:
            pending = {}
            for entry in selected:
                if entry.name not in kernels:
                    failures.append(f"missing {entry.name}")
                else:
                    future = pool.submit(
                        compile_entry, entry.name, args.output, args.architecture,
                        None, False, True,
                    )
                    pending[future] = entry
            for future in as_completed(pending):
                entry = pending[future]
                if future.result() != kernels[entry.name]["input_sha256"]:
                    mismatches.append(entry.name)
        # Some TileLang symbolic variables retain a name assigned by an earlier
        # lowering in the worker. Retry each mismatch in a fresh worker before
        # reporting it: alpha-renaming must not turn an unchanged kernel stale.
        if mismatches:
            with ProcessPoolExecutor(
                max_workers=args.jobs,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_worker,
                initargs=(False,),
                max_tasks_per_child=1,
            ) as pool:
                pending = {
                    pool.submit(
                        compile_entry, name, args.output, args.architecture,
                        None, False, True,
                    ): name
                    for name in mismatches
                }
                for future in as_completed(pending):
                    name = pending[future]
                    if future.result() != kernels[name]["input_sha256"]:
                        failures.append(f"stale {name}")
        for failure in sorted(failures):
            print(failure, flush=True)
        print(f"Checked {len(selected)} variants: {len(failures)} discrepancies", flush=True)
        if failures:
            raise SystemExit(1)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "manifest.json"
    progress_path = args.output / "build-progress.json"
    previous = (
        json.loads(path.read_text())
        if path.exists()
        else {"kernels": {}, "operations": {}, "dependencies_sha256": None}
    )
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else None
    stamp = dependency_stamp()
    cold = args.cold or (progress or previous)["dependencies_sha256"] != stamp
    # Both our reuse and TileLang's cache must honor transitive headers/toolchains.
    old_entries = previous["kernels"] | (progress["kernels"] if progress else {})
    old_entries = {
        dispatch_key(e["operation"], e["choices"]): e for e in old_entries.values()
    }
    manifest = dict(
        abi_version=ARTIFACT_ABI,
        architecture=args.architecture,
        dependencies_sha256=stamp,
        kernels=dict(previous["kernels"]) if args.only else {},
        operations=dict(previous["operations"]) if args.only else {},
        runtime_libraries=[],
    )
    selected_operations = {entry.operation for entry in selected}
    declared_names = {entry.name for entry in declared}
    manifest["kernels"] = {
        name: entry
        for name, entry in manifest["kernels"].items()
        if name in declared_names
    }
    declared_operations = {entry.operation for entry in declared}
    manifest["operations"] = {
        name: signature
        for name, signature in manifest["operations"].items()
        if name in declared_operations and name not in selected_operations
    }
    for entry in declared:
        if entry.operation not in selected_operations:
            continue
        manifest["operations"].setdefault(
            entry.operation, entry.signature | {"variants": []}
        )["variants"].append(entry.choices)
    for name in RUNTIME_LIBRARIES:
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
        pending = {}
        for e in selected:
            key = dispatch_key(e.operation, e.choices)
            try:
                old = old_entries[key]
            except KeyError:
                old = None
            future = pool.submit(
                compile_entry,
                e.name,
                args.output,
                args.architecture,
                old,
                not cold,
            )
            pending[future] = e
        for future in as_completed(pending):
            entry = pending[future]
            result = future.result()
            manifest["kernels"][entry.name] = result
            print(entry.name, "unchanged" if result["reused"] else "built", flush=True)
            write_manifest(progress_path, manifest)
    manifest["kernels"] = dict(sorted(manifest["kernels"].items()))
    available = {
        dispatch_key(kernel["operation"], kernel["choices"])
        for kernel in manifest["kernels"].values()
    }
    for operation, signature in tuple(manifest["operations"].items()):
        signature["variants"] = [
            choices
            for choices in signature["variants"]
            if dispatch_key(operation, choices) in available
        ]
        if not signature["variants"]:
            del manifest["operations"][operation]
    manifest["build_seconds"] = time.perf_counter() - started
    from vertex_lab.aot.bindings import write

    # A partial build may refresh the global stub only when every declared
    # variant is actually present, not merely when a previous manifest exists.
    complete = declared_names == set(manifest["kernels"])
    write(manifest, args.output, update_stub=complete)
    write_manifest(path, manifest)
    progress_path.unlink(missing_ok=True)
    print(
        f"Build complete: {len(selected)} variants, {manifest['build_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
