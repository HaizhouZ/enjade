"""Explicit native build: python -m vertex_lab.aot.build --output DIR."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import shutil
import os


def write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2))
    os.replace(temporary, path)


def main():
    started = time.perf_counter()
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--architecture", default="sm_89")
    p.add_argument(
        "--selection",
        type=Path,
        help="Additional explicit operation/hardware variants (JSON)",
    )
    p.add_argument(
        "--cold", action="store_true", help="Disable all compiler cache reuse"
    )
    p.add_argument(
        "--only", nargs="+", help="Build only these operation names or artifact names"
    )
    args = p.parse_args()
    import tilelang
    from vertex_lab.aot.tile_backend import _compile_flags, _pass_configs
    from vertex_lab.aot.inventory import inventory
    import importlib

    if args.cold:
        tilelang.disable_cache()
    args.output.mkdir(parents=True, exist_ok=True)
    entries = inventory()
    if args.selection:
        from vertex_lab.aot.inventory import Entry
        from vertex_lab.aot.kernel_api import _programs
        from vertex_lab.aot.dispatch import dispatch_key

        seen = {dispatch_key(e.program.operation, e.choices) for e in entries}
        for selected in json.loads(args.selection.read_text()):
            program = _programs[selected["operation"]]
            choices = program.choices(*selected["choices"])
            key = dispatch_key(program.operation, choices)
            if key not in seen:
                suffix = hashlib.sha256(key.encode()).hexdigest()[:12]
                entries.append(
                    Entry(
                        program.operation.replace(".", "_") + "_" + suffix,
                        program,
                        choices,
                    )
                )
                seen.add(key)
    if args.only:
        entries = [
            e
            for e in entries
            if e.name in args.only or e.program.operation in args.only
        ]
        if not entries:
            p.error("--only did not match an operation or artifact")
    manifest_path = args.output / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    progress_path = args.output / "build-progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    previous_kernels = previous.get("kernels", {}) | progress.get("kernels", {})
    manifest = dict(
        abi_version=2,
        architecture=args.architecture,
        scope="Explicit operation/hardware inventory; scene sizes and physical parameters are runtime data",
        cold=args.cold,
        kernels=dict(previous.get("kernels", {})) if args.only else {},
    )
    manifest["runtime_libraries"] = []
    for name in (
        "libstub_cuda.so",
        "libstub_cudart.so",
        "libstub_hip.so",
        "libtvm_runtime.so",
    ):
        path = args.output / name
        source = Path(tilelang.__file__).parent / "lib" / name
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            temporary = path.with_suffix(".tmp")
            shutil.copyfile(source, temporary)
            os.replace(temporary, path)
        manifest["runtime_libraries"].append(
            dict(
                file=name,
                bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    for entry in entries:
        name = entry.name
        begin = time.perf_counter()
        factory = getattr(
            importlib.import_module("vertex_lab." + entry.program.module),
            entry.program.factory,
        )
        function = factory(*entry.choices)
        parsed = time.perf_counter()
        policies = dict(_pass_configs)
        if entry.program.policy in ("compact_jit", "resident_jit"):
            policies["tl.disable_shared_memory_reuse"] = True
        if entry.program.policy in ("grouped_jit", "resident_jit"):
            policies["tl.disable_thread_storage_sync"] = True
        metadata = dict(
            operation=entry.program.operation,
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
                + str(_compile_flags)
                + str(policies)
                + args.architecture
                + tilelang.__version__
            ).encode()
        ).hexdigest()
        old = previous_kernels.get(name, {})
        path = args.output / old.get("file", name + ".so")
        if (
            not args.cold
            and old.get("input_sha256") == fingerprint
            and path.exists()
            and hashlib.sha256(path.read_bytes()).hexdigest() == old.get("sha256")
        ):
            manifest["kernels"][name] = (
                old
                | metadata
                | {"reused": True, "current_build_seconds": time.perf_counter() - begin}
            )
            print(name, "unchanged", flush=True)
            continue
        kernel = tilelang.compile(
            function,
            target={"kind": "cuda", "arch": args.architecture},
            execution_backend="tvm_ffi",
            compile_flags=_compile_flags,
            pass_configs=policies,
        )
        compiled = time.perf_counter()
        path = args.output / (name + "-" + fingerprint[:16] + ".so")
        temporary = path.with_suffix(".building.so")
        kernel.export_library(str(temporary))
        os.replace(temporary, path)
        manifest["kernels"][name] = dict(
            **metadata,
            lowering_seconds=parsed - begin,
            input_sha256=fingerprint,
            reused=False,
            file=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            bytes=path.stat().st_size,
            compile_seconds=compiled - begin,
            native_compile_seconds=compiled - parsed,
            export_seconds=time.perf_counter() - compiled,
            current_build_seconds=time.perf_counter() - begin,
        )
        print(name, manifest["kernels"][name], flush=True)
        # Interrupted builds resume independently of the installed manifest.
        # Immutable executables keep already-running simulations valid.
        write_manifest(progress_path, manifest)
    manifest["build_seconds"] = time.perf_counter() - started
    manifest["built_entries"] = len(entries)
    write_manifest(manifest_path, manifest)
    progress_path.unlink(missing_ok=True)
    print(
        "Build complete:",
        manifest["build_seconds"],
        "seconds;",
        len(entries),
        "entries",
        flush=True,
    )


if __name__ == "__main__":
    main()
