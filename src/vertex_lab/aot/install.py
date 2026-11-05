"""Install complete native artifacts; stale and diagnostic files are excluded."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

ARTIFACT_ABI = 4

RUNTIME_LIBRARIES = (
    "libstub_cuda.so",
    "libstub_cudart.so",
    "libstub_hip.so",
    "libtvm_runtime.so",
)


def artifact_path(directory, entry):
    """Resolve and verify one manifest-owned native file for install or loading."""
    filename = entry["file"]
    if Path(filename).name != filename:
        raise RuntimeError("Artifact filenames must be local basenames")
    path = directory / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"Invalid native artifact: {path}")
    return path


def install(source, target):
    manifests = {
        kind: json.loads((source / kind / "manifest.json").read_text())
        for kind in ("artifacts", "pcg_artifacts")
    }
    if len({m["architecture"] for m in manifests.values()}) != 1:
        raise RuntimeError("TileLang and CUDA targets differ")
    if (
        not manifests["artifacts"]["operations"]
        or not manifests["artifacts"]["kernels"]
    ):
        raise RuntimeError("Missing TileLang kernel declarations")
    if set(manifests["pcg_artifacts"]["kernels"]) != {
        "runtime",
    }:
        raise RuntimeError("Incomplete native runtime library")
    compiled = manifests["artifacts"]
    if compiled["abi_version"] != ARTIFACT_ABI:
        raise RuntimeError(f"Artifact ABI {ARTIFACT_ABI} required; rebuild the library")
    expected = {
        (op, json.dumps(choices))
        for op, info in compiled["operations"].items()
        for choices in info["variants"]
    }
    actual = {
        (entry["operation"], json.dumps(entry["choices"]))
        for entry in compiled["kernels"].values()
    }
    if actual != expected or len(actual) != len(compiled["kernels"]):
        raise RuntimeError(
            "Incomplete or duplicate TileLang variants; run the full build"
        )
    runtime = compiled["runtime_libraries"]
    if {e["file"] for e in runtime} != set(RUNTIME_LIBRARIES) or len(runtime) != len(
        RUNTIME_LIBRARIES
    ):
        raise RuntimeError("Incomplete TileLang runtime libraries")
    try:
        bindings = compiled["bindings"]
    except KeyError:
        raise RuntimeError("Typed native exports are missing; rebuild the library")
    type_stub = source / "types" / "vertex_lab" / "aot" / "_program_types.pyi"
    if not type_stub.is_file():
        raise RuntimeError("Native type declarations are missing; run the full build")
    expected_stub = f"# bindings-sha256: {bindings['sha256']}\n"
    with type_stub.open() as declarations:
        if declarations.readline() != expected_stub:
            raise RuntimeError("Native type declarations are stale; run the full build")
    artifact_entries = [*compiled["kernels"].values(), *runtime, bindings]
    native_entries = manifests["pcg_artifacts"]["kernels"].values()
    files = {
        kind: {artifact_path(source / kind, entry).name for entry in entries}
        for kind, entries in (
            ("artifacts", artifact_entries),
            ("pcg_artifacts", native_entries),
        )
    }
    # Validate everything before altering an existing installation.
    for kind, names in files.items():
        destination = target / kind
        if destination.resolve() == (source / kind).resolve():
            raise ValueError("Install destination must differ from the build directory")
        destination.mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            path = source / kind / name
            shutil.copy2(path, destination / path.name)
        shutil.copy2(source / kind / "manifest.json", destination / "manifest.json")
        for stale in destination.iterdir():
            if stale.is_file() and stale.name not in names | {"manifest.json"}:
                stale.unlink()
    shutil.copy2(type_stub, target / "_program_types.pyi")


if __name__ == "__main__":
    install(Path(sys.argv[1]), Path(sys.argv[2]))
