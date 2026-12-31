"""Install complete native artifacts; stale and diagnostic files are excluded."""

import hashlib
import json
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING or __package__:
    from enjade.backend.aot.bindings import Artifact, Export, Manifest, generate
else:
    from bindings import Artifact, Export, Manifest, generate


class SupportManifest(TypedDict):
    architecture: str
    kernels: dict[str, Artifact]


ARTIFACT_ABI = 7


def artifact_path(directory: Path, entry: Artifact):
    """Resolve and verify one manifest-owned native file for install or loading."""
    filename = entry["file"]
    if Path(filename).name != filename:
        raise RuntimeError("Artifact filenames must be local basenames")
    path = directory / filename
    data = path.read_bytes()
    if (
        len(data) != entry.get("bytes", len(data))
        or hashlib.sha256(data).hexdigest() != entry["sha256"]
    ):
        raise RuntimeError(f"Invalid native artifact: {path}")
    return path


def verified_files(directory: Path, entries: Iterable[Artifact | Export]):
    """Check the entire inventory before loading any module or copying any file."""
    unique: dict[str, Artifact] = {}
    for entry in entries:
        if "file" not in entry or "sha256" not in entry:
            raise RuntimeError("Missing native artifact metadata")
        name = entry["file"]
        metadata: Artifact = {"file": name, "sha256": entry["sha256"]}
        if "bytes" in entry:
            metadata["bytes"] = entry["bytes"]
        first = unique.setdefault(name, metadata)
        if first["sha256"] != entry["sha256"] or first.get("bytes") != entry.get(
            "bytes"
        ):
            raise RuntimeError(f"Conflicting native artifact metadata: {name}")
    return {name: artifact_path(directory, entry) for name, entry in unique.items()}


def validate_inventory(compiled: Manifest):
    if compiled.get("abi_version") != ARTIFACT_ABI:
        raise RuntimeError(
            f"EnJade requires artifact ABI {ARTIFACT_ABI}; rebuild the kernel library"
        )
    if set(compiled.get("modules", ())) != set(
        compiled.get("required_modules", ())
    ) or not compiled.get("modules"):
        raise RuntimeError(
            "Incomplete native module build; compile all modules before installation"
        )
    if "bindings" not in compiled or not compiled["bindings"]:
        raise RuntimeError("Typed native exports are missing; rebuild the library")
    if not compiled.get("operations") or not compiled.get("kernels"):
        raise RuntimeError("Missing CuTe kernel declarations")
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
        raise RuntimeError("Incomplete or duplicate CuTe variants; run the full build")
    for symbol, entry in compiled["kernels"].items():
        module = entry["operation"].rsplit(".", 1)[0]
        if (
            "file" not in entry
            or symbol != entry["entry"]
            or entry["file"] != module.replace(".", "_") + ".so"
        ):
            raise RuntimeError(f"Inconsistent native export: {symbol}")
    # Generated dispatch indexes the ordered kernel table by integer position.
    if (
        hashlib.sha256(generate(compiled).encode()).hexdigest()
        != compiled["bindings"]["sha256"]
    ):
        raise RuntimeError("Native kernel order does not match generated bindings")
    expected_files = {name.replace(".", "_") + ".so" for name in compiled["modules"]}
    if {entry.get("file") for entry in compiled["kernels"].values()} != expected_files:
        raise RuntimeError("Kernel files do not match native modules")
    return compiled["bindings"]


def install(source: Path, target: Path):
    compiled: Manifest = json.loads(
        (source / "artifacts" / "manifest.json").read_text()
    )
    support: SupportManifest = json.loads(
        (source / "pcg_artifacts" / "manifest.json").read_text()
    )
    if compiled["architecture"] != support["architecture"]:
        raise RuntimeError("CuTe and CUDA targets differ")
    if set(support["kernels"]) != {
        "runtime",
        "galerkin",
    }:
        raise RuntimeError("Incomplete native runtime library")
    bindings = validate_inventory(compiled)
    type_stub = source / "types" / "enjade" / "backend" / "aot" / "_program_types.pyi"
    if not type_stub.is_file():
        raise RuntimeError("Native type declarations are missing; run the full build")
    expected_stub = f"# bindings-sha256: {bindings['sha256']}\n"
    with type_stub.open() as declarations:
        if declarations.readline() != expected_stub:
            raise RuntimeError("Native type declarations are stale; run the full build")
    artifact_entries = [*compiled["kernels"].values(), bindings]
    native_entries = support["kernels"].values()
    files = {
        "artifacts": verified_files(source / "artifacts", artifact_entries),
        "pcg_artifacts": verified_files(source / "pcg_artifacts", native_entries),
    }
    # Validate everything before altering an existing installation.
    for kind, paths in files.items():
        destination = target / kind
        if destination.resolve() == (source / kind).resolve():
            raise ValueError("Install destination must differ from the build directory")
        destination.mkdir(parents=True, exist_ok=True)
        for name, path in paths.items():
            shutil.copy2(path, destination / name)
        shutil.copy2(source / kind / "manifest.json", destination / "manifest.json")
        for stale in destination.iterdir():
            if (
                stale.is_file()
                and stale.name != "manifest.json"
                and stale.name not in paths
            ):
                stale.unlink()
    shutil.copy2(type_stub, target / "_program_types.pyi")


if __name__ == "__main__":
    install(Path(sys.argv[1]), Path(sys.argv[2]))
