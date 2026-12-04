"""Install complete native artifacts; stale and diagnostic files are excluded."""

import hashlib
import json
import shutil
import sys
from pathlib import Path
if __package__:
    from .cloth_fb_inventory import verify_cloth_fb_inventory
else:
    from cloth_fb_inventory import verify_cloth_fb_inventory

ARTIFACT_ABI = 5

RUNTIME_LIBRARIES = ()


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
        raise RuntimeError("CuTe and CUDA targets differ")
    cloth_fb = verify_cloth_fb_inventory(source / "hybrid_dat", manifests["artifacts"]["architecture"])
    if (
        not manifests["artifacts"]["operations"]
        or not manifests["artifacts"]["kernels"]
    ):
        raise RuntimeError("Missing CuTe kernel declarations")
    if set(manifests["pcg_artifacts"]["kernels"]) != {
        "runtime", "galerkin",
    }:
        raise RuntimeError("Incomplete native runtime library")
    compiled = manifests["artifacts"]
    if set(compiled.get("modules", ())) != set(compiled.get("required_modules", ())) or not compiled.get("modules"):
        raise RuntimeError("Incomplete native module build; compile all modules before installation")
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
            "Incomplete or duplicate CuTe variants; run the full build"
        )
    runtime = compiled["runtime_libraries"]
    if {e["file"] for e in runtime} != set(RUNTIME_LIBRARIES) or len(runtime) != len(
        RUNTIME_LIBRARIES
    ):
        raise RuntimeError("Incomplete CuTe runtime libraries")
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
    files = {}
    for kind, entries in (("artifacts", artifact_entries), ("pcg_artifacts", native_entries)):
        verified = {}
        for entry in entries:
            filename = entry["file"]
            signature = (entry["sha256"], entry.get("bytes"))
            if filename in verified:
                if verified[filename] != signature:
                    raise RuntimeError(f"Conflicting native artifact metadata: {filename}")
            else:
                artifact_path(source / kind, entry)
                verified[filename] = signature
        files[kind] = set(verified)
    # Validate the hybrid sidecar before any destination is changed. The
    # ordinary manifest owns the same libraries; the sidecar adds an
    # independently loadable inventory for incremental source checkouts.
    hybrid_path = source / "artifacts" / "hybrid_dat_manifest.json"
    hybrid_names = {name.rsplit(".", 1)[-1] for name in compiled.get("modules", ())
                    if name.startswith("solver._hybrid_dat.")}
    if hybrid_names:
        hybrid = json.loads(hybrid_path.read_text())
        if (hybrid.get("version") != 1 or hybrid.get("architecture") != compiled["architecture"]
                or set(hybrid.get("modules", {})) != hybrid_names):
            raise RuntimeError("Incomplete or incompatible hybrid DAT inventory")
        for name, entry in hybrid["modules"].items():
            if entry["file"] != f"solver__hybrid_dat_{name}.so":
                raise RuntimeError(f"Invalid hybrid DAT filename: {name}")
            path = artifact_path(source / "artifacts", entry)
            if path.stat().st_size != entry["bytes"]:
                raise RuntimeError(f"Invalid hybrid DAT artifact length: {path}")
            original = {key for key, value in compiled["kernels"].items() if value["file"] == entry["file"]}
            if original != set(entry["entries"]):
                raise RuntimeError(f"Hybrid and ordinary inventories disagree: {name}")
        files["artifacts"].add(hybrid_path.name)
    files["hybrid_dat"] = {entry["file"] for entry in cloth_fb["kernels"].values()}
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
