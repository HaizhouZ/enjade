"""Validate the complete hybrid AOT inventory before loading native modules."""
import hashlib
import json
from pathlib import Path


def verify_hybrid_inventory(directory, ordinary, architecture):
    directory = Path(directory)
    names = {name.rsplit(".", 1)[-1] for name in ordinary["modules"]
             if name.startswith("solver._hybrid_dat.")}
    if not {"local_jacobi", "search", "programs"} <= names:
        raise RuntimeError("Obsolete hybrid DAT inventory; rebuild the AOT targets")
    manifest_path = directory / "hybrid_dat_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Missing CuTe hybrid DAT inventory; build the hybrid_dat_kernels CMake target")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or manifest.get("architecture") != architecture:
        raise RuntimeError("CuTe hybrid DAT inventory has an incompatible ABI or GPU architecture")
    inventory = manifest.get("modules")
    if not isinstance(inventory, dict) or set(inventory) != set(names):
        raise RuntimeError("Incomplete CuTe hybrid DAT module inventory")
    if ordinary.get("architecture") != manifest["architecture"]:
        raise RuntimeError("Ordinary and hybrid DAT AOT architectures disagree")
    kernels = ordinary.get("kernels", {})
    for name in names:
        info = inventory[name]
        if not isinstance(info, dict) or info.get("file") != f"solver__hybrid_dat_{name}.so":
            raise RuntimeError(f"Missing CuTe hybrid DAT module {name} in inventory")
        path = directory / info["file"]
        if not path.is_file():
            raise RuntimeError(f"Missing CuTe hybrid DAT artifact: {path}")
        data = path.read_bytes()
        if len(data) != info.get("bytes") or hashlib.sha256(data).hexdigest() != info.get("sha256"):
            raise RuntimeError(f"CuTe hybrid DAT module {name} does not match its inventory")
        exported = info.get("entries")
        if not isinstance(exported, list) or not exported:
            raise RuntimeError(f"Missing hybrid DAT exports for {name}")
        matched = [entry for entry in kernels.values() if entry.get("file") == info["file"]]
        if (not matched or {entry.get("entry") for entry in matched} != set(exported)
                or any(entry.get("sha256") != info["sha256"] or entry.get("bytes") != info["bytes"]
                       for entry in matched)):
            raise RuntimeError(f"Ordinary AOT inventory is stale for hybrid DAT module {name}; rebuild cute_kernels")
