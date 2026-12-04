"""Create and verify the cloth-only FB native library inventory."""
import hashlib
import json
from pathlib import Path
import sys


NAMES = ("any", "recovery")


def verify_cloth_fb_inventory(directory, architecture):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("version") != 1 or manifest.get("architecture") != architecture:
        raise RuntimeError("Cloth FB inventory has an incompatible version or GPU architecture")
    kernels = manifest.get("kernels")
    if not isinstance(kernels, dict) or set(kernels) != set(NAMES):
        raise RuntimeError("Incomplete cloth FB inventory")
    for name in NAMES:
        entry = kernels[name]
        if not isinstance(entry, dict) or entry.get("file") != name + ".so":
            raise RuntimeError(f"Invalid cloth FB artifact entry: {name}")
        path = directory / entry["file"]
        data = path.read_bytes()
        if len(data) != entry.get("bytes") or hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            raise RuntimeError(f"Cloth FB artifact does not match inventory: {path}")
    return manifest


def write_cloth_fb_inventory(directory, architecture):
    directory = Path(directory)
    kernels = {}
    for name in NAMES:
        path = directory / (name + ".so")
        data = path.read_bytes()
        kernels[name] = dict(file=path.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest = dict(version=1, architecture=architecture, kernels=kernels)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    write_cloth_fb_inventory(Path(sys.argv[1]), sys.argv[2])
