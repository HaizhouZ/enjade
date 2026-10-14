"""Install complete native artifacts; stale and diagnostic files are excluded."""

import hashlib
import json
import shutil
import sys
from pathlib import Path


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
        "live_assemble",
        "live_assemble_analytic",
        "pcg",
        "runtime",
    }:
        raise RuntimeError("Incomplete native CUDA library")
    compiled = manifests["artifacts"]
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
    for kind, manifest in manifests.items():
        destination = target / kind
        destination.mkdir(parents=True, exist_ok=True)
        for entry in list(manifest["kernels"].values()) + manifest.get(
            "runtime_libraries", []
        ):
            path = source / kind / entry["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Invalid native artifact: {path}")
            shutil.copy2(path, destination / path.name)
        shutil.copy2(source / kind / "manifest.json", destination / "manifest.json")


if __name__ == "__main__":
    install(Path(sys.argv[1]), Path(sys.argv[2]))
