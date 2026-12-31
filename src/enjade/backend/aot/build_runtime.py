"""Describe the native runtime already compiled and linked by CMake."""

import hashlib
import json
import sys
from pathlib import Path


def main():
    directory, architecture = Path(sys.argv[1]), sys.argv[2]
    kernels: dict[str, dict[str, str]] = {}
    for name in ("runtime", "galerkin"):
        library = directory / (name + ".so")
        kernels[name] = {
            "file": library.name,
            "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        }
    manifest = {"architecture": architecture, "kernels": kernels}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
