"""Describe the native runtime already compiled and linked by CMake."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    directory, architecture = Path(sys.argv[1]), sys.argv[2]
    kernels = {}
    for name in ("runtime", "galerkin"):
        library = directory / (name + ".so")
        kernels[name] = dict(file=library.name, sha256=hashlib.sha256(library.read_bytes()).hexdigest())
    manifest = dict(architecture=architecture, kernels=kernels)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
