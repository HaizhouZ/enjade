"""Record the native CUDA targets built by CMake."""

import hashlib
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    directory, architecture = Path(sys.argv[1]), sys.argv[2]
    names = ("live_assemble", "live_assemble_analytic", "pcg")
    manifest = {
        "architecture": architecture,
        "kernels": {
            name: {
                "file": name + ".so",
                "sha256": hashlib.sha256(
                    (directory / (name + ".so")).read_bytes()
                ).hexdigest(),
            }
            for name in names
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
