"""Write the CMake-built hybrid AOT inventory without compiling any kernels."""
import hashlib
import json
import sys
import subprocess
from pathlib import Path
from vertex_lab.aot.build import native_exports

MODULES = ("component", "global_simplex", "assembly", "batch_admission", "screening", "search", "subset_simplex")


def main(directory, architecture):
    directory = Path(directory)
    modules = {}
    for name in MODULES:
        module = "solver._hybrid_dat." + name
        filename = "solver__hybrid_dat_" + name + ".so"
        path = directory / filename
        data = path.read_bytes()
        entries = [symbol for _, _, symbol in native_exports(module)]
        symbols = {line.split()[-1] for line in subprocess.run(
            ["nm", "-D", "--defined-only", str(path)], check=True, capture_output=True, text=True
        ).stdout.splitlines() if line.split()}
        missing = [symbol for symbol in entries if symbol + "_function_name" not in symbols]
        if missing:
            raise RuntimeError(f"{filename} lacks compiled exports: {missing}")
        modules[name] = {"file": filename, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                         "entries": entries}
    output = directory / "hybrid_dat_manifest.json"
    contents = json.dumps({"version": 1, "architecture": architecture, "modules": modules}, indent=2) + "\n"
    if not output.exists() or output.read_text() != contents:
        output.write_text(contents)


if __name__ == "__main__":
    main(*sys.argv[1:])
