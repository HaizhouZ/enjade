"""One generated TileLang specialization per guarded process; no device execution."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("name")
args = parser.parse_args()
root = Path("results/compact-static")
manifest = json.loads((root / "manifest.json").read_text())
source = root / (args.name + ".py")
assert (
    hashlib.sha256(source.read_bytes()).hexdigest()
    == manifest["kernels"][args.name]["source_sha256"]
)
spec = importlib.util.spec_from_file_location("compact_static_generated", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

import tilelang  # noqa: E402
import tvm  # noqa: E402


fn = module.factory.get_tir()
with (
    tvm.transform.PassContext(
        opt_level=3,
        config=module.factory.pass_configs,
    ),
    tvm.target.Target({"kind": "cuda", "arch": "sm_89"}),
):
    artifact = tilelang.lower(
        fn,
        target={"kind": "cuda", "arch": "sm_89"},
        enable_host_codegen=False,
        enable_device_compile=False,
    )
(root / (args.name + ".cu")).write_text(artifact.kernel_source)
(root / (args.name + ".tir")).write_text(artifact.device_mod.script())
print("COMPACT_STATIC_SOURCE_SAVED", args.name, flush=True)
