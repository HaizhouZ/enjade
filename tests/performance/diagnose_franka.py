"""Profile one original frame eagerly after graph warmup, with per-operation NVTX."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import runpy
import sys

sys.path[:0] = ["src", "examples", "tests/grasp", "tests/performance"]
import torch
import state_snapshot
from vertex_lab.aot.dispatch import runtime_library
from vertex_lab.aot.library import NativeKernel

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--geometry", type=Path)
parser.add_argument(
    "--counts", action="store_true", help="Synchronizing workload census, never timing"
)
args, rest = parser.parse_known_args()
if args.geometry:
    from franka_coacd import install

    install(args.geometry)

entries = {e["input_sha256"]: e for e in runtime_library().manifest["kernels"].values()}
original_snapshot = state_snapshot.snapshot
original_invoke = NativeKernel.__call__
active = False
keep_graph = []
operations = {}
census = []
captured = False


def snapshot(sim, **kwargs):
    global active
    saved = original_snapshot(sim, **kwargs)
    keep_graph.append(sim.graph)
    sim.graph = None
    active = True
    return saved


def traced(kernel, *values):
    global captured
    if not active:
        return original_invoke(kernel, *values)
    entry = entries[kernel.source_hash]
    name = (
        entry["operation"] + ":" + json.dumps(entry["choices"], separators=(",", ":"))
    )
    operations[name] = entry
    if (
        args.counts
        and not captured
        and entry["operation"] == "contact.tile_contact_identity.response_geometry_program"
    ):
        torch.save(
            dict(
                entry=entry,
                arguments=kernel.argument_names,
                values=[
                    v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                    for v in values
                ],
            ),
            output.with_suffix(".geometry.pt"),
        )
        captured = True
    with torch.cuda.nvtx.range("operation/" + name):
        result = original_invoke(kernel, *values)
    if args.counts and any(
        s in entry["operation"]
        for s in (
            "prediction_geometry",
            "response_geometry",
            "slot_persistent",
            "group_filter",
        )
    ):
        row = dict(operation=name)
        for key, value in zip(kernel.argument_names, values):
            if key in (
                "Sizes",
                "ArgAllCount",
                "Count",
                "ActiveCount",
                "SlotControl",
                "ArgCount",
                "Control",
            ) and isinstance(value, torch.Tensor):
                row[key] = value.detach().cpu().tolist()
            elif key == "jobs":
                row[key] = value
        census.append(row)
    return result


state_snapshot.snapshot = snapshot
NativeKernel.__call__ = traced
output = Path(rest[rest.index("--output") + 1])
sys.argv = ["tests/performance/profile_franka.py", *rest]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    NativeKernel.__call__ = original_invoke
    state_snapshot.snapshot = original_snapshot
    output.with_suffix(".operations.json").write_text(
        json.dumps(operations, indent=2) + "\n"
    )
    if args.counts:
        output.with_suffix(".counts.json").write_text(
            json.dumps(census, indent=2) + "\n"
        )
