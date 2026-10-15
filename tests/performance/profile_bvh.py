"""Profile one live BVH query outside conditional graphs, on identical inputs.

The prefix is physically simulated by DeviceRun. One unmeasured eager frame
captures inputs at the requested query. No recorded physical state is replayed.
"""

# ruff: noqa: E402
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = ["src", "tests/performance"]
from profile_scenes import load_case
from vertex_lab.aot.dispatch import runtime_library
from vertex_lab.aot.library import NativeKernel
from vertex_lab.common import runtime as gpu
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--frame", type=int, default=300)
    parser.add_argument("--kind", type=int, choices=(0, 1), required=True)
    parser.add_argument("--outer", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--chain", type=int, default=128)
    parser.add_argument("--export-inputs", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, metadata, controller = load_case("franka_2fold")
    sim = Simulation([model], dt=metadata["dt"], sweeps=metadata["outer"])
    install_dual_state_local_pcg(sim, metadata["inner"], residual_forwarding=True)
    run = sim.capture_run(controller=controller)
    if args.frame > 1:
        run.launch(args.frame - 1)
        status = run.result()
        if status["error"] or status["completed"] != args.frame - 1:
            raise RuntimeError(f"Prefix failed: {status}")
    library = runtime_library()
    entries = {
        id(library.functions[name]): entry
        for name, entry in library.manifest["kernels"].items()
    }
    invoke = NativeKernel.__call__
    captured = []
    occurrence = 0

    def capture(program, *inputs):
        nonlocal occurrence
        entry = entries[id(program)]
        if (
            entry["operation"] == "contact.dat_queries.group_query_program"
            and entry["choices"][0] == args.kind
        ):
            if occurrence == args.outer:
                captured.append(
                    (
                        program,
                        tuple(
                            x.clone() if isinstance(x, gpu.Tensor) else x
                            for x in inputs
                        ),
                    )
                )
            occurrence += 1
        return invoke(program, *inputs)

    with patch.object(NativeKernel, "__call__", capture):
        run._frame()
    gpu.synchronize()
    if len(captured) != 1 or sim.runtime_batches[0].storage["count"][0, 2].item():
        raise RuntimeError("Failed live query capture")
    program, inputs = captured[0]
    choices = entries[id(program)]["choices"]
    tile = choices[2] if len(choices) == 4 else (64 if choices[0] == 0 else 128)
    by_name = dict(zip(program.argument_names, inputs))
    sizes = by_name["QuerySizes"]
    original_sizes = sizes.clone()
    counts = by_name["AllCount"]
    original_counts = counts.clone()
    graph = gpu.Graph()
    with graph.capture():
        for _ in range(args.chain):
            sizes.copy_(original_sizes)
            counts.copy_(original_counts)
            program(*inputs)
    for _ in range(100):
        graph.replay()
    gpu.synchronize()
    gpu.checked(gpu.cu.cudaProfilerStart())
    for repeat in range(args.repeats):
        with gpu.trace(f"measure/bvh/{args.kind}/{repeat}"):
            graph.replay()
        gpu.synchronize()
    gpu.checked(gpu.cu.cudaProfilerStop())
    import json

    result = dict(
        frame=args.frame,
        kind=args.kind,
        tile=tile,
        outer=args.outer,
        repeats=args.repeats,
        chain=args.chain,
        pairs=sizes.numpy().tolist(),
        error=counts.numpy()[:, 2].tolist(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.export_inputs:
        import numpy as np

        selected = {
            "AllI",
            "AllF",
            "AllQ",
            "AllTree",
            "AllBounds",
            "Dirty",
            "NodeDirty",
            "Control",
            "Physical",
            "Delta",
            "QueryPlan",
        }
        np.savez_compressed(
            args.output.with_suffix(".npz"),
            tile=tile,
            pairs=by_name["QueryLeafPairs"][0, : result["pairs"][0]].numpy(),
            **{
                name: value.numpy()
                for name, value in by_name.items()
                if name in selected
            },
            **{
                name: value
                for name, value in by_name.items()
                if not isinstance(value, gpu.Tensor)
            },
        )
    print(result, flush=True)
    if any(result["error"]):
        raise RuntimeError("Query failed")


if __name__ == "__main__":
    main()
