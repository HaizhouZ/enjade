"""One large-batch original/packed local comparison, no frozen-physics claim."""

import argparse
import atexit
import gc
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from vertex_lab.tile_backend import kernel_resources
from vertex_lab.tile_material_state import make_material_state
from vertex_lab.tile_worlds import make_world_stage
from vertex_lab.world_pack import (
    make_packed_local,
    make_packed_stage,
    topology_plan,
    PACK,
)


def marker(value):
    if os.environ.get("VERTEX_GPU_GUARD"):
        print("VERTEX_GPU_EXECUTION_" + value, flush=True)


def run(kind, worlds, p, plan, profile=False, profile_color=None):
    begin = time.perf_counter()
    compact_stats = None
    if kind == "compact":
        from vertex_lab.compact_plan import (
            locality_order,
            permute_payload,
            compact_plan,
        )

        p, _ = permute_payload(p, locality_order(p))
        plan, compact_stats = compact_plan(p)
    i, f = pack(p)
    n, ni, nf, cap = len(p["reference"]), len(i), len(f), len(p["contact_ids"])
    host = [
        i,
        f,
        p["reference"],
        np.zeros_like(p["reference"]),
        np.ones(n, np.float32),
        p["contact_lam"],
        p["contact_params"][:, 0].copy(),
    ]
    inputs = []
    for value in host:
        seed = torch.as_tensor(value, device="cuda")
        if kind in ("packed", "compact"):
            destination = torch.empty(
                ((worlds + PACK - 1) // PACK, value.size, PACK),
                dtype=seed.dtype,
                device="cuda",
            )
            destination.copy_(seed.reshape(1, -1, 1))
        else:
            destination = torch.empty(
                (worlds, *value.shape), dtype=seed.dtype, device="cuda"
            )
            destination.copy_(seed)
        inputs.append(destination)
    del seed
    buffers = []
    if kind in ("packed", "compact"):
        factory, extra = make_packed_local, {}
        if kind == "compact":
            from vertex_lab.world_pack_compact import make_compact_local

            factory, extra = make_compact_local, {"windows": len(plan[4])}
        kernel = factory(
            worlds,
            n,
            ni,
            nf,
            cap,
            *plan[0].shape[:2],
            len(plan[2]),
            tuple(int(v) for v in i[:64]),
            **extra,
        )
        buffers = [torch.as_tensor(v, device="cuda") for v in plan]
        prepare = make_packed_stage(
            worlds,
            n,
            ni,
            nf,
            cap,
            len(p["dat_candidates"]),
            len(p["tri_indices"]),
            len(p["edge_indices"]),
            len(p["tet_indices"]),
            "prepare",
        )
        smem = 12288 if kind == "compact" else 9216
    else:
        blocks = (int(np.bincount(p["particle_colors"]).max()) + 15) // 16
        kernel = make_world_stage(
            worlds,
            n,
            ni,
            nf,
            cap,
            len(p["dat_candidates"]),
            "local",
            vertices=16,
            blocks=blocks,
            prepared=True,
            inferred=True,
            contracted_bending=True,
            contiguous=True,
            reuse_indices=True,
        )
        prepare = make_material_state(
            worlds, n, ni, nf, len(p["tri_indices"]), len(p["edge_indices"])
        )
        smem = 0
    resource = kernel_resources(kernel, smem)
    Path(f"results/world-pack-{kind}-{worlds}.cu").write_text(
        kernel.get_kernel_source()
    )
    assert resource["local_bytes_per_thread"] == 0, resource
    if kind in ("packed", "compact"):
        assert "cp_async_wait<1>" in kernel.get_kernel_source()
    if kind == "compact" and resource["registers_per_thread"] > 80:
        raise RuntimeError(
            f"Compact local resource gate failed before timing: {resource}"
        )
    setup_seconds = time.perf_counter() - begin
    marker("BEGIN")
    pb, pe = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    pb.record()
    if kind in ("packed", "compact"):
        prepare(*inputs)
    else:
        prepare(inputs[0].flatten(), inputs[1].flatten(), inputs[2].flatten(0, 1))
    pe.record()
    pe.synchronize()
    preparation_ms = pb.elapsed_time(pe)
    colors = [profile_color] if profile else range(8)
    for color in colors:
        kernel(*inputs, *buffers, color)
    torch.cuda.synchronize()
    if profile:
        with torch.cuda.nvtx.range("world_pack_profile"):
            for color in colors:
                with torch.cuda.nvtx.range(f"{kind}_color_{color}"):
                    kernel(*inputs, *buffers, color)
        torch.cuda.synchronize()
        marker("END")
        return dict(kind=kind, worlds=worlds, resources=resource)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for color in range(8):
            kernel(*inputs, *buffers, color)
    torch.cuda.current_stream().wait_stream(stream)
    samples = []
    for _ in range(5):
        b, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        b.record()
        graph.replay()
        e.record()
        e.synchronize()
        samples.append(b.elapsed_time(e))
    marker("END")
    result = dict(
        kind=kind,
        worlds=worlds,
        local_all_eight_colors_ms=samples,
        median_ms=float(np.median(samples)),
        resources=resource,
        core_and_plan_bytes=sum(v.numel() * v.element_size() for v in inputs + buffers),
        setup_seconds=setup_seconds,
        physical_prior_preparation_ms=preparation_ms,
        compact_plan=compact_stats,
    )
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--pause-pid", type=int)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--kind", choices=("original", "packed", "compact", "both"), default="both"
    )
    parser.add_argument("--color", type=int, choices=range(8))
    args = parser.parse_args()
    if args.kind == "compact":
        from vertex_lab.compact_plan import implementation_hash

        check = Path("results/world-pack-compact-check.json")
        if not check.exists():
            parser.error("Run the compact GPU color comparison before timing")
        if (
            json.loads(check.read_text()).get("implementation_sha256")
            != implementation_hash()
        ):
            parser.error(
                "Compact GPU comparison is stale; changed code needs verification"
            )
    if args.worlds < 1:
        parser.error("worlds must be positive")
    if args.profile and (args.worlds > 64 or args.kind == "both" or args.color is None):
        parser.error(
            "Profiling requires <=64 worlds, one --kind and one --color. "
            "1024-world kernel replay exhausted host memory; use plain timing for large batches."
        )
    if args.pause_pid:
        cmd = Path(f"/proc/{args.pause_pid}/cmdline").read_bytes()
        if b"scripts/simulate.py" not in cmd or b"--viser" not in cmd:
            raise ValueError("Only pause the known viewer")
        os.kill(args.pause_pid, signal.SIGSTOP)
        atexit.register(os.kill, args.pause_pid, signal.SIGCONT)
    p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    plan = topology_plan(p)
    rows = []
    kinds = ("original", "packed") if args.kind == "both" else (args.kind,)
    for kind in kinds:
        rows.append(run(kind, args.worlds, p, plan, args.profile, args.color))
        gc.collect()
        torch.cuda.empty_cache()
    if args.profile:
        return
    output = (
        "results/world-pack-compact-benchmark.json"
        if args.kind == "compact"
        else "results/world-pack-benchmark.json"
    )
    Path(output).write_text(
        json.dumps(
            {
                "scope": "fixed native110 incoming Q; eight local colors only; no DAT/apply/search/integration; not complete sweeps or substeps",
                "samples": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
