# ruff: noqa: E741
"""GPU apply oracle and matched full-substep Nsight comparison; no timing events."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.compact_local import compile_source
from vertex_lab.compact_static_codegen import stage_source
from vertex_lab.compact_runtime_codegen import apply_status, world_major
from vertex_lab.tile_compact_apply import make_compact_apply
from vertex_lab.tile_runtime import make_contacts
from vertex_lab.fields import Field
from benchmark_inplace import save_state


def run(a):
    a.output.parent.mkdir(parents=True, exist_ok=True)
    model = Model.load("data/original-grasp-v3/model.npz")
    with np.load("data/native-probes/all-particles.npz") as f:
        q, v = f["q"][109].copy(), f["v"][109].copy()
    with np.load("data/original-grasp-v3/motion.npz") as f:
        group, targets = f["group"], f["targets"]
    goal = model.rest.copy()
    for side in (1, 2):
        goal[group == side] += targets[110, side - 1] - targets[0, side - 1]
    sim = Simulation([model.clone() for _ in range(8)], dt=1 / 480, sweeps=50)
    for w in sim.worlds:
        w.set_kinematics(q, v)
        w.set_targets(goal)
        w.state("drive")
    _, args, stages, nc = sim.groups[0]
    batch = sim.runtime_batches[0]
    local = stages["local"]
    sparse = local.kernels["apply"]
    dense = (
        make_compact_apply(8, local.n, local.ni, local.nf, local.layout, sparse=False),
        sparse[1],
    )
    source = stage_source(
        local.plan, local.ni, local.nf, local.cap, local.layout, "apply"
    )
    old, names, _ = compile_source(world_major(apply_status(source, 8), 8))
    legacy = (old, names)
    variants = dict(legacy=legacy, tile_dense=dense, tile_sparse=sparse)
    kernels_dir = a.output.parent / (a.output.stem + "-kernels")
    kernels_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, (kernel, _) in variants.items():
        source = kernel.get_kernel_source()
        (kernels_dir / f"{name}.cu").write_text(source)
        hashes[name] = hashlib.sha256(source.encode()).hexdigest()
    sim.enable_graph()
    sim.step()
    restore = save_state(sim)
    print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)

    def invoke(variant, color):
        kernel, names = variants[variant]
        kernel(*(color if name == "color" else local.values[name] for name in names))

    if a.counters:
        for name in variants:
            restore()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("apply_profile")
            invoke(name, 0)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
        a.output.write_text(
            json.dumps(
                dict(
                    order=list(variants),
                    hashes=hashes,
                    scope="Same saved production state, one color0 apply per variant; isolated Nsight Compute counters, not full-pipeline latency.",
                ),
                indent=2,
            )
            + "\n"
        )
        print("VERTEX_GPU_EXECUTION_END", flush=True)
        return

    checks = []
    torch.manual_seed(42)
    n = local.n
    I = local.values["AllI"]
    F = local.values["AllF"]
    colors = I[
        :, local.layout[Field.particle_colors] : local.layout[Field.particle_colors] + n
    ]
    mask = I[:, local.layout[Field.dat_mask] : local.layout[Field.dat_mask] + n]
    ref = F[
        :, local.layout[Field.reference] : local.layout[Field.reference] + 3 * n
    ].view(8, n, 3)
    Q = local.values["AllQ"].view(8, n, 3)
    D = local.values["AllD"].view(8, n, 3)
    factors = local.values["Factors"]
    keys = ("AllQ", "AllD", "Factors", "Q16", "Error", "Status")
    for color in (-1, 0, nc - 1):
        restore()
        ref.copy_(Q)
        D.copy_(torch.randn_like(D) * 0.001)
        Q.copy_(ref + D)
        local.values["Q16"][:, :, :3].copy_(Q.permute(1, 0, 2))
        local.values["Q16"][:, :, 3].zero_()
        mask.copy_(
            (
                (
                    torch.arange(n, device="cuda")[None, :]
                    + torch.arange(8, device="cuda")[:, None]
                )
                % 19
                == 0
            ).int()
        )
        factors.copy_(torch.where(mask.bool(), torch.rand_like(factors) * 0.8 + 0.2, 1))
        if color >= 0:
            D.add_(torch.randn_like(D) * 0.001 * (colors == color)[:, :, None])
        # DAT membership is deliberately independent of AL contact activation.
        I[:, Field.contact_count].zero_()
        before = {k: local.values[k].clone() for k in keys}
        outputs = {}
        for name in variants:
            for k, value in before.items():
                local.values[k].copy_(value)
            invoke(name, color)
            outputs[name] = {k: local.values[k].clone() for k in keys}
        for name in ("tile_dense", "tile_sparse"):
            delta = {
                k: float(
                    (outputs[name][k].float() - outputs["legacy"][k].float())
                    .abs()
                    .max()
                )
                for k in keys
            }
            assert all(v == 0 for v in delta.values()), (name, color, delta)
            checks.append(dict(variant=name, color=color, max_abs=delta))
    for label, invalid in (
        ("overflow", 70000.0),
        ("infinity", float("inf")),
        ("nan", float("nan")),
    ):
        restore()
        D.zero_()
        ref[7, n - 1, 0] = invalid
        invoke("tile_sparse", -1)
        assert (
            local.values["Error"].item() != 0 and int(local.values["Status"][7, 2]) & 2
        )
        checks.append(dict(invalid=label, vertex=n - 1, world=7, reported=True))
    restore()

    contact_variants = {}
    for member in (False, True):
        contact_variants[member] = {
            mode: make_contacts(
                local.n,
                local.ni,
                local.nf,
                local.cap,
                mode,
                worlds=8,
                membership=member,
            )
            for mode in ("clear", "history", "prefix", "scatter")
        }
    graphs = {}
    for name in variants:
        local.kernels["apply"] = variants[name]
        batch.contacts = contact_variants[name == "tile_sparse"]
        restore()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sim._advance()
        graphs[name] = graph
    endpoints = {}
    for name in (*graphs, "legacy_repeat"):
        graph = graphs["legacy" if name == "legacy_repeat" else name]
        restore()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        endpoints[name] = {
            k: local.values[k].clone()
            for k in ("AllQ", "Q16", "AllD", "Factors", "Status")
        }
        endpoints[name]["velocity"] = batch.velocity.clone()
    comparisons = {}
    for name in ("legacy_repeat", "tile_dense", "tile_sparse"):
        delta = {
            k: float(
                (endpoints[name][k].float() - endpoints["legacy"][k].float())
                .abs()
                .max()
            )
            for k in endpoints[name]
        }
        assert bool(torch.isfinite(endpoints[name]["AllQ"]).all()), name
        assert bool((endpoints[name]["Status"][:, 2] == 0).all()), name
        comparisons[name] = delta
    # Atomic contact queue ordering can differ between independent rollouts.
    # Check the apply map on identical inputs at every color of one real substep.
    actual_checks = []
    local.kernels["apply"] = sparse
    batch.contacts = contact_variants[True]

    def paired_apply(color):
        before = {k: local.values[k].clone() for k in keys}
        invoke("legacy", color)
        expected = {k: local.values[k].clone() for k in keys}
        for k, value in before.items():
            local.values[k].copy_(value)
        invoke("tile_sparse", color)
        differences = {
            k: float((local.values[k].float() - expected[k].float()).abs().max())
            for k in keys
        }
        assert all(v == 0 for v in differences.values()), (color, differences)
        actual_checks.append(differences)

    restore()
    stages["apply"] = lambda *args: paired_apply(args[-1])
    stages["prediction_apply"] = lambda *args: paired_apply(-1)
    try:
        sim._advance()
    finally:
        stages["apply"] = local.apply
        stages["prediction_apply"] = local.prediction_apply
    assert len(actual_checks) == 401
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for iteration in range(a.repeats):
            names = list(graphs) if iteration % 2 == 0 else list(graphs)[::-1]
            for name in names:
                restore()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"runtime/w8/{name}/sample{iteration}")
                graphs[name].replay()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
    finally:
        torch.cuda.cudart().cudaProfilerStop()
    a.output.write_text(
        json.dumps(
            dict(
                checks=checks,
                dynamic_3_substep_comparison=comparisons,
                same_trajectory_apply_calls=len(actual_checks),
                same_trajectory_max_abs={
                    k: max(row[k] for row in actual_checks) for k in keys
                },
                hashes=hashes,
                repeats=a.repeats,
                scope="Same production instance and restored state; original versus dense tile versus sparse tile. Sparse alone includes rebuilding DAT membership in CSR. 8 worlds, 6603 vertices, 8 colors, 50 sweeps. Timings only from Nsight; no CUDA timing events.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(dict(checks=checks, dynamic_3_substep_comparison=comparisons)),
        flush=True,
    )
    print("VERTEX_GPU_EXECUTION_END", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--counters", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
