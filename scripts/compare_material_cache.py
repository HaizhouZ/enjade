"""Alternating complete runtime cache ablation from exactly one saved device state."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.tile_worlds import make_world_stage


def run(
    worlds,
    repeats,
    kind="cache",
    frame=110,
    baseline_source=None,
    material_baseline="native",
    assembly_full=False,
):
    model = Model.load("data/original-grasp-v3/model.npz")
    native = Path(
        "/home/harper/Documents/moto_sim/build/newton_dat_soft_gripper_2026-09-24/color_0/all-particles.npz"
    )
    with np.load(native) as data:
        q, v = data["q"][frame - 1].copy(), data["v"][frame - 1].copy()
    with np.load("data/original-grasp-v3/motion.npz") as data:
        group, targets = data["group"], data["targets"]
    goal = model.rest.copy()
    for side in (1, 2):
        goal[group == side] += targets[frame, side - 1] - targets[0, side - 1]
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=1 / 480,
        sweeps=50,
        pipeline="assembly" if kind in ("assembly", "bound", "serial") else "split",
        sparse_apply=kind in ("sparse", "sparse_access"),
        dat_fused=kind in ("dat_fusion", "full"),
        search_reuse=kind
        in (
            "collision",
            "dat",
            "local_search",
            "engineering",
            "access",
            "rest",
            "positions",
            "memory",
            "contiguous",
            "local_access",
            "sparse_access",
            "pipeline",
            "neighborhood",
            "deferred_neighborhood",
            "offsets",
            "cooperative",
            "stream",
            "assembly",
            "bound",
            "serial",
            "contact_serial",
            "symmetric",
            "four",
            "four_symmetric",
            "linearized",
            "element_assembly",
            "local",
            "history",
            "dat_fusion",
            "full",
        ),
        local_dat=kind
        in (
            "collision",
            "dat",
            "local_search",
            "engineering",
            "access",
            "rest",
            "positions",
            "memory",
            "contiguous",
            "local_access",
            "sparse_access",
            "pipeline",
            "neighborhood",
            "deferred_neighborhood",
            "offsets",
            "cooperative",
            "stream",
            "assembly",
            "bound",
            "serial",
            "contact_serial",
            "symmetric",
            "four",
            "four_symmetric",
            "linearized",
            "element_assembly",
            "local",
            "history",
            "dat_fusion",
            "full",
        ),
    )
    if kind in ("assembly", "bound", "serial"):
        # Allocate optional tet storage, but preserve the original warm-step map.
        for group, _, stages, _ in sim.groups:
            w = group[0]
            extent = max(
                int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
            )
            stages["local"] = make_world_stage(
                len(group),
                w.n,
                w.ni,
                w.nf,
                w.cap,
                w.cap,
                "local",
                vertices=16,
                blocks=max((extent + 15) // 16, (w.n + 127) // 128),
                prepared=True,
                inferred=True,
                contracted_bending=True,
                contiguous=True,
                reuse_indices=True,
            )
    for w in sim.worlds:
        w.args[2].copy_(device(q))
        w.velocity.copy_(device(v))
        w.set_targets(goal)
        w.state("drive")
    sim.enable_graph()
    sim.step()
    tensors = []
    for w in sim.worlds:
        tensors += w.args + [
            w.velocity,
            w.count,
            w.keys,
            w.oldkeys,
            w.oldnormals,
            w.oldlam,
            w.oldk,
            w.oldcount,
            w.degrees,
            w.cursor,
            w.history_table,
        ]
    if kind in ("linearized", "element_assembly"):

        def keep(value):
            if isinstance(value, torch.Tensor):
                tensors.append(value)
            elif isinstance(value, dict):
                for item in value.values():
                    keep(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    keep(item)

        for batch in sim.runtime_batches:
            keep(batch.storage)
            keep(batch.trees)
            if batch.search_cache is not None:
                keep(vars(batch.search_cache))
    saved = [x.clone() for x in tensors]

    def restore():
        for x, y in zip(tensors, saved):
            x.copy_(y)

    prepared = [b.prepare_material for b in sim.runtime_batches]
    caches = [b.search_cache for b in sim.runtime_batches]
    dat_stages = [stages["dat"] for _, _, stages, _ in sim.groups]
    global_caches = []
    if kind == "local_search":
        import importlib.util
        from importlib import import_module

        source = Path(baseline_source).resolve() / "src" / "vertex_lab"
        spec = importlib.util.spec_from_file_location(
            "vertex_lab_global",
            source / "__init__.py",
            submodule_search_locations=[str(source)],
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules["vertex_lab_global"] = package
        spec.loader.exec_module(package)
        GlobalSearchCache = import_module("vertex_lab_global.search_cache").SearchCache
        global_caches = [
            GlobalSearchCache(b, sim.cache_slack, sim.cache_capacity)
            for b in sim.runtime_batches
        ]
    graphs = {}
    graph_owners = []
    for enabled in (False, True):
        if kind in ("dat_fusion", "full", "sparse_access"):
            sim.dat_fused = enabled and kind != "sparse_access"
            from vertex_lab.tile_runtime import make_contacts

            for batch in sim.runtime_batches:
                w = batch.worlds[0]
                batch.contacts = {
                    mode: make_contacts(
                        w.n,
                        w.ni,
                        w.nf,
                        w.cap,
                        mode,
                        worlds=batch.size,
                        membership=enabled,
                    )
                    for mode in ("clear", "history", "prefix", "scatter")
                }
        sim.fused_history = kind in (
            "access",
            "rest",
            "positions",
            "memory",
            "contiguous",
            "local_access",
            "sparse_access",
            "pipeline",
            "neighborhood",
            "deferred_neighborhood",
            "offsets",
            "cooperative",
            "stream",
            "assembly",
            "bound",
            "serial",
            "contact_serial",
            "symmetric",
            "four",
            "four_symmetric",
            "linearized",
            "element_assembly",
        ) or (enabled and kind in ("engineering", "history", "full"))
        if kind == "local_search":
            for batch, local, global_ in zip(
                sim.runtime_batches, caches, global_caches
            ):
                batch.search_cache = local if enabled else global_
        if kind in ("assembly", "bound", "serial"):
            from vertex_lab.tile_material_state import make_material_state

            for batch in sim.runtime_batches:
                w = batch.worlds[0]
                batch.material_state = make_material_state(
                    batch.size,
                    w.n,
                    w.ni,
                    w.nf,
                    len(w.model.data["tri_indices"]),
                    len(w.model.data["edge_indices"]),
                    nz=len(w.model.data["tet_indices"])
                    if enabled or kind in ("bound", "serial")
                    else 0,
                )
        for batch, prepare in zip(sim.runtime_batches, prepared):
            batch.prepare_material = (
                prepare if enabled or kind != "cache" else lambda: None
            )
        if kind in ("collision", "dat"):
            for batch, cache in zip(sim.runtime_batches, caches):
                batch.search_cache = cache if enabled or kind == "dat" else None
            for (group, _, stages, _), cached_dat in zip(sim.groups, dat_stages):
                w = group[0]
                stages["dat"] = (
                    cached_dat
                    if enabled
                    else make_world_stage(
                        len(group), w.n, w.ni, w.nf, w.cap, w.cap, "dat"
                    )
                )
        for group, args, stages, nc in sim.groups:
            w = group[0]
            stages["local"] = make_world_stage(
                len(group),
                w.n,
                w.ni,
                w.nf,
                w.cap,
                w.cap,
                "local",
                blocks=w.blocks,
                prepared=enabled or kind != "cache",
                sparse=enabled if kind == "sparse" else False,
                color_capacity=w.blocks * 40,
            )
            if kind in (
                "access",
                "rest",
                "positions",
                "memory",
                "contiguous",
                "local_access",
                "sparse_access",
                "pipeline",
                "neighborhood",
                "deferred_neighborhood",
                "offsets",
                "cooperative",
                "stream",
                "assembly",
                "bound",
                "serial",
                "contact_serial",
                "symmetric",
                "four",
                "four_symmetric",
                "linearized",
                "element_assembly",
            ) or (enabled and kind in ("engineering", "local", "full")):
                extent = max(
                    int(np.bincount(w.model.data["particle_colors"]).max())
                    for w in group
                )
                row = (
                    128
                    if enabled and kind == "serial"
                    else 32
                    if enabled and kind in ("four", "four_symmetric")
                    else 16
                )
                jobs = max((extent + row - 1) // row, (w.n + row * 8 - 1) // (row * 8))
                stages["local"] = make_world_stage(
                    len(group),
                    w.n,
                    w.ni,
                    w.nf,
                    w.cap,
                    w.cap,
                    "local",
                    vertices=row,
                    adjacency=1
                    if enabled and kind == "serial"
                    else 4
                    if enabled and kind in ("four", "four_symmetric")
                    else 8,
                    serial_contacts=enabled and kind == "contact_serial",
                    symmetric=enabled and kind in ("symmetric", "four_symmetric"),
                    blocks=jobs,
                    prepared=True,
                    inferred=True,
                    contracted_bending=True,
                    reuse_indices=(
                        enabled and kind in ("access", "memory", "local_access")
                    )
                    or kind
                    in (
                        "rest",
                        "positions",
                        "contiguous",
                        "sparse_access",
                        "pipeline",
                        "neighborhood",
                        "deferred_neighborhood",
                        "offsets",
                        "cooperative",
                        "stream",
                        "assembly",
                        "bound",
                        "serial",
                        "contact_serial",
                        "symmetric",
                        "four",
                        "four_symmetric",
                        "linearized",
                        "element_assembly",
                    ),
                    contiguous=kind
                    in (
                        "sparse_access",
                        "pipeline",
                        "neighborhood",
                        "deferred_neighborhood",
                        "offsets",
                        "cooperative",
                        "stream",
                        "assembly",
                        "bound",
                        "serial",
                        "contact_serial",
                        "symmetric",
                        "four",
                        "four_symmetric",
                        "linearized",
                        "element_assembly",
                    )
                    or (enabled and kind in ("contiguous", "local_access")),
                    sparse=enabled and kind == "sparse_access",
                    color_capacity=w.blocks * 40,
                    compact_assembly=(enabled and kind == "assembly")
                    or kind in ("bound", "serial"),
                    bind_assembly=(enabled and kind == "bound") or kind == "serial",
                    static_layout=tuple(int(x) for x in w.header)
                    if (kind == "offsets" and enabled)
                    or kind
                    in (
                        "assembly",
                        "bound",
                        "serial",
                        "contact_serial",
                        "symmetric",
                        "four",
                        "four_symmetric",
                        "linearized",
                        "element_assembly",
                    )
                    else None,
                )
            if (kind in ("rest", "memory") and enabled) or kind == "positions":
                from vertex_lab.local_access import RestLocal

                stages["local"] = RestLocal(
                    group, positions=enabled and kind in ("positions", "memory")
                )
                if enabled and kind in ("positions", "memory"):
                    stages["apply"] = stages["local"].apply
                    stages["prediction_apply"] = stages["local"].apply
                stages["local_prepare"] = stages["local"].prepare
            if kind in ("sparse", "sparse_access"):
                stages["apply"] = make_world_stage(
                    len(group),
                    w.n,
                    w.ni,
                    w.nf,
                    w.cap,
                    w.cap,
                    "apply",
                    blocks=w.blocks,
                    prepared=True,
                    sparse=enabled,
                    color_capacity=w.blocks * 40,
                )
        if kind in ("pipeline", "deferred_neighborhood") and enabled:
            from vertex_lab.deferred_apply import DeferredSweep

            for group, _, stages, _ in sim.groups:
                stages["sweep"] = DeferredSweep(
                    group,
                    stages["dat"],
                    stages["apply"],
                    neighborhood=kind == "deferred_neighborhood",
                )
        if kind == "neighborhood" and enabled:
            from vertex_lab.material_neighborhood import NeighborhoodLocal

            for group, _, stages, _ in sim.groups:
                stages["local"] = NeighborhoodLocal(group)
        if kind == "cooperative" and enabled:
            from vertex_lab.cooperative_sweep import CooperativeSweep

            for group, _, stages, _ in sim.groups:
                stages["sweep"] = CooperativeSweep(group)
        if kind == "element_assembly":
            from vertex_lab.element_assembly import ElementAssembly, FullElementAssembly
            from vertex_lab.linearized_material import LinearizedLocal

            for group, _, stages, _ in sim.groups:
                if enabled or material_baseline == "linearized":
                    stages["local"] = (
                        (
                            FullElementAssembly(group)
                            if assembly_full
                            else ElementAssembly(group)
                        )
                        if enabled
                        else LinearizedLocal(group, compact=True)
                    )
                    stages["sweep_prepare"] = stages["local"].prepare
        if kind == "linearized" and enabled:
            from vertex_lab.linearized_material import LinearizedLocal

            for group, _, stages, _ in sim.groups:
                stages["local"] = LinearizedLocal(group, compact=True)
                stages["sweep_prepare"] = stages["local"].prepare
        if kind == "stream" and enabled:
            from vertex_lab.material_stream import StreamLocal

            for group, _, stages, _ in sim.groups:
                stages["local"] = StreamLocal(group)
        graph_owners.extend(stages["local"] for _, _, stages, _ in sim.groups)
        restore()
        sim.enable_graph()
        graphs[enabled] = sim.graph

    class Timed:
        def __init__(self, g):
            self.g = g
            self.begin = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)

        def replay(self):
            self.begin.record()
            self.g.replay()
            self.end.record()

    timed = {k: Timed(g) for k, g in graphs.items()}
    samples = {k: [] for k in graphs}
    outputs = {k: [] for k in graphs}
    counts = {k: [] for k in graphs}
    for sample in range(repeats + 3):
        for enabled in (False, True) if sample % 2 == 0 else (True, False):
            restore()
            torch.cuda.synchronize()
            sim.graph = timed[enabled]
            start = time.perf_counter()
            for w in sim.worlds:
                w.state("drive")
            sim.step()
            complete = (time.perf_counter() - start) * 1000
            gpu = timed[enabled].begin.elapsed_time(timed[enabled].end)
            if sample >= 3:
                samples[enabled].append([complete, gpu])
                outputs[enabled].append(np.stack([w.positions() for w in sim.worlds]))
                counts[enabled].append([w.count.cpu().tolist() for w in sim.worlds])
    result = dict(
        worlds=worlds,
        frame=frame,
        sweeps=50,
        repeats=repeats,
        ablation=kind,
        scope="Alternating order; exact same saved q/v, packed inputs and contact history restored before each complete step. Same packed allocation for both; cache ablation omits prior preparation in its uncached graph; sparse ablation retains common endpoint-list rebuilding in both variants. Status/root assignment, graph submission, completion and health readback included; restoration/render excluded. Collision ablation compares original search/DAT with conservative search reuse and prepared DAT geometry; DAT ablation holds reused search fixed; local_search compares checkpoint whole-world caching with dirty-feature caching using the same core and saved state. Engineering ablation compares original local/dual-history scheduling against inferred local tiles, contracted bending and fused dual-history; local/history modes isolate each. Access compares contracted to indexed; rest compares indexed to soa including preparation; positions compares soa to component-major positions including publication; memory compares contracted to the combined layout. Contiguous compares indexed striped to indexed contiguous; local_access compares contracted to indexed contiguous. Sparse_access compares dense to sparse on indexed contiguous, charging endpoint membership only to the sparse graph. Pipeline compares the adopted split path to two-bank deferred apply with final canonical publication. Neighborhood stages only material positions in shared storage; deferred_neighborhood combines both. Offsets specializes packed-field addresses, leaving all physical values live. Cooperative executes all colors with supported grid barriers and a checked residency limit. Stream evaluates material corners in element order into component-major per-color scratch before the original local contact/inertia solve. Assembly compares offset-specialized baseline to direct bending plus prepared tet invariants; bound compares that assembly to explicit scalar binding. Serial compares bound to complete per-vertex incidence accumulation; contact_serial compares offset baseline to per-vertex contact accumulation only. Symmetric stores six Hessian entries; four groups32 vertices with four incidence accumulators; four_symmetric combines both, each against offset baseline. Numerical scatter also measured within repeated baseline runs.",
    )
    for enabled in graphs:
        a = np.array(samples[enabled])
        o = np.array(outputs[enabled])
        result[
            ("sparse" if enabled else "dense")
            if kind == "sparse"
            else ("cached" if enabled else "uncached")
        ] = dict(
            complete_ms=dict(
                zip(
                    ("p50", "p95", "p99"),
                    map(float, np.percentile(a[:, 0], (50, 95, 99))),
                )
            ),
            gpu_ms_p50=float(np.median(a[:, 1])),
            world_substeps_per_second=worlds * 1000 / float(np.median(a[:, 0])),
            max_repeat_position_spread_m=float((o.max(0) - o.min(0)).max()),
            counts=counts[enabled],
            samples_ms=samples[enabled],
        )
    old, new = np.array(outputs[False]), np.array(outputs[True])
    result["max_paired_position_difference_m"] = float(abs(old - new).max())
    result["median_paired_complete_saving_ms"] = float(
        np.median(np.array(samples[False])[:, 0] - np.array(samples[True])[:, 0])
    )
    if kind in ("linearized", "element_assembly"):
        result["material_baseline"] = material_baseline
        result["assembly_storage"] = "full" if assembly_full else "diagonal"
        result["scope"] += (
            " Sweep-linearized materials are a changed iteration relative to native VBD. Element assembly preserves the previous linearized equation, with different reduction order. All preparation, original current contacts and per-color DAT are timed. Native baseline uses offset specialization; material_baseline identifies any linearized baseline. Search/BVH buffers are restored as well as state/history. No identical-trajectory claim."
        )
        result["extra_bytes"] = sum(
            stages["local"].bytes for _, _, stages, _ in sim.groups
        )
        result["plan_seconds"] = sum(
            stages["local"].plan_seconds for _, _, stages, _ in sim.groups
        )
        result["setup_seconds"] = sum(
            stages["local"].setup_seconds for _, _, stages, _ in sim.groups
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", nargs="+", type=int, default=[1, 8])
    p.add_argument(
        "--material-baseline", choices=("native", "linearized"), default="native"
    )
    p.add_argument("--assembly-full", action="store_true")
    p.add_argument("--frame", type=int, default=110)
    p.add_argument(
        "--baseline-source", type=Path, default=Path("/tmp/vertex_lab_global_cache")
    )
    p.add_argument("--repeats", type=int, default=21)
    p.add_argument(
        "--kind",
        choices=[
            "cache",
            "sparse",
            "collision",
            "dat",
            "local_search",
            "engineering",
            "access",
            "rest",
            "positions",
            "memory",
            "contiguous",
            "local_access",
            "sparse_access",
            "pipeline",
            "neighborhood",
            "deferred_neighborhood",
            "offsets",
            "cooperative",
            "stream",
            "assembly",
            "bound",
            "serial",
            "contact_serial",
            "symmetric",
            "four",
            "four_symmetric",
            "linearized",
            "element_assembly",
            "local",
            "history",
            "dat_fusion",
            "full",
        ],
        default="cache",
    )
    p.add_argument(
        "--output", type=Path, default=Path("results/material-cache-paired.json")
    )
    a = p.parse_args()
    rows = []
    for n in a.worlds:
        rows.append(
            run(
                n,
                a.repeats,
                a.kind,
                a.frame,
                a.baseline_source,
                a.material_baseline,
                a.assembly_full,
            )
        )
        a.output.write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(rows[-1]), flush=True)
