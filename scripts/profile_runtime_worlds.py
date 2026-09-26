"""Instrument matched complete substeps; report uninstrumented latency separately."""

import argparse
import json
from pathlib import Path
import sys
import os
import time
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(
    0,
    str(
        Path(os.environ.get("VERTEX_LAB_SOURCE", Path(__file__).resolve().parents[1]))
        / "src"
    ),
)
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from benchmark_inplace import save_state


def run(a):
    if a.sample_sweep is not None and not 0 <= a.sample_sweep < a.sweeps:
        raise ValueError("Sample sweep must be within the original step budget")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    model = Model.load(a.scene / "model.npz")
    with np.load(a.native / "all-particles.npz") as data:
        q = data["q"][a.frame - 1].copy()
        v = data["v"][a.frame - 1].copy()
    with np.load(a.scene / "motion.npz") as data:
        group = data["group"]
        targets = data["targets"]
    goal = model.rest.copy()
    for side in (1, 2):
        goal[group == side] += targets[a.frame, side - 1] - targets[0, side - 1]
    rows = []
    for worlds in a.worlds:
        setup_begin = time.perf_counter()
        s = Simulation(
            [model.clone() for _ in range(worlds)],
            dt=1 / 480,
            sweeps=a.sweeps,
            search_reuse=a.search_reuse,
            local_dat=a.local_dat,
            cache_slack=a.cache_slack,
            local_schedule=a.local_schedule,
            fused_history=a.fused_history,
            pipeline=a.pipeline,
            **({"sparse_apply": True} if a.sparse_apply else {}),
        )
        if a.interleave_queries:
            from check_query_layout import select_query_layout

            select_query_layout(s)
        for w in s.worlds:
            w.args[2].copy_(device(q))
            w.velocity.copy_(device(v))
            w.set_targets(goal)
            w.state("drive")
        s.enable_graph()
        s.step()
        setup_seconds = time.perf_counter() - setup_begin
        restore = save_state(s)
        print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
        last_begin = {}

        def measure(graph):
            samples = []
            for _ in range(a.repeats):
                restore()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
                last_begin["event"] = start
            last_begin["samples_ms"] = samples
            return float(np.median(samples))

        warm_q = np.stack([w.positions() for w in s.worlds])
        warm_v = np.stack([w.velocity.cpu().numpy() for w in s.worlds])
        base = measure(s.graph)
        base_samples = last_begin["samples_ms"]
        if a.nsight:
            restore()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            s.graph.replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        complete_samples = []
        paired_gpu_samples = []
        original_graph = s.graph

        class TimedGraph:
            def __init__(self):
                self.start = torch.cuda.Event(enable_timing=True)
                self.end = torch.cuda.Event(enable_timing=True)

            def replay(self):
                self.start.record()
                original_graph.replay()
                self.end.record()

        timed_graph = TimedGraph()
        s.graph = timed_graph
        for _ in range(a.repeats):
            restore()
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for w in s.worlds:
                w.state("drive")
            s.step()
            complete_samples.append((time.perf_counter() - begin) * 1000)
            paired_gpu_samples.append(timed_graph.start.elapsed_time(timed_graph.end))
        s.graph = original_graph
        # Save compact numerical endpoints alongside timings for paired audits.
        np.savez_compressed(
            a.output.with_name(a.output.stem + f"-w{worlds}-state.npz"),
            warm_q=warm_q,
            warm_v=warm_v,
            end_q=np.stack([w.positions() for w in s.worlds]),
            end_v=np.stack([w.velocity.cpu().numpy() for w in s.worlds]),
            counts=np.stack([w.count.cpu().numpy() for w in s.worlds]),
        )
        complete = float(np.median(complete_samples))
        events = []
        selected = {"sweep": -1}

        def wrap(name, fn):
            def call(*args, **kw):
                if a.sample_sweep is not None and selected["sweep"] != a.sample_sweep:
                    return fn(*args, **kw)
                start = torch.cuda.Event(enable_timing=True, external=True)
                end = torch.cuda.Event(enable_timing=True, external=True)
                start.record()
                fn(*args, **kw)
                end.record()
                events.append((name, start, end))

            return call

        owners = getattr(s, "runtime_batches", s.worlds)
        for w in owners:
            if a.sample_sweep is not None:
                if len(owners) != 1:
                    raise ValueError("Sampled profiling requires one compatible batch")
                original_refresh = w.refresh

                def sampled_refresh(first=False, predict=False):
                    if predict:
                        selected["sweep"] = -1
                    elif first:
                        selected["sweep"] = 0
                    else:
                        selected["sweep"] += 1
                    return original_refresh(first=first, predict=predict)

                w.refresh = sampled_refresh
            if hasattr(w, "prepare_material"):
                w.prepare_material = wrap(
                    "material prior preparation", w.prepare_material
                )
            w.state = wrap("integration/reference", w.state)
            w.trees = [
                (
                    nodes,
                    bounds,
                    [(wrap("BVH refit", fn), ids) for fn, ids in refits],
                    wrap("BVH query", query),
                )
                for nodes, bounds, refits, query in w.trees
            ]
            if getattr(w, "search_cache", None) is not None:
                cache = w.search_cache
                cache.guards = {
                    key: wrap("search coverage", fn) for key, fn in cache.guards.items()
                }
                cache.commit = wrap("search cache commit", cache.commit)
                cache.trees = [
                    (parent, wrap("BVH grow", grow), wrap("cached discovery", query))
                    for parent, grow, query in cache.trees
                ]
                cache.emit = wrap("cached narrow phase", cache.emit)
            if w.plane_detector is not None:
                w.plane_detector = wrap("plane query", w.plane_detector)
            contact_name = "contacts" if hasattr(w, "contacts") else "contact_kernels"
            setattr(
                w,
                contact_name,
                {
                    key: wrap(
                        "history lookup" if key == "history" else "contact CSR", fn
                    )
                    for key, fn in getattr(w, contact_name).items()
                },
            )
            if s.fused_history:
                w.finish_kernel = wrap("dual/history snapshot", w.finish_kernel)
                w.history_index = wrap("history index", w.history_index)
            else:
                w.snapshot_history = wrap("history snapshot/index", w.snapshot_history)
            w.health = wrap("health", w.health)
        for _, _, stages, _ in s.groups:
            if a.pipeline == "compact2":
                local = stages["local"]
                original_run = local._run

                def make_run(fn):
                    def call(name, color=0):
                        return wrap("compact " + name, fn)(name, color)

                    return call

                local._run = make_run(original_run)
            for key in list(stages):
                stages[key] = wrap("solver " + key, stages[key])
        restore()
        torch.cuda.synchronize()
        profiled = torch.cuda.CUDAGraph()
        with torch.cuda.graph(profiled):
            s._advance()
        instrumented = measure(profiled)
        sums = defaultdict(float)
        counts = defaultdict(int)
        for name, start, end in events:
            sums[name] += start.elapsed_time(end)
            counts[name] += 1
        timeline = [
            dict(
                stage=name,
                start_us=last_begin["event"].elapsed_time(start) * 1000,
                duration_us=start.elapsed_time(end) * 1000,
            )
            for name, start, end in events
        ]
        a.output.with_name(a.output.stem + f"-w{worlds}-timeline.json").write_text(
            json.dumps(timeline, indent=2) + "\n"
        )
        rows.append(
            dict(
                worlds=worlds,
                pipeline=a.pipeline,
                frame=a.frame,
                search_reuse=a.search_reuse,
                local_dat=a.local_dat,
                local_schedule=a.local_schedule,
                fused_history=a.fused_history,
                cache_slack=a.cache_slack,
                cache=[
                    dict(
                        control=b.search_cache.control.cpu().tolist(),
                        bytes=b.search_cache.bytes,
                    )
                    for b in s.runtime_batches
                    if b.search_cache is not None
                ],
                sweeps=s.sweeps,
                base_gpu_ms=base,
                base_gpu_samples_ms=base_samples,
                paired_gpu_ms=float(np.median(paired_gpu_samples)),
                paired_gpu_samples_ms=paired_gpu_samples,
                complete_step_ms=complete,
                complete_step_samples_ms=complete_samples,
                complete_step_percentiles_ms=dict(
                    zip(
                        ("p50", "p95", "p99"),
                        map(float, np.percentile(complete_samples, (50, 95, 99))),
                    )
                ),
                setup_warm_capture_seconds=setup_seconds,
                complete_world_substeps_per_second=worlds * 1000 / complete,
                instrumented_gpu_ms=instrumented,
                instrumented_gpu_samples_ms=last_begin["samples_ms"],
                stage_replay_gpu_ms=last_begin["samples_ms"][-1],
                overhead_ratio=instrumented / base,
                stage_ms=dict(sums),
                stage_dispatches=dict(counts),
                sampled_sweep=a.sample_sweep,
                scope=f"Same frame{a.frame - 1} native incoming q/v with original frame{a.frame} roots, one warm substep then restored matched state. Complete step includes root assignment, graph submission, status reset, device completion and health readback; excludes state restoration, target construction/upload and rendering. CUDA events add overhead. Stage sums from final instrumented replay, not normal production latency. Sampled-sweep selection, when set, reports only that zero-based sweep; do not treat it as a complete-step stage total.",
            )
        )
        print(json.dumps(rows[-1]), flush=True)
        a.output.write_text(json.dumps(rows, indent=2) + "\n")
        print("VERTEX_GPU_EXECUTION_END", flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--scene", type=Path, default=Path("data/original-grasp-v3"))
    p.add_argument(
        "--native",
        type=Path,
        default=Path("data/native-probes"),
    )
    p.add_argument("--worlds", type=int, nargs="+", default=[8])
    p.add_argument("--pipeline", choices=("compact2", "split"), default="compact2")
    p.add_argument("--nsight", action="store_true")
    p.add_argument(
        "--local-schedule",
        choices=[
            "original",
            "tiled",
            "contracted",
            "indexed",
            "soa",
            "positions",
            "contiguous",
        ],
        default="contiguous",
    )
    p.add_argument(
        "--fused-history", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--frame", type=int, default=110)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--sweeps", type=int, default=50)
    p.add_argument("--sample-sweep", type=int)
    p.add_argument("--search-reuse", action="store_true")
    p.add_argument("--local-dat", action="store_true")
    p.add_argument("--cache-slack", type=float, default=0.001)
    p.add_argument("--sparse-apply", action="store_true")
    p.add_argument("--interleave-queries", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
