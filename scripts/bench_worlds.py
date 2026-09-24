# ruff: noqa: E402
"""Independent-world throughput. Captured states, not evolving simulations."""

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from vertex_lab.tile_worlds import make_world_stage
from vertex_lab.tile_sweep import make_staged
from throughput import graph, measure_graphs
from bench_staged import statistics


class Worlds:
    def __init__(self, scenes, group_size=8):
        self.scenes = scenes
        self.count = len(scenes)
        self.n = len(scenes[0]["reference"])
        self.nc = int(scenes[0]["particle_colors"].max()) + 1
        assert self.nc == 8
        for a in scenes:
            assert len(a["reference"]) == self.n
            assert int(a["particle_colors"].max()) + 1 == self.nc
            assert np.bincount(a["particle_colors"]).max() <= 24 * 40
            np.testing.assert_array_equal(a["trace_q"][0], a["reference"])
        packed = [pack(a) for a in scenes]
        self.ni = max(len(i) for i, _ in packed)
        self.nf = max(len(f) for _, f in packed)
        self.nk = max(len(a["contact_lam"]) for a in scenes)
        self.nd = max(len(a["dat_candidates"]) for a in scenes)

        def to(x):
            return torch.as_tensor(np.array(x), device="cuda")

        self.args = [
            to([np.pad(i, (0, self.ni - len(i))) for i, _ in packed]),
            to([np.pad(f, (0, self.nf - len(f))) for _, f in packed]),
            to([a["reference"] for a in scenes]),
            torch.zeros((self.count, self.n, 3), device="cuda"),
            torch.ones((self.count, self.n), device="cuda"),
            to(
                [
                    np.pad(
                        a["contact_lam"], ((0, self.nk - len(a["contact_lam"])), (0, 0))
                    )
                    for a in scenes
                ]
            ),
            to(
                [
                    np.pad(
                        a["contact_params"][:, 0], (0, self.nk - len(a["contact_lam"]))
                    )
                    for a in scenes
                ]
            ),
        ]
        self.initial = {i: self.args[i].clone() for i in (2, 5, 6)}
        self.views = [[v[w] for v in self.args] for w in range(self.count)]
        # These ABI placeholders are unused by a non-traced direct fused kernel.
        self.extra = [
            torch.zeros((24, 1), dtype=torch.int32, device="cuda"),
            torch.zeros(24, dtype=torch.int32, device="cuda"),
            torch.zeros((24, self.n), dtype=torch.int32, device="cuda"),
            torch.empty((8, self.n, 10), device="cuda"),
            torch.empty((self.n, 12), device="cuda"),
            torch.empty((self.nk * 4, 4), dtype=torch.int32, device="cuda"),
        ]
        for i in (2, 3, 4, 5, 6):
            assert len({v[i].data_ptr() for v in self.views}) == self.count
        self.streams = [torch.cuda.Stream() for _ in scenes]
        self.fused = make_staged(self.n)
        self.stages = {
            s: make_world_stage(
                self.count, self.n, self.ni, self.nf, self.nk, self.nd, s
            )
            for s in ("local", "dat", "apply", "dual")
        }

        self.groups = []
        for start in range(0, self.count, group_size):
            stop = min(start + group_size, self.count)
            args = [v[start:stop] for v in self.args]
            stages = {
                stage: make_world_stage(
                    stop - start, self.n, self.ni, self.nf, self.nk, self.nd, stage
                )
                for stage in ("local", "dat", "apply", "dual")
            }
            self.groups.append((args, stages))

    def reset(self):
        for i, x in self.initial.items():
            self.args[i].copy_(x)
        self.args[3].zero_()
        self.args[4].fill_(1)

    def serial(self):
        for args in self.views:
            self.fused(*args, *self.extra, 0)

    def streams_fused(self):
        root = torch.cuda.current_stream()
        for stream, args in zip(self.streams, self.views):
            stream.wait_stream(root)
            with torch.cuda.stream(stream):
                self.fused(*args, *self.extra, 0)
        for stream in self.streams:
            root.wait_stream(stream)

    def batched(self):
        for c in range(self.nc):
            for name in ("local", "dat", "apply"):
                self.stages[name](*self.args, c)
        self.stages["dual"](*self.args, 0)

    def grouped(self):
        for args, stages in self.groups:
            for c in range(self.nc):
                for name in ("local", "dat", "apply"):
                    stages[name](*args, c)
            stages["dual"](*args, 0)

    def validate(self, runner, colors=False):
        self.reset()
        color_errors = []
        if colors:
            for c in range(self.nc):
                for name in ("local", "dat", "apply"):
                    self.stages[name](*self.args, c)
                out = [x.cpu().numpy() for x in self.args[2:5]]
                for w, a in enumerate(self.scenes):
                    for i, key, tol in [
                        (0, "trace_qout", 1e-7),
                        (1, "trace_dout", 1e-7),
                        (2, "trace_t", 5e-6),
                    ]:
                        np.testing.assert_allclose(
                            out[i][w], a[key][c], atol=tol, rtol=0
                        )
                    np.testing.assert_array_equal(out[2][w] < 1, a["trace_t"][c] < 1)
                    color_errors.append(
                        float(abs(out[0][w] - a["trace_qout"][c]).max())
                    )
            self.stages["dual"](*self.args, 0)
        else:
            runner()
        arrays = [x.cpu().numpy() for x in self.args[2:]]
        maxima = {}
        for w, a in enumerate(self.scenes):
            for i, key, target, tol in [
                (0, "q", a["trace_qout"][-1], 1e-7),
                (1, "d", a["trace_dout"][-1], 1e-7),
                (2, "t", a["trace_t"][-1], 5e-6),
                (3, "lam", a["dual_lam"], 1e-5),
                (4, "k", a["dual_k"], 1e-4),
            ]:
                actual = arrays[i][w]
                if i >= 3:
                    actual = actual[: len(target)]
                np.testing.assert_allclose(actual, target, atol=tol, rtol=0)
                maxima[key] = max(
                    maxima.get(key, 0), float(abs(actual - target).max(initial=0))
                )
            np.testing.assert_array_equal(arrays[2][w] < 1, a["trace_t"][-1] < 1)
        return dict(
            worlds=self.count,
            maxima=maxima,
            color_states=len(color_errors),
            max_color_q_m=max(color_errors, default=0),
        )

    def memory_bytes(self):
        return dict(
            inputs_state=sum(x.numel() * x.element_size() for x in self.args),
            reset_copies=sum(
                x.numel() * x.element_size() for x in self.initial.values()
            ),
            unused_abi_scratch=sum(x.numel() * x.element_size() for x in self.extra),
        )


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    scenes = [dict(np.load(p)) for p in a.inputs]
    # Different counts and geometry expose cross-world indexing/aliasing errors.
    mixed = Worlds(scenes[::-1], group_size=2)
    checks = {"heterogeneous": mixed.validate(mixed.batched, colors=True)}
    for name in ("serial", "streams_fused", "grouped"):
        checks["heterogeneous_" + name] = mixed.validate(getattr(mixed, name))
    del mixed
    gc.collect()
    summary = dict(
        samples=a.samples,
        group_size=8,
        scope="Independent mutable worlds, homogeneous copies of the chosen real state for scaling. One preserved sweep per world. No collision refresh or dynamic-step claim.",
        validation=checks,
        rows=[],
    )
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    for count in a.worlds:
        start = time.perf_counter()
        w = Worlds([scenes[a.scene]] * count)
        prep = time.perf_counter() - start
        rows = {}
        graphs = {}
        for name in ("serial", "streams_fused", "batched", "grouped"):
            runner = getattr(w, name)
            rows[name] = w.validate(runner)
            w.reset()
            graphs[name] = graph(runner)
        for name, fn in w.stages.items():
            (a.output / f"w{count}-{name}.cu").write_text(fn.get_kernel_source())
        # Same graph plus a device restore: distinguishes operation latency
        # from sustained independent workload throughput including restoration.
        restored = {}
        for name in graphs:
            fn = getattr(w, name)

            def call(fn=fn, w=w):
                w.reset()
                fn()

            restored[name] = graph(call)

        # Warm with independent restored inputs, approximately equal total
        # world work at every batch size; never advance frozen contacts twice.
        def warm(restored=restored, count=count):
            for _ in range(max(4, (512 + count - 1) // count)):
                for g in restored.values():
                    g.replay()
            torch.cuda.synchronize()

        warm()
        core = measure_graphs(graphs, a.samples, {name: w.reset for name in graphs})
        warm()
        sustained = measure_graphs(restored, a.samples)
        stats = statistics(core)
        restats = statistics(sustained)
        row = dict(
            worlds=count,
            validation=rows,
            memory_bytes=w.memory_bytes(),
            preparation_compile_s=prep,
            batch=stats,
            with_restore=restats,
        )
        row["core_world_sweeps_s"] = {
            name: count * 1e6 / v["gpu_us"]["p50"] for name, v in stats.items()
        }
        row["restored_world_sweeps_s"] = {
            name: count * 1e6 / v["gpu_us"]["p50"] for name, v in restats.items()
        }
        summary["rows"].append(row)
        (a.output / f"w{count}-raw.json").write_text(
            json.dumps(dict(core=core, restored=sustained))
        )
        (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
        print("WORLD RESULT", json.dumps(row), flush=True)
        del graphs, restored, w
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--scene", type=int, default=1)
    p.add_argument("--worlds", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--samples", type=int, default=101)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
