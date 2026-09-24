"""Optimistic CUDA-graph dependent-dispatch probe, not a universal hardware bound."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tilelang.language.common as T
from vertex_lab.tile_backend import jit


@jit
def increment(worlds: int):
    @T.prim_func
    def main(x: T.Tensor((worlds,), "float32")):
        with T.Kernel(worlds) as w:
            for j in T.Parallel(1):
                x[w] = x[w] + 1.0

    return main


def run():
    rows = []
    for worlds in [1, 8]:
        x = torch.zeros(worlds, device="cuda")
        fn = increment(worlds)
        fn(x)
        for count in [400, 800, 1200, 1600, 2000]:
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(count):
                    fn(x)
            for _ in range(5):
                g.replay()
            samples = []
            for _ in range(31):
                x.zero_()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                g.replay()
                end.record()
                end.synchronize()
                assert bool((x == count).all())
                samples.append(start.elapsed_time(end))
            rows.append(
                dict(
                    worlds=worlds,
                    dispatches=count,
                    p50_ms=float(np.median(samples)),
                    p95_ms=float(np.percentile(samples, 95)),
                )
            )
    print(json.dumps(rows, indent=2))
    Path("results/dispatch-chain.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    run()
