"""Nsight Systems kernel duration trace; profiler timings are diagnostic only."""

import argparse
from pathlib import Path
import torch
from throughput import Work, CONFIGS, compile_set, graph

p = argparse.ArgumentParser(__doc__)
p.add_argument("input", type=Path)
p.add_argument("--config", default="base")
p.add_argument("--method", default="split")
p.add_argument("--repeats", type=int, default=30)
a = p.parse_args()
w = Work(a.input)
k = compile_set(w.n, CONFIGS[a.config], [a.method])
run = w.runner(k, a.method)


def call():
    w.reset()
    run()


g = graph(call)
for _ in range(20):
    g.replay()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(a.repeats):
    g.replay()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
