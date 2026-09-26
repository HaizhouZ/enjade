"""GPU-only local probe: resources and captured kernel latency, not simulation rate."""

import atexit
import os
import signal
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from check_inplace_gpu import load_fixture
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.tile_backend import kernel_resources

p = argparse.ArgumentParser()
p.add_argument("--worlds", type=int, default=8)
p.add_argument("--tag", default="current")
p.add_argument("--pause-pid", type=int)
p.add_argument(
    "--pipelines", nargs="+", default=["split", "components", "components_prefetch"]
)
a = p.parse_args()
if a.pause_pid:
    command = Path(f"/proc/{a.pause_pid}/cmdline").read_bytes()
    if b"scripts/simulate.py" not in command or b"--viser" not in command:
        raise ValueError("Only pause the known viewer")
    os.kill(a.pause_pid, signal.SIGSTOP)
    atexit.register(os.kill, a.pause_pid, signal.SIGCONT)
data = dict(np.load("data/native-probes/probe_110/sweep.npz"))
rows = {}
for pipeline in a.pipelines:
    sim = Simulation(
        [Model.load("data/original-grasp-v3/model.npz") for _ in range(a.worlds)],
        dt=float(data["dt"]),
        sweeps=1,
        pipeline=pipeline,
    )
    load_fixture(sim, data)
    _, args, stages, _ = sim.groups[0]
    fn = stages["local"]
    kernel = getattr(fn, "kernel", fn)
    smem = 384 if pipeline.startswith("components") else 0
    if kernel.artifact is not None:
        for func in kernel.artifact.device_mod.functions.values():
            smem = max(smem, int(func.attrs.get("dyn_shared_memory_buf", 0)))
    resource = kernel_resources(kernel, smem)
    Path(f"results/components-{a.tag}-{pipeline}.cu").write_text(
        kernel.get_kernel_source()
    )
    if os.environ.get("VERTEX_GPU_GUARD"):
        print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
    for _ in range(3):
        fn(*args, 0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(*args, 0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(50):
            fn(*args, 0)
    times = []
    for _ in range(9):
        b, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        b.record()
        graph.replay()
        e.record()
        e.synchronize()
        times.append(b.elapsed_time(e) * 1000 / 50)
    rows[pipeline] = {
        "resources": resource,
        "local_us": float(np.median(times)),
        "samples_us": times,
    }
    if os.environ.get("VERTEX_GPU_GUARD"):
        print("VERTEX_GPU_EXECUTION_END", flush=True)
    print(pipeline, rows[pipeline], flush=True)
Path(f"results/components-{a.tag}-probe.json").write_text(
    json.dumps(rows, indent=2) + "\n"
)
