"""Nsight capture entry for the retained baseline; NVTX labels, no device timers."""

# ruff: noqa: E402
import argparse
from pathlib import Path
import sys
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]
from baseline_fixture import build
from baseline_profile_labels import install


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--sweeps", type=int, default=50)
    p.add_argument("--samples", type=int, default=5)
    a = p.parse_args()
    sim = build(a.worlds, a.sweeps)
    install(sim, "baseline")
    sim.enable_graph()
    print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for i in range(a.samples):
            with torch.cuda.nvtx.range(f"baseline/substep/{i}"):
                sim.step()
    finally:
        torch.cuda.cudart().cudaProfilerStop()
    print("VERTEX_GPU_EXECUTION_END", flush=True)


if __name__ == "__main__":
    main()
