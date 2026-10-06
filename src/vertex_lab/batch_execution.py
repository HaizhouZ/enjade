"""Explicit throughput experiment: independent complete batches on CUDA streams.

Not installed by Simulation. Each batch retains its existing coupled FEM/rigid
pipeline and numerical owners; only inter-batch dependencies change.
"""

import torch


class ConcurrentBatches:
    def __init__(self, simulation, concurrency):
        if concurrency < 1:
            raise ValueError("Batch concurrency must be positive")
        self.simulation = simulation
        self.original = simulation._advance
        self.batches = tuple(simulation.runtime_batches)
        self.streams = [
            torch.cuda.Stream() for _ in range(min(concurrency, len(self.batches)))
        ]

    def __call__(self):
        sim = self.simulation
        if tuple(sim.runtime_batches) != self.batches:
            raise RuntimeError(
                "Reinstall batch execution after rebuilding the simulation"
            )
        if len(self.streams) <= 1:
            return self.original()
        if any(w.model.bodies for w in sim.worlds) and any(
            not hasattr(b.nonlocal_step, "bodies") for b in self.batches
        ):
            raise RuntimeError("Rigid models require dual-state local PCG")
        caller = torch.cuda.current_stream()
        for stream in self.streams:
            stream.wait_stream(caller)
        for i, ((_, args, _, colors), batch) in enumerate(
            zip(sim.groups, self.batches)
        ):
            with torch.cuda.stream(self.streams[i % len(self.streams)]):
                with torch.cuda.nvtx.range(f"batch/{i}"):
                    for _ in range(sim.substeps):
                        batch.nonlocal_step.advance(args, colors, sim.sweeps)
        for stream in self.streams:
            caller.wait_stream(stream)


def install_concurrent_batches(simulation, concurrency):
    """Install before graph capture; rebuilding requires explicit reinstallation."""
    if simulation.graph is not None:
        raise ValueError("Install batch execution before CUDA graph capture")
    if isinstance(simulation._advance, ConcurrentBatches):
        previous = simulation._advance
        if tuple(simulation.runtime_batches) == previous.batches:
            raise ValueError("Batch execution is already installed")
        simulation._advance = previous.original
    execution = ConcurrentBatches(simulation, concurrency)
    simulation._advance = execution
    return execution
