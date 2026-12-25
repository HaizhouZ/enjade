"""Isolate EnJade's native BSR prefix in an eager, flat or WHILE submission.

This is a storage and graph-lifetime regression. It uses a four-row dense
pattern without contact generation, a solver, a world or any topology edits.
"""

import argparse
import json
from functools import partial

import numpy as np

from enjade.aot.dispatch import artifact_directory, programs, runtime_library
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.solver._schedule.outer import _control


def probe(mode, sweeps, repetitions):
    rows = np.zeros(17, np.int32)
    rows[:16:4] = np.arange(4) * 4
    rows[2:16:4] = 4
    rows[-1] = 16
    settings = np.zeros((1, 64), np.int32)
    settings[0, Field.soft_vertex_count] = 4
    data = [
        rows,
        np.full(4, 4, np.int32),
        np.zeros(2, np.int8),
        np.full(5, -1, np.int32),
        np.array([0, 4], np.int32),
        np.zeros(5, np.int32),
        np.zeros((1, 3), np.int32),
        np.zeros((1, 3), np.int32),
        settings,
        np.array([[1, 0, 0, 0]], np.int32),
    ]
    tensors = [gpu.tensor(a) for a in data]
    launch = gpu.BoundLaunch(
        programs().assembly.bsr.runtime.prefix(2),
        *(v.as_cute() for v in tensors),
        16,
    )
    counter = gpu.empty(1, dtype=gpu.int32)
    branch = gpu.conditional_stream() if mode == "while" else None
    graph = gpu.Graph() if mode != "eager" else None

    def run():
        for _ in range(sweeps):
            launch()

    if graph is not None:
        with graph.capture():
            if mode == "while":
                start = partial(_control, counter, sweeps)
                with gpu.conditional(
                    gpu.ConditionalMode.WHILE, branch, start
                ) as repeat:
                    launch()
                    _control(counter, 0, repeat)
            else:
                run()
    print(
        "active",
        hex(tensors[3].data_ptr()),
        "status",
        hex(tensors[7].data_ptr()),
        flush=True,
    )
    for _ in range(repetitions):
        tensors[3].fill_(-1)
        if graph is None:
            run()
        else:
            graph.replay()
        np.testing.assert_array_equal(tensors[3].numpy(), [0, -1, -1, -1, -1])
    data[0][1:16:4] = np.arange(1, 5) * 4
    data[0][3:16:4] = 1
    data[3][0] = 0
    for expected, device in zip(data, tensors, strict=True):
        np.testing.assert_array_equal(device.numpy(), expected)
    if mode == "while":
        assert counter.numpy().item() == 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("eager", "flat", "while"))
    cli.add_argument("--cycles", type=int, default=128)
    cli.add_argument("--repetitions", type=int, default=8)
    cli.add_argument("--sweeps", type=int, default=9)
    cfg = cli.parse_args()
    if min(cfg.cycles, cfg.repetitions, cfg.sweeps) <= 0:
        cli.error("Positive counts required")
    artifacts = artifact_directory().resolve()
    if runtime_library().directory.resolve() != artifacts:
        raise RuntimeError("Expected checkout AOT")
    print(json.dumps(vars(cfg) | {"artifacts": str(artifacts)}), flush=True)
    for cycle in range(cfg.cycles):
        probe(cfg.mode, cfg.sweeps, cfg.repetitions)
    print("completed", cfg.cycles)
