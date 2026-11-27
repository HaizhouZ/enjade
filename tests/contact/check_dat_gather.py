"""CPU oracle for DAT gather, including warp and tail boundaries."""
from pathlib import Path
import sys

import numpy as np
from cuda.bindings import driver as cuda

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu


def main():
    worlds, owners = 3, 13  # 13 leaves a partially occupied four-warp block.
    counts_row = np.array([0, 1, 31, 32, 33, 65, 0, 1, 31, 32, 33, 65, 1], dtype=np.int32)
    counts = np.tile(counts_row, (worlds, 1))
    offsets = np.tile(np.r_[0, np.cumsum(counts_row[:-1])].astype(np.int32), (worlds, 1))
    count_entries = int(counts_row.sum())
    rng = np.random.default_rng(314159)
    bounds = rng.uniform(0.02, 0.98, (worlds, 128, 4)).astype(np.float32)
    entries = rng.integers(0, 128 * 4, (worlds, count_entries), dtype=np.int32)
    dirty = ((np.arange(worlds)[:, None] + np.arange(owners)) % 2).astype(np.int32)
    caps = rng.uniform(0.05, 0.95, (worlds, owners)).astype(np.float32)
    next_initial = rng.uniform(0.1, 0.9, (worlds, owners)).astype(np.float32)
    previous_initial = np.full((worlds, owners), -2, dtype=np.float32)
    expected_next = next_initial.copy()
    for world in range(worlds):
        for owner in range(owners):
            if dirty[world, owner]:
                start = offsets[world, owner]
                ids = entries[world, start : start + counts[world, owner]]
                values = bounds[world].reshape(-1)[ids]
                expected_next[world, owner] = min(caps[world, owner], np.min(values, initial=np.float32(1)))
    inputs = (bounds, counts, dirty, entries, offsets, caps, next_initial, previous_initial)
    leading = (2, 1, 1, 1, 1, 1, 1, 1)
    kernel = programs().contact.dat_refine.gather
    results = []
    for mode in ("direct", "graph"):
        tensors = [gpu.tensor(array) for array in inputs]

        def launch():
            kernel(*(tensor.as_cute(dim) for tensor, dim in zip(tensors, leading)),
                   cuda.CUstream(gpu.current_stream().cuda_stream))

        if mode == "direct":
            launch()
        else:
            graph = gpu.Graph()
            with graph.capture():
                launch()
            graph.replay()
        gpu.synchronize()
        actual = tuple(tensors[i].numpy() for i in (6, 7, 2))
        for value, expected in zip(actual, (expected_next, next_initial, np.zeros_like(dirty))):
            np.testing.assert_array_equal(value, expected, err_msg=mode)
        results.append(actual)
    for direct, graph_result in zip(*results):
        np.testing.assert_array_equal(direct, graph_result)
    print("PASS DAT gather: direct and graph match CPU oracle", flush=True)


if __name__ == "__main__":
    main()
