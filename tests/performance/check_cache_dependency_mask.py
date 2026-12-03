"""Published dependency bits match direct per-vertex bucket membership."""

import numpy as np

from vertex_lab.common import runtime as gpu
from vertex_lab.contact.data import ContactHistoryData, SearchData
from vertex_lab.contact.runtime_dat import SearchCoverageAlgo
from vertex_lab.solver.data import IntegrationData


def main():
    rng = np.random.default_rng(218)
    for vertices in (1, 31, 127, 128, 129, 1979, 8193):
        worlds = 3
        guard = np.zeros((worlds, 1, 2), np.int32)
        guard[:, 0, 0] = 1
        data = SearchData()
        data.saved_settings = gpu.zeros((worlds, 14))
        data.control = gpu.zeros((worlds, 6), dtype="int32")
        data.guard_partial = gpu.tensor(guard)
        data.Counts = gpu.zeros((worlds, 19), dtype="int32")
        data.vertex_dirty = gpu.zeros((worlds, vertices), dtype="int32")
        data.DependencyMask = gpu.zeros((worlds, 32), dtype="int32")
        history = ContactHistoryData.__new__(ContactHistoryData)
        history.control = gpu.zeros((worlds, 4), dtype="int32")
        integration = IntegrationData()
        integration.integers = gpu.zeros((worlds, 256), dtype="int32")
        integration.status = gpu.zeros((worlds, 3), dtype="int32")
        integration.settings = gpu.zeros((worlds, 14))
        owner = SearchCoverageAlgo(data, integration=integration, history=history)
        publish = owner._bind_search("coverage_publish", owner.force, owner.prepared)
        graph = gpu.Graph()
        with graph.capture():
            publish()
        for epoch in range(4):
            if epoch == 2:
                previous = data.DependencyMask
                previous_bits = previous.numpy().copy()
                data.DependencyMask = gpu.zeros_like(previous)
                graph = gpu.Graph()
                with graph.capture():
                    publish()
            dirty = rng.integers(0, 2, (worlds, vertices), dtype=np.int32)
            dirty[0] = epoch % 2
            data.vertex_dirty.copy_(dirty)
            graph.replay()
            if epoch == 2:
                np.testing.assert_array_equal(previous.numpy(), previous_bits)
            actual = data.DependencyMask.numpy().view(np.uint32)
            expected = np.zeros((worlds, 32), np.uint32)
            for w in range(worlds):
                for v in np.flatnonzero(dirty[w]):
                    bucket = int(v) * 1024 // vertices
                    expected[w, bucket // 32] |= np.uint32(1 << (bucket % 32))
            np.testing.assert_array_equal(actual, expected)
    print("Dependency mask: seven sizes, three worlds, four graph replays pass")


if __name__ == "__main__":
    main()
