"""Regression for a partially full DAT queue during incremental contact search."""

import numpy as np

from enjade.common import runtime as gpu
from enjade.contact.data import SearchData
from enjade.contact.runtime_dat import SearchPagesAlgo
from enjade.solver.data import IntegrationData


def test_retain_only_counts_written_rows():
    # The first group must retain a page after a new pair arrives. Another
    # group has already consumed some or all of the raw buffer in these worlds.
    worlds, capacity = 4, 32
    before = np.array([1, 16, 29, 32], dtype=np.int32)
    owner = SearchPagesAlgo.__new__(SearchPagesAlgo)
    owner.integration = IntegrationData()
    status = owner.integration.status = gpu.zeros((worlds, 3), dtype="int32")
    p = owner.pages = SearchData()
    p.allocate_pages(gpu.empty, worlds, capacity, 2, 6)
    control = np.zeros((worlds, 6), np.int32)
    control[:, 0] = 1
    control[:, 1] = before
    p.control = gpu.tensor(control)
    p.Counts.copy_(np.stack((np.ones_like(before), before - 1), axis=1))
    p.Changed.zero_()
    p.Mask.zero_()
    p.Heads.copy_(np.tile(np.array([0, -1], np.int32), (worlds, 1)))
    p.Lengths.copy_(np.tile(np.array([16, 0], np.int32), (worlds, 1)))
    pages = np.zeros((worlds, 6, 3), np.int32)
    pages[:, 0] = [-1, 0, 16]
    p.Pages.copy_(pages)
    p.State.copy_(np.tile(np.array([5, 1, 16], np.int32), (worlds, 1)))
    p.Queue.copy_(np.full((worlds, capacity, 2), -1, np.int32))
    p.Canonical.zero_()
    call = owner._bind_search("group_prefix_tiles", 256)
    graph = gpu.Graph()
    with graph.capture():
        call()
    graph.replay()
    counts = p.Counts.numpy()
    queue = p.Queue.numpy()
    np.testing.assert_array_equal(status.numpy()[:, 2], [0, 0, 5, 5])
    for w, offset in enumerate(before):
        appended = queue[w, offset:, 1]
        written = np.sort(appended[appended >= 0])
        np.testing.assert_array_equal(written, np.arange(1, 1 + min(16, capacity - offset)))
        # No ghost slots pointing into uninitialized canonical page entries.
        assert counts[w, 0] == 1 + len(written), (w, counts[w, 0], len(written))
        assert int(counts[w].sum()) <= capacity
