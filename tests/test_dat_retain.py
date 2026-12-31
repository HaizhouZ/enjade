"""Regression for a partially full DAT queue during incremental contact search."""

import numpy as np

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import dat_kernels
from enjade.core.data import IntegrationData
from enjade.core.layout.contact_data import SearchData
from enjade.execution.runtime_dat import SearchPagesAlgo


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
    call = owner.bind_search(dat_kernels().pages.kernel.group_prefix_tiles)
    graph = gpu.Graph()
    graph.capture(call)
    graph.replay()
    counts = p.Counts.numpy()
    queue = p.Queue.numpy(expected=np.int32)
    np.testing.assert_array_equal(status.numpy()[:, 2], [0, 0, 5, 5])
    for w, offset in enumerate(before):
        appended = queue[w, offset:, 1]
        written = np.sort(appended[appended >= 0])
        np.testing.assert_array_equal(
            written, np.arange(1, 1 + min(16, capacity - offset))
        )
        # No ghost slots pointing into uninitialized canonical page entries.
        assert counts[w, 0] == 1 + len(written), (w, counts[w, 0], len(written))
        assert int(counts[w].sum()) <= capacity


def test_page_parallel_commit():
    """Match the page walk to the group walk with holes, VT, EE and dirty endpoints."""
    from enjade.core.fields.spec import Field

    worlds, capacity, groups, pages = 2, 256, 4, 20
    owner = SearchPagesAlgo.__new__(SearchPagesAlgo)
    owner.integration = IntegrationData()
    owner.integration.status = gpu.zeros((worlds, 3), dtype="int32")
    integers = np.zeros((worlds, 256), np.int32)
    # Two triangles and two edges. Use a second edge for EE's secondary.
    integers[:, Field.surface_tri_indices] = 128
    integers[:, 128:134] = np.arange(6)
    integers[:, Field.surface_edge_indices] = 144
    integers[:, 144:152] = [0, 0, 6, 7, 0, 0, 8, 9]
    owner.integration.integers = gpu.tensor(integers)
    p = owner.pages = SearchData()
    p.allocate_pages(gpu.empty, worlds, capacity, groups, pages)
    p.node_dirty = gpu.zeros((worlds, 256), dtype="int32")
    dirty = np.zeros((worlds, 256), np.int32)
    dirty[0, 17::7] = 1
    dirty[1, 9] = 1
    p.vertex_dirty = gpu.tensor(dirty)
    chain = list(range(7)) + [9, 10, 11, 12]
    table = np.zeros((worlds, pages, 3), np.int32)
    table[:, :, 1] = -1
    for i, pg in enumerate(chain):
        table[:, pg] = [
            chain[i + 1] if i + 1 < len(chain) else -1,
            0,
            16 if pg != 12 else 5,
        ]
    table[:, 13] = [-1, 1, 2]  # Unaffected group.
    table[:, 14] = [-1, 2, 1]
    p.Pages.copy_(table)
    p.Heads.copy_(np.tile(np.array([0, 13, 14, -1], np.int32), (worlds, 1)))
    p.Lengths.copy_(np.tile(np.array([165, 2, 1, 0], np.int32), (worlds, 1)))
    p.State.copy_(np.tile(np.array([7, 15, 168], np.int32), (worlds, 1)))
    masks = np.zeros((worlds, groups, 32), np.int32)
    masks[:, [0, 2], 29] = 4
    p.Mask.copy_(masks)
    p.DependencyMask.copy_(masks[:, 0].copy())
    canonical = np.zeros((worlds, 16 * pages, 4), np.int32)
    ids = np.r_[0:112, 144:197]
    canonical[:, ids, 3] = ids + 10
    canonical[:, 14 * 16, 3] = 1
    p.Canonical.copy_(canonical)
    p.control = gpu.zeros((worlds, 8), dtype="int32")
    # One block selects group traversal. Eight permit splitting a long row.
    for jobs in (1, 8):
        p.Counts.zero_()
        p.control.copy_(
            np.tile(np.array([1, 0, 0, 0, 0, 0, 0, 0], np.int32), (worlds, 1))
        )
        owner.bind_search(dat_kernels().pages.kernel.group_commit, jobs, 2)()
        np.testing.assert_array_equal(owner.integration.status.numpy(), 0)
        np.testing.assert_array_equal(p.Changed.numpy(), [[1, 0, 1, 0]] * worlds)
        for w in range(worlds):
            vt = ids[dirty[w, ids + 10] == 0] + 10
            ee = 1 - int(dirty[w, 9])
            n = len(vt) + ee
            assert p.control.numpy()[w, 1] == n
            np.testing.assert_array_equal(p.Counts.numpy()[w], [len(vt), 0, ee, 0])
            rows = p.Queue.numpy()[w, :n]
            np.testing.assert_array_equal(
                np.sort(rows[rows[:, 0] == 0, 1]), np.arange(len(vt))
            )
            np.testing.assert_array_equal(
                np.sort(p.Raw.numpy()[w, :n, 3]), np.r_[[1] * ee, vt]
            )
