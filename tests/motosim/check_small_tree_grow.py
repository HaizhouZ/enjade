"""Exact bounds/dirty equivalence for shared tree levels and atomic ancestors."""

from functools import partial
# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
import numpy as np

from vertex_lab.aot.dispatch import programs
from vertex_lab.contact.data import SearchData
from vertex_lab.contact.runtime_dat import SearchTreeAlgo
from vertex_lab.solver.data import IntegrationData
from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field


def main():
    rng = np.random.default_rng(83)
    n, ni, nn = 9, 512, 7
    tree = rt.tensor(
        [
            [1, 4, 7, -1],
            [2, 3, 4, -1],
            [-1, -1, 3, 0],
            [-1, -1, 4, 1],
            [5, 6, 7, -1],
            [-1, -1, 6, 2],
            [-1, -1, 7, 3],
        ],
        dtype=rt.int32,
        device="cuda",
    )
    for worlds in (1, 8):
        integer = rt.zeros((worlds, ni), dtype=rt.int32, device="cuda")
        integer[:, Field.surface_tri_indices] = 300
        integer[:, Field.surface_edge_indices] = 350
        integer[:, 300:312] = np.arange(12, dtype=np.int32)[None] % n
        edges = np.zeros((4, 4), np.int32)
        edges[:, 2:] = np.arange(8, dtype=np.int32).reshape(4, 2)
        integer[:, 350:366] = edges.ravel()[None]
        nodes = rt.tensor(np.tile(tree.numpy(), (worlds, 1)))
        leaf = rt.tensor(np.tile(np.array([2, 3, 5, 6], np.int32), worlds))
        parent = rt.tensor(
            np.tile(np.array([-1, 0, 1, 1, 0, 4, 4], np.int32), (worlds, 1))
        )
        levels = np.tile([2, 1, 0, 0, 1, 0, 0], (worlds, 1))
        for kind in (0, 1):
            for curved in (False, True):
                order = rt.tensor(
                    np.argsort(levels, axis=1, kind="stable").astype(np.int32)
                )
                bounds = rt.empty((worlds * nn, 2, 3), device="cuda")
                bounds[:, 0] = float("inf")
                bounds[:, 1] = -float("inf")
                q = rt.tensor(
                    rng.standard_normal(size=(worlds * n, 3)).astype(np.float32)
                )
                for step in range(8):
                    delta_host = (
                        rng.standard_normal((worlds, n, 4 if curved else 3)) * 0.05
                    ).astype(np.float32)
                    if curved:
                        delta_host[:, :, 3] = np.abs(delta_host[:, :, 3])
                    delta = rt.tensor(delta_host)
                    dirty = rt.tensor((rng.random((worlds, n)) > 0.5).astype(np.int32))
                    if step == 0:
                        dirty.fill_(1)
                    control = rt.ones((worlds, 6), dtype=rt.int32, device="cuda")
                    if step == 7:
                        control[:, 0] = 0
                    flags = rt.zeros((worlds, nn + 2), dtype=rt.int32, device="cuda")
                    flags[:, :2] = 31
                    sizes = rt.ones(worlds, dtype=rt.int32, device="cuda")
                    b2, f2, s2 = bounds.clone(), flags.clone(), sizes.clone()
                    dop = rt.zeros((worlds, 4, 6, 2))
                    dop2 = dop.clone()
                    kernels = programs().contact.dat_search
                    for small, target_bounds, target_flags, target_sizes, target_dop in (
                        (False, bounds, flags, sizes, dop),
                        (True, b2, f2, s2, dop2),
                    ):
                        owner = SearchTreeAlgo.__new__(SearchTreeAlgo)
                        owner.Tree = nodes.view(worlds, nn, 4)
                        owner.Bounds = target_bounds.view(worlds, nn, 2, 3)
                        owner.Dop = target_dop
                        owner.Leaf = leaf.view(worlds, 4)
                        owner.Parents = parent
                        owner.node_offset = 2
                        owner.data = SearchData()
                        owner.data.control = control
                        owner.data.vertex_dirty = dirty
                        owner.data.node_dirty = target_flags
                        owner.data.query_sizes = target_sizes
                        owner.data.search_delta = delta
                        owner.data.slack = 0.01
                        owner.integration = IntegrationData()
                        owner.integration.integers = integer
                        owner.integration.positions = q.view(worlds, n, 3)
                        if small:
                            owner.Levels = order
                            owner.LevelRanges = rt.tensor([[4, 0], [2, 4], [1, 6]], dtype="int32")
                            call = partial(owner._native_query_grow_small, kind, curved, False, owner.node_offset, owner.data.slack)
                        else:
                            call = partial(owner._native_query_grow_warp, kind, 128, curved, False, owner.node_offset, owner.data.slack)
                        call()
                    assert np.array_equal(bounds.numpy(), b2.numpy()), (
                        worlds,
                        kind,
                        curved,
                        step,
                        "bounds",
                    )
                    assert np.array_equal(flags.numpy(), f2.numpy()), (
                        worlds,
                        kind,
                        curved,
                        step,
                        "dirty",
                    )
                    assert np.array_equal(sizes.numpy(), s2.numpy())
                    q.copy_(q.numpy() + delta.numpy()[:, :, :3].reshape(-1, 3))
    print(
        "PASS: bounds/dirty exact across W1/W8, VT/EE, curved/linear, inactive and incremental updates"
    )


if __name__ == "__main__":
    main()
