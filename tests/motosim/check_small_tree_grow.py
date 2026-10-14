"""Exact bounds/dirty equivalence for shared tree levels and atomic ancestors."""

# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
from vertex_lab.common import runtime as rt
import numpy as np

from vertex_lab.common.fields import Field
from vertex_lab.contact.dat_search import TreeLayout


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
                config = dict(
                    kind=kind,
                    leaves=4,
                    n=n,
                    ni=ni,
                    nn=nn,
                    node_offset=2,
                    tile=128,
                    total_nodes=nn + 2,
                    worlds=worlds,
                    depth=3,
                    curved=curved,
                )
                old = TreeLayout(
                    kind=config["kind"],
                    leaves=config["leaves"],
                    n=config["n"],
                    ni=config["ni"],
                    nn=config["nn"],
                    node_offset=config["node_offset"],
                    tile=config["tile"],
                    worlds=config["worlds"],
                    curved=config.get("curved", False),
                    analytic=config.get("analytic", False),
                ).grow()
                new = TreeLayout(
                    kind=config["kind"],
                    leaves=config["leaves"],
                    n=config["n"],
                    ni=config["ni"],
                    nn=config["nn"],
                    node_offset=config["node_offset"],
                    worlds=config["worlds"],
                    curved=config.get("curved", False),
                    analytic=config.get("analytic", False),
                ).grow((4, 2, 1))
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
                    args = (integer.flatten(), q, nodes, leaf, parent)
                    old(*args, bounds, dirty, flags, control, 0.01, sizes, delta)
                    new(*args, b2, dirty, f2, control, 0.01, s2, delta, order)
                    assert np.array_equal(np.asarray(bounds), np.asarray(b2)), (
                        worlds,
                        kind,
                        curved,
                        step,
                        "bounds",
                    )
                    assert np.array_equal(np.asarray(flags), np.asarray(f2)), (
                        worlds,
                        kind,
                        curved,
                        step,
                        "dirty",
                    )
                    assert np.array_equal(np.asarray(sizes), np.asarray(s2))
                    q.copy_(q.numpy() + delta.numpy()[:, :, :3].reshape(-1, 3))
    print(
        "PASS: bounds/dirty exact across W1/W8, VT/EE, curved/linear, inactive and incremental updates"
    )


if __name__ == "__main__":
    main()
