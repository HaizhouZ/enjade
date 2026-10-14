"""Exact bounds/dirty equivalence for shared tree levels and atomic ancestors."""

# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
from vertex_lab.common.fields import Field
from vertex_lab.contact.dat_search import make_query_grow
from vertex_lab.contact.dat_search import make_query_grow_small
import torch


def main():
    torch.manual_seed(83)
    n, ni, nn = 9, 512, 7
    tree = torch.tensor(
        [
            [1, 4, 7, -1],
            [2, 3, 4, -1],
            [-1, -1, 3, 0],
            [-1, -1, 4, 1],
            [5, 6, 7, -1],
            [-1, -1, 6, 2],
            [-1, -1, 7, 3],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    for worlds in (1, 8):
        integer = torch.zeros((worlds, ni), dtype=torch.int32, device="cuda")
        integer[:, Field.surface_tri_indices] = 300
        integer[:, Field.surface_edge_indices] = 350
        integer[:, 300:312] = torch.arange(12, device="cuda") % n
        edges = torch.zeros((4, 4), dtype=torch.int32, device="cuda")
        edges[:, 2:] = torch.arange(8, device="cuda").reshape(4, 2)
        integer[:, 350:366] = edges.flatten()
        nodes = tree.repeat(worlds, 1)
        leaf = torch.tensor([2, 3, 5, 6], dtype=torch.int32, device="cuda").repeat(
            worlds
        )
        parent = torch.tensor(
            [-1, 0, 1, 1, 0, 4, 4], dtype=torch.int32, device="cuda"
        ).repeat(worlds, 1)
        levels = torch.tensor(
            [2, 1, 0, 0, 1, 0, 0], dtype=torch.int32, device="cuda"
        ).repeat(worlds, 1)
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
                old = make_query_grow(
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
                )
                new = make_query_grow_small(
                    kind=config["kind"],
                    leaves=config["leaves"],
                    n=config["n"],
                    ni=config["ni"],
                    nn=config["nn"],
                    node_offset=config["node_offset"],
                    worlds=config["worlds"],
                    depth=config["depth"],
                    curved=config.get("curved", False),
                    level_lengths=(4, 2, 1),
                    analytic=config.get("analytic", False),
                )
                order = torch.argsort(levels, dim=1, stable=True).int()
                bounds = torch.empty((worlds * nn, 2, 3), device="cuda")
                bounds[:, 0] = float("inf")
                bounds[:, 1] = -float("inf")
                q = torch.randn((worlds * n, 3), device="cuda")
                for step in range(8):
                    delta = (
                        torch.randn((worlds, n, 4 if curved else 3), device="cuda")
                        * 0.05
                    )
                    if curved:
                        delta[:, :, 3].abs_()
                    dirty = (torch.rand((worlds, n), device="cuda") > 0.5).int()
                    if step == 0:
                        dirty.fill_(1)
                    control = torch.ones((worlds, 6), dtype=torch.int32, device="cuda")
                    if step == 7:
                        control[:, 0] = 0
                    flags = torch.zeros(
                        (worlds, nn + 2), dtype=torch.int32, device="cuda"
                    )
                    flags[:, :2] = 31
                    sizes = torch.ones(worlds, dtype=torch.int32, device="cuda")
                    b2, f2, s2 = bounds.clone(), flags.clone(), sizes.clone()
                    args = (integer.flatten(), q, nodes, leaf, parent)
                    old(*args, bounds, dirty, flags, control, 0.01, sizes, delta)
                    new(*args, b2, dirty, f2, control, 0.01, s2, delta, order)
                    assert torch.equal(bounds, b2), (
                        worlds,
                        kind,
                        curved,
                        step,
                        "bounds",
                    )
                    assert torch.equal(flags, f2), (worlds, kind, curved, step, "dirty")
                    assert torch.equal(sizes, s2)
                    q.add_(delta[:, :, :3].flatten(0, 1))
    print(
        "PASS: bounds/dirty exact across W1/W8, VT/EE, curved/linear, inactive and incremental updates"
    )


if __name__ == "__main__":
    main()
