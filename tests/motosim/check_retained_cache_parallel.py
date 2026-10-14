"""Independent integer-prefix and concurrent BVH-growth oracles (W1/W8)."""

# ruff: noqa: E402
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field
from vertex_lab.contact.dat_search import make_query_grow


def device(x):
    return torch.as_tensor(x.copy(), device="cuda")


def check_prefix():
    rng = np.random.default_rng(82)
    for worlds in (1, 8):
        for groups in (257, 32769):
            chunks = (groups + 255) // 256
            kernels = (
                load_kernel("contact.dat_cache.group_prefix_tiles_program", 256),
                bind(
                    load_kernel("contact.dat_cache.group_prefix_offsets_program", 256),
                    scalars=(groups * 7,),
                ),
            )
            for empty in (False, True):
                counts = rng.integers(0, 8, (worlds, groups), dtype=np.int32)
                if empty:
                    counts.fill(0)
                counts[:, ::3] = 0
                control = np.ones((worlds, 6), np.int32)
                if worlds == 8:
                    control[3, 0] = 0
                offsets = np.full((worlds, groups + 1), -31, np.int32)
                ordinals = np.full((worlds, groups), -17, np.int32)
                expected_o, expected_d = offsets.copy(), ordinals.copy()
                for w in range(worlds):
                    if control[w, 0]:
                        expected_o[w, 0] = 0
                        expected_o[w, 1:] = np.cumsum(counts[w], dtype=np.int32)
                        expected_d[w] = np.cumsum(counts[w] > 0, dtype=np.int32) - 1
                ctrl, count, off, dense = map(
                    device, (control, counts, offsets, ordinals)
                )
                totals = torch.empty(
                    (worlds, chunks, 2), dtype=torch.int32, device="cuda"
                )
                kernels[0](ctrl, count, off, dense, totals)
                kernels[1](ctrl, off, dense, totals)
                np.testing.assert_array_equal(off.cpu().numpy(), expected_o)
                np.testing.assert_array_equal(dense.cpu().numpy(), expected_d)


def tree(leaves):
    nodes, parents, leaf_ids = [], [], []

    def visit(lo, hi, parent):
        node = len(nodes)
        nodes.append([-1, -1, -1, -1])
        parents.append(parent)
        if hi - lo == 1:
            nodes[node][3] = lo
            leaf_ids.append(node)
        else:
            mid = (lo + hi) // 2
            nodes[node][0] = visit(lo, mid, node)
            nodes[node][1] = visit(mid, hi, node)
        nodes[node][2] = len(nodes)
        return node

    visit(0, leaves, -1)
    return tuple(np.asarray(a, np.int32) for a in (nodes, parents, leaf_ids))


def check_grow():
    rng = np.random.default_rng(831)
    leaves = 512
    nodes, parent, leaf = tree(leaves)
    nn, n, ni = len(nodes), leaves * 3, 300 + leaves * 4
    for worlds in (1, 8):
        for kind, curved in ((0, False), (1, True)):
            integer = np.zeros((worlds, ni), np.int32)
            integer[
                :,
                Field.surface_tri_indices if kind == 0 else Field.surface_edge_indices,
            ] = 256
            primitive = np.arange(leaves * 3, dtype=np.int32).reshape(leaves, 3)
            if kind == 1:
                primitive = np.column_stack(
                    (np.zeros((leaves, 2), np.int32), primitive[:, :2])
                )
            integer[:, 256 : 256 + primitive.size] = primitive.reshape(-1)
            ids = primitive if kind == 0 else primitive[:, 2:]
            config = dict(
                kind=kind,
                leaves=leaves,
                n=n,
                ni=ni,
                nn=nn,
                node_offset=2,
                tile=128,
                total_nodes=nn + 2,
                worlds=worlds,
                depth=10,
                curved=curved,
            )
            kernel = make_query_grow(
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
            q = rng.normal(size=(worlds, n, 3)).astype(np.float32)
            bounds = np.empty((worlds, nn, 2, 3), np.float32)
            bounds[:, :, 0] = np.inf
            bounds[:, :, 1] = -np.inf
            static = tuple(
                map(
                    device,
                    (
                        integer.reshape(-1),
                        np.tile(nodes, (worlds, 1)),
                        np.tile(leaf, worlds),
                        np.tile(parent, (worlds, 1)),
                    ),
                )
            )
            for step in range(5):
                delta = (
                    rng.normal(size=(worlds, n, 4 if curved else 3)) * 0.05
                ).astype(np.float32)
                if curved:
                    delta[:, :, 3] = np.abs(delta[:, :, 3])
                dirty = (rng.random((worlds, n)) > 0.7).astype(np.int32)
                if step == 0:
                    dirty.fill(1)
                ctrl = np.ones((worlds, 6), np.int32)
                if step == 4:
                    ctrl[::2, 0] = 0
                flags = np.zeros((worlds, nn + 2), np.int32)
                flags[:, :2] = 31
                expected_b, expected_f = bounds.copy(), flags.copy()
                for w in range(worlds):
                    if not ctrl[w, 0]:
                        continue
                    for prim, node0 in enumerate(leaf):
                        vertices = ids[prim]
                        if not dirty[w, vertices].any():
                            continue
                        x = q[w, vertices]
                        y = x + delta[w, vertices, :3]
                        curve = delta[w, vertices, 3:4] if curved else np.float32(0)
                        lo = np.min(np.minimum(x, y) - curve, axis=0)
                        hi = np.max(np.maximum(x, y) + curve, axis=0)
                        outside = (lo < bounds[w, node0, 0]).any() or (
                            hi > bounds[w, node0, 1]
                        ).any()
                        lo, hi = lo - np.float32(0.01), hi + np.float32(0.01)
                        node = node0
                        while node >= 0:
                            expected_f[w, 2 + node] = 1
                            if outside:
                                expected_b[w, node, 0] = np.minimum(
                                    expected_b[w, node, 0], lo
                                )
                                expected_b[w, node, 1] = np.maximum(
                                    expected_b[w, node, 1], hi
                                )
                            node = parent[node]
                for _ in range(3):
                    b, f = device(bounds.reshape(-1, 2, 3)), device(flags)
                    sizes = torch.ones(worlds, dtype=torch.int32, device="cuda")
                    kernel(
                        static[0],
                        device(q.reshape(-1, 3)),
                        *static[1:],
                        b,
                        device(dirty),
                        f,
                        device(ctrl),
                        0.01,
                        sizes,
                        device(delta),
                    )
                    np.testing.assert_array_equal(
                        b.cpu().numpy().reshape(expected_b.shape), expected_b
                    )
                    np.testing.assert_array_equal(f.cpu().numpy(), expected_f)
                    assert not sizes.any().item()
                bounds = expected_b
                q += delta[:, :, :3]


if __name__ == "__main__":
    check_prefix()
    check_grow()
    print(
        "PASS: exact prefix and full-ancestor CPU oracle; W1/W8, concurrent growth, partial/inactive and curved updates"
    )
