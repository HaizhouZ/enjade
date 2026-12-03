"""FP64 support oracle for forced/dirty leaf bounds and wide topology."""

import numpy as np
import cuda.bindings.driver as cuda
from cutlass import cute
from preparation_oracle import build_tree

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.data import SearchData
from vertex_lab.contact.runtime_dat import SearchTreeAlgo
from vertex_lab.solver.data import IntegrationData

AXES = np.array(
    [[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float
)


def device(x):
    return gpu.tensor(np.ascontiguousarray(x))


def wide_children(tree):
    result = gpu.empty((*tree.shape[:2], 2, 8), dtype="int32")
    programs().contact.bvh.wide_children(
        cute.runtime.from_dlpack(tree).iterator,
        cute.runtime.from_dlpack(result).iterator,
        *tree.shape[:2], *tree.strides, *result.strides,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    return result


def run():
    rng = np.random.default_rng(173)
    for worlds in (1, 3, 9):
        for count in (1, 5, 33):
            n = count * 3
            tri = np.arange(n).reshape(count, 3)
            q = rng.uniform(-0.5, 0.5, (worlds, n, 3)).astype(np.float32)
            for kind in (0, 1):
                ids = tri if kind == 0 else tri[:, :2]
                tree, levels = build_tree(q[0], ids)
                nn = len(tree)
                trees = device(np.tile(tree, (worlds, 1, 1)))
                packed = wide_children(trees).numpy()
                wide = packed[:, :, 0, :]
                for world in range(worlds):
                    for node in range(nn):
                        for lane, child in enumerate(wide[world, node]):
                            if child >= 0:
                                tag = packed[world, node, 1, lane]
                                if tree[child, 3] >= 0:
                                    assert tag == tree[child, 3]
                                    assert child + 1 == tree[child, 2]
                                else:
                                    assert -tag - 1 == tree[child, 2]

                def descendants(node):
                    return set(tree[node : tree[node, 2], 3]) - {-1}

                for node in range(nn):
                    if tree[node, 3] >= 0:
                        assert wide[0, node, 0] == node
                    else:
                        children = wide[0, node]
                        children = children[children >= 0]
                        parts = [descendants(c) for c in children]
                        assert sum(map(len, parts)) == len(set.union(*parts))
                        assert set.union(*parts) == descendants(node)
                for curved, analytic in ((False, False), (True, False), (True, True)):
                    integers = np.zeros((worlds, 256 + n * 6), np.int32)
                    integers[:, Field.surface_tri_indices] = 64
                    integers[:, 64 : 64 + tri.size] = tri.ravel()
                    integers[:, Field.surface_edge_indices] = 64 + tri.size
                    packed = np.column_stack((tri[:, :2], tri[:, :2])).ravel()
                    integers[:, 64 + tri.size : 64 + tri.size + len(packed)] = packed
                    if analytic:
                        # Some proxies use conservative Cartesian shape envelopes.
                        offset = 64 + tri.size + len(packed)
                        integers[:, Field.vertex_shape] = offset
                        integers[:, offset : offset + 2 * n : 2] = np.arange(n) % 2
                    delta = rng.uniform(
                        -0.05, 0.05, (worlds, n, 10 if analytic else 4 if curved else 3)
                    ).astype(np.float32)
                    if curved:
                        delta[:, :, 3] = abs(delta[:, :, 3])
                    if analytic:
                        delta[:, :, 4:7] = q - 0.1
                        delta[:, :, 7:10] = q + 0.1
                    boxes = gpu.empty((worlds, nn, 2, 3))
                    dop = gpu.empty((worlds, count, 6, 2))
                    sizes = gpu.ones(worlds, dtype=gpu.int32)
                    data_i = device(integers)
                    data_q = device(q)
                    data_d = device(delta)
                    owner = SearchTreeAlgo.__new__(SearchTreeAlgo)
                    owner.Tree, owner.Bounds, owner.Dop = trees, boxes, dop
                    owner.integration = IntegrationData()
                    owner.integration.integers = data_i
                    owner.integration.scalars = gpu.zeros((worlds, n * 3))
                    owner.integration.positions = data_q
                    owner.data = SearchData()
                    owner.data.search_delta = data_d
                    owner.data.query_sizes = sizes
                    owner.predict = 0
                    kernels = programs().contact.dat_search
                    refit = owner._bind_refits([
                        (kernels.refit(kind, level == 0, 128, curved, analytic),
                         device(np.tile(rows, (worlds, 1))).as_cute(1))
                        for level, rows in enumerate(levels)
                    ], owner.predict)
                    refit()
                    if worlds == 1 and count == 5 and not curved:
                        expected = dop.numpy()
                        owner.Dop = gpu.zeros_like(dop)
                        dop.fill_(-100)
                        refit()
                        np.testing.assert_array_equal(owner.Dop.numpy(), expected)
                        np.testing.assert_array_equal(dop.numpy(), -100)
                        dop = owner.Dop

                    def oracle():
                        start = q.astype(float) @ AXES.T
                        end = (q.astype(float) + delta[:, :, :3].astype(float)) @ AXES.T
                        bend = 2 * delta[:, :, 3:4] if curved else 0
                        lo = np.minimum(start, end) - bend
                        hi = np.maximum(start, end) + bend
                        if analytic:
                            is_shape = (np.arange(n) % 2) != 0
                            lower = delta[:, :, 4:7].astype(float)
                            upper = delta[:, :, 7:10].astype(float)
                            alo = (
                                lower @ np.maximum(AXES, 0).T
                                + upper @ np.minimum(AXES, 0).T
                            )
                            ahi = (
                                upper @ np.maximum(AXES, 0).T
                                + lower @ np.minimum(AXES, 0).T
                            )
                            lo[:, is_shape] = alo[:, is_shape]
                            hi[:, is_shape] = ahi[:, is_shape]
                        return lo[:, ids].min(2), hi[:, ids].max(2)

                    lo, hi = oracle()
                    actual = dop.numpy()
                    assert np.all(actual[..., 0] <= lo + 1e-6)
                    assert np.all(actual[..., 1] >= hi - 1e-6)
                    old = actual.copy()
                    dirty = np.zeros((worlds, n), np.int32)
                    dirty[:, ::7] = 1
                    q[:, ::7] += 0.02
                    data_q.copy_(device(q))
                    flags = gpu.zeros((worlds, nn), dtype=gpu.int32)
                    control = np.ones((worlds, 6), np.int32)
                    if worlds > 1:
                        control[-1, 0] = 0
                    owner.Parents = gpu.full((worlds, nn), -1, dtype="int32")
                    owner._native_parents()
                    owner.Leaf = device(np.tile(levels[0], (worlds, 1)))
                    owner.node_offset = 0
                    owner.data.vertex_dirty = device(dirty)
                    owner.data.node_dirty = flags
                    owner.data.control = device(control)
                    owner.data.slack = 0.001
                    owner._bind_search("query_grow_warp", kind, 128, curved, analytic,
                                                  owner.node_offset, owner.data.slack)()
                    lo, hi = oracle()
                    actual = dop.numpy()
                    for w in range(worlds):
                        for primitive in range(count):
                            changed = control[w, 0] and dirty[w, ids[primitive]].any()
                            if changed:
                                assert np.all(
                                    actual[w, primitive, :, 0]
                                    <= lo[w, primitive] + 1e-6
                                )
                                assert np.all(
                                    actual[w, primitive, :, 1]
                                    >= hi[w, primitive] - 1e-6
                                )
                                assert np.all(
                                    actual[w, primitive, :, 0]
                                    <= old[w, primitive, :, 0]
                                )
                                assert np.all(
                                    actual[w, primitive, :, 1]
                                    >= old[w, primitive, :, 1]
                                )
                            else:
                                np.testing.assert_array_equal(
                                    actual[w, primitive], old[w, primitive]
                                )
    print(
        "PASS BVH8 coverage and FP32 leaf supports: forced/dirty, W1/3/9, D3/D4/D10, singleton/unbalanced, gated worlds"
    )


if __name__ == "__main__":
    run()
