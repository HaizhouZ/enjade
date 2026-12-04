"""Exact-key collisions, duplicate insertion, full-width carriers and overflow."""

# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
import numpy as np
import cutlass
from cutlass import cute

from cutlass.cute import jit
from vertex_lab.common import runtime as rt
from vertex_lab.contact.views import ContactPairData
from vertex_lab.contact.contact_area import _stage_active_response


def program():
    @cute.kernel
    def main(
        Records: cute.Tensor,
        Heads: cute.Tensor,
        Geometry: cute.Tensor,
        Count: cute.Tensor,
    ):
        n = cute.size(Records, mode=[0])
        block = cute.arch.block_idx()[0]
        row = block * 128 + cute.arch.thread_idx()[0]
        if row < n:
            key = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32)
            support = cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Int32)
            ids = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Int32)
            weights = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
            normal = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            for h in cutlass.range_constexpr(2):
                key[h], support[h] = Records[row, h], Records[row, 2 + h]
            for h in cutlass.range_constexpr(4):
                ids[h], weights[h] = -1, 0.0
            weights[0], weights[1] = 1.0, -1.0
            for k in cutlass.range_constexpr(3):
                normal[k] = (1.0 if k == 2 else 0.0)
            pair = ContactPairData(ids, weights, normal, kind=0, left=0, right=0)
            _stage_active_response(pair, key, cutlass.Float32(key[0] + 1), 0,
                                   support_given=support, arg_history_data=None, arg_history_keys=None,
                                   arg_history_response_geometry=Geometry, arg_history_response_heads=Heads,
                                   arg_integration_integers=None, arg_integration_status=Count)


    @jit
    def launch(records: cute.Tensor, heads: cute.Tensor, geometry: cute.Tensor, count: cute.Tensor):
        main(records, heads, geometry, count).launch(
            grid=[(cute.size(records, mode=[0]) + 127) // 128, 1, 1], block=[128, 1, 1])
    return launch


def hash_(a, b, cap):
    v = ((a * 73856093) ^ (b * 19349663)) & 0xFFFFFFFF
    v ^= v >> 16
    v = v * 2246822507 & 0xFFFFFFFF
    v ^= v >> 13
    return v % cap


fn = program()
cap = 8
keys = [(a, 10000 + a) for a in range(1, 1000) if hash_(a, 10000 + a, cap) == 0][
    : cap + 1
]
assert len(keys) == cap + 1
heads = rt.empty((1, 4 * cap + 2), device="cuda", dtype=rt.int32)
geometry = rt.zeros((1, cap, 12), device="cuda")
count = rt.zeros((1, 3), device="cuda", dtype=rt.int32)
rng = np.random.default_rng(17)
for unique in (1, cap, cap + 1):
    records = np.array(
        [
            [*key, 100000000 + copy, 200000000 + copy]
            for key in keys[:unique]
            for copy in range(32)
        ],
        np.int32,
    )
    for repeat in range(8):
        heads.fill_(-1)
        heads[0, 4 * cap] = 0
        geometry.view(rt.int32)[:, :, 8:10] = -1
        count.zero_()
        values = rt.tensor(records[rng.permutation(len(records))], device="cuda")
        fn(values.as_cute(1), heads.as_cute(1), geometry.as_cute(2), count.as_cute(1))
        h = heads.numpy()[0]
        g = geometry.numpy()[0]
        occupied = h[3 * cap : 3 * cap + h[4 * cap]]
        actual = [tuple(h[2 * i : 2 * i + 2]) for i in occupied]
        assert len(actual) == len(set(actual)) == min(unique, cap)
        assert int(count[0, 2]) == int(unique > cap)
        if unique <= cap:
            assert set(actual) == set(keys[:unique])
        for i, key in zip(occupied, actual):
            assert g[i, 7] == key[0] + 1
            # Stored word order is b then a; full32-bit references survive.
            np.testing.assert_array_equal(
                g[i, 8:10].view(np.int32), [200000000, 100000000]
            )
    print(
        dict(unique=unique, duplicates=unique * 31, replays=8, overflow=unique > cap),
        flush=True,
    )
