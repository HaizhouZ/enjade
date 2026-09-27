"""Separate conservative rejection from type-specific exact contact geometry."""

# ruff: noqa: E741
import tilelang.language.common as T
from .tile_backend import jit
from .tile_search_cache import separating_gap
from .tile_runtime import emit_pair
from .fields import Field


@jit
def make_compacted_geometry(worlds, n, ni, nf, cap, cache_cap, kind=-1, tile=128):
    jobs = T.ceildiv(n, tile) if kind < 0 else min(T.ceildiv(cap, tile), 4)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllRest: T.Tensor((worlds * n, 3), "float32"),
        AllCount: T.Tensor((worlds * 3,), "int32"),
        AllKeys: T.Tensor((worlds * cap, 3), "int32"),
        AllSettings: T.Tensor((worlds * 14,), "float32"),
        Cache: T.Tensor((worlds, 2, cache_cap, 3), "int32"),
        Axes: T.Tensor((worlds, 2, cache_cap, 3), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
        predict: T.int32,
        Queue: T.Tensor((worlds, cache_cap), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Rest = T.make_tensor(
                AllRest.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * 3), (3,), "int32"
            )
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * cap * 3), (cap, 3), "int32"
            )
            Settings = T.make_tensor(
                AllSettings.access_ptr("rw", offset=world * 14), (14,), "float32"
            )
            total = T.alloc_var("int32", init=T.min(Control[world, 1], cache_cap))
            if kind >= 0:
                total = Sizes[world, kind]
            for step in T.serial(T.ceildiv(total, jobs * tile)):
                for j in T.Parallel(tile):
                    slot = (step * jobs + bx) * tile + j
                    if slot < total:
                        bank = Control[world, 3] % 2
                        if kind < 0:
                            row = slot
                            which = Cache[world, bank, row, 0]
                            left = Cache[world, bank, row, 1]
                            right = Cache[world, bank, row, 2]
                            ids = T.alloc_local((4,), "int32")
                            axis = T.alloc_local((3,), "float32")
                            gap = T.alloc_local((1,), "float32")
                            scale = T.alloc_local((1,), "float32")
                            for k in T.unroll(3):
                                axis[k] = T.if_then_else(
                                    T.abs(Axes[world, bank, row, k])
                                    < T.infinity("float32"),
                                    Axes[world, bank, row, k],
                                    0.0,
                                )
                            if which == 0:
                                ids[0] = left
                                for h in T.unroll(3):
                                    ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
                                separating_gap(0, ids, Q, axis, gap, scale)
                            else:
                                for h in T.unroll(2):
                                    ids[h] = I[I[Field.edge_indices] + left * 4 + h + 2]
                                    ids[h + 2] = I[
                                        I[Field.edge_indices] + right * 4 + h + 2
                                    ]
                                separating_gap(1, ids, Q, axis, gap, scale)
                            length = T.sqrt(
                                axis[0] * axis[0]
                                + axis[1] * axis[1]
                                + axis[2] * axis[2]
                            )
                            one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
                            if predict != 0 or not (
                                gap[0]
                                > Settings[1] * length
                                + 1e-6 * scale[0] * T.max(1.0, one_norm)
                            ):
                                index = T.atomic_add(
                                    Sizes[world, which], 1, return_prev=True
                                )
                                Queue[
                                    world,
                                    T.if_then_else(
                                        which == 0, index, cache_cap - 1 - index
                                    ),
                                ] = row
                        else:
                            source = Queue[
                                world, slot if kind == 0 else cache_cap - 1 - slot
                            ]
                            emit_pair(
                                kind,
                                Cache[world, bank, source, 1],
                                Cache[world, bank, source, 2],
                                I,
                                F,
                                Q,
                                Rest,
                                Count,
                                Keys,
                                Settings,
                                predict,
                                cap,
                                rest_checked=True,
                            )

    return main

