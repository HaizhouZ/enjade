# ruff: noqa: E741
"""Parallel coverage checks followed by publication of per-world control."""

import tilelang.language.common as T
from vertex_lab.tile_backend import jit
from vertex_lab.fields import Field


@jit
def make_guard_tiles(
    worlds, n, force=False, tile=256, dynamic_radius=True, curved=False
):
    blocks = (n + tile - 1) // tile

    @T.prim_func
    def main(
        Q: T.Tensor((worlds * n, 3), "float32"),
        D: T.Tensor((worlds * n, 3), "float32"),
        Delta: T.Tensor((worlds, n, 4 if curved else 3), "float32"),
        Motion: T.Tensor((worlds, n), "float32"),
        CachedMotion: T.Tensor((worlds, n), "float32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        Settings: T.Tensor((worlds * 14,), "float32"),
        Saved: T.Tensor((worlds, 14), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Partial: T.Tensor((worlds, blocks, 2), "int32"),
        slack: T.float32,
        Curve: T.Tensor(
            (worlds if curved else 1, n if curved else 1, 5 if curved else 1), "float32"
        ),
    ):
        # A 32-vertex tile must have one warp: duplicated fragment lanes in
        # a 128-thread block otherwise race while reading/updating cache endpoints.
        with T.Kernel(blocks, worlds, threads=min(128, tile)) as (block, world):
            settings_changed = T.alloc_fragment((tile,), "int32")
            forced = T.alloc_fragment((1,), "int32")
            changed = T.alloc_fragment((tile,), "int32")
            any_changed = T.alloc_fragment((1,), "int32")
            for j in T.Parallel(tile):
                settings_changed[j] = T.int32(force) | T.int32(Control[world, 2] == 0)
                if j < 14:
                    if Settings[world * 14 + j] != Saved[world, j]:
                        settings_changed[j] = 1
            T.reduce_max(settings_changed, forced, dim=0)
            for j in T.Parallel(tile):
                v = block * tile + j
                changed[j] = 0
                if v < n:
                    changed[j] = forced[0]
                    for k in T.unroll(3):
                        if T.abs(Q[world * n + v, k] - Anchor[world, v, k]) > slack:
                            changed[j] = 1
                    length2 = T.alloc_var("float32", init=0.0)
                    for k in T.unroll(3):
                        if (
                            T.abs(
                                Q[world * n + v, k]
                                + T.if_then_else(
                                    dynamic_radius, D[world * n + v, k], 0.0
                                )
                                - Anchor[world, v, k]
                                - Delta[world, v, k]
                            )
                            > slack
                        ):
                            changed[j] = 1
                        if dynamic_radius:
                            length2 += D[world * n + v, k] * D[world * n + v, k]
                    length = T.alloc_var("float32", init=T.sqrt(length2))
                    if curved:
                        length = T.max(length, Curve[world, v, 4])
                        if Curve[world, v, 3] / 8 > Delta[world, v, 3]:
                            changed[j] = 1
                        if changed[j] != 0:
                            Delta[world, v, 3] = Curve[world, v, 3] / 8
                    Motion[world, v] = length
                    Dirty[world, v] = changed[j]
                    if changed[j] != 0:
                        CachedMotion[world, v] = length
                    if changed[j] != 0:
                        for k in T.unroll(3):
                            Anchor[world, v, k] = Q[world * n + v, k]
                            Delta[world, v, k] = T.if_then_else(
                                dynamic_radius, D[world * n + v, k], 0.0
                            )
            T.reduce_max(changed, any_changed, dim=0)
            Partial[world, block, 0] = any_changed[0]
            Partial[world, block, 1] = forced[0]

    return main


class CacheGuard:
    def __init__(self, worlds, n, partial, curve, force=False, tile=256, curved=False):
        self.partial = partial
        self.curve = curve
        self.tiles = make_guard_tiles(worlds, n, force, tile, curved=curved)

    def __call__(
        self,
        q,
        d,
        delta,
        motion,
        cached_motion,
        anchor,
        settings,
        saved,
        dirty,
        control,
        slack,
    ):
        self.tiles(
            q,
            d,
            delta,
            motion,
            cached_motion,
            anchor,
            settings,
            saved,
            dirty,
            control,
            self.partial,
            slack,
            self.curve,
        )
        self.publish(settings, saved, control, self.partial)


@jit
def make_coverage_publish(force, groups, n, ni, tile, worlds):
    blocks = (n + tile - 1) // tile
    extent = 1 << (max(16, blocks) - 1).bit_length()

    @T.prim_func
    def main(
        Settings: T.Tensor((worlds * 14,), "float32"),
        Saved: T.Tensor((worlds, 14), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Partial: T.Tensor((worlds, blocks, 2), "int32"),
        GroupCounts: T.Tensor((worlds, groups), "int32"),
        SlotControl: T.Tensor((worlds, 4), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        I: T.Tensor((worlds, ni), "int32"),
        prepared: T.int32,
    ):
        with T.Kernel(worlds) as world:
            changed = T.alloc_fragment((extent,), "int32")
            any_changed = T.alloc_fragment((1,), "int32")
            for j in T.Parallel(extent):
                changed[j] = 0
                if j < blocks:
                    changed[j] = Partial[world, j, 0]
            T.reduce_max(changed, any_changed, dim=0)
            forced = Partial[world, 0, 1]
            for j in T.Parallel(14):
                if forced != 0:
                    Saved[world, j] = Settings[world * 14 + j]
            for owner in T.Parallel(1):
                Control[world, 0] = any_changed[0]
                Control[world, 5] = forced
                if any_changed[0] != 0:
                    Control[world, 4] = T.if_then_else(
                        forced != 0, 0, Control[world, 1]
                    )
                    Control[world, 1] = 0
                    Control[world, 2] = 1
                    Control[world, 3] = T.if_then_else(force, 0, Control[world, 3]) + 1
            if any_changed[0] != 0:
                for chunk in T.serial(T.ceildiv(groups, 256)):
                    for j in T.Parallel(256):
                        g = chunk * 256 + j
                        if g < groups:
                            GroupCounts[world, g] = 0
            for owner in T.Parallel(1):
                if prepared != 0:
                    Count[world, 0] = 0
                    Count[world, 1] = 0
                    if SlotControl[world, 0] < 2147483647:
                        SlotControl[world, 0] += 1
                    else:
                        T.atomic_or(Count[world, 2], 2)
                    SlotControl[world, 2] = 0
                    SlotControl[world, 3] = 0
                    I[world, Field.dat_vertex_count] = 0

    return main
