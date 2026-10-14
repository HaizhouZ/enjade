# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""VBD and dynamic-radius cache guards with shared coverage publication."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.contact.shape_bounds import vertex_shape, swept_shape_bounds


@variants((128,))
def guard_tiles_program(tile=256):
    worlds, n, blocks = (T.dynamic(x) for x in ("worlds", "n", "blocks"))

    ni = T.dynamic("ni")

    @T.prim_func
    def main(
        ArgQ: T.Tensor((worlds, n, 3), "float32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        ArgSettings: T.Tensor((worlds, 14), "float32"),
        Saved: T.Tensor((worlds, 14), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Partial: T.Tensor((worlds, blocks, 2), "int32"),
        slack: T.float32,
        I: T.Tensor((worlds, ni), "int32"),
        force: T.int32,
    ):
        Q = T.make_tensor(ArgQ.access_ptr("rw"), (worlds * n, 3), "float32")
        Settings = T.make_tensor(
            ArgSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        with T.Kernel(blocks, worlds) as (block, world):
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
                    Dirty[world, v] = 0
                if v < n and (
                    I[world, Field.collision_vertex_mask] == 0
                    or I[world, I[world, Field.collision_vertex_mask] + v] != 0
                ):
                    changed[j] = forced[0]
                    for k in T.unroll(3):
                        if T.abs(Q[world * n + v, k] - Anchor[world, v, k]) > slack:
                            changed[j] = 1
                    Dirty[world, v] = changed[j]
                    if changed[j] != 0:
                        for k in T.unroll(3):
                            Anchor[world, v, k] = Q[world * n + v, k]
            T.reduce_max(changed, any_changed, dim=0)
            Partial[world, block, 0] = any_changed[0]
            Partial[world, block, 1] = forced[0]

    return main


@variants(())
def coverage_publish_program():
    worlds, groups, ni, blocks = (
        T.dynamic(x) for x in ("worlds", "groups", "ni", "blocks")
    )
    extent = 128

    @T.prim_func
    def main(
        ArgSettings: T.Tensor((worlds, 14), "float32"),
        Saved: T.Tensor((worlds, 14), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Partial: T.Tensor((worlds, blocks, 2), "int32"),
        GroupCounts: T.Tensor((worlds, groups), "int32"),
        SlotControl: T.Tensor((worlds, 4), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        I: T.Tensor((worlds, ni), "int32"),
        prepared: T.int32,
        force: T.int32,
    ):
        Settings = T.make_tensor(
            ArgSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        with T.Kernel(worlds) as world:
            changed = T.alloc_fragment((extent,), "int32")
            any_changed = T.alloc_fragment((1,), "int32")
            for j in T.Parallel(extent):
                changed[j] = 0
                for stripe in T.serial(T.ceildiv(blocks, extent)):
                    part = stripe * extent + j
                    if part < blocks:
                        changed[j] = T.max(changed[j], Partial[world, part, 0])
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
                    Control[world, 3] = (
                        T.if_then_else(force != 0, 0, Control[world, 3]) + 1
                    )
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


@variants(
    (256, True, False),
    (32, True, False),
    (256, False, False),
    (256, True, True),
    (32, True, True),
    (256, False, True),
)
def dat_guard_tiles_program(tile=256, curved=False, analytic=False):
    worlds, n, blocks = (T.dynamic(x) for x in ("worlds", "n", "blocks"))

    ni, nf, bodies = (T.dynamic(x) for x in ("ni", "nf", "bodies"))

    @T.prim_func
    def main(
        ArgQ: T.Tensor((worlds, n, 3), "float32"),
        ArgD: T.Tensor((worlds, n, 3), "float32"),
        Delta: T.Tensor(
            (worlds, n, 10 if analytic else (4 if curved else 3)), "float32"
        ),
        Motion: T.Tensor((worlds, n), "float32"),
        CachedMotion: T.Tensor((worlds, n), "float32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        ArgSettings: T.Tensor((worlds, 14), "float32"),
        Saved: T.Tensor((worlds, 14), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Partial: T.Tensor((worlds, blocks, 2), "int32"),
        slack: T.float32,
        Curve: T.Tensor(
            (worlds if curved else 1, n if curved else 1, 5 if curved else 1), "float32"
        ),
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Pose: T.Tensor((worlds, bodies, 7), "float32"),
        BodyMotion: T.Tensor((worlds, bodies, 6), "float32"),
        force: T.int32,
        dynamic_radius: T.int32,
    ):
        Q = T.make_tensor(ArgQ.access_ptr("rw"), (worlds * n, 3), "float32")
        Settings = T.make_tensor(
            ArgSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        D = T.make_tensor(ArgD.access_ptr("rw"), (worlds * n, 3), "float32")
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
                    Dirty[world, v] = 0
                if v < n and (
                    I[world, Field.collision_vertex_mask] == 0
                    or I[world, I[world, Field.collision_vertex_mask] + v] != 0
                ):
                    changed[j] = forced[0]
                    for k in T.unroll(3):
                        if T.abs(Q[world * n + v, k] - Anchor[world, v, k]) > slack:
                            changed[j] = 1
                    shape_bounds = T.alloc_local((2, 3), "float32")
                    shape = T.alloc_var("int32", init=-1)
                    if analytic:
                        ii = T.make_tensor(
                            I.access_ptr("rw", offset=world * ni), (ni,), "int32"
                        )
                        ff = T.make_tensor(
                            F.access_ptr("rw", offset=world * F.shape[1]),
                            (F.shape[1],),
                            "float32",
                        )
                        shape = vertex_shape(ii, v)
                        if shape >= 0:
                            swept_shape_bounds(
                                ii, ff, Pose, BodyMotion, world, shape, shape_bounds
                            )
                            for k in T.unroll(3):
                                if (
                                    shape_bounds[0, k] < Delta[world, v, 4 + k] - slack
                                    or shape_bounds[1, k]
                                    > Delta[world, v, 7 + k] + slack
                                ):
                                    changed[j] = 1
                    length2 = T.alloc_var("float32", init=0.0)
                    for k in T.unroll(3):
                        if (
                            T.abs(
                                Q[world * n + v, k]
                                + T.if_then_else(
                                    dynamic_radius != 0, D[world * n + v, k], 0.0
                                )
                                - Anchor[world, v, k]
                                - Delta[world, v, k]
                            )
                            > slack
                        ):
                            changed[j] = 1
                        if dynamic_radius != 0:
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
                        if analytic and shape >= 0:
                            for side in T.unroll(2):
                                for k in T.unroll(3):
                                    Delta[world, v, 4 + 3 * side + k] = shape_bounds[
                                        side, k
                                    ]
                    if changed[j] != 0:
                        for k in T.unroll(3):
                            Anchor[world, v, k] = Q[world * n + v, k]
                            Delta[world, v, k] = T.if_then_else(
                                dynamic_radius != 0, D[world * n + v, k], 0.0
                            )
            T.reduce_max(changed, any_changed, dim=0)
            Partial[world, block, 0] = any_changed[0]
            Partial[world, block, 1] = forced[0]

    return main
