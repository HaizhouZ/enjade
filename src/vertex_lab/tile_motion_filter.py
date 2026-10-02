# ruff: noqa: E741
"""Conservative motion separating-axis filter before expensive DAT planes."""

import tilelang.language.common as T
from .tile_backend import jit


@T.macro
def swept_axis_keep(kind, ids, w, Q, D, x, normal, Keep):
    """Reject only a strict gap over independent swept vertex intervals."""
    Keep[0] = 0
    axis_valid = T.alloc_var("int32", init=1)
    for k in T.unroll(3):
        if T.reinterpret(normal[k], "uint32") & T.uint32(2139095040) == T.uint32(
            2139095040
        ):
            axis_valid = 0
    amin = T.alloc_var("float32", init=T.infinity("float32"))
    amax = T.alloc_var("float32", init=-T.infinity("float32"))
    bmin = T.alloc_var("float32", init=T.infinity("float32"))
    bmax = T.alloc_var("float32", init=-T.infinity("float32"))
    error = T.alloc_var("float32", init=0.0)
    for h in T.unroll(4):
        p = T.alloc_var("float32", init=0.0)
        d = T.alloc_var("float32", init=0.0)
        magnitude = T.alloc_var("float32", init=0.0)
        for k in T.unroll(3):
            p += x[h, k] * normal[k]
            d += D[w, ids[h], k] * normal[k]
            magnitude += T.abs(normal[k]) * (
                T.abs(Q[w, ids[h], k]) + T.abs(Q[w, ids[0], k]) + T.abs(D[w, ids[h], k])
            )
        error = T.max(error, 1e-5 * magnitude + 1e-30)
        if (kind == 0 and h == 0) or (kind != 0 and h < 2):
            amin = T.min(amin, p + T.min(d, 0.0))
            amax = T.max(amax, p + T.max(d, 0.0))
        else:
            bmin = T.min(bmin, p + T.min(d, 0.0))
            bmax = T.max(bmax, p + T.max(d, 0.0))
    if axis_valid == 0 or not (amin - bmax > 2 * error or bmin - amax > 2 * error):
        Keep[0] = 1


@jit
def make_motion_filter(worlds, n, cap, tile=128):
    @T.prim_func
    def main(
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Moving: T.Tensor((worlds, n), "int32"),
        Boxes: T.Tensor((worlds, n, 2, 3), "float32"),
        Pairs: T.Tensor((worlds, cap, 5), "int32"),
        Axes: T.Tensor((worlds, cap, 3), "float32"),
        Active: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 8), "int32"),
    ):
        with T.Kernel(32, worlds) as (bx, w):
            for step in T.serial(T.ceildiv(Control[w, 1], 32 * tile)):
                for j in T.Parallel(tile):
                    row = (step * 32 + bx) * tile + j
                    if row < Control[w, 1]:
                        kind = Pairs[w, row, 0]
                        ids = T.alloc_local((4,), "int32")
                        moving = T.alloc_var("int32", init=0)
                        for h in T.unroll(4):
                            ids[h] = Pairs[w, row, h + 1]
                            moving = moving | Moving[w, ids[h]]
                        overlap = T.alloc_var("int32", init=moving)
                        if moving != 0:
                            for k in T.unroll(3):
                                alo = T.alloc_var("float32", init=T.infinity("float32"))
                                ahi = T.alloc_var(
                                    "float32", init=-T.infinity("float32")
                                )
                                blo = T.alloc_var("float32", init=T.infinity("float32"))
                                bhi = T.alloc_var(
                                    "float32", init=-T.infinity("float32")
                                )
                                for h in T.unroll(4):
                                    if (kind == 0 and h == 0) or (kind != 0 and h < 2):
                                        alo = T.min(alo, Boxes[w, ids[h], 0, k])
                                        ahi = T.max(ahi, Boxes[w, ids[h], 1, k])
                                    else:
                                        blo = T.min(blo, Boxes[w, ids[h], 0, k])
                                        bhi = T.max(bhi, Boxes[w, ids[h], 1, k])
                                if alo > bhi or blo > ahi:
                                    overlap = 0
                        if overlap != 0:
                            x = T.alloc_local((4, 3), "float32")
                            normal = T.alloc_local((3,), "float32")
                            for h in T.unroll(4):
                                for k in T.unroll(3):
                                    x[h, k] = Q[w, ids[h], k] - Q[w, ids[0], k]
                            # An approximate axis is sufficient: only a validated
                            # strict projection gap may discard a candidate.
                            for k in T.unroll(3):
                                normal[k] = Axes[w, row, k]
                            keep = T.alloc_local((1,), "int32")
                            swept_axis_keep(kind, ids, w, Q, D, x, normal, keep)
                            if keep[0] != 0:
                                out = T.atomic_add(Control[w, 4], 1, return_prev=True)
                                Active[w, out] = row

    return main
