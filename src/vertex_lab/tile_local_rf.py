"""RF vector passes with FP32 vectors, block partials and global RF scalars."""

import tilelang.language.common as T
from .tile_backend import jit
from .precompute_math import sym_index


@jit
def make_rf_vectors(n, worlds, mode):
    tile = 128 // worlds
    tiles = T.ceildiv(n, tile)
    channels = {
        "seed_update": 2,
    }.get(mode, 0)

    @T.prim_func
    def main(
        Inv: T.Tensor((n, 6, worlds), "float32"),
        Output: T.Tensor((worlds, n, 3), "float32"),
        X: T.Tensor((n, 3, worlds), "float32"),
        R: T.Tensor((n, 3, worlds), "float32"),
        P: T.Tensor((n, 3, worlds), "float32"),
        A: T.Tensor((n, 3, worlds), "float32"),
        History: T.Tensor((n, 3, worlds), "float32"),
        Image: T.Tensor((n, 3, worlds), "float32"),
        Parts: T.Tensor((3, tiles, worlds), "float32"),
        Scalars: T.Tensor((3, worlds), "float32"),
        RF: T.Tensor((5, worlds), "float32"),
        parity: T.int32,
    ):
        with T.Kernel(tiles, threads=128) as bx:
            if channels:
                values0 = T.alloc_fragment((tile, worlds), "float32")
                sums0 = T.alloc_fragment((worlds,), "float32")
            if channels > 1:
                values1 = T.alloc_fragment((tile, worlds), "float32")
                sums1 = T.alloc_fragment((worlds,), "float32")
            for lane, w in T.Parallel(tile, worlds):
                v = bx * tile + lane
                s0 = T.alloc_var("float32", init=0)
                s1 = T.alloc_var("float32", init=0)
                if v < n:
                    if mode == "seed_update":
                        r = T.alloc_local((3,), "float32")
                        for k in T.unroll(3):
                            X[v, k, w] = T.Cast("float32", RF[1, w]) * History[v, k, w]
                            r[k] = (
                                R[v, k, w]
                                - T.Cast("float32", RF[1, w]) * Image[v, k, w]
                            )
                            R[v, k, w] = r[k]
                        for k in T.unroll(3):
                            z = T.alloc_var("float32", init=0)
                            for j in T.unroll(3):
                                z += Inv[v, sym_index(k, j, 3), w] * r[j]
                            value = T.if_then_else(RF[4, w] != 0, z, 0.0)
                            P[v, k, w] = value
                            s0 += r[k] * z
                            s1 += Image[v, k, w] * value
                    else:
                        beta = T.alloc_var("float32", init=0)
                        if mode == "direction" or mode == "direction_finish":
                            if Scalars[parity, w] > 0 and Scalars[2, w] > 0:
                                beta = Scalars[1 - parity, w] / Scalars[parity, w]
                        for k in T.unroll(3):
                            tentative = T.alloc_var("float32", init=P[v, k, w])
                            if mode == "direction" or mode == "direction_finish":
                                tentative = T.if_then_else(
                                    Scalars[2, w] > 0 and RF[4, w] != 0,
                                    A[v, k, w] + beta * P[v, k, w],
                                    0.0,
                                )
                            value = T.if_then_else(
                                RF[4, w] != 0,
                                tentative
                                - T.Cast("float32", RF[2, w]) * History[v, k, w],
                                0.0,
                            )
                            P[v, k, w] = value
                            if mode == "finish" or mode == "direction_finish":
                                Output[w, v, k] = X[v, k, w]
                                rho_row = 0 if mode == "finish" else 1 - parity
                                scale = T.if_then_else(
                                    Scalars[rho_row, w] > 0,
                                    T.rsqrt(Scalars[rho_row, w]),
                                    1.0,
                                )
                                History[v, k, w] = value * scale
                if channels:
                    values0[lane, w] = s0
                    if channels > 1:
                        values1[lane, w] = s1
            if channels:
                T.reduce_sum(values0, sums0, dim=0)
                for w in T.Parallel(worlds):
                    Parts[0, bx, w] = sums0[w]
            if channels > 1:
                T.reduce_sum(values1, sums1, dim=0)
                for w in T.Parallel(worlds):
                    Parts[1, bx, w] = sums1[w]

    return main


@jit
def make_rf_update(n, worlds):
    tile = 128 // worlds
    tiles = T.ceildiv(n, tile)

    @T.prim_func
    def main(
        Inv: T.Tensor((n, 6, worlds), "float32"),
        X: T.Tensor((n, 3, worlds), "float32"),
        R: T.Tensor((n, 3, worlds), "float32"),
        P: T.Tensor((n, 3, worlds), "float32"),
        A: T.Tensor((n, 3, worlds), "float32"),
        Image: T.Tensor((n, 3, worlds), "float32"),
        Parts: T.Tensor((3, tiles, worlds), "float32"),
        Scalars: T.Tensor((3, worlds), "float32"),
        Diagnostic: T.Tensor((worlds, 3), "int32"),
        parity: T.int32,
    ):
        with T.Kernel(tiles, threads=128) as bx:
            rho_values = T.alloc_fragment((tile, worlds), "float32")
            rho_sum = T.alloc_fragment((worlds,), "float32")
            values0 = T.alloc_fragment((tile, worlds), "float32")
            sums0 = T.alloc_fragment((worlds,), "float32")
            values1 = T.alloc_fragment((tile, worlds), "float32")
            sums1 = T.alloc_fragment((worlds,), "float32")
            for lane, w in T.Parallel(tile, worlds):
                v = bx * tile + lane
                rho = T.alloc_var("float32", init=0)
                wz = T.alloc_var("float32", init=0)
                wp = T.alloc_var("float32", init=0)
                if v < n:
                    oldrz, curvature = Scalars[parity, w], Scalars[2, w]
                    alpha = T.alloc_var("float32", init=0)
                    if (
                        oldrz > 0
                        and curvature > 0
                        and curvature < T.infinity("float32")
                    ):
                        alpha = oldrz / curvature
                    elif v == 0 and oldrz > 0:
                        T.atomic_add(Diagnostic[w, 1], 1)
                    r = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        r[k] = R[v, k, w] - alpha * A[v, k, w]
                        R[v, k, w] = r[k]
                        X[v, k, w] += alpha * P[v, k, w]
                    for k in T.unroll(3):
                        z = T.alloc_var("float32", init=0)
                        for j in T.unroll(3):
                            z += Inv[v, sym_index(k, j, 3), w] * r[j]
                        A[v, k, w] = z
                        rho += r[k] * z
                        image = Image[v, k, w]
                        wz += image * z
                        wp += image * P[v, k, w]
                rho_values[lane, w] = rho
                values0[lane, w] = wz
                values1[lane, w] = wp
            T.reduce_sum(rho_values, rho_sum, dim=0)
            T.reduce_sum(values0, sums0, dim=0)
            T.reduce_sum(values1, sums1, dim=0)
            for w in T.Parallel(worlds):
                Parts[0, bx, w] = T.Cast("float32", rho_sum[w])
                Parts[1, bx, w] = sums0[w]
                Parts[2, bx, w] = sums1[w]

    return main


@jit
def make_rf_reduce(worlds, tiles, mode):
    width = (
        T.ceildiv(tiles, 256) * 256
        if mode == "update"
        else max(128, 1 << (int(tiles) - 1).bit_length())
    )
    channels = {"seed": 3, "seed_update": 2, "update": 3}[mode]
    threads = 256 if mode == "update" else 128

    @T.prim_func
    def main(
        Parts: T.Tensor((3, tiles, worlds), "float32"),
        Scalars: T.Tensor((3, worlds), "float32"),
        RF: T.Tensor((5, worlds), "float32"),
        Diagnostic: T.Tensor((worlds, 3), "int32"),
        parity: T.int32,
    ):
        with T.Kernel(worlds, threads=threads) as w:
            values = T.alloc_fragment((channels, width), "float32")
            sums = T.alloc_fragment((channels,), "float32")
            shared = T.alloc_shared((channels,), "float32")
            for k, j in T.Parallel(channels, width):
                values[k, j] = 0
                if j < tiles:
                    values[k, j] = Parts[k, j, w]
            T.reduce_sum(values, sums, dim=1)
            T.copy(sums, shared)
            T.sync_threads()
            for j in T.Parallel(1):
                if mode == "seed":
                    norm, h, num = shared[0], shared[1], shared[2]
                    finite = (
                        T.call_extern("bool", "isfinite", norm)
                        and T.call_extern("bool", "isfinite", h)
                        and T.call_extern("bool", "isfinite", num)
                    )
                    valid = finite and (norm == 0 or h > 0)
                    RF[0, w] = h
                    RF[1, w] = T.if_then_else(valid and norm > 0, num / h, T.float32(0))
                    RF[4, w] = T.Cast("float32", valid)
                    if not valid:
                        T.atomic_add(Diagnostic[w, 1], 1)
                elif mode == "seed_update":
                    finite = (
                        T.call_extern("bool", "isfinite", shared[1])
                        and T.call_extern("bool", "isfinite", shared[0])
                        and shared[0] >= 0
                    )
                    Scalars[0, w] = T.if_then_else(
                        finite and RF[4, w] != 0, T.Cast("float32", shared[0]), 0.0
                    )
                    Scalars[1, w] = 0
                    Scalars[2, w] = 0
                    if not finite:
                        RF[4, w] = 0
                        T.atomic_add(Diagnostic[w, 2], 1)
                    RF[2, w] = T.if_then_else(
                        RF[4, w] != 0 and RF[0, w] > 0,
                        shared[1] / RF[0, w],
                        T.float32(0),
                    )
                elif mode == "update":
                    beta = T.alloc_var("float32", init=0)
                    if Scalars[parity, w] > 0 and Scalars[2, w] > 0:
                        beta = shared[0] / Scalars[parity, w]
                    numerator = T.alloc_var("float32", init=0)
                    if Scalars[2, w] > 0 and RF[4, w] != 0:
                        numerator = shared[1] + beta * shared[2]
                    finite = T.call_extern(
                        "bool", "isfinite", numerator
                    ) and T.call_extern("bool", "isfinite", shared[0])
                    if not finite:
                        RF[4, w] = 0
                        T.atomic_add(Diagnostic[w, 2], 1)
                    Scalars[1 - parity, w] = shared[0]
                    RF[2, w] = T.if_then_else(
                        RF[4, w] != 0 and RF[0, w] > 0,
                        numerator / RF[0, w],
                        T.float32(0),
                    )

    return main
