"""RF vector passes with FP32 vectors, block partials and global RF scalars."""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_body_math import block_precondition


@T.macro
def rf_update_scalars(shared, Scalars, RF, Diagnostic, parity, w, bodies):
    rho = T.if_then_else(bodies and shared[0] <= RF[3, w], 0.0, shared[0])
    beta = T.alloc_var("float32", init=0)
    if Scalars[parity, w] > 0 and Scalars[2, w] > 0:
        beta = rho / Scalars[parity, w]
    numerator = T.alloc_var("float32", init=0)
    if Scalars[2, w] > 0 and RF[4, w] != 0:
        numerator = shared[1] + beta * shared[2]
    finite = T.call_extern("bool", "isfinite", numerator) and T.call_extern(
        "bool", "isfinite", shared[0]
    )
    if not finite:
        RF[4, w] = 0
        T.atomic_add(Diagnostic[w, 2], 1)
    Scalars[1 - parity, w] = rho
    RF[2, w] = T.if_then_else(
        RF[4, w] != 0 and RF[0, w] > 0 and (not bodies or rho > 0),
        numerator / RF[0, w],
        T.float32(0),
    )


@jit
def make_rf_vectors(n, worlds, mode, bodies=0, geometry_n=0):
    tile = 128 // worlds
    soft_n = n - 2 * bodies
    units = n - bodies
    tiles = T.ceildiv(units, tile)
    channels = {
        "seed_update": 3 if bodies else 2,
    }.get(mode, 0)

    @T.prim_func
    def main(
        Inv: T.Tensor((n, 6, worlds), "float32"),
        Output: T.Tensor((worlds, geometry_n or n, 3), "float32"),
        X: T.Tensor((n, 3, worlds), "float32"),
        R: T.Tensor((n, 3, worlds), "float32"),
        P: T.Tensor((n, 3, worlds), "float32"),
        A: T.Tensor((n, 3, worlds), "float32"),
        History: T.Tensor((n, 3, worlds), "float32"),
        Image: T.Tensor((n, 3, worlds), "float32"),
        Parts: T.Tensor((3, tiles, worlds), "float32"),
        Scalars: T.Tensor((3, worlds), "float32"),
        RF: T.Tensor((5, worlds), "float32"),
        BodyInv: T.Tensor(
            (
                max(1, bodies),
                6 if bodies else 1,
                6 if bodies else 1,
                worlds if bodies else 1,
            ),
            "float32",
        ),
        parity: T.int32,
    ):
        with T.Kernel(tiles, threads=128) as bx:
            if channels:
                values0 = T.alloc_fragment((tile, worlds), "float32")
                sums0 = T.alloc_fragment((worlds,), "float32")
            if channels > 1:
                values1 = T.alloc_fragment((tile, worlds), "float32")
                sums1 = T.alloc_fragment((worlds,), "float32")
            if channels > 2:
                values2 = T.alloc_fragment((tile, worlds), "float32")
                sums2 = T.alloc_fragment((worlds,), "float32")
            for lane, w in T.Parallel(tile, worlds):
                unit = bx * tile + lane
                v = T.if_then_else(unit < soft_n, unit, soft_n + 2 * (unit - soft_n))
                dims = T.if_then_else(unit < soft_n, 3, 6) if bodies else 3
                s0 = T.alloc_var("float32", init=0)
                s1 = T.alloc_var("float32", init=0)
                s2 = T.alloc_var("float32", init=0)
                if unit < units:
                    if mode == "seed_update":
                        if bodies:
                            original = T.alloc_local((6,), "float32")
                            initial_z = T.alloc_local((6,), "float32")
                            for k in T.unroll(6):
                                if k < dims:
                                    original[k] = R[v + k // 3, k % 3, w]
                            block_precondition(
                                Inv, BodyInv, v, w, soft_n, bodies, original, initial_z
                            )
                            for k in T.unroll(6):
                                if k < dims:
                                    s2 += original[k] * initial_z[k]
                        r = T.alloc_local((6 if bodies else 3,), "float32")
                        for k in T.unroll(6 if bodies else 3):
                            if k < dims:
                                X[v + k // 3, k % 3, w] = (
                                    T.Cast("float32", RF[1, w])
                                    * History[v + k // 3, k % 3, w]
                                )
                                r[k] = (
                                    R[v + k // 3, k % 3, w]
                                    - T.Cast("float32", RF[1, w])
                                    * Image[v + k // 3, k % 3, w]
                                )
                                R[v + k // 3, k % 3, w] = r[k]
                        zvec = T.alloc_local((6 if bodies else 3,), "float32")
                        block_precondition(Inv, BodyInv, v, w, soft_n, bodies, r, zvec)
                        for k in T.unroll(6 if bodies else 3):
                            if k < dims:
                                z = zvec[k]
                                value = T.if_then_else(RF[4, w] != 0, z, 0.0)
                                P[v + k // 3, k % 3, w] = value
                                s0 += r[k] * z
                                s1 += Image[v + k // 3, k % 3, w] * value
                    else:
                        beta = T.alloc_var("float32", init=0)
                        if mode == "direction" or mode == "direction_finish":
                            if Scalars[parity, w] > 0 and Scalars[2, w] > 0:
                                beta = Scalars[1 - parity, w] / Scalars[parity, w]
                        for k in T.unroll(6 if bodies else 3):
                            if k < dims:
                                tentative = T.alloc_var(
                                    "float32", init=P[v + k // 3, k % 3, w]
                                )
                                if mode == "direction" or mode == "direction_finish":
                                    tentative = T.if_then_else(
                                        Scalars[2, w] > 0 and RF[4, w] != 0,
                                        A[v + k // 3, k % 3, w]
                                        + beta * P[v + k // 3, k % 3, w],
                                        0.0,
                                    )
                                active_rho = Scalars[
                                    0 if mode in ("project", "finish") else 1 - parity,
                                    w,
                                ]
                                value = T.if_then_else(
                                    RF[4, w] != 0 and (not bodies or active_rho > 0),
                                    tentative
                                    - T.Cast("float32", RF[2, w])
                                    * History[v + k // 3, k % 3, w],
                                    0.0,
                                )
                                P[v + k // 3, k % 3, w] = value
                                if mode == "finish" or mode == "direction_finish":
                                    if unit < soft_n:
                                        Output[w, v, k] = X[v, k, w]
                                    rho_row = 0 if mode == "finish" else 1 - parity
                                    scale = T.if_then_else(
                                        Scalars[rho_row, w] > 0,
                                        T.rsqrt(Scalars[rho_row, w]),
                                        1.0,
                                    )
                                    History[v + k // 3, k % 3, w] = value * scale
                if channels:
                    values0[lane, w] = s0
                    if channels > 1:
                        values1[lane, w] = s1
                    if channels > 2:
                        values2[lane, w] = s2
            if channels:
                T.reduce_sum(values0, sums0, dim=0)
                for w in T.Parallel(worlds):
                    Parts[0, bx, w] = sums0[w]
            if channels > 1:
                T.reduce_sum(values1, sums1, dim=0)
                for w in T.Parallel(worlds):
                    Parts[1, bx, w] = sums1[w]
            if channels > 2:
                T.reduce_sum(values2, sums2, dim=0)
                for w in T.Parallel(worlds):
                    Parts[2, bx, w] = sums2[w]

    return main


@jit
def make_rf_update(n, worlds, bodies=0):
    tile = 128 // worlds
    soft_n = n - 2 * bodies
    units = n - bodies
    tiles = T.ceildiv(units, tile)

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
        BodyInv: T.Tensor(
            (
                max(1, bodies),
                6 if bodies else 1,
                6 if bodies else 1,
                worlds if bodies else 1,
            ),
            "float32",
        ),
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
                unit = bx * tile + lane
                v = T.if_then_else(unit < soft_n, unit, soft_n + 2 * (unit - soft_n))
                dims = T.if_then_else(unit < soft_n, 3, 6) if bodies else 3
                rho = T.alloc_var("float32", init=0)
                wz = T.alloc_var("float32", init=0)
                wp = T.alloc_var("float32", init=0)
                if unit < units:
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
                    r = T.alloc_local((6 if bodies else 3,), "float32")
                    for k in T.unroll(6 if bodies else 3):
                        if k < dims:
                            r[k] = (
                                R[v + k // 3, k % 3, w]
                                - alpha * A[v + k // 3, k % 3, w]
                            )
                            R[v + k // 3, k % 3, w] = r[k]
                            X[v + k // 3, k % 3, w] += alpha * P[v + k // 3, k % 3, w]
                    zvec = T.alloc_local((6 if bodies else 3,), "float32")
                    block_precondition(Inv, BodyInv, v, w, soft_n, bodies, r, zvec)
                    for k in T.unroll(6 if bodies else 3):
                        if k < dims:
                            z = zvec[k]
                            A[v + k // 3, k % 3, w] = z
                            rho += r[k] * z
                            image = Image[v + k // 3, k % 3, w]
                            wz += image * z
                            wp += image * P[v + k // 3, k % 3, w]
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
def make_rf_reduce(worlds, tiles, mode, bodies=0):
    width = (
        T.ceildiv(tiles, 256) * 256
        if mode == "update"
        else max(128, 1 << (int(tiles) - 1).bit_length())
    )
    channels = {"seed": 3, "seed_update": 3 if bodies else 2, "update": 3}[mode]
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
                        and (
                            T.call_extern("bool", "isfinite", shared[2])
                            and shared[2] >= 0
                            if bodies
                            else True
                        )
                    )
                    if bodies:
                        RF[3, w] = shared[2] * T.float32(2.0**-40)
                    rho = T.if_then_else(
                        bodies and shared[0] <= RF[3, w], 0.0, shared[0]
                    )
                    Scalars[0, w] = T.if_then_else(
                        finite and RF[4, w] != 0, T.Cast("float32", rho), 0.0
                    )
                    Scalars[1, w] = 0
                    Scalars[2, w] = 0
                    if not finite:
                        RF[4, w] = 0
                        T.atomic_add(Diagnostic[w, 2], 1)
                    RF[2, w] = T.if_then_else(
                        RF[4, w] != 0
                        and RF[0, w] > 0
                        and (not bodies or Scalars[0, w] > 0),
                        shared[1] / RF[0, w],
                        T.float32(0),
                    )
                elif mode == "update":
                    rf_update_scalars(
                        shared, Scalars, RF, Diagnostic, parity, w, bodies
                    )

    return main


@jit
def make_rf_update_fused(
    n, worlds, bodies, products_count, geometry_n, finish, live_products=None
):
    live_products = products_count if live_products is None else live_products
    tile = 128
    soft_n = n - 2 * bodies
    units = n - bodies
    tiles = T.ceildiv(units, 128 // worlds)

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
        BodyInv: T.Tensor(
            (
                max(1, bodies),
                6 if bodies else 1,
                6 if bodies else 1,
                worlds if bodies else 1,
            ),
            "float32",
        ),
        History: T.Tensor((n, 3, worlds), "float32"),
        RF: T.Tensor((5, worlds), "float32"),
        Output: T.Tensor((worlds, geometry_n, 3), "float32"),
        Products: T.Tensor((1, products_count, worlds), "float32"),
        parity: T.int32,
    ):
        with T.Kernel(worlds, threads=128) as w:
            rho_values = T.alloc_fragment((tile, 1), "float32")
            rho_sum = T.alloc_fragment((1,), "float32")
            values0 = T.alloc_fragment((tile, 1), "float32")
            sums0 = T.alloc_fragment((1,), "float32")
            values1 = T.alloc_fragment((tile, 1), "float32")
            sums1 = T.alloc_fragment((1,), "float32")
            curvature_values = T.alloc_fragment(
                (T.ceildiv(live_products, 256) * 256,), "float32"
            )
            curvature_sum = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(T.ceildiv(live_products, 256) * 256):
                curvature_values[j] = T.if_then_else(
                    j < live_products, Products[0, j, w], 0.0
                )
            T.reduce_sum(curvature_values, curvature_sum, dim=0)
            for once in T.Parallel(1):
                Scalars[2, w] = curvature_sum[0]
            T.sync_threads()
            for lane, local_world in T.Parallel(tile, 1):
                unit = lane
                v = T.if_then_else(unit < soft_n, unit, soft_n + 2 * (unit - soft_n))
                dims = T.if_then_else(unit < soft_n, 3, 6) if bodies else 3
                rho = T.alloc_var("float32", init=0)
                wz = T.alloc_var("float32", init=0)
                wp = T.alloc_var("float32", init=0)
                if unit < units:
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
                    r = T.alloc_local((6 if bodies else 3,), "float32")
                    for k in T.unroll(6 if bodies else 3):
                        if k < dims:
                            r[k] = (
                                R[v + k // 3, k % 3, w]
                                - alpha * A[v + k // 3, k % 3, w]
                            )
                            R[v + k // 3, k % 3, w] = r[k]
                            X[v + k // 3, k % 3, w] += alpha * P[v + k // 3, k % 3, w]
                    zvec = T.alloc_local((6 if bodies else 3,), "float32")
                    block_precondition(Inv, BodyInv, v, w, soft_n, bodies, r, zvec)
                    for k in T.unroll(6 if bodies else 3):
                        if k < dims:
                            z = zvec[k]
                            A[v + k // 3, k % 3, w] = z
                            rho += r[k] * z
                            image = Image[v + k // 3, k % 3, w]
                            wz += image * z
                            wp += image * P[v + k // 3, k % 3, w]
                rho_values[lane, 0] = rho
                values0[lane, 0] = wz
                values1[lane, 0] = wp
            T.reduce_sum(rho_values, rho_sum, dim=0)
            T.reduce_sum(values0, sums0, dim=0)
            T.reduce_sum(values1, sums1, dim=0)
            shared = T.alloc_shared((3,), "float32")
            for once in T.Parallel(1):
                shared[0] = rho_sum[0]
                shared[1] = sums0[0]
                shared[2] = sums1[0]
            T.sync_threads()
            for once in T.Parallel(1):
                rf_update_scalars(shared, Scalars, RF, Diagnostic, parity, w, bodies)
            T.sync_threads()
            for unit in T.Parallel(tile):
                if unit < units:
                    v = T.if_then_else(
                        unit < soft_n, unit, soft_n + 2 * (unit - soft_n)
                    )
                    dims = T.if_then_else(unit < soft_n, 3, 6) if bodies else 3
                    beta = T.alloc_var("float32", init=0)
                    if Scalars[parity, w] > 0 and Scalars[2, w] > 0:
                        beta = Scalars[1 - parity, w] / Scalars[parity, w]
                    for k in T.unroll(6 if bodies else 3):
                        if k < dims:
                            tentative = T.if_then_else(
                                Scalars[2, w] > 0 and RF[4, w] != 0,
                                A[v + k // 3, k % 3, w]
                                + beta * P[v + k // 3, k % 3, w],
                                0.0,
                            )
                            value = T.if_then_else(
                                RF[4, w] != 0
                                and (not bodies or Scalars[1 - parity, w] > 0),
                                tentative - RF[2, w] * History[v + k // 3, k % 3, w],
                                0.0,
                            )
                            P[v + k // 3, k % 3, w] = value
                            if finish:
                                if unit < soft_n:
                                    Output[w, v, k] = X[v, k, w]
                                scale = T.if_then_else(
                                    Scalars[1 - parity, w] > 0,
                                    T.rsqrt(Scalars[1 - parity, w]),
                                    1.0,
                                )
                                History[v + k // 3, k % 3, w] = value * scale

    return main
