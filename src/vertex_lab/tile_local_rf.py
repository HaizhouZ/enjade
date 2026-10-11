"""RF vector passes with FP32 vectors, block partials and global RF scalars."""

import tilelang.language.common as T
from .tile_world import world_view
from .tile_body_math import block_precondition


from vertex_lab.kernel_api import (
    make_rf_vectors as make_rf_vectors,
    make_rf_update as make_rf_update,
    make_rf_reduce as make_rf_reduce,
    make_rf_update_fused as make_rf_update_fused,
)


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


@T.macro
def rf_seed_scalars(shared, RF, Diagnostic, w):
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


@T.macro
def rf_seed_update_scalars(shared, Scalars, RF, Diagnostic, w, bodies):
    finite = (
        T.call_extern("bool", "isfinite", shared[1])
        and T.call_extern("bool", "isfinite", shared[0])
        and shared[0] >= 0
        and (
            (T.call_extern("bool", "isfinite", shared[2]) and shared[2] >= 0)
            if bodies
            else True
        )
    )
    if bodies:
        RF[3, w] = shared[2] * T.float32(2.0**-40)
    rho = T.if_then_else(bodies and shared[0] <= RF[3, w], 0.0, shared[0])
    Scalars[0, w] = T.if_then_else(
        finite and RF[4, w] != 0, T.Cast("float32", rho), 0.0
    )
    Scalars[1, w] = 0
    Scalars[2, w] = 0
    if not finite:
        RF[4, w] = 0
        T.atomic_add(Diagnostic[w, 2], 1)
    RF[2, w] = T.if_then_else(
        RF[4, w] != 0 and RF[0, w] > 0 and (not bodies or Scalars[0, w] > 0),
        shared[1] / RF[0, w],
        T.float32(0),
    )


def rf_vectors_program(mode, bodies=False, world_tile=1):
    batch_worlds = T.dynamic("batch_worlds")
    if world_tile not in (1, 8):
        raise ValueError("Supported vector world tiles are 1 and 8")
    worlds = world_tile
    n, geometry_n, tiles, body_storage = (
        T.dynamic(x) for x in ("n", "geometry_n", "tiles", "body_storage")
    )
    tile = 128 // worlds
    channels = {
        "seed_update": 3 if bodies else 2,
    }.get(mode, 0)

    @T.prim_func
    def main(
        ArgInv: T.Tensor((n, 6, batch_worlds), "float32"),
        ArgOutput: T.Tensor((batch_worlds, geometry_n, 3), "float32"),
        ArgX: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgR: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgP: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgA: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgHistory: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgImage: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgParts: T.Tensor((3, tiles, batch_worlds), "float32"),
        ArgScalars: T.Tensor((3, batch_worlds), "float32"),
        ArgRF: T.Tensor((5, batch_worlds), "float32"),
        ArgBodyInv: T.Tensor(
            (
                body_storage,
                6 if bodies else 1,
                6 if bodies else 1,
                batch_worlds if bodies else 1,
            ),
            "float32",
        ),
        parity: T.int32,
        body_count: T.int32,
    ):
        soft_n = n - 2 * body_count
        units = n - body_count
        with T.Kernel(tiles, T.ceildiv(batch_worlds, worlds), threads=128) as (
            bx,
            world_block,
        ):
            world = world_block * worlds
            Inv = world_view(ArgInv, 2, world, worlds)
            Output = world_view(ArgOutput, 0, world, worlds)
            X = world_view(ArgX, 2, world, worlds)
            R = world_view(ArgR, 2, world, worlds)
            P = world_view(ArgP, 2, world, worlds)
            A = world_view(ArgA, 2, world, worlds)
            History = world_view(ArgHistory, 2, world, worlds)
            Image = world_view(ArgImage, 2, world, worlds)
            Parts = world_view(ArgParts, 2, world, worlds)
            Scalars = world_view(ArgScalars, 1, world, worlds)
            RF = world_view(ArgRF, 1, world, worlds)
            BodyInv = world_view(ArgBodyInv, 3, world, worlds)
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
                if unit < units and w < Inv.shape[2]:
                    if mode == "seed_update":
                        if bodies:
                            original = T.alloc_local((6 if bodies else 3,), "float32")
                            initial_z = T.alloc_local((6 if bodies else 3,), "float32")
                            for k in T.unroll(6 if bodies else 3):
                                if k < dims:
                                    original[k] = R[v + k // 3, k % 3, w]
                            block_precondition(
                                Inv, BodyInv, v, w, soft_n, bodies, original, initial_z
                            )
                            for k in T.unroll(6 if bodies else 3):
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
                    if w < Inv.shape[2]:
                        Parts[0, bx, w] = sums0[w]
            if channels > 1:
                T.reduce_sum(values1, sums1, dim=0)
                for w in T.Parallel(worlds):
                    if w < Inv.shape[2]:
                        Parts[1, bx, w] = sums1[w]
            if channels > 2:
                T.reduce_sum(values2, sums2, dim=0)
                for w in T.Parallel(worlds):
                    if w < Inv.shape[2]:
                        Parts[2, bx, w] = sums2[w]

    return main


def rf_update_program(bodies=False, world_tile=1):
    batch_worlds = T.dynamic("batch_worlds")
    if world_tile not in (1, 8):
        raise ValueError("Supported vector world tiles are 1 and 8")
    worlds = world_tile
    n, tiles, body_storage = (T.dynamic(x) for x in ("n", "tiles", "body_storage"))
    tile = 128 // worlds

    @T.prim_func
    def main(
        ArgInv: T.Tensor((n, 6, batch_worlds), "float32"),
        ArgX: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgR: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgP: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgA: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgImage: T.Tensor((n, 3, batch_worlds), "float32"),
        ArgParts: T.Tensor((3, tiles, batch_worlds), "float32"),
        ArgScalars: T.Tensor((3, batch_worlds), "float32"),
        ArgDiagnostic: T.Tensor((batch_worlds, 3), "int32"),
        ArgBodyInv: T.Tensor(
            (
                body_storage,
                6 if bodies else 1,
                6 if bodies else 1,
                batch_worlds if bodies else 1,
            ),
            "float32",
        ),
        parity: T.int32,
        body_count: T.int32,
    ):
        soft_n = n - 2 * body_count
        units = n - body_count
        with T.Kernel(tiles, T.ceildiv(batch_worlds, worlds), threads=128) as (
            bx,
            world_block,
        ):
            world = world_block * worlds
            Inv = world_view(ArgInv, 2, world, worlds)
            X = world_view(ArgX, 2, world, worlds)
            R = world_view(ArgR, 2, world, worlds)
            P = world_view(ArgP, 2, world, worlds)
            A = world_view(ArgA, 2, world, worlds)
            Image = world_view(ArgImage, 2, world, worlds)
            Parts = world_view(ArgParts, 2, world, worlds)
            Scalars = world_view(ArgScalars, 1, world, worlds)
            Diagnostic = world_view(ArgDiagnostic, 0, world, worlds)
            BodyInv = world_view(ArgBodyInv, 3, world, worlds)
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
                if unit < units and w < Inv.shape[2]:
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
                if w < Inv.shape[2]:
                    Parts[0, bx, w] = T.Cast("float32", rho_sum[w])
                    Parts[1, bx, w] = sums0[w]
                    Parts[2, bx, w] = sums1[w]

    return main


def rf_reduce_program(mode, bodies=False):
    worlds, tiles = T.dynamic("worlds"), T.dynamic("tiles")
    width = 256 if mode == "update" else 128
    channels = {"seed": 3, "seed_update": 3 if bodies else 2, "update": 3}[mode]
    threads = width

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
            T.clear(values)
            for block in T.serial(T.ceildiv(tiles, width)):
                for k, lane in T.Parallel(channels, width):
                    j = block * width + lane
                    if j < tiles:
                        values[k, lane] += Parts[k, j, w]
            T.reduce_sum(values, sums, dim=1)
            T.copy(sums, shared)
            T.sync_threads()
            for j in T.Parallel(1):
                if mode == "seed":
                    rf_seed_scalars(shared, RF, Diagnostic, w)
                elif mode == "seed_update":
                    rf_seed_update_scalars(shared, Scalars, RF, Diagnostic, w, bodies)
                elif mode == "update":
                    rf_update_scalars(
                        shared, Scalars, RF, Diagnostic, parity, w, bodies
                    )

    return main


def rf_update_fused_program(bodies=False, finish=False, register_vectors=False):
    n, worlds, tiles, products_count, geometry_n, body_storage = (
        T.dynamic(x)
        for x in (
            "n",
            "worlds",
            "tiles",
            "products_count",
            "geometry_n",
            "body_storage",
        )
    )
    tile = 128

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
                body_storage,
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
        body_count: T.int32,
        live_products: T.int32,
    ):
        soft_n = n - 2 * body_count
        units = n - body_count
        with T.Kernel(worlds, threads=128) as w:
            if register_vectors:
                zcache = T.alloc_fragment((128, 6 if bodies else 3), "float32")
                pcache = T.alloc_fragment((128, 6 if bodies else 3), "float32")
            rho_values = T.alloc_fragment((tile, 1), "float32")
            rho_sum = T.alloc_fragment((1,), "float32")
            values0 = T.alloc_fragment((tile, 1), "float32")
            sums0 = T.alloc_fragment((1,), "float32")
            values1 = T.alloc_fragment((tile, 1), "float32")
            sums1 = T.alloc_fragment((1,), "float32")
            curvature_values = T.alloc_fragment((256,), "float32")
            curvature_sum = T.alloc_fragment((1,), "float32")
            T.clear(curvature_values)
            for block in T.serial(T.ceildiv(live_products, 256)):
                for lane in T.Parallel(256):
                    j = block * 256 + lane
                    if j < live_products:
                        curvature_values[lane] += Products[0, j, w]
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
                            if register_vectors:
                                pcache[unit, k] = P[v + k // 3, k % 3, w]
                                zcache[unit, k] = z
                            else:
                                A[v + k // 3, k % 3, w] = z
                            rho += r[k] * z
                            image = Image[v + k // 3, k % 3, w]
                            wz += image * z
                            if register_vectors:
                                wp += image * pcache[unit, k]
                            else:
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
                            tentative = T.alloc_var("float32", init=0)
                            if Scalars[2, w] > 0 and RF[4, w] != 0:
                                if register_vectors:
                                    tentative = zcache[unit, k] + beta * pcache[unit, k]
                                else:
                                    tentative = (
                                        A[v + k // 3, k % 3, w]
                                        + beta * P[v + k // 3, k % 3, w]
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
