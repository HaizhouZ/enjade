"""Hexahedral MPM bulk operator and dependent collision-surface interpolation."""

# ruff: noqa: E741
import tilelang.language.common as T
from vertex_lab.common.tile_math import determinant


from vertex_lab.aot.kernel_api import (
    make_embedding as make_embedding,
    make_embedding_apply as make_embedding_apply,
    make_hex_tangent as make_hex_tangent,
    make_surface_condense as make_surface_condense,
    make_lift_direction as make_lift_direction,
    make_hex_accumulate as make_hex_accumulate,
    make_products as make_products,
    make_bridge_state as make_bridge_state,
    make_hex_step_bound as make_hex_step_bound,
    make_scale_step as make_scale_step,
)


def embedding_program():
    count = T.dynamic("count")

    @T.prim_func
    def main(
        X: T.Tensor((count, 3), "float32"),
        Ids: T.Tensor((count, 27), "int32"),
        Weights: T.Tensor((count, 27), "float32"),
        Status: T.Tensor((1,), "int32"),
        nn: T.int32,
        h: T.float32,
    ):
        nc = nn - 1
        with T.Kernel(T.ceildiv(count, 128), threads=128) as block:
            for lane in T.Parallel(128):
                s = block * 128 + lane
                if s < count:
                    base = T.alloc_local((3,), "int32")
                    frac = T.alloc_local((3,), "float32")
                    valid = T.alloc_var("bool", init=True)
                    for k in T.unroll(3):
                        base[k] = T.Cast("int32", T.floor(X[s, k] / h - 0.5))
                        frac[k] = X[s, k] / h - 0.5 - base[k]
                        valid = valid & (base[k] >= 0) & (base[k] + 1 < nc)
                    if not valid:
                        T.atomic_or(Status[0], 32)
                    for slot in T.serial(27):
                        ix, iy, iz = slot // 9, slot // 3 % 3, slot % 3
                        wx = T.if_then_else(
                            ix == 0,
                            (1 - frac[0]) / 2,
                            T.if_then_else(ix == 1, 0.5, frac[0] / 2),
                        )
                        wy = T.if_then_else(
                            iy == 0,
                            (1 - frac[1]) / 2,
                            T.if_then_else(iy == 1, 0.5, frac[1] / 2),
                        )
                        wz = T.if_then_else(
                            iz == 0,
                            (1 - frac[2]) / 2,
                            T.if_then_else(iz == 1, 0.5, frac[2] / 2),
                        )
                        node = ((base[0] + ix) * nn + base[1] + iy) * nn + base[2] + iz
                        Ids[s, slot] = T.if_then_else(valid, node, 0)
                        Weights[s, slot] = T.if_then_else(valid, wx * wy * wz, 0.0)

    return main


def embedding_apply_program(transpose=False):
    count = T.dynamic("count")
    nodes = T.dynamic("nodes")

    @T.prim_func
    def main(
        Ids: T.Tensor((count, 27), "int32"),
        Weights: T.Tensor((count, 27), "float32"),
        Grid: T.Tensor((nodes, 3), "float32"),
        Surface: T.Tensor((count, 3), "float32"),
    ):
        with T.Kernel(T.ceildiv(count, 128), threads=128) as block:
            for lane in T.Parallel(128):
                s = block * 128 + lane
                if s < count:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0.0)
                        for slot in T.serial(27):
                            if transpose:
                                T.atomic_add(
                                    Grid[Ids[s, slot], k],
                                    Weights[s, slot] * Surface[s, k],
                                )
                            else:
                                value += Weights[s, slot] * Grid[Ids[s, slot], k]
                        if not transpose:
                            Surface[s, k] = value

    return main


def hex_tangent_program():
    geometry_n = T.dynamic("geometry_n")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        Q: T.Tensor((geometry_n, 3), "float32"),
        S: T.Tensor((cells, 9), "float32"),
        C: T.Tensor((cells, 23), "float32"),
        Cache: T.Tensor((cells, 90), "float32"),
        Status: T.Tensor((1,), "int32"),
        nn: T.int32,
        h: T.float32,
        mu: T.float32,
        lam: T.float32,
    ):
        nc = nn - 1
        with T.Kernel(T.ceildiv(cells, 64), threads=64) as block:
            for lane in T.Parallel(64):
                c = block * 64 + lane
                if c < cells:
                    if C[c, 1] > 0:
                        L = T.alloc_local((3, 3), "float32")
                        F = T.alloc_local((3, 3), "float32")
                        A = T.alloc_local((3, 3), "float32")
                        H = T.alloc_local((9, 9), "float32")
                        U = T.alloc_local((9, 9), "float32")
                        cx, cy, cz = c // (nc * nc), c // nc % nc, c % nc
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                L[i, j] = 0
                        for corner in T.serial(8):
                            bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                            node = ((cx + bx) * nn + cy + by) * nn + cz + bz
                            for i in T.unroll(3):
                                L[i, 0] += Q[node, i] * (2 * bx - 1) / (4 * h)
                                L[i, 1] += Q[node, i] * (2 * by - 1) / (4 * h)
                                L[i, 2] += Q[node, i] * (2 * bz - 1) / (4 * h)
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                F[i, j] = 0
                                for k in T.unroll(3):
                                    F[i, j] += L[i, k] * S[c, 3 * k + j]
                        J = determinant(F)
                        if not (J > 0 and J < 1e10):
                            T.atomic_or(Status[0], 64)
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                A[i, j] = (
                                    F[(i + 1) % 3, (j + 1) % 3]
                                    * F[(i + 2) % 3, (j + 2) % 3]
                                    - F[(i + 1) % 3, (j + 2) % 3]
                                    * F[(i + 2) % 3, (j + 1) % 3]
                                ) / T.max(J, 1e-20)
                                Cache[c, 3 * i + j] = C[c, 1] * (
                                    mu * F[i, j]
                                    + (lam * T.log(T.max(J, 1e-20)) - mu) * A[i, j]
                                )
                        coeff = mu - lam * T.log(T.max(J, 1e-20))
                        for i in T.serial(9):
                            for j in T.serial(9):
                                H[i, j] = (
                                    mu * T.float32(i == j)
                                    + lam * A[i // 3, i % 3] * A[j // 3, j % 3]
                                    + coeff * A[i // 3, j % 3] * A[j // 3, i % 3]
                                )
                                U[i, j] = T.float32(i == j)
                        # Symmetric constitutive PSD projection. No gradient change.
                        for sweep in T.serial(12):
                            for p in T.serial(8):
                                for q in T.serial(p + 1, 9):
                                    if T.abs(H[p, q]) > 1e-6 * (
                                        1 + T.abs(H[p, p]) + T.abs(H[q, q])
                                    ):
                                        theta = (H[q, q] - H[p, p]) / (2 * H[p, q])
                                        t = T.copysign(
                                            1
                                            / (
                                                T.abs(theta) + T.sqrt(1 + theta * theta)
                                            ),
                                            theta,
                                        )
                                        cs = 1 / T.sqrt(1 + t * t)
                                        sn = t * cs
                                        apq = H[p, q]
                                        H[p, p] -= t * apq
                                        H[q, q] += t * apq
                                        H[p, q], H[q, p] = 0, 0
                                        for k in T.serial(9):
                                            if k != p and k != q:
                                                ap, aq = H[k, p], H[k, q]
                                                H[k, p], H[p, k] = (
                                                    cs * ap - sn * aq,
                                                    cs * ap - sn * aq,
                                                )
                                                H[k, q], H[q, k] = (
                                                    sn * ap + cs * aq,
                                                    sn * ap + cs * aq,
                                                )
                                            up, uq = U[k, p], U[k, q]
                                            U[k, p], U[k, q] = (
                                                cs * up - sn * uq,
                                                sn * up + cs * uq,
                                            )
                        for i in T.serial(9):
                            for j in T.serial(9):
                                value = T.alloc_var("float32", init=0)
                                for k in T.serial(9):
                                    value += U[i, k] * T.max(H[k, k], 0.0) * U[j, k]
                                Cache[c, 9 + 9 * i + j] = C[c, 1] * value
                    else:
                        for k in T.serial(90):
                            Cache[c, k] = 0

    return main


def surface_condense_program(action=False):
    nodes = T.dynamic("nodes")
    surface = T.dynamic("surface")
    solver_n = T.dynamic("solver_n")
    geometry_n = T.dynamic("geometry_n")
    from vertex_lab.common.tile_math import sym_index

    @T.prim_func
    def main(
        Ids: T.Tensor((surface, 27), "int32"),
        Weights: T.Tensor((surface, 27), "float32"),
        R: T.Tensor((solver_n, 3, 1), "float32"),
        Inv: T.Tensor((solver_n, 6, 1), "float32"),
        P: T.Tensor((solver_n, 3, 1), "float32"),
        Diagonal: T.Tensor((nodes, 3, 3), "float32"),
        Mass: T.Tensor((surface,), "float32"),
        Q: T.Tensor((solver_n, 3), "float32"),
        Target: T.Tensor((solver_n, 3), "float32"),
        ContactH: T.Tensor((1, geometry_n, 6, 1), "float32"),
        dt: T.float32,
    ):
        with T.Kernel(T.ceildiv(surface, 128), threads=128) as block:
            for lane in T.Parallel(128):
                s = block * 128 + lane
                if s < surface:
                    v = nodes + s
                    H = T.alloc_local((3, 3), "float32")
                    if not action:
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                H[i, j] = ContactH[
                                    0, v, sym_index(T.min(i, j), T.max(i, j), 3), 0
                                ]
                    for k in T.unroll(3):
                        value = R[v, k, 0] - Mass[s] / (dt * dt) * (
                            P[v, k, 0] if action else Target[v, k] - Q[v, k]
                        )
                        for slot in T.serial(27):
                            node = Ids[s, slot]
                            weight = Weights[s, slot]
                            T.atomic_add(R[node, k, 0], weight * value)
                            if not action:
                                for j in T.unroll(3):
                                    T.atomic_add(
                                        Diagonal[node, k, j], weight * weight * H[k, j]
                                    )
                        R[v, k, 0] = 0
                        if not action:
                            P[v, k, 0] = 0
                    if not action:
                        for k in T.unroll(6):
                            Inv[v, k, 0] = 0

    return main


def lift_direction_program():
    surface = T.dynamic("surface")
    solver_n = T.dynamic("solver_n")

    @T.prim_func
    def main(
        Ids: T.Tensor((surface, 27), "int32"),
        Weights: T.Tensor((surface, 27), "float32"),
        P: T.Tensor((solver_n, 3, 1), "float32"),
        nodes: T.int32,
    ):
        with T.Kernel(T.ceildiv(surface, 128), threads=128) as block:
            for lane in T.Parallel(128):
                s = block * 128 + lane
                if s < surface:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        for slot in T.serial(27):
                            value += Weights[s, slot] * P[Ids[s, slot], k, 0]
                        P[nodes + s, k, 0] = value

    return main


def hex_accumulate_program(action=False):
    nodes = T.dynamic("nodes")
    cells = T.dynamic("cells")
    solver_n = T.dynamic("solver_n")
    ni = T.dynamic("ni")
    from vertex_lab.common.fields import Field
    from vertex_lab.solver.tile_local_pcg import inverse3
    from vertex_lab.common.tile_math import sym_index

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        S: T.Tensor((cells, 9), "float32"),
        Cache: T.Tensor((cells, 90), "float32"),
        R: T.Tensor((solver_n, 3, 1), "float32"),
        Inv: T.Tensor((solver_n, 6, 1), "float32"),
        P: T.Tensor((solver_n, 3, 1), "float32"),
        Diagonal: T.Tensor((nodes, 3, 3), "float32"),
        nn: T.int32,
        h: T.float32,
    ):
        nc = nn - 1
        layout = I
        with T.Kernel(T.ceildiv(nodes, 64), threads=64) as block:
            for lane in T.Parallel(64):
                node = block * 64 + lane
                if node < nodes:
                    if I[layout[Field.particle_flags] + node] & 1 != 0:
                        x, y, z = node // (nn * nn), node // nn % nn, node % nn
                        g = T.alloc_local((3,), "float32")
                        H = T.alloc_local((3, 3), "float32")
                        inv = T.alloc_local((3, 3), "float32")
                        for i in T.unroll(3):
                            g[i] = R[node, i, 0]
                            for j in T.unroll(3):
                                inv[i, j] = Inv[
                                    node, sym_index(T.min(i, j), T.max(i, j), 3), 0
                                ]
                        if not action:
                            inverse3(inv, H)
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    H[i, j] += Diagonal[node, i, j]
                        for corner in T.serial(8):
                            bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                            cx, cy, cz = x - bx, y - by, z - bz
                            if (
                                cx >= 0
                                and cy >= 0
                                and cz >= 0
                                and cx < nc
                                and cy < nc
                                and cz < nc
                            ):
                                c = (cx * nc + cy) * nc + cz
                                b = T.alloc_local((3,), "float32")
                                for k in T.unroll(3):
                                    b[k] = (
                                        (2 * bx - 1) * S[c, k]
                                        + (2 * by - 1) * S[c, 3 + k]
                                        + (2 * bz - 1) * S[c, 6 + k]
                                    ) / (4 * h)
                                if action:
                                    dF = T.alloc_local((9,), "float32")
                                    for k in T.unroll(9):
                                        dF[k] = 0
                                    for other in T.serial(8):
                                        ox, oy, oz = (
                                            other // 4,
                                            other // 2 % 2,
                                            other % 2,
                                        )
                                        v = ((cx + ox) * nn + cy + oy) * nn + cz + oz
                                        for k in T.unroll(3):
                                            ob = (
                                                (2 * ox - 1) * S[c, k]
                                                + (2 * oy - 1) * S[c, 3 + k]
                                                + (2 * oz - 1) * S[c, 6 + k]
                                            ) / (4 * h)
                                            for j in T.unroll(3):
                                                dF[3 * j + k] += P[v, j, 0] * ob
                                    for i in T.unroll(3):
                                        for j in T.unroll(3):
                                            for k in T.serial(9):
                                                g[i] += (
                                                    b[j]
                                                    * Cache[c, 9 + (3 * i + j) * 9 + k]
                                                    * dF[k]
                                                )
                                else:
                                    for i in T.unroll(3):
                                        for j in T.unroll(3):
                                            g[i] -= Cache[c, 3 * i + j] * b[j]
                                            for k in T.unroll(3):
                                                for l in T.unroll(3):
                                                    H[i, k] += (
                                                        b[j]
                                                        * Cache[
                                                            c,
                                                            9
                                                            + (3 * i + j) * 9
                                                            + 3 * k
                                                            + l,
                                                        ]
                                                        * b[l]
                                                    )
                        for k in T.unroll(3):
                            R[node, k, 0] = g[k]
                        if not action:
                            inverse3(H, inv)
                            for i in T.unroll(3):
                                value = T.alloc_var("float32", init=0)
                                for j in T.unroll(3):
                                    value += inv[i, j] * g[j]
                                    if j >= i:
                                        Inv[node, sym_index(i, j, 3), 0] = inv[i, j]
                                P[node, i, 0] = value

    return main


def products_program():
    n = T.dynamic("n")
    products = T.dynamic("products")

    @T.prim_func
    def main(
        P: T.Tensor((n, 3, 1), "float32"),
        R: T.Tensor((n, 3, 1), "float32"),
        Products: T.Tensor((1, products, 1), "float32"),
    ):
        with T.Kernel(products, threads=128) as block:
            vals = T.alloc_shared((128,), "float32")
            total = T.alloc_shared((1,), "float32")
            for lane in T.Parallel(128):
                node = block * 128 + lane
                vals[lane] = 0
                if node < n:
                    for k in T.unroll(3):
                        vals[lane] += P[node, k, 0] * R[node, k, 0]
            T.reduce_sum(vals, total, dim=0)
            Products[0, block, 0] = total[0]

    return main


def bridge_state_program(finish=False):
    nodes = T.dynamic("nodes")
    surface = T.dynamic("surface")
    geometry_n = T.dynamic("geometry_n")
    ni = T.dynamic("ni")
    nf = T.dynamic("nf")
    from vertex_lab.common.fields import Field

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        Fields: T.Tensor((nf,), "float32"),
        Q: T.Tensor((geometry_n, 3), "float32"),
        Velocity: T.Tensor((geometry_n, 3), "float32"),
        Target: T.Tensor((geometry_n, 3), "float32"),
        Mass: T.Tensor((nodes,), "float32"),
        GridVelocity: T.Tensor((nodes, 3), "float32"),
        GridTarget: T.Tensor((nodes, 3), "float32"),
        Ids: T.Tensor((surface, 27), "int32"),
        Weights: T.Tensor((surface, 27), "float32"),
        SurfaceInitial: T.Tensor((surface, 3), "float32"),
        Status: T.Tensor((1,), "int32"),
        SolverStatus: T.Tensor((1, 3), "int32"),
        nn: T.int32,
        h: T.float32,
        dt: T.float32,
        boundary: T.int32,
        gravity0: T.float32,
        gravity1: T.float32,
        gravity2: T.float32,
    ):
        layout = I
        with T.Kernel(T.ceildiv(nodes + surface, 128), threads=128) as block:
            for lane in T.Parallel(128):
                v = block * 128 + lane
                if v < nodes + surface:
                    if v < nodes:
                        xyz = T.alloc_local((3,), "float32")
                        ix, iy, iz = v // (nn * nn), v // nn % nn, v % nn
                        xyz[0], xyz[1], xyz[2] = ix * h, iy * h, iz * h
                        live = (
                            ix >= boundary
                            and iy >= boundary
                            and iz >= boundary
                            and ix < nn - boundary
                            and iy < nn - boundary
                            and iz < nn - boundary
                            and Mass[v] > 0
                        )
                        if not finish:
                            I[layout[Field.particle_flags] + v] = T.int32(live)
                            Fields[layout[Field.particle_mass] + v] = Mass[v]
                        for k in T.unroll(3):
                            if finish:
                                GridVelocity[v, k] = (Q[v, k] - xyz[k]) / dt
                            else:
                                Q[v, k] = xyz[k]
                                Target[v, k] = xyz[k]
                                g = T.if_then_else(
                                    k == 0,
                                    gravity0,
                                    T.if_then_else(k == 1, gravity1, gravity2),
                                )
                                Velocity[v, k] = T.if_then_else(
                                    live, GridTarget[v, k] - dt * g, 0.0
                                )
                    else:
                        s = v - nodes
                        for k in T.unroll(3):
                            value = T.alloc_var("float32", init=0)
                            for slot in T.serial(27):
                                node = Ids[s, slot]
                                if finish:
                                    idx = (
                                        node // (nn * nn)
                                        if k == 0
                                        else T.if_then_else(
                                            k == 1, node // nn % nn, node % nn
                                        )
                                    )
                                    value += Weights[s, slot] * (Q[node, k] - h * idx)
                                else:
                                    ix, iy, iz = (
                                        node // (nn * nn),
                                        node // nn % nn,
                                        node % nn,
                                    )
                                    live = (
                                        ix >= boundary
                                        and iy >= boundary
                                        and iz >= boundary
                                        and ix < nn - boundary
                                        and iy < nn - boundary
                                        and iz < nn - boundary
                                        and Mass[node] > 0
                                    )
                                    g = T.if_then_else(
                                        k == 0,
                                        gravity0,
                                        T.if_then_else(k == 1, gravity1, gravity2),
                                    )
                                    # Prediction adds gravity independently; account for fixed nodes.
                                    value += Weights[s, slot] * T.if_then_else(
                                        live, GridTarget[node, k], 0.0
                                    )
                            if finish:
                                if (
                                    T.abs(Q[v, k] - SurfaceInitial[s, k] - value)
                                    > 2e-5 * h
                                ):
                                    T.atomic_or(Status[0], 128)
                            else:
                                SurfaceInitial[s, k] = Q[v, k]
                                g = T.if_then_else(
                                    k == 0,
                                    gravity0,
                                    T.if_then_else(k == 1, gravity1, gravity2),
                                )
                                Velocity[v, k] = value - dt * g
                    if finish and v == 0 and SolverStatus[0, 2] != 0:
                        T.atomic_or(Status[0], 256)

    return main


def hex_step_bound_program():
    geometry_n = T.dynamic("geometry_n")
    cells = T.dynamic("cells")

    @T.prim_func
    def main(
        Q: T.Tensor((geometry_n, 3), "float32"),
        D: T.Tensor((geometry_n, 3), "float32"),
        C: T.Tensor((cells, 23), "float32"),
        Alpha: T.Tensor((1,), "float32"),
        nn: T.int32,
        h: T.float32,
    ):
        nc = nn - 1
        with T.Kernel(T.ceildiv(cells, 128), threads=128) as block:
            for lane in T.Parallel(128):
                c = block * 128 + lane
                if c < cells and C[c, 1] > 0:
                    L = T.alloc_local((3, 3), "float32")
                    Delta = T.alloc_local((3, 3), "float32")
                    cx, cy, cz = c // (nc * nc), c // nc % nc, c % nc
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            L[i, j], Delta[i, j] = 0, 0
                    for corner in T.serial(8):
                        bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                        node = ((cx + bx) * nn + cy + by) * nn + cz + bz
                        for j in T.unroll(3):
                            sign = (
                                (2 * bx - 1)
                                if j == 0
                                else ((2 * by - 1) if j == 1 else (2 * bz - 1))
                            )
                            for i in T.unroll(3):
                                L[i, j] += Q[node, i] * sign / (4 * h)
                                Delta[i, j] += D[node, i] * sign / (4 * h)
                    det = determinant(L)
                    norm2 = T.alloc_var("float32", init=0)
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            value = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                inv = (
                                    L[(k + 1) % 3, (i + 1) % 3]
                                    * L[(k + 2) % 3, (i + 2) % 3]
                                    - L[(k + 1) % 3, (i + 2) % 3]
                                    * L[(k + 2) % 3, (i + 1) % 3]
                                ) / T.max(det, 1e-20)
                                value += inv * Delta[k, j]
                            norm2 += value * value
                    bound = T.min(1.0, 0.9 / T.max(T.sqrt(norm2), 1e-20))
                    T.atomic_min(Alpha[0], bound)

    return main


def scale_step_program():
    geometry_n = T.dynamic("geometry_n")
    solver_n = T.dynamic("solver_n")

    @T.prim_func
    def main(
        D: T.Tensor((geometry_n, 3), "float32"),
        SolverD: T.Tensor((solver_n, 3, 1), "float32"),
        Alpha: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(T.max(geometry_n, solver_n), 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                v = block * 128 + lane
                for k in T.unroll(3):
                    if v < geometry_n:
                        D[v, k] *= Alpha[0]
                    if v < solver_n:
                        SolverD[v, k, 0] *= Alpha[0]

    return main
