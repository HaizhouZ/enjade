"""Experimental, scene-independent material block assembly and sparse actions."""

# ruff: noqa: E741
import tilelang.language as T
from vertex_lab.fields import Field
from vertex_lab.tile_types import ElementState, BendingMaterial
from vertex_lab.tile_math import elastic_geometry, membrane_tangent_coefficients
from vertex_lab.tile_local_pcg import bending_action


def element_program(kind, prepare_only=False):
    W, N, E, G, M, NI, NF, NE, NB = (
        T.dynamic(s)
        for s in (
            "worlds",
            "vertices",
            "elements",
            "geometries",
            "materials",
            "ni",
            "nf",
            "prior_count",
            "blocks",
        )
    )
    arity = 3 if kind == 0 else 4
    dim = 2 if kind == 0 else 3

    @T.prim_func
    def main(
        I: T.Tensor((W, NI), "int32"),
        F: T.Tensor((W, NF), "float32"),
        Q: T.Tensor((N, W, 4), "float32"),
        Records: T.Tensor((E, 7), "int32"),
        Geo: T.Tensor((G, W, (4, 2, 8)[kind]), "float32"),
        GeoTail: T.Tensor((G, W), "float32"),
        Mat: T.Tensor((M, W, 2 if kind == 1 else 4), "float32"),
        MatTail: T.Tensor(
            (M, W, 1 if kind == 1 else 2), "uint32" if kind == 1 else "float32"
        ),
        Prior: T.Tensor((NE, W, 2 if kind == 1 else 4), "float32"),
        GS: T.Tensor((5,), "float32"),
        MS: T.Tensor((3, 6), "float32"),
        Blocks: T.Tensor((16, E, W), "float32")
        if prepare_only
        else T.Tensor((9, NB, W), "float32"),
        offset: T.int32,
    ):
        with T.Kernel(T.ceildiv(E * W, 128), threads=128) as bx:
            for lane in T.Parallel(128):
                e, w = (bx * 128 + lane) // W, (bx * 128 + lane) % W
                if e < E:
                    idx, g, mat = Records[e, 0], Records[e, 1], Records[e, 2]
                    dt = F[w, I[w, Field.dt]]
                    x = T.alloc_local((4, 3), "float32")
                    ids = T.alloc_local((4, 1), "int32")
                    q = T.alloc_local((4,), "float32")
                    for c in T.unroll(arity):
                        ids[c, 0] = Records[e, 3 + c]
                        for j in T.vectorized(4):
                            q[j] = Q[ids[c, 0], w, j]
                        for j in T.unroll(3):
                            x[c, j] = q[j]
                    cache = T.alloc_local((1, 32), "float32")
                    for j in T.unroll(32):
                        cache[0, j] = 0
                    if kind == 1:
                        force = T.alloc_local((3,), "float32")
                        dummy = T.alloc_local((4, 3, 1), "float32")
                        flags = T.int32(MatTail[mat, w, 0])
                        material = BendingMaterial(
                            Mat[mat, w, 0] * MS[1, 0],
                            Mat[mat, w, 1] * MS[1, 1],
                            Geo[g, w, 0] * GS[2],
                            Geo[g, w, 1] * GS[3],
                            0,
                            T.float32(T.reinterpret(Prior[idx, w, 1], "uint32")),
                            flags,
                        )
                        bending_action(
                            ElementState(0, 0, x, ids),
                            material,
                            dt,
                            F[w, I[w, Field.length_scale]],
                            dummy,
                            0,
                            force,
                            cache,
                            True,
                        )
                        if prepare_only:
                            for i in T.unroll(13):
                                Blocks[i, e, w] = cache[0, i]
                        else:
                            for a in T.unroll(4):
                                for b in T.unroll(a, 4):
                                    block = (
                                        offset
                                        + (a * 4 - a * (a - 1) // 2 + b - a) * E
                                        + e
                                    )
                                    for i in T.unroll(3):
                                        for j in T.unroll(3):
                                            Blocks[i * 3 + j, block, w] = (
                                                cache[0, 12]
                                                * cache[0, a * 3 + i]
                                                * cache[0, b * 3 + j]
                                            )
                    else:
                        rest = T.alloc_local((9,), "float32")
                        geo = T.alloc_local((8, 3), "float32")
                        normal = T.alloc_local((3,), "float32")
                        correction = T.alloc_local((5,), "float32")
                        gradients = T.alloc_local((arity, dim), "float32")
                        cofactor = T.alloc_local((arity, 3), "float32")
                        deformed = T.alloc_local((arity, 3), "float32")
                        fft = T.alloc_local((3, 3), "float32")
                        flags = T.int32(T.reinterpret(MatTail[mat, w, 1], "uint32"))
                        for j in T.unroll(dim * dim):
                            rest[j] = (Geo[g, w, j] if j < 8 else GeoTail[g, w]) * GS[
                                0 if kind == 0 else 4
                            ]
                        for a in T.unroll(8):
                            for i in T.unroll(3):
                                geo[a, i] = 0
                        elastic_geometry(kind, x, rest, geo)
                        mu = Mat[mat, w, 0] * MS[kind, 0]
                        lm = Mat[mat, w, 3] * MS[kind, 3]
                        damping = T.if_then_else(
                            flags & 2 != 0, 2 * Mat[mat, w, 2] * MS[kind, 2] / dt, 0
                        )
                        measure = (
                            GeoTail[g, w] * GS[1]
                            if kind == 0
                            else F[w, I[w, Field.prior_tet_state] + idx * 19]
                        )
                        if kind == 0:
                            alpha = 1 + MatTail[mat, w, 0] * MS[0, 4]
                            membrane_tangent_coefficients(
                                geo, mu, lm * (geo[7, 0] - alpha), normal, correction
                            )
                        for c in T.unroll(arity):
                            for a in T.unroll(dim):
                                gradients[c, a] = 0
                                for b in T.unroll(dim):
                                    gradients[c, a] += rest[b * dim + a] * (
                                        T.float32(c == b + 1) - T.float32(c == 0)
                                    )
                        for c in T.unroll(arity):
                            for i in T.unroll(3):
                                cofactor[c, i], deformed[c, i] = 0, 0
                                for a in T.unroll(dim):
                                    cofactor[c, i] += gradients[c, a] * geo[3 + a, i]
                                    deformed[c, i] += gradients[c, a] * geo[a, i]
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                fft[i, j] = 0
                                for a in T.unroll(dim):
                                    fft[i, j] += geo[a, i] * geo[a, j]
                        for a in T.unroll(arity):
                            for b in T.unroll(a, arity):
                                dot = T.alloc_var("float32", init=0)
                                for k in T.unroll(dim):
                                    dot += gradients[a, k] * gradients[b, k]
                                normal_coeff = T.alloc_var("float32", init=0)
                                cross_coeff = T.alloc_var("float32", init=0)
                                if kind == 0:
                                    normal_coeff = gradients[a, 0] * (
                                        correction[0] * gradients[b, 0]
                                        + correction[1] * gradients[b, 1]
                                    ) + gradients[a, 1] * (
                                        correction[1] * gradients[b, 0]
                                        + correction[2] * gradients[b, 1]
                                    )
                                    cross_coeff = correction[4] * (
                                        gradients[a, 1] * gradients[b, 0]
                                        - gradients[a, 0] * gradients[b, 1]
                                    )
                                block = (
                                    offset
                                    + (a * arity - a * (a - 1) // 2 + b - a) * E
                                    + e
                                )
                                for i in T.unroll(3):
                                    for j in T.unroll(3):
                                        v = T.alloc_var(
                                            "float32",
                                            init=lm * cofactor[a, i] * cofactor[b, j]
                                            + mu * dot * T.float32(i == j),
                                        )
                                        v += damping * (
                                            dot * fft[i, j]
                                            + deformed[b, i] * deformed[a, j]
                                        )
                                        if kind == 0:
                                            v += (
                                                (correction[3] - mu)
                                                * dot
                                                * T.float32(i == j)
                                            )
                                            v -= normal[i] * normal[j] * normal_coeff
                                            v += cross_coeff * (
                                                T.float32(j == (i + 2) % 3)
                                                * normal[(i + 1) % 3]
                                                - T.float32(j == (i + 1) % 3)
                                                * normal[(i + 2) % 3]
                                            )
                                        Blocks[i * 3 + j, block, w] = T.if_then_else(
                                            flags & 1 != 0, measure * v, 0
                                        )

    return main


def merge_program(packed=False):
    B, U, L, W = (T.dynamic(s) for s in ("blocks", "element_blocks", "links", "worlds"))

    @T.prim_func
    def main(
        Offsets: T.Tensor((B + 1,), "int32"),
        Links: T.Tensor((L,), "int32"),
        Elements: T.Tensor((9, U, W), "float32"),
        Output: T.Tensor((B, W, 12), "float32")
        if packed
        else T.Tensor((B, 9, W), "float32"),
    ):
        with T.Kernel(T.ceildiv(B * W, 128), threads=128) as bx:
            lane = T.get_thread_binding()
            b, w = (bx * 128 + lane) // W, (bx * 128 + lane) % W
            if b < B:
                values = T.alloc_local((3, 4), "float32")
                for i in T.unroll(3):
                    for j in T.unroll(4):
                        values[i, j] = 0
                for step in T.serial(Offsets[b + 1] - Offsets[b]):
                    code = Links[Offsets[b] + step]
                    e, flip = code // 2, code % 2
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            values[i, j] += Elements[
                                T.if_then_else(flip != 0, j * 3 + i, i * 3 + j), e, w
                            ]
                for i in T.unroll(3):
                    if packed:
                        for j in T.vectorized(4):
                            Output[b, w, i * 4 + j] = values[i, j]
                    else:
                        for j in T.unroll(3):
                            Output[b, i * 3 + j, w] = values[i, j]

    return main


def pack_program():
    N, W = T.dynamic("vertices"), T.dynamic("worlds")

    @T.prim_func
    def main(P: T.Tensor((N, 3, W), "float32"), Packed: T.Tensor((N, W, 4), "float32")):
        with T.Kernel(T.ceildiv(N * W, 128), threads=128) as bx:
            lane = T.get_thread_binding()
            v, w = (bx * 128 + lane) // W, (bx * 128 + lane) % W
            if v < N:
                temp = T.alloc_local((4,), "float32")
                for j in T.unroll(3):
                    temp[j] = P[v, j, w]
                temp[3] = 0
                for j in T.vectorized(4):
                    Packed[v, w, j] = temp[j]

    return main


def apply_program(packed=False, vectorized=False, direction_packed=True):
    N, S, W, B, L = (
        T.dynamic(s) for s in ("vertices", "solver_size", "worlds", "blocks", "links")
    )

    @T.prim_func
    def main(
        Rows: T.Tensor((N + 1,), "int32"),
        Columns: T.Tensor((L,), "int32"),
        Blocks: T.Tensor((L,), "int32"),
        Values: T.Tensor((B, W, 12), "float32")
        if packed
        else T.Tensor((B, 9, W), "float32"),
        P: T.Tensor((S, W, 4), "float32")
        if packed and direction_packed
        else T.Tensor((S, 3, W), "float32"),
        Out: T.Tensor((S, 3, W), "float32"),
    ):
        with T.Kernel(T.ceildiv(N * W, 128), threads=128) as bx:
            lane = T.get_thread_binding()
            v, w = (bx * 128 + lane) // W, (bx * 128 + lane) % W
            if v < N:
                acc = T.alloc_local((3,), "float32")
                pv = T.alloc_local((4,), "float32")
                coeff = T.alloc_local((3, 4), "float32")
                for j in T.unroll(3):
                    acc[j] = 0
                for step in T.serial(Rows[v + 1] - Rows[v]):
                    edge = Rows[v] + step
                    column = Columns[edge]
                    code = Blocks[edge]
                    b, flip = code // 2, code % 2
                    if packed:
                        if vectorized:
                            if direction_packed:
                                for j in T.vectorized(4):
                                    pv[j] = P[column, w, j]
                            else:
                                for j in T.unroll(3):
                                    pv[j] = P[column, j, w]
                            for i in T.unroll(3):
                                for j in T.vectorized(4):
                                    coeff[i, j] = Values[b, w, i * 4 + j]
                        else:
                            for j in T.unroll(3):
                                pv[j] = (
                                    P[column, w, j]
                                    if direction_packed
                                    else P[column, j, w]
                                )
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    coeff[i, j] = Values[b, w, i * 4 + j]
                    else:
                        for j in T.unroll(3):
                            pv[j] = P[column, j, w]
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                coeff[i, j] = Values[b, i * 3 + j, w]
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            acc[i] += (
                                T.if_then_else(flip != 0, coeff[j, i], coeff[i, j])
                                * pv[j]
                            )
                for i in T.unroll(3):
                    Out[v, i, w] = acc[i]

    return main


def coupled_program(world_tile=1, rf=False, packed=False):
    """Fuse BSR row gather with existing contact, plane, inertia and RF epilogue."""
    from vertex_lab.tile_world import world_view
    from vertex_lab.tile_types import (
        LocalBatch,
        PlaneContacts,
        WorldState,
        LocalContacts,
    )
    from vertex_lab.tile_local_pcg import contact_action, finish_action

    W, N, S, NI, NF, CAP, PLANES, PRODUCTS, B, L, JOBS = (
        T.dynamic(s)
        for s in (
            "worlds",
            "vertices",
            "solver_size",
            "ni",
            "nf",
            "cap",
            "planes",
            "products",
            "blocks",
            "links",
            "jobs",
        )
    )
    centers = 16 if world_tile == 1 else 8

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((W, NI), "int32"),
        ArgAllF: T.Tensor((W, NF), "float32"),
        ArgAllQ: T.Tensor((W, 3 * N), "float32"),
        ArgAllD: T.Tensor((W, 3 * N), "float32"),
        ArgContactData: T.Tensor((W, 16, CAP), "float32"),
        ArgContactResponse: T.Tensor((W, 5, CAP), "float32"),
        ArgContactPrevious: T.Tensor((1, N, 6, W), "float32"),
        ArgSlotWeights: T.Tensor((W, 4, CAP), "float32"),
        ArgSlotIds: T.Tensor((W, 4, CAP), "int32"),
        ArgPlaneState: T.Tensor((PLANES, N, 4, W), "float32"),
        ArgPlaneActive: T.Tensor((PLANES, N, W), "int32"),
        ArgPlaneDepth: T.Tensor((PLANES, N, W), "float32"),
        ArgPlaneTable: T.Tensor((W, PLANES, 22), "float32"),
        ArgPcgDirection: T.Tensor((S, 3, W), "float32"),
        ArgPcgAction: T.Tensor((S, 3, W), "float32"),
        ArgPcgResidual: T.Tensor((S, 3, W), "float32"),
        ArgPcgProducts: T.Tensor((1, PRODUCTS, W), "float32"),
        ArgRFImage: T.Tensor((S, 3, W), "float32"),
        ArgRFSeed: T.Tensor((3, PRODUCTS, W), "float32"),
        Rows: T.Tensor((T.dynamic("soft_n") + 1,), "int32"),
        Columns: T.Tensor((L,), "int32"),
        Blocks: T.Tensor((L,), "int32"),
        Values: T.Tensor((B, W, 12), "float32")
        if packed
        else T.Tensor((B, 9, W), "float32"),
        Jobs: T.Tensor((1, JOBS, 16), "int32"),
        active_blocks: T.int32,
        product_end: T.int32,
        plane_count: T.int32,
    ):
        with T.Kernel(
            active_blocks,
            T.ceildiv(W, world_tile),
            threads=max(32, centers * 2 * world_tile),
        ) as (physical, wb):
            origin = wb * world_tile
            AllI = world_view(ArgAllI, 0, origin, world_tile)
            AllF = world_view(ArgAllF, 0, origin, world_tile)
            AllQ = world_view(ArgAllQ, 0, origin, world_tile)
            AllD = world_view(ArgAllD, 0, origin, world_tile)
            Data = world_view(ArgContactData, 0, origin, world_tile)
            Response = world_view(ArgContactResponse, 0, origin, world_tile)
            Previous = world_view(ArgContactPrevious, 3, origin, world_tile)
            Weights = world_view(ArgSlotWeights, 0, origin, world_tile)
            Ids = world_view(ArgSlotIds, 0, origin, world_tile)
            PlaneState = world_view(ArgPlaneState, 3, origin, world_tile)
            PlaneActive = world_view(ArgPlaneActive, 2, origin, world_tile)
            PlaneDepth = world_view(ArgPlaneDepth, 2, origin, world_tile)
            PlaneTable = world_view(ArgPlaneTable, 0, origin, world_tile)
            P = world_view(ArgPcgDirection, 2, origin, world_tile)
            Ap = world_view(ArgPcgAction, 2, origin, world_tile)
            R = world_view(ArgPcgResidual, 2, origin, world_tile)
            Products = world_view(ArgPcgProducts, 2, origin, world_tile)
            Image = world_view(ArgRFImage, 2, origin, world_tile)
            Seed = world_view(ArgRFSeed, 2, origin, world_tile)
            layout = T.make_tensor(AllI.access_ptr("r"), (NI,), "int32")
            partial = T.alloc_shared((3, centers, 2, world_tile), "float32")
            bx, subgroup = physical // (16 // centers), physical % (16 // centers)
            for center, part, w in T.Parallel(centers, 2, world_tile):
                v = T.if_then_else(
                    w < AllI.shape[0], Jobs[0, bx, subgroup * centers + center], -1
                )
                ff = T.alloc_local((3,), "float32")
                for i in T.unroll(3):
                    ff[i] = 0
                if v >= 0:
                    if (
                        AllI[w, layout[Field.particle_flags] + v] & 1 != 0
                        and AllF[w, layout[Field.particle_mass] + v] > 0
                    ):
                        I = T.make_tensor(
                            AllI.access_ptr("r", offset=w * NI), (NI,), "int32"
                        )
                        F = T.make_tensor(
                            AllF.access_ptr("r", offset=w * NF), (NF,), "float32"
                        )
                        Q = T.make_tensor(
                            AllQ.access_ptr("r", offset=w * 3 * N), (N, 3), "float32"
                        )
                        if part == 0:
                            coeff = T.alloc_local((3, 4), "float32")
                            pv = T.alloc_local((3,), "float32")
                            for step in T.serial(Rows[v + 1] - Rows[v]):
                                edge = Rows[v] + step
                                column = Columns[edge]
                                code = Blocks[edge]
                                block, flip = code // 2, code % 2
                                for j in T.unroll(3):
                                    pv[j] = P[column, j, w]
                                if packed:
                                    for i in T.unroll(3):
                                        for j in T.vectorized(4):
                                            coeff[i, j] = Values[
                                                block, origin + w, i * 4 + j
                                            ]
                                else:
                                    for i in T.unroll(3):
                                        for j in T.unroll(3):
                                            coeff[i, j] = Values[
                                                block, i * 3 + j, origin + w
                                            ]
                                for i in T.unroll(3):
                                    for j in T.unroll(3):
                                        ff[i] += (
                                            T.if_then_else(
                                                flip != 0, coeff[j, i], coeff[i, j]
                                            )
                                            * pv[j]
                                        )
                        contact_action(
                            WorldState(I, F, Q, layout),
                            LocalContacts(Data, Response, Previous, Weights),
                            Ids,
                            P,
                            ff,
                            v,
                            part,
                            w,
                            ArgAllD,
                            cached=True,
                        )
                for i in T.unroll(3):
                    partial[i, center, part, w] = ff[i]
            T.sync_threads()
            finish_action(
                LocalBatch(AllI, AllF, AllQ, AllD, layout),
                PlaneContacts(
                    PlaneState, PlaneActive, PlaneDepth, PlaneTable, plane_count
                ),
                partial,
                Jobs,
                0,
                bx,
                subgroup,
                P,
                Ap,
                Products,
                0,
                rf=rf,
                residual=R,
                rf_image=Image,
                rf_seed=Seed,
            )
            for w in T.Parallel(world_tile):
                if w < AllI.shape[0]:
                    for step in T.serial(
                        T.ceildiv(product_end - active_blocks, active_blocks)
                    ):
                        p = active_blocks + step * active_blocks + physical
                        if p < product_end:
                            if rf:
                                for i in T.unroll(3):
                                    Seed[i, p, w] = 0
                            else:
                                Products[0, p, w] = 0

    return main


@T.macro
def direct_block(
    kind,
    x,
    row,
    col,
    geo_table,
    geo_tail,
    mat_table,
    mat_tail,
    prior,
    g,
    mat,
    idx,
    w,
    dt,
    scale,
    gs,
    ms,
    floats,
    header,
    acc,
    prepared_state=None,
):
    """One existing element tangent block, accumulated without global staging."""
    if kind == 1:
        cache = T.alloc_local((1, 32), "float32")
        ids = T.alloc_local((4, 1), "int32")
        dummy = T.alloc_local((4, 3, 1), "float32")
        force = T.alloc_local((3,), "float32")
        for c in T.unroll(4):
            ids[c, 0] = c
        if prepared_state is not None:
            for i in T.unroll(13):
                cache[0, i] = prepared_state[idx, i]
        else:
            material = BendingMaterial(
                mat_table[mat, w, 0] * ms[1, 0],
                mat_table[mat, w, 1] * ms[1, 1],
                geo_table[g, w, 0] * gs[2],
                geo_table[g, w, 1] * gs[3],
                0,
                T.float32(T.reinterpret(prior[idx, w, 1], "uint32")),
                T.int32(mat_tail[mat, w, 0]),
            )
            bending_action(
                ElementState(0, 0, x, ids),
                material,
                dt,
                scale,
                dummy,
                0,
                force,
                cache,
                True,
            )
        ga = T.alloc_local((3,), "float32")
        gb = T.alloc_local((3,), "float32")
        for i in T.unroll(3):
            ga[i], gb[i] = 0, 0
            for c in T.unroll(4):
                ga[i] += T.float32(row == c) * cache[0, c * 3 + i]
                gb[i] += T.float32(col == c) * cache[0, c * 3 + i]
        for i in T.unroll(3):
            for j in T.unroll(3):
                acc[i, j] += cache[0, 12] * ga[i] * gb[j]
    else:
        dim = 2 if kind == 0 else 3
        rest = T.alloc_local((9,), "float32")
        geometry = T.alloc_local((8, 3), "float32")
        normal = T.alloc_local((3,), "float32")
        correction = T.alloc_local((5,), "float32")
        ga = T.alloc_local((3,), "float32")
        gb = T.alloc_local((3,), "float32")
        fa = T.alloc_local((3,), "float32")
        fb = T.alloc_local((3,), "float32")
        ma = T.alloc_local((dim,), "float32")
        mb = T.alloc_local((dim,), "float32")
        flags = T.int32(T.reinterpret(mat_tail[mat, w, 1], "uint32"))
        for j in T.unroll(dim * dim):
            rest[j] = (geo_table[g, w, j] if j < 8 else geo_tail[g, w]) * gs[
                0 if kind == 0 else 4
            ]
        for a in T.unroll(8):
            for i in T.unroll(3):
                geometry[a, i] = 0
        if prepared_state is None:
            elastic_geometry(kind, x, rest, geometry)
        else:
            for a in T.unroll(8):
                for i in T.unroll(3):
                    geometry[a, i] = prepared_state[idx, a * 3 + i]
        mu = mat_table[mat, w, 0] * ms[kind, 0]
        lm = mat_table[mat, w, 3] * ms[kind, 3]
        damping = T.if_then_else(
            flags & 2 != 0, 2 * mat_table[mat, w, 2] * ms[kind, 2] / dt, 0
        )
        measure = (
            geo_tail[g, w] * gs[1]
            if kind == 0
            else floats[w, header[w, Field.prior_tet_state] + idx * 19]
        )
        if kind == 0:
            if prepared_state is None:
                alpha = 1 + mat_tail[mat, w, 0] * ms[0, 4]
                membrane_tangent_coefficients(
                    geometry, mu, lm * (geometry[7, 0] - alpha), normal, correction
                )
            else:
                for i in T.unroll(3):
                    normal[i] = prepared_state[idx, 24 + i]
                for i in T.unroll(5):
                    correction[i] = prepared_state[idx, 27 + i]
        for a in T.unroll(dim):
            ma[a], mb[a] = 0, 0
            for b in T.unroll(dim):
                ma[a] += rest[b * dim + a] * (
                    T.float32(row == b + 1) - T.float32(row == 0)
                )
                mb[a] += rest[b * dim + a] * (
                    T.float32(col == b + 1) - T.float32(col == 0)
                )
        dot = T.alloc_var("float32", init=0)
        for a in T.unroll(dim):
            dot += ma[a] * mb[a]
        for i in T.unroll(3):
            ga[i], gb[i], fa[i], fb[i] = 0, 0, 0, 0
            for a in T.unroll(dim):
                ga[i] += ma[a] * geometry[3 + a, i]
                gb[i] += mb[a] * geometry[3 + a, i]
                fa[i] += ma[a] * geometry[a, i]
                fb[i] += mb[a] * geometry[a, i]
        nc = T.alloc_var("float32", init=0)
        cross = T.alloc_var("float32", init=0)
        if kind == 0:
            nc = ma[0] * (correction[0] * mb[0] + correction[1] * mb[1]) + ma[1] * (
                correction[1] * mb[0] + correction[2] * mb[1]
            )
            cross = correction[4] * (ma[1] * mb[0] - ma[0] * mb[1])
        for i in T.unroll(3):
            for j in T.unroll(3):
                fft = T.alloc_var("float32", init=0)
                for a in T.unroll(dim):
                    fft += geometry[a, i] * geometry[a, j]
                value = T.alloc_var(
                    "float32",
                    init=lm * ga[i] * gb[j]
                    + mu * dot * T.float32(i == j)
                    + damping * (dot * fft + fb[i] * fa[j]),
                )
                if kind == 0:
                    value += (correction[3] - mu) * dot * T.float32(i == j) - normal[
                        i
                    ] * normal[j] * nc
                    value += cross * (
                        T.float32(j == (i + 2) % 3) * normal[(i + 1) % 3]
                        - T.float32(j == (i + 1) % 3) * normal[(i + 2) % 3]
                    )
                acc[i, j] += T.if_then_else(flags & 1 != 0, measure * value, 0)


def direct_program(kind, packed=False, prepared=False):
    W, N, E, G, M, NI, NF, NE, B, K, L = (
        T.dynamic(s)
        for s in (
            "worlds",
            "vertices",
            "elements",
            "geometries",
            "materials",
            "ni",
            "nf",
            "prior_count",
            "blocks",
            "kind_blocks",
            "contributors",
        )
    )

    @T.prim_func
    def main(
        I: T.Tensor((W, NI), "int32"),
        F: T.Tensor((W, NF), "float32"),
        Q: T.Tensor((N, W, 4), "float32"),
        Records: T.Tensor((E, 7), "int32"),
        Geo: T.Tensor((G, W, (4, 2, 8)[kind]), "float32"),
        GeoTail: T.Tensor((G, W), "float32"),
        Mat: T.Tensor((M, W, 2 if kind == 1 else 4), "float32"),
        MatTail: T.Tensor(
            (M, W, 1 if kind == 1 else 2), "uint32" if kind == 1 else "float32"
        ),
        Prior: T.Tensor((NE * 32, 1, 1, W), "float32")
        if prepared
        else T.Tensor((NE, W, 2 if kind == 1 else 4), "float32"),
        GS: T.Tensor((5,), "float32"),
        MS: T.Tensor((3, 6), "float32"),
        BlockIds: T.Tensor((K, 2), "int32"),
        Offsets: T.Tensor((K + 1,), "int32"),
        Links: T.Tensor((L, 3), "int32"),
        Output: T.Tensor((B, W, 12), "float32")
        if packed
        else T.Tensor((B, 9, W), "float32"),
    ):
        with T.Kernel(T.ceildiv(K * W, 128), threads=128) as bx:
            lane = T.get_thread_binding()
            row, w = (bx * 128 + lane) // W, (bx * 128 + lane) % W
            if row < K:
                acc = T.alloc_local((3, 4), "float32")
                for i in T.unroll(3):
                    for j in T.unroll(4):
                        acc[i, j] = 0
                for step in T.serial(Offsets[row + 1] - Offsets[row]):
                    link = Offsets[row] + step
                    e, a, b = Links[link, 0], Links[link, 1], Links[link, 2]
                    idx, g, mat = Records[e, 0], Records[e, 1], Records[e, 2]
                    x = T.alloc_local((4, 3), "float32")
                    q = T.alloc_local((4,), "float32")
                    if prepared:
                        state = T.make_tensor(
                            Prior.access_ptr("rw", offset=w),
                            (NE, 32),
                            "float32",
                            strides=(W, NE * W),
                        )
                    else:
                        for c in T.unroll(3 if kind == 0 else 4):
                            for j in T.vectorized(4):
                                q[j] = Q[Records[e, 3 + c], w, j]
                            for j in T.unroll(3):
                                x[c, j] = q[j]
                    direct_block(
                        kind,
                        x,
                        a,
                        b,
                        Geo,
                        GeoTail,
                        Mat,
                        MatTail,
                        Prior,
                        g,
                        mat,
                        idx,
                        w,
                        F[w, I[w, Field.dt]],
                        F[w, I[w, Field.length_scale]],
                        GS,
                        MS,
                        F,
                        I,
                        acc,
                        state if prepared else None,
                    )
                block, first = BlockIds[row, 0], BlockIds[row, 1]
                if packed:
                    for i in T.unroll(3):
                        for j in T.vectorized(4):
                            if first == 0:
                                acc[i, j] += Output[block, w, i * 4 + j]
                            Output[block, w, i * 4 + j] = acc[i, j]
                else:
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            if first == 0:
                                acc[i, j] += Output[block, i * 3 + j, w]
                            Output[block, i * 3 + j, w] = acc[i, j]

    return main


def cached_bending_program(packed=False):
    W, E, B, K, L = (
        T.dynamic(s)
        for s in ("worlds", "elements", "blocks", "kind_blocks", "contributors")
    )

    @T.prim_func
    def main(
        Prepared: T.Tensor((16, E, W), "float32"),
        BlockIds: T.Tensor((K, 2), "int32"),
        Offsets: T.Tensor((K + 1,), "int32"),
        Links: T.Tensor((L, 3), "int32"),
        Output: T.Tensor((B, W, 12), "float32")
        if packed
        else T.Tensor((B, 9, W), "float32"),
    ):
        with T.Kernel(T.ceildiv(K * W, 128), threads=128) as bx:
            lane = T.get_thread_binding()
            row, w = (bx * 128 + lane) // W, (bx * 128 + lane) % W
            if row < K:
                acc = T.alloc_local((3, 4), "float32")
                for i in T.unroll(3):
                    for j in T.unroll(4):
                        acc[i, j] = 0
                for step in T.serial(Offsets[row + 1] - Offsets[row]):
                    link = Offsets[row] + step
                    e, a, b = Links[link, 0], Links[link, 1], Links[link, 2]
                    scale = Prepared[12, e, w]
                    ga = T.alloc_local((3,), "float32")
                    gb = T.alloc_local((3,), "float32")
                    for i in T.unroll(3):
                        ga[i] = Prepared[3 * a + i, e, w]
                        gb[i] = Prepared[3 * b + i, e, w]
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            acc[i, j] += scale * ga[i] * gb[j]
                block, first = BlockIds[row, 0], BlockIds[row, 1]
                if packed:
                    for i in T.unroll(3):
                        for j in T.vectorized(4):
                            if first == 0:
                                acc[i, j] += Output[block, w, i * 4 + j]
                            Output[block, w, i * 4 + j] = acc[i, j]
                else:
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            if first == 0:
                                acc[i, j] += Output[block, i * 3 + j, w]
                            Output[block, i * 3 + j, w] = acc[i, j]

    return main
