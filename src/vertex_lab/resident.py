# ruff: noqa: E741
"""Cooperative color sweep with owned shared position/displacement tiles."""

import tilelang
import tilelang.language as T
from .tile_math import membrane, bending, tet, contact, determinant, position


@T.macro
def assembly(v, j, adj, I, F, Q, L, K, ff, hh, cf, ch, cache=None, base=0, extent=0):
    dt = F[I[48]]
    flags = T.alloc_local((4,), "int32")
    for k in T.unroll(3):
        ff[k] = 0.0
        cf[k] = 0.0
        for l in T.unroll(3):
            hh[k, l] = 0.0
            ch[k, l] = 0.0
    if (I[I[4] + v] & 1) != 0 and F[I[32] + v] != 0:
        for k in T.serial(T.ceildiv(I[I[11] + v + 1] - I[I[11] + v], adj)):
            p = I[I[11] + v] + k * adj + j
            if p < I[I[11] + v + 1]:
                e = I[I[12] + p]
                membrane(e // 3, e % 3, I, F, Q, dt, ff, hh, cache, base, extent)
        for k in T.serial(T.ceildiv(I[I[15] + v + 1] - I[I[15] + v], adj)):
            p = I[I[15] + v] + k * adj + j
            if p < I[I[15] + v + 1]:
                e = I[I[16] + p]
                bending(e // 4, e % 4, I, F, Q, dt, ff, hh, cache, base, extent)
        for k in T.serial(T.ceildiv(I[I[13] + v + 1] - I[I[13] + v], adj)):
            p = I[I[13] + v] + k * adj + j
            if p < I[I[13] + v + 1]:
                e = I[I[14] + p]
                tet(e // 4, e % 4, I, F, Q, dt, ff, hh, cache, base, extent)
        for k in T.serial(T.ceildiv(I[I[18] + v + 1] - I[I[18] + v], adj)):
            p = I[I[18] + v] + k * adj + j
            if p < I[I[18] + v + 1]:
                e = I[I[19] + p]
                contact(
                    e // 4, e % 4, I, F, Q, L, K, dt, cf, ch, flags, cache, base, extent
                )


@T.macro
def solve(v, I, F, Q, values, contacts, delta, cache=None, base=0, extent=0):
    ff = T.alloc_local((3,), "float32")
    hh = T.alloc_local((3, 3), "float32")
    for a in T.unroll(3):
        delta[a] = 0.0
        for b in T.unroll(3):
            hh[a, b] = values[3 + 3 * a + b]
    invdt2 = 1.0 / (F[I[48]] * F[I[48]])
    mass = F[I[32] + v]
    for k in T.unroll(3):
        hh[k, k] += mass * invdt2
    for a in T.unroll(3):
        for b in T.unroll(3):
            hh[a, b] += contacts[3 + 3 * a + b]
    for k in T.unroll(3):
        ff[k] = values[k] + (
            (F[I[34] + 3 * v + k] - position(Q, v, k, cache, base, extent))
            * (mass * invdt2)
            + contacts[k]
        )
    det = determinant(hh)
    if T.abs(det) > 1e-8:
        inv = 1.0 / det
        for k in T.unroll(3):
            a = (k + 1) % 3
            b = (k + 2) % 3
            cof0 = hh[1, a] * hh[2, b] - hh[2, a] * hh[1, b]
            cof1 = hh[2, a] * hh[0, b] - hh[0, a] * hh[2, b]
            cof2 = hh[0, a] * hh[1, b] - hh[1, a] * hh[0, b]
            delta[k] = (cof0 * ff[0] + cof1 * ff[1] + cof2 * ff[2]) * inv


@tilelang.jit(
    compile_flags=["--fmad=true", "-lineinfo"],
    pass_configs={
        "tl.disable_safe_memory_legalize": True,
        "tl.disable_thread_storage_sync": True,
    },
)
def make_resident(
    n: int,
    blocks: int,
    width: int,
    source: str,
    vertices: int = 16,
    adj: int = 8,
    threads: int = 128,
    resident: bool = True,
    sparse: bool = True,
    trace: bool = False,
):
    assert resident or not sparse
    cap = (n + blocks - 1) // blocks
    ni, nf, nk = T.dynamic("ni nf nk")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        D: T.Tensor((n, 3), "float32"),
        Ts: T.Tensor((n,), "float32"),
        L: T.Tensor((nk, 3), "float32"),
        K: T.Tensor((nk,), "float32"),
        Jobs: T.Tensor((blocks, 8, width), "int32"),
        Counts: T.Tensor((blocks, 8), "int32"),
        Mask: T.Tensor((n, 2), "int32"),
        Trace: T.Tensor((8, n, 10), "float32"),
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            T.import_source(source)
            sq = T.alloc_shared((cap, 3), "float32")
            sd = T.alloc_shared((cap, 3), "float32")
            sr = T.alloc_shared((cap, 3), "float32")
            smask = T.alloc_shared((cap, 2), "int32")
            p = T.alloc_fragment((vertices, adj, 12), "float32")
            cp = T.alloc_fragment((vertices, adj, 12), "float32")
            total = T.alloc_fragment((vertices, 12), "float32")
            ct = T.alloc_fragment((vertices, 12), "float32")
            base = bx * cap
            if sparse:
                for i, k in T.Parallel(cap, 2):
                    if base + i < n:
                        smask[i, k] = Mask[base + i, k]
            if resident:
                for i, k in T.Parallel(cap, 3):
                    v = base + i
                    if v < n:
                        sq[i, k] = Q[v, k]
                        sd[i, k] = D[v, k]
                        sr[i, k] = F[I[35] + 3 * v + k]
                for i in T.Parallel(cap):
                    if base + i < n:
                        Ts[base + i] = 1.0
                T.sync_threads()
            for c in T.serial(8):
                for group in T.serial(T.ceildiv(Counts[bx, c], vertices)):
                    T.clear(p)
                    T.clear(cp)
                    for i, j in T.Parallel(vertices, adj):
                        index = group * vertices + i
                        if index < Counts[bx, c]:
                            assembly_vertex = T.alloc_var("int32")
                            assembly_vertex = Jobs[bx, c, index]
                            ff = T.alloc_local((3,), "float32")
                            hh = T.alloc_local((3, 3), "float32")
                            cf = T.alloc_local((3,), "float32")
                            ch = T.alloc_local((3, 3), "float32")
                            assembly(
                                assembly_vertex,
                                j,
                                adj,
                                I,
                                F,
                                Q,
                                L,
                                K,
                                ff,
                                hh,
                                cf,
                                ch,
                                sq if resident else None,
                                base,
                                cap,
                            )
                            for k in T.unroll(12):
                                p[i, j, k] = T.if_then_else(
                                    k < 3, ff[k % 3], hh[(k - 3) // 3, (k - 3) % 3]
                                )
                                cp[i, j, k] = T.if_then_else(
                                    k < 3, cf[k % 3], ch[(k - 3) // 3, (k - 3) % 3]
                                )
                    T.reduce_sum(p, total, dim=1)
                    T.reduce_sum(cp, ct, dim=1)
                    for i in T.Parallel(vertices):
                        values = T.alloc_local((12,), "float32")
                        contacts = T.alloc_local((12,), "float32")
                        for k in T.unroll(12):
                            values[k] = total[i, k]
                            contacts[k] = ct[i, k]
                        index = group * vertices + i
                        if index < Counts[bx, c]:
                            solve_vertex = T.alloc_var("int32")
                            solve_vertex = Jobs[bx, c, index]
                            delta = T.alloc_local((3,), "float32")
                            if (I[I[4] + solve_vertex] & 1) != 0 and F[
                                I[32] + solve_vertex
                            ] != 0:
                                solve(
                                    solve_vertex,
                                    I,
                                    F,
                                    Q,
                                    values,
                                    contacts,
                                    delta,
                                    sq if resident else None,
                                    base,
                                    cap,
                                )
                                for k in T.unroll(3):
                                    if resident:
                                        sd[solve_vertex - base, k] += delta[k]
                                    else:
                                        D[solve_vertex, k] += delta[k]
                            else:
                                for k in T.unroll(3):
                                    if resident:
                                        sd[solve_vertex - base, k] = 0.0
                                    else:
                                        D[solve_vertex, k] = 0.0
                if resident:
                    T.sync_threads()
                for i in T.Parallel(cap):
                    v = base + i
                    if v < n:
                        if not sparse or smask[i, 1] != 0:
                            Ts[v] = 1.0
                            if resident:
                                if sparse or I[I[5] + v] == c:
                                    for k in T.unroll(3):
                                        D[v, k] = sd[i, k]
                        if trace:
                            for k in T.unroll(3):
                                Trace[c, v, k] = sd[i, k] if resident else D[v, k]
                T.sync_grid()
                for i in T.Parallel(T.ceildiv(I[2], blocks)):
                    e = bx * T.ceildiv(I[2], blocks) + i
                    if e < I[2]:
                        T.evaluate(
                            T.call_extern(
                                "handle",
                                "vl::candidate",
                                e,
                                I.access_ptr("r"),
                                F.access_ptr("r"),
                                D.access_ptr("r"),
                                Ts.access_ptr("rw"),
                            )
                        )
                T.sync_grid()
                for i, k in T.Parallel(cap, 3):
                    v = base + i
                    if v < n:
                        if resident:
                            sd[i, k] *= (
                                T.if_then_else(smask[i, 1] != 0, Ts[v], 1.0)
                                if sparse
                                else Ts[v]
                            )
                            sq[i, k] = sr[i, k] + sd[i, k]
                            if not sparse or c == 7 or smask[i, 0] != 0:
                                Q[v, k] = sq[i, k]
                            if not sparse or c == 7:
                                D[v, k] = sd[i, k]
                        else:
                            D[v, k] *= Ts[v]
                            Q[v, k] = F[I[35] + 3 * v + k] + D[v, k]
                        if trace:
                            Trace[c, v, 3 + k] = sq[i, k] if resident else Q[v, k]
                            Trace[c, v, 7 + k] = sd[i, k] if resident else D[v, k]
                if trace:
                    for i in T.Parallel(cap):
                        if base + i < n:
                            Trace[c, base + i, 6] = Ts[base + i]
                T.sync_grid()
            for i in T.Parallel(T.ceildiv(I[3], blocks)):
                e = bx * T.ceildiv(I[3], blocks) + i
                if e < I[3]:
                    T.evaluate(
                        T.call_extern(
                            "handle",
                            "vl::dual",
                            e,
                            I.access_ptr("r"),
                            F.access_ptr("r"),
                            Q.access_ptr("r"),
                            L.access_ptr("rw"),
                            K.access_ptr("rw"),
                        )
                    )

    return main


@tilelang.jit(
    pass_configs={
        "tl.disable_safe_memory_legalize": True,
        "tl.disable_thread_storage_sync": True,
    }
)
def make_visibility(n: int, blocks: int, stage: int):
    ni = T.dynamic("ni")
    cap = (n + blocks - 1) // blocks

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        Static: T.Tensor((n,), "int32"),
        Mask: T.Tensor((n, 2), "int32"),
    ):
        with T.Kernel(T.ceildiv(n, 128) if stage == 0 else 24, threads=128) as bx:
            if stage == 0:
                for i in T.Parallel(128):
                    v = bx * 128 + i
                    if v < n:
                        Mask[v, 0] = Static[v]
                        Mask[v, 1] = 0
            else:
                for i in T.Parallel(T.ceildiv(I[3], 24)):
                    e = bx * T.ceildiv(I[3], 24) + i
                    if e < I[3]:
                        ids = T.alloc_local((4,), "int32")
                        first = T.alloc_var("int32")
                        cross = T.alloc_var("int32")
                        first = -1
                        cross = 0
                        for j in T.unroll(4):
                            ids[j] = I[I[17] + 4 * e + j]
                            if ids[j] >= 0:
                                if first < 0:
                                    first = ids[j] // cap
                                elif ids[j] // cap != first:
                                    cross = 1
                        if cross != 0:
                            for j in T.unroll(4):
                                if ids[j] >= 0:
                                    T.atomic_or(Mask[ids[j], 0], 1)
                for i in T.Parallel(T.ceildiv(I[2], 24)):
                    e = bx * T.ceildiv(I[2], 24) + i
                    if e < I[2]:
                        for j in T.unroll(4):
                            T.atomic_or(Mask[I[I[20] + 5 * e + 1 + j], 1], 1)

    return main
