# ruff: noqa: E741
"""Staged tile assembly with original striped jobs and optional gathered state.

Local math is TileLang. CUDA helpers are confined to the original DAT and dual.
Layout hints map one adjacency partition to each of eight neighboring lanes;
no hand-written shuffle/reduction instructions are used in local computation.
"""

import tilelang
import tilelang.language as T
from .fields import Field
from .tile_math import membrane, bending, tet, contact, determinant


@T.macro
def update_color(
    I,
    F,
    Q,
    D,
    Lam,
    Ks,
    color,
    bx,
    blocks,
    vertices,
    adj,
    partial,
    total,
    contacts,
    cached=None,
    lookup=None,
    diagnostic=-1,
    Output=None,
    Branches=None,
):
    # Materialize each incidence ID below: a plain assignment is inlined into
    # many addresses by the current lowering, widening/repeating its decode.
    # Each thread's material accumulator dies before contact assembly starts.
    T.clear(partial)
    for i, lane in T.Parallel(vertices, adj):
        idx = I[I[Field.color_offsets] + color] + (i // 4 * blocks + bx) * 4 + i % 4
        if idx < I[I[Field.color_offsets] + color + 1]:
            v = I[I[Field.color_ids] + idx]
            if (I[I[Field.particle_flags] + v] & 1) != 0 and F[
                I[Field.particle_mass] + v
            ] != 0:
                force = T.alloc_local((3,), "float32")
                hessian = T.alloc_local((3, 3), "float32")
                for a in T.unroll(3):
                    force[a] = 0.0
                    for b in T.unroll(3):
                        hessian[a, b] = 0.0
                dt = F[I[Field.dt]]
                if diagnostic == -1 or diagnostic == 0:
                    for step in T.serial(
                        T.ceildiv(
                            I[I[Field.tri_offsets] + v + 1]
                            - I[I[Field.tri_offsets] + v],
                            adj,
                        )
                    ):
                        p = I[I[Field.tri_offsets] + v] + step * adj + lane
                        if p < I[I[Field.tri_offsets] + v + 1]:
                            e = T.alloc_var("int32", init=I[I[Field.tri_inc] + p])
                            membrane(
                                e // 3,
                                e % 3,
                                I,
                                F,
                                Q,
                                dt,
                                force,
                                hessian,
                                cached,
                                bx,
                                0,
                                lookup,
                            )
                if diagnostic == -1 or diagnostic == 1:
                    for step in T.serial(
                        T.ceildiv(
                            I[I[Field.edge_offsets] + v + 1]
                            - I[I[Field.edge_offsets] + v],
                            adj,
                        )
                    ):
                        p = I[I[Field.edge_offsets] + v] + step * adj + lane
                        if p < I[I[Field.edge_offsets] + v + 1]:
                            e = T.alloc_var("int32", init=I[I[Field.edge_inc] + p])
                            bending(
                                e // 4,
                                e % 4,
                                I,
                                F,
                                Q,
                                dt,
                                force,
                                hessian,
                                cached,
                                bx,
                                0,
                                lookup,
                            )
                if diagnostic == -1 or diagnostic == 2:
                    for step in T.serial(
                        T.ceildiv(
                            I[I[Field.tet_offsets] + v + 1]
                            - I[I[Field.tet_offsets] + v],
                            adj,
                        )
                    ):
                        p = I[I[Field.tet_offsets] + v] + step * adj + lane
                        if p < I[I[Field.tet_offsets] + v + 1]:
                            e = T.alloc_var("int32", init=I[I[Field.tet_inc] + p])
                            tet(
                                e // 4,
                                e % 4,
                                I,
                                F,
                                Q,
                                dt,
                                force,
                                hessian,
                                cached,
                                bx,
                                0,
                                lookup,
                            )
                for k in T.unroll(12):
                    partial[i, lane, k] = T.if_then_else(
                        k < 3, force[k % 3], hessian[(k - 3) // 3, (k - 3) % 3]
                    )
    T.reduce_sum(partial, total, dim=1)
    # Reuse the same large fragment. Only the reduced material tile survives.
    T.clear(partial)
    if diagnostic == -1 or diagnostic == 3:
        for i, lane in T.Parallel(vertices, adj):
            idx = I[I[Field.color_offsets] + color] + (i // 4 * blocks + bx) * 4 + i % 4
            if idx < I[I[Field.color_offsets] + color + 1]:
                v = I[I[Field.color_ids] + idx]
                if (I[I[Field.particle_flags] + v] & 1) != 0 and F[
                    I[Field.particle_mass] + v
                ] != 0:
                    force = T.alloc_local((3,), "float32")
                    hessian = T.alloc_local((3, 3), "float32")
                    flags = T.alloc_local((4,), "int32")
                    for a in T.unroll(3):
                        force[a] = 0.0
                        for b in T.unroll(3):
                            hessian[a, b] = 0.0
                    for step in T.serial(
                        T.ceildiv(
                            I[I[Field.contact_offsets] + v + 1]
                            - I[I[Field.contact_offsets] + v],
                            adj,
                        )
                    ):
                        p = I[I[Field.contact_offsets] + v] + step * adj + lane
                        if p < I[I[Field.contact_offsets] + v + 1]:
                            e = T.alloc_var("int32", init=I[I[Field.contact_inc] + p])
                            contact(
                                e // 4,
                                e % 4,
                                I,
                                F,
                                Q,
                                Lam,
                                Ks,
                                F[I[Field.dt]],
                                force,
                                hessian,
                                flags,
                                cached,
                                bx,
                                0,
                                lookup,
                            )
                            if Branches is not None:
                                for a in T.unroll(4):
                                    Branches[e, a] = flags[a]
                    for k in T.unroll(12):
                        partial[i, lane, k] = T.if_then_else(
                            k < 3, force[k % 3], hessian[(k - 3) // 3, (k - 3) % 3]
                        )
    T.reduce_sum(partial, contacts, dim=1)
    for i in T.Parallel(vertices):
        values = T.alloc_local((12,), "float32")
        contact_values = T.alloc_local((12,), "float32")
        for k in T.unroll(12):
            values[k] = total[i, k]
            contact_values[k] = contacts[i, k]
        idx = I[I[Field.color_offsets] + color] + (i // 4 * blocks + bx) * 4 + i % 4
        if idx < I[I[Field.color_offsets] + color + 1]:
            v = I[I[Field.color_ids] + idx]
            if diagnostic >= 0:
                for k in T.unroll(12):
                    Output[v, k] = values[k] + contact_values[k]
            else:
                if (I[I[Field.particle_flags] + v] & 1) != 0 and F[
                    I[Field.particle_mass] + v
                ] != 0:
                    force = T.alloc_local((3,), "float32")
                    hessian = T.alloc_local((3, 3), "float32")
                    invdt2 = 1.0 / (F[I[Field.dt]] * F[I[Field.dt]])
                    mass = F[I[Field.particle_mass] + v]
                    for a in T.unroll(3):
                        for b in T.unroll(3):
                            hessian[a, b] = values[3 + 3 * a + b]
                    for a in T.unroll(3):
                        hessian[a, a] += mass * invdt2
                    for a in T.unroll(3):
                        for b in T.unroll(3):
                            hessian[a, b] += contact_values[3 + 3 * a + b]
                    for a in T.unroll(3):
                        force[a] = values[a] + (
                            (F[I[Field.inertia] + 3 * v + a] - Q[v, a])
                            * (mass * invdt2)
                            + contact_values[a]
                        )
                    det = determinant(hessian)
                    if T.abs(det) > 1e-8:
                        inv = 1.0 / det
                        for k in T.unroll(3):
                            a = (k + 1) % 3
                            b = (k + 2) % 3
                            cof0 = (
                                hessian[1, a] * hessian[2, b]
                                - hessian[2, a] * hessian[1, b]
                            )
                            cof1 = (
                                hessian[2, a] * hessian[0, b]
                                - hessian[0, a] * hessian[2, b]
                            )
                            cof2 = (
                                hessian[0, a] * hessian[1, b]
                                - hessian[1, a] * hessian[0, b]
                            )
                            D[v, k] += (
                                cof0 * force[0] + cof1 * force[1] + cof2 * force[2]
                            ) * inv
                else:
                    for k in T.unroll(3):
                        D[v, k] = 0.0


@tilelang.jit(
    compile_flags=["--fmad=true", "-lineinfo"],
    pass_configs={
        "tl.disable_safe_memory_legalize": True,
        "tl.disable_warp_specialized": True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    },
)
def make_staged(
    n: int,
    source: str,
    blocks: int = 24,
    vertices: int = 40,
    mode: str = "direct",
    capacity: int = 1,
    hinted: bool = True,
    fused: bool = True,
    trace: bool = False,
    diagnostic: int = -1,
    shared_lookup: bool = False,
):
    assert mode in ("direct", "reload", "retain")
    assert not shared_lookup or (mode != "direct" and capacity < 32768)
    assert vertices % 4 == 0 and 0 < capacity <= n
    assert (
        n <= blocks * vertices * 8
    )  # One prepared-work wave; launch wrapper checks dynamic work counts.
    adj = 8
    threads = vertices * adj
    ni, nf, nk = T.dynamic("ni nf nk")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        D: T.Tensor((n, 3), "float32"),
        Factors: T.Tensor((n,), "float32"),
        Lam: T.Tensor((nk, 3), "float32"),
        Ks: T.Tensor((nk,), "float32"),
        Gather: T.Tensor((blocks, capacity), "int32"),
        Counts: T.Tensor((blocks,), "int32"),
        Lookup: T.Tensor((blocks, n), "int32"),
        Trace: T.Tensor((8, n, 10), "float32"),
        Output: T.Tensor((n, 12), "float32"),
        Branches: T.Tensor((nk * 4, 4), "int32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, threads=threads) as bx:
            T.import_source(source)
            partial = T.alloc_fragment((vertices, adj, 12), "float32")
            total = T.alloc_fragment((vertices, 12), "float32")
            contacts = T.alloc_fragment((vertices, 12), "float32")
            positions = T.alloc_shared((capacity, 3), "float32")
            indices = T.alloc_shared((n,), "int16")
            if shared_lookup:
                for v in T.Parallel(n):
                    indices[v] = T.Cast("int16", Lookup[bx, v])
                T.sync_threads()
            if hinted:
                T.annotate_layout(
                    {
                        partial: T.Fragment(
                            (vertices, adj, 12),
                            forward_fn=lambda i, j, k: (i * adj + j, k),
                        ),
                        total: T.Fragment(
                            (vertices, 12),
                            forward_fn=lambda i, k, rep: (i * adj + rep, k),
                            replicate=adj,
                        ),
                        contacts: T.Fragment(
                            (vertices, 12),
                            forward_fn=lambda i, k, rep: (i * adj + rep, k),
                            replicate=adj,
                        ),
                    }
                )
            if mode == "retain":
                for i, k in T.Parallel(capacity, 3):
                    if i < Counts[bx]:
                        positions[i, k] = Q[Gather[bx, i], k]
                T.sync_threads()
            for ci in T.serial(8 if fused else 1):
                c = ci if fused else color
                for i in T.Parallel(threads):
                    v = bx * threads + i
                    if v < n:
                        Factors[v] = 1.0
                if mode == "reload":
                    for i, k in T.Parallel(capacity, 3):
                        if i < Counts[bx]:
                            positions[i, k] = Q[Gather[bx, i], k]
                    T.sync_threads()
                update_color(
                    I,
                    F,
                    Q,
                    D,
                    Lam,
                    Ks,
                    c,
                    bx,
                    blocks,
                    vertices,
                    adj,
                    partial,
                    total,
                    contacts,
                    positions if mode != "direct" else None,
                    (indices if shared_lookup else Lookup)
                    if mode != "direct"
                    else None,
                    diagnostic,
                    Output,
                    Branches if diagnostic == 3 else None,
                )
                if fused:
                    T.sync_grid()
                    if trace:
                        for i in T.Parallel(threads):
                            v = bx * threads + i
                            if v < n:
                                for k in T.unroll(3):
                                    Trace[c, v, k] = D[v, k]
                    # Original DAT and complete apply, including remote endpoints.
                    for wave in T.serial(
                        T.ceildiv(I[Field.candidate_count], blocks * threads)
                    ):
                        for i in T.Parallel(threads):
                            e = (wave * blocks + bx) * threads + i
                            if e < I[Field.candidate_count]:
                                T.evaluate(
                                    T.call_extern(
                                        "handle",
                                        "vl::candidate",
                                        e,
                                        I.access_ptr("r"),
                                        F.access_ptr("r"),
                                        D.access_ptr("rw"),
                                        Factors.access_ptr("rw"),
                                    )
                                )
                    T.sync_grid()
                    for i in T.Parallel(threads):
                        v = bx * threads + i
                        if v < n:
                            for k in T.unroll(3):
                                delta = D[v, k] * Factors[v]
                                D[v, k] = delta
                                Q[v, k] = F[I[Field.reference] + 3 * v + k] + delta
                                if trace:
                                    Trace[c, v, 3 + k] = Q[v, k]
                                    Trace[c, v, 7 + k] = delta
                            if trace:
                                Trace[c, v, 6] = Factors[v]
                    T.sync_grid()
                    if mode == "retain":
                        if c < 7:
                            for i, k in T.Parallel(capacity, 3):
                                if i < Counts[bx]:
                                    v = Gather[bx, i]
                                    if (
                                        I[I[Field.particle_colors] + v] == c
                                        or I[I[Field.dat_mask] + v] != 0
                                    ):
                                        positions[i, k] = Q[v, k]
                            T.sync_threads()
            if fused:
                for wave in T.serial(
                    T.ceildiv(I[Field.contact_count], blocks * threads)
                ):
                    for i in T.Parallel(threads):
                        e = (wave * blocks + bx) * threads + i
                        if e < I[Field.contact_count]:
                            T.evaluate(
                                T.call_extern(
                                    "handle",
                                    "vl::dual",
                                    e,
                                    I.access_ptr("r"),
                                    F.access_ptr("r"),
                                    Q.access_ptr("rw"),
                                    Lam.access_ptr("rw"),
                                    Ks.access_ptr("rw"),
                                )
                            )

    return main
