# ruff: noqa: E741
"""Staged tile assembly with original striped jobs and optional gathered state.

Local math, DAT and dual are expressed in TileLang without imported device source.
The source argument is retained for existing benchmark callers and is unused.
Fragment layouts are inferred by default. Vertex metadata is computed once
per color and reused by all local stages; no explicit lane selection is needed.
The existing CUDA launch and cooperative synchronization remain backend-specific.
"""

import tilelang.language.common as T
from .tile_backend import jit, grid_barrier
from .tile_contact import candidate, dual
from .fields import Field
from .tile_linearized import frozen_response
from .tile_math import (
    membrane,
    bending,
    tet,
    contact,
    determinant,
    position,
    packed_offset,
)


def assembly_entry(k, force, hessian, symmetric):
    if symmetric:
        row = T.if_then_else(k < 6, 0, T.if_then_else(k < 8, 1, 2))
        col = T.if_then_else(k < 6, k - 3, T.if_then_else(k < 8, k - 5, 2))
        return T.if_then_else(k < 3, force[k % 3], hessian[row, col])
    return T.if_then_else(k < 3, force[k % 3], hessian[(k - 3) // 3, (k - 3) % 3])


def assembly_index(k, symmetric):
    if symmetric:
        a, b = (k - 3) // 3, (k - 3) % 3
        i, j = T.min(a, b), T.max(a, b)
        return T.if_then_else(k < 3, k, 3 + i * 3 - i * (i - 1) // 2 + j - i)
    return k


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
    prepared=False,
    material_mask=7,
    work_ids=None,
    contracted_bending=False,
    contiguous=False,
    reuse_indices=False,
    rest_soa=None,
    rest_counts=(0, 0),
    displacement_input=None,
    factors_input=None,
    material_positions=None,
    corner_maps=None,
    static_layout=None,
    material_values=None,
    material_maps=None,
    compact_assembly=False,
    bind_assembly=False,
    serial_contacts=False,
    symmetric=False,
    linearized=None,
    frozen_elements=None,
    canonical_refs=None,
    endpoint_list=None,
    endpoint_start=0,
    endpoint_count=0,
    skip_endpoints=False,
    publish=False,
    publish_endpoints=True,
    direct_color_ids=False,
    material_records=None,
    expanded_records=False,
    element_corners=False,
    assembled_material=None,
    skip_contact=False,
    compact_color_output=False,
):
    vertex_ids = T.alloc_fragment((vertices,), "int32")
    enabled = T.alloc_fragment((vertices,), "int32")
    T.fill(vertex_ids, -1)
    T.clear(enabled)
    for i in T.Parallel(vertices):
        if endpoint_list is not None:
            idx = endpoint_start + bx * vertices + i
            if idx < endpoint_start + endpoint_count:
                endpoint_vertex = T.alloc_var("int32", init=endpoint_list[idx])
                if (
                    I[
                        packed_offset(I, Field.particle_colors, static_layout)
                        + endpoint_vertex
                    ]
                    == color
                ):
                    vertex_ids[i] = endpoint_vertex
        elif work_ids is None:
            idx = I[packed_offset(I, Field.color_offsets, static_layout) + color] + (
                bx * vertices + i if contiguous else (i // 4 * blocks + bx) * 4 + i % 4
            )
            if (
                idx
                < I[packed_offset(I, Field.color_offsets, static_layout) + color + 1]
            ):
                if direct_color_ids:
                    vertex_ids[i] = idx
                else:
                    vertex_ids[i] = I[
                        packed_offset(I, Field.color_ids, static_layout) + idx
                    ]
        else:
            vertex_ids[i] = work_ids[color, bx * vertices + i]
        if skip_endpoints:
            if vertex_ids[i] >= 0:
                if (
                    I[packed_offset(I, Field.dat_mask, static_layout) + vertex_ids[i]]
                    != 0
                ):
                    vertex_ids[i] = -1
        if vertex_ids[i] >= 0:
            v = vertex_ids[i]
            enabled[i] = T.int32(
                (I[packed_offset(I, Field.particle_flags, static_layout) + v] & 1) != 0
                and F[packed_offset(I, Field.particle_mass, static_layout) + v] != 0
            )
    if assembled_material is None:
        # Each thread's material accumulator dies before contact assembly starts.
        T.clear(partial)
        for i, lane in T.Parallel(vertices, adj):
            if vertex_ids[i] >= 0:
                v = vertex_ids[i]
                if enabled[i] != 0:
                    force = T.alloc_local((3,), "float32")
                    hessian = T.alloc_local((3, 3), "float32")
                    for a in T.unroll(3):
                        force[a] = 0.0
                        for b in T.unroll(3):
                            hessian[a, b] = 0.0
                    dt = F[packed_offset(I, Field.dt, static_layout)]
                    if material_mask & 1 and (
                        frozen_elements is not None
                        or diagnostic == -1
                        or diagnostic == 4
                        or diagnostic == 0
                    ):
                        for step in T.serial(
                            T.ceildiv(
                                I[
                                    packed_offset(I, Field.tri_offsets, static_layout)
                                    + v
                                    + 1
                                ]
                                - I[
                                    packed_offset(I, Field.tri_offsets, static_layout)
                                    + v
                                ],
                                adj,
                            )
                        ):
                            p = (
                                I[
                                    packed_offset(I, Field.tri_offsets, static_layout)
                                    + v
                                ]
                                + step * adj
                                + lane
                            )
                            if (
                                p
                                < I[
                                    packed_offset(I, Field.tri_offsets, static_layout)
                                    + v
                                    + 1
                                ]
                            ):
                                e = T.alloc_var(
                                    "int32",
                                    init=I[
                                        packed_offset(I, Field.tri_inc, static_layout)
                                        + p
                                    ],
                                )
                                if frozen_elements is not None:
                                    frozen_response(
                                        e // 3,
                                        e % 3,
                                        I,
                                        Q,
                                        frozen_elements[0],
                                        frozen_elements[1],
                                        0,
                                        force,
                                        static_layout,
                                    )
                                elif material_values is not None:
                                    row = material_maps[0][p]
                                    for k in T.unroll(3):
                                        force[k] += material_values[k, row]
                                        for j in T.unroll(3):
                                            hessian[k, j] += material_values[
                                                3 + 3 * k + j, row
                                            ]
                                else:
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
                                        prepared,
                                        rest_soa,
                                        rest_counts,
                                        None
                                        if material_positions is None
                                        else (material_positions, corner_maps[0], p, 3),
                                        static_layout=static_layout,
                                        symmetric=symmetric,
                                        bind_scalars=bind_assembly,
                                        record=None
                                        if material_records is None
                                        else (
                                            material_records[0],
                                            material_records[1],
                                            e // 3 if element_corners else p,
                                            p if expanded_records else e // 3,
                                        ),
                                    )
                    if material_mask & 2 and (
                        frozen_elements is not None
                        or diagnostic == -1
                        or diagnostic == 4
                        or diagnostic == 1
                    ):
                        for step in T.serial(
                            T.ceildiv(
                                I[
                                    packed_offset(I, Field.edge_offsets, static_layout)
                                    + v
                                    + 1
                                ]
                                - I[
                                    packed_offset(I, Field.edge_offsets, static_layout)
                                    + v
                                ],
                                adj,
                            )
                        ):
                            p = (
                                I[
                                    packed_offset(I, Field.edge_offsets, static_layout)
                                    + v
                                ]
                                + step * adj
                                + lane
                            )
                            if (
                                p
                                < I[
                                    packed_offset(I, Field.edge_offsets, static_layout)
                                    + v
                                    + 1
                                ]
                            ):
                                e = T.alloc_var(
                                    "int32",
                                    init=I[
                                        packed_offset(I, Field.edge_inc, static_layout)
                                        + p
                                    ],
                                )
                                if frozen_elements is not None:
                                    frozen_response(
                                        e // 4,
                                        e % 4,
                                        I,
                                        Q,
                                        frozen_elements[0],
                                        frozen_elements[2],
                                        1,
                                        force,
                                        static_layout,
                                    )
                                elif material_values is not None:
                                    row = material_maps[1][p]
                                    for k in T.unroll(3):
                                        force[k] += material_values[k, row]
                                        for j in T.unroll(3):
                                            hessian[k, j] += material_values[
                                                3 + 3 * k + j, row
                                            ]
                                else:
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
                                        prepared,
                                        contracted_bending,
                                        reuse_indices,
                                        None
                                        if material_positions is None
                                        else (material_positions, corner_maps[1], p, 4),
                                        static_layout=static_layout,
                                        symmetric=symmetric,
                                        bind_scalars=bind_assembly,
                                        compact=compact_assembly,
                                        record=None
                                        if material_records is None
                                        else (
                                            material_records[2],
                                            material_records[3],
                                            e // 4 if element_corners else p,
                                            p if expanded_records else e // 4,
                                        ),
                                    )
                    if material_mask & 4 and (
                        frozen_elements is not None
                        or diagnostic == -1
                        or diagnostic == 4
                        or diagnostic == 2
                    ):
                        for step in T.serial(
                            T.ceildiv(
                                I[
                                    packed_offset(I, Field.tet_offsets, static_layout)
                                    + v
                                    + 1
                                ]
                                - I[
                                    packed_offset(I, Field.tet_offsets, static_layout)
                                    + v
                                ],
                                adj,
                            )
                        ):
                            p = (
                                I[
                                    packed_offset(I, Field.tet_offsets, static_layout)
                                    + v
                                ]
                                + step * adj
                                + lane
                            )
                            if (
                                p
                                < I[
                                    packed_offset(I, Field.tet_offsets, static_layout)
                                    + v
                                    + 1
                                ]
                            ):
                                e = T.alloc_var(
                                    "int32",
                                    init=I[
                                        packed_offset(I, Field.tet_inc, static_layout)
                                        + p
                                    ],
                                )
                                if frozen_elements is not None:
                                    frozen_response(
                                        e // 4,
                                        e % 4,
                                        I,
                                        Q,
                                        frozen_elements[0],
                                        frozen_elements[3],
                                        2,
                                        force,
                                        static_layout,
                                    )
                                elif material_values is not None:
                                    row = material_maps[2][p]
                                    for k in T.unroll(3):
                                        force[k] += material_values[k, row]
                                        for j in T.unroll(3):
                                            hessian[k, j] += material_values[
                                                3 + 3 * k + j, row
                                            ]
                                else:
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
                                        rest_soa,
                                        rest_counts,
                                        None
                                        if material_positions is None
                                        else (material_positions, corner_maps[2], p, 4),
                                        static_layout=static_layout,
                                        symmetric=symmetric,
                                        bind_scalars=bind_assembly,
                                        compact=compact_assembly,
                                    )
                    if linearized is not None:
                        ref, offsets, columns, matrix, values = linearized
                        if lane == 0:
                            for k in T.unroll(3):
                                force[k] += values[k, v]
                                for j in T.unroll(3):
                                    hessian[k, j] = values[3 + 3 * k + j, v]
                        if frozen_elements is None:
                            for step in T.serial(
                                T.ceildiv(offsets[v + 1] - offsets[v], adj)
                            ):
                                p = offsets[v] + step * adj + lane
                                if p < offsets[v + 1]:
                                    u = columns[p]
                                    if canonical_refs is not None:
                                        block_ref = T.alloc_var(
                                            "int32", init=canonical_refs[p]
                                        )
                                        block = T.alloc_var(
                                            "int32",
                                            init=T.if_then_else(
                                                block_ref < 0, -block_ref - 1, block_ref
                                            ),
                                        )
                                        for k in T.unroll(3):
                                            for j in T.unroll(3):
                                                component = T.if_then_else(
                                                    block_ref < 0, 3 * j + k, 3 * k + j
                                                )
                                                force[k] -= matrix[block, component] * (
                                                    Q[u, j] - linearized[0][u, j]
                                                )
                                    else:
                                        for k in T.unroll(3):
                                            for j in T.unroll(3):
                                                force[k] -= matrix[3 * k + j, p] * (
                                                    Q[u, j] - ref[u, j]
                                                )
                    for k in T.unroll(9 if symmetric else 12):
                        partial[i, lane, k] = assembly_entry(
                            k, force, hessian, symmetric
                        )
        T.reduce_sum(partial, total, dim=1)
    else:
        T.clear(total)
        for i, k in T.Parallel(vertices, 12):
            if vertex_ids[i] >= 0:
                total[i, k] = (
                    assembled_material[k, bx * vertices + i]
                    if compact_color_output
                    else assembled_material[vertex_ids[i], k]
                )
    if skip_contact:
        T.clear(contacts)
    elif serial_contacts:
        T.clear(contacts)
        if diagnostic == -1 or diagnostic == 4 or diagnostic == 3:
            for i in T.Parallel(vertices):
                if vertex_ids[i] >= 0 and enabled[i] != 0:
                    v = vertex_ids[i]
                    force = T.alloc_local((3,), "float32")
                    hessian = T.alloc_local((3, 3), "float32")
                    flags = T.alloc_local((4,), "int32")
                    for a in T.unroll(3):
                        force[a] = 0.0
                        for b in T.unroll(3):
                            hessian[a, b] = 0.0
                    begin = T.alloc_var(
                        "int32",
                        init=I[
                            packed_offset(I, Field.contact_offsets, static_layout) + v
                        ],
                    )
                    end = T.alloc_var(
                        "int32",
                        init=I[
                            packed_offset(I, Field.contact_offsets, static_layout)
                            + v
                            + 1
                        ],
                    )
                    for p in T.serial(begin, end):
                        e = T.alloc_var(
                            "int32",
                            init=I[
                                packed_offset(I, Field.contact_inc, static_layout) + p
                            ],
                        )
                        contact(
                            e // 4,
                            e % 4,
                            I,
                            F,
                            Q,
                            Lam,
                            Ks,
                            F[packed_offset(I, Field.dt, static_layout)],
                            force,
                            hessian,
                            flags,
                            cached,
                            bx,
                            0,
                            lookup,
                            static_layout=static_layout,
                            symmetric=symmetric,
                        )
                        if Branches is not None:
                            for a in T.unroll(4):
                                Branches[e, a] = flags[a]
                    for k in T.unroll(9 if symmetric else 12):
                        contacts[i, k] = assembly_entry(k, force, hessian, symmetric)
    else:
        # Reuse the same large fragment. Only the reduced material tile survives.
        T.clear(partial)
        if diagnostic == -1 or diagnostic == 4 or diagnostic == 3:
            for i, lane in T.Parallel(vertices, adj):
                if vertex_ids[i] >= 0:
                    v = vertex_ids[i]
                    if enabled[i] != 0:
                        force = T.alloc_local((3,), "float32")
                        hessian = T.alloc_local((3, 3), "float32")
                        flags = T.alloc_local((4,), "int32")
                        for a in T.unroll(3):
                            force[a] = 0.0
                            for b in T.unroll(3):
                                hessian[a, b] = 0.0
                        for step in T.serial(
                            T.ceildiv(
                                I[
                                    packed_offset(
                                        I, Field.contact_offsets, static_layout
                                    )
                                    + v
                                    + 1
                                ]
                                - I[
                                    packed_offset(
                                        I, Field.contact_offsets, static_layout
                                    )
                                    + v
                                ],
                                adj,
                            )
                        ):
                            p = (
                                I[
                                    packed_offset(
                                        I, Field.contact_offsets, static_layout
                                    )
                                    + v
                                ]
                                + step * adj
                                + lane
                            )
                            if (
                                p
                                < I[
                                    packed_offset(
                                        I, Field.contact_offsets, static_layout
                                    )
                                    + v
                                    + 1
                                ]
                            ):
                                e = T.alloc_var(
                                    "int32",
                                    init=I[
                                        packed_offset(
                                            I, Field.contact_inc, static_layout
                                        )
                                        + p
                                    ],
                                )
                                contact(
                                    e // 4,
                                    e % 4,
                                    I,
                                    F,
                                    Q,
                                    Lam,
                                    Ks,
                                    F[packed_offset(I, Field.dt, static_layout)],
                                    force,
                                    hessian,
                                    flags,
                                    cached,
                                    bx,
                                    0,
                                    lookup,
                                    static_layout=static_layout,
                                    symmetric=symmetric,
                                )
                                if Branches is not None:
                                    for a in T.unroll(4):
                                        Branches[e, a] = flags[a]
                        for k in T.unroll(9 if symmetric else 12):
                            partial[i, lane, k] = assembly_entry(
                                k, force, hessian, symmetric
                            )
        T.reduce_sum(partial, contacts, dim=1)
    for i in T.Parallel(vertices):
        values = T.alloc_local((12,), "float32")
        contact_values = T.alloc_local((12,), "float32")
        for k in T.unroll(12):
            values[k] = total[i, assembly_index(k, symmetric)]
            contact_values[k] = contacts[i, assembly_index(k, symmetric)]
        if vertex_ids[i] >= 0:
            v = vertex_ids[i]
            if diagnostic >= 0:
                for k in T.unroll(12):
                    if compact_color_output:
                        Output[k, bx * vertices + i] = values[k] + contact_values[k]
                    else:
                        Output[v, k] = values[k] + contact_values[k]
            else:
                if displacement_input is not None:
                    for k in T.unroll(3):
                        D[v, k] = displacement_input[v, k] * factors_input[v]
                if enabled[i] != 0:
                    force = T.alloc_local((3,), "float32")
                    hessian = T.alloc_local((3, 3), "float32")
                    invdt2 = 1.0 / (
                        F[packed_offset(I, Field.dt, static_layout)]
                        * F[packed_offset(I, Field.dt, static_layout)]
                    )
                    mass = F[packed_offset(I, Field.particle_mass, static_layout) + v]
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
                            (
                                F[
                                    packed_offset(I, Field.inertia, static_layout)
                                    + 3 * v
                                    + a
                                ]
                                - position(Q, v, a, cached, bx, 0, lookup)
                            )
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
                if publish:
                    if (
                        publish_endpoints
                        or I[packed_offset(I, Field.dat_mask, static_layout) + v] == 0
                    ):
                        for k in T.unroll(3):
                            Q[v, k] = (
                                F[
                                    packed_offset(I, Field.reference, static_layout)
                                    + 3 * v
                                    + k
                                ]
                                + D[v, k]
                            )


@jit
def make_staged(
    n: int,
    source: str = "",
    blocks: int = 24,
    vertices: int = 40,
    mode: str = "direct",
    capacity: int = 1,
    hinted: bool = False,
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
                    grid_barrier()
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
                            e = T.alloc_var(
                                "int32", init=(wave * blocks + bx) * threads + i
                            )
                            if e < I[Field.candidate_count]:
                                candidate(e, I, F, D, Factors)
                    grid_barrier()
                    for j in T.Parallel(threads * 3):
                        v = bx * threads + j // 3
                        k = j % 3
                        if v < n:
                            delta = D[v, k] * Factors[v]
                            D[v, k] = delta
                            Q[v, k] = F[I[Field.reference] + 3 * v + k] + delta
                            if trace:
                                Trace[c, v, 3 + k] = Q[v, k]
                                Trace[c, v, 7 + k] = delta
                                if k == 0:
                                    Trace[c, v, 6] = Factors[v]
                    grid_barrier()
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
                        e = T.alloc_var(
                            "int32", init=(wave * blocks + bx) * threads + i
                        )
                        if e < I[Field.contact_count]:
                            dual(e, I, F, Q, Lam, Ks)

    return main
