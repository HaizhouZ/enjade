# ruff: noqa: E741
"""Stage batching of independent worlds; numerical laws are shared unchanged.

Dispatch completion supplies global dependencies. There is no in-kernel grid
barrier, no cross-world contact or mutable-state alias, and no thread tuning.
"""

import tilelang.language.common as T
from .tile_backend import jit
from .tile_sweep import update_color
from .tile_contact import candidate, dual
from .fields import Field


@jit
def make_world_stage(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    nk: int,
    candidate_capacity: int,
    stage: str,
    vertices: int = 40,
    blocks: int = 24,
    tile: int = 256,
    prepared: bool = False,
    sparse: bool = False,
    color_capacity: int = 0,
    inferred: bool = False,
    contracted_bending: bool = False,
    contiguous: bool = False,
    reuse_indices: bool = False,
    static_layout: tuple = None,
    compact_assembly: bool = False,
    bind_assembly: bool = False,
    adjacency: int = 8,
    serial_contacts: bool = False,
    symmetric: bool = False,
):
    assert stage in ("local", "dat", "apply", "prediction_apply", "dual")
    assert not sparse or color_capacity > 0
    jobs = (
        blocks
        if stage == "local"
        else T.ceildiv(
            (color_capacity if sparse and stage == "apply" else n) * 3
            if stage in ("apply", "prediction_apply")
            else candidate_capacity
            if stage == "dat"
            else nk,
            tile,
        )
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, nk, 3), "float32"),
        AllKs: T.Tensor((worlds, nk), "float32"),
        color: T.int32,
    ):
        with T.Kernel(
            jobs,
            worlds,
            threads=vertices * 8 if stage == "local" and not inferred else None,
        ) as (bx, world):
            # Explicit world offsets survive lowering; rw on these read-only
            # inputs avoids the current make_tensor const-to-void codegen issue.
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * nk * 3), (nk, 3), "float32"
            )
            Ks = T.make_tensor(
                AllKs.access_ptr("rw", offset=world * nk), (nk,), "float32"
            )
            if stage == "local":
                partial = T.alloc_fragment(
                    (vertices, adjacency, 9 if symmetric else 12), "float32"
                )
                total = T.alloc_fragment((vertices, 9 if symmetric else 12), "float32")
                contacts = T.alloc_fragment(
                    (vertices, 9 if symmetric else 12), "float32"
                )
                if sparse:
                    for j in T.Parallel(vertices * 8):
                        index = bx * vertices * 8 + j
                        offset = I[I[Field.color_offsets] + color]
                        if index < I[I[Field.color_offsets] + color + 1] - offset:
                            Factors[I[I[Field.color_ids] + offset + index]] = 1.0
                    for step in T.serial(
                        T.ceildiv(I[Field.dat_vertex_count], blocks * vertices * 8)
                    ):
                        for j in T.Parallel(vertices * 8):
                            index = (step * blocks + bx) * vertices * 8 + j
                            if index < I[Field.dat_vertex_count]:
                                v = I[I[Field.dat_vertices] + index]
                                if I[I[Field.particle_colors] + v] != color:
                                    Factors[v] = 1.0
                else:
                    for j in T.Parallel(vertices * 8):
                        v = bx * vertices * 8 + j
                        if v < n:
                            Factors[v] = 1.0
                update_color(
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
                    adjacency,
                    partial,
                    total,
                    contacts,
                    prepared=prepared,
                    contracted_bending=contracted_bending,
                    contiguous=contiguous,
                    reuse_indices=reuse_indices,
                    static_layout=static_layout,
                    compact_assembly=compact_assembly,
                    bind_assembly=bind_assembly,
                    serial_contacts=serial_contacts,
                    symmetric=symmetric,
                )
            elif stage == "apply" and sparse:
                # Every current-color vertex, plus every DAT endpoint of other
                # colors. The two sets are disjoint, with no cross-block reads.
                for j in T.Parallel(tile):
                    index = bx * tile + j
                    offset = I[I[Field.color_offsets] + color]
                    if index < (I[I[Field.color_offsets] + color + 1] - offset) * 3:
                        v = I[I[Field.color_ids] + offset + index // 3]
                        k = index % 3
                        delta = D[v, k] * Factors[v]
                        D[v, k] = delta
                        Q[v, k] = F[I[Field.reference] + 3 * v + k] + delta
                for step in T.serial(
                    T.ceildiv(I[Field.dat_vertex_count] * 3, jobs * tile)
                ):
                    for j in T.Parallel(tile):
                        index = (step * jobs + bx) * tile + j
                        if index < I[Field.dat_vertex_count] * 3:
                            v = I[I[Field.dat_vertices] + index // 3]
                            if I[I[Field.particle_colors] + v] != color:
                                k = index % 3
                                delta = D[v, k] * Factors[v]
                                D[v, k] = delta
                                Q[v, k] = F[I[Field.reference] + 3 * v + k] + delta
            elif stage == "apply" or stage == "prediction_apply":
                for j in T.Parallel(tile):
                    index = bx * tile + j
                    if index < n * 3:
                        v = index // 3
                        k = index % 3
                        delta = D[v, k] * Factors[v]
                        D[v, k] = delta
                        Q[v, k] = F[I[Field.reference] + 3 * v + k] + delta
            else:
                for j in T.Parallel(tile):
                    e = T.alloc_var("int32", init=bx * tile + j)
                    if stage == "dat":
                        if e < I[Field.candidate_count]:
                            candidate(e, I, F, D, Factors)
                    else:
                        if e < I[Field.contact_count]:
                            dual(e, I, F, Q, Lam, Ks)

    return main
