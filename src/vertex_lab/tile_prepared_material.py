"""Shared current material state for initialization and repeated local actions."""

# ruff: noqa: E741
import tilelang.language.common as T
from vertex_lab.fields import Field
from vertex_lab.tile_dual_local_pcg import dual_state_point
from vertex_lab.tile_compact_material import assemble_record
from vertex_lab.tile_local_pcg import bending_action
from vertex_lab.tile_types import (
    ElementState,
    LocalSystem,
    WorldState,
    MaterialTables,
    MaterialHistory,
    BendingMaterial,
)


def material_state_program(kind):
    W, N, E, G, M, NI, NF, NE = (
        T.dynamic(s)
        for s in (
            "worlds",
            "vertices",
            "records",
            "geometry",
            "materials",
            "ni",
            "nf",
            "elements",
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
        Prior: T.Tensor((NE, W, 2 if kind == 1 else 4), "float32"),
        PriorTail: T.Tensor((NE, W, 2), "float32"),
        GS: T.Tensor((5,), "float32"),
        MS: T.Tensor((3, 6), "float32"),
        State: T.Tensor((NE * 32, 1, 1, W), "float32"),
        Positions: T.Tensor((W, N, 3), "float32"),
        Displacement: T.Tensor((W, N, 3), "float32"),
        Factors: T.Tensor((W, N), "float32"),
        Trial: T.Tensor((W, N, 3), "float32"),
        Status: T.Tensor((W, 3), "int32"),
    ):
        with T.Kernel(
            T.ceildiv(T.max(E, N if kind == 0 else 0) * W, 128), threads=128
        ) as bx:
            lane = T.get_thread_binding()
            e, w = (bx * 128 + lane) // W, (bx * 128 + lane) % W
            if kind == 0:
                if e < N:
                    layout = T.make_tensor(I.access_ptr("rw"), (NI,), "int32")
                    dual_state_point(
                        I,
                        F,
                        Positions,
                        Displacement,
                        Factors,
                        Q,
                        Trial,
                        Trial,
                        Trial,
                        Trial,
                        Status,
                        Status,
                        MS,
                        layout,
                        "trial_bind",
                        0,
                        e,
                        w,
                    )
            if e < E:
                idx, g, m = Records[e, 0], Records[e, 1], Records[e, 2]
                layout = T.make_tensor(I.access_ptr("rw"), (NI,), "int32")
                ir = T.make_tensor(I.access_ptr("rw", offset=w * NI), (NI,), "int32")
                fr = T.make_tensor(F.access_ptr("rw", offset=w * NF), (NF,), "float32")
                x = T.alloc_local((4, 3), "float32")
                ids = T.alloc_local((4, 1), "int32")
                q = T.alloc_local((4,), "float32")
                for c in T.unroll(3 if kind == 0 else 4):
                    ids[c, 0] = Records[e, 3 + c]
                    if kind == 0:
                        # Independent immutable input: another block may still
                        # be publishing this vertex's Q/Q32 row.
                        for j in T.unroll(3):
                            x[c, j] = Trial[w, ids[c, 0], j]
                    else:
                        for j in T.vectorized(4):
                            q[j] = Q[ids[c, 0], w, j]
                        for j in T.unroll(3):
                            x[c, j] = q[j]
                cache = T.alloc_local((1, 32), "float32")
                for j in T.unroll(32):
                    cache[0, j] = 0
                # The local cache owns row0; original idx remains the prior index.
                # Elastic prepare writes through the element's index, so use a
                # strided global view there; hinge needs extra angle/validity.
                state = T.make_tensor(
                    State.access_ptr("rw", offset=w),
                    (NE, 32),
                    "float32",
                    strides=(W, NE * W),
                )
                force = T.alloc_local((3,), "float32")
                h = T.alloc_local((3, 3), "float32")
                dummy = T.alloc_local((4, 3, 1), "float32")
                for j in T.unroll(3):
                    force[j] = 0
                    for k in T.unroll(3):
                        h[j, k] = 0
                if kind == 1:
                    angle = T.alloc_local((2,), "float32")
                    initial_gradient = T.alloc_local((4, 3), "float32")
                    material = BendingMaterial(
                        Mat[m, w, 0] * MS[1, 0],
                        Mat[m, w, 1] * MS[1, 1],
                        Geo[g, w, 0] * GS[2],
                        Geo[g, w, 1] * GS[3],
                        0,
                        T.float32(T.reinterpret(Prior[idx, w, 1], "uint32")),
                        T.int32(MatTail[m, w, 0]),
                    )
                    bending_action(
                        ElementState(0, 0, x, ids),
                        material,
                        fr[layout[Field.dt]],
                        fr[layout[Field.length_scale]],
                        dummy,
                        0,
                        force,
                        cache,
                        True,
                        angle,
                        initial_gradient,
                    )
                    for j in T.unroll(13):
                        state[idx, j] = cache[0, j]
                    state[idx, 13], state[idx, 14] = angle[0], angle[1]
                    for corner in T.unroll(4):
                        for j in T.unroll(3):
                            state[idx, 15 + corner * 3 + j] = initial_gradient[
                                corner, j
                            ]
                else:
                    # Active preparation overwrites every value that consumers
                    # read. Clear only disabled elements, avoiding a second
                    # complete state write for the ordinary material path.
                    flags = T.int32(T.reinterpret(MatTail[m, w, 1], "uint32"))
                    if flags & 1 == 0:
                        for j in T.unroll(32 if kind == 0 else 24):
                            state[idx, j] = 0
                    assemble_record(
                        kind,
                        ElementState(idx, 0, x, ids),
                        WorldState(ir, fr, x, layout),
                        LocalSystem(force, h),
                        MaterialTables(Geo, GeoTail, Mat, MatTail, GS, MS),
                        MaterialHistory(Prior, Prior, Prior, PriorTail),
                        g,
                        m,
                        w,
                        "prepare_action",
                        dummy,
                        action_cache=(state, state, state),
                    )

    return main


def prepared_local_program(
    id_dtype,
    material_kinds,
    pcg=False,
    rf=False,
    bodies=False,
    contact_parts=2,
    cached_contacts=False,
    centers=8,
    material_parts=2,
    init_phase="",
    patch=False,
    world_tile=8,
):
    """Fixed strided cloth layout; scene sizes and batch count remain dynamic."""
    from vertex_lab.tile_compact_material import generic_local_program

    if material_kinds != 3 or world_tile != 8 or pcg not in ("init", "action"):
        raise ValueError("Prepared material requires the strided cloth layout")
    return generic_local_program(
        id_dtype,
        material_kinds,
        pcg,
        rf,
        bodies,
        contact_parts,
        cached_contacts,
        centers,
        material_parts,
        init_phase,
        patch,
        world_tile,
        prepared_material=3,
    )
