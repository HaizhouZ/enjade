# ruff: noqa: E741
"""Shared candidate geometry, with prediction and stable-slot publication."""

import tilelang.language.common as T
from vertex_lab.contact.tile_warp_contact import warp_increment
from vertex_lab.model.tile_body_math import pair_ownership
from vertex_lab.model.tile_body_geometry import body_reference_geometry
from vertex_lab.model.tile_body_dat import body_dat_pair
from vertex_lab.common.fields import Field
from vertex_lab.contact.tile_shape_bounds import local_pair_radius
from vertex_lab.contact.tile_shape_bounds import vertex_shape
from vertex_lab.contact.tile_primitive_geometry import emit_primitive_dat
from vertex_lab.contact.retained_dat.tile_contact import pair_geometry
from vertex_lab.contact.retained_dat.tile_dat_geometry import reference_geometry
from vertex_lab.common.tile_types import GeometryState
from vertex_lab.contact.retained_dat.tile_relative_accept import (
    unknown,
    prepare_pair,
    accept_pair,
    cache_projection,
)


@T.macro
def emit_pair(
    state,
    kind,
    left,
    right,
    predict,
    world,
    slots,
    model,
    first,
    contact_margin,
    Motion,
    bodies=0,
    D=None,
    Factors=None,
    Curve=None,
    BodyFactors=None,
    fused=False,
    aggregate=False,
    Coefficients=None,
    Previous=None,
    Next=None,
    Active=None,
    ActiveCount=None,
    Proposal=None,
    Status=None,
    cached_projection=False,
):
    """Queue filtering already checked rest distance; only current geometry lives here."""
    I, F, Q = state.integers, state.scalars, state.positions
    count = state.count
    shape = T.alloc_var("bool", init=False)
    if state.pose is not None and kind == 0:
        sa = vertex_shape(I, left)
        sb = vertex_shape(I, I[I[Field.surface_tri_indices] + 3 * right])
        shape = sa >= 0 or sb >= 0
    if state.pose is not None and shape:
        emit_primitive_dat(
            state,
            left,
            right,
            world,
            Proposal,
            Curve,
            Coefficients,
            Previous,
            Next,
            Active,
            ActiveCount,
        )
    else:
        cap = state.dat_geometry.shape[1]
        ids = T.alloc_local((4,), "int32")
        x = T.alloc_local((4, 3), "float32")
        lo = T.alloc_local((4, 3), "float32")
        hi = T.alloc_local((4, 3), "float32")
        if kind == 0:
            ids[0] = left
            for h in T.unroll(3):
                ids[h + 1] = I[I[Field.surface_tri_indices] + right * 3 + h]
        else:
            for h in T.unroll(2):
                ids[h] = I[I[Field.surface_edge_indices] + left * 4 + h + 2]
                ids[h + 2] = I[I[Field.surface_edge_indices] + right * 4 + h + 2]
        radius = T.alloc_local((1,), "float32")
        local_pair_radius(kind, left, right, I, Motion, world, contact_margin, radius)
        ownership = T.alloc_local((2,), "int32")
        pair_ownership(I, ids, ownership)
        valid = T.alloc_var("int32", init=1 - ownership[0])
        if kind == 0:
            for h in T.unroll(1, 4):
                if ids[0] == ids[h]:
                    valid = 0
        else:
            if left == right:
                valid = 0
            for a in T.unroll(2):
                for b in T.unroll(2):
                    if ids[a] == ids[b + 2]:
                        valid = 0
        for h in T.unroll(4):
            for k in T.unroll(3):
                x[h, k] = Q[ids[h], k]
                future = T.if_then_else(
                    predict != 0, F[I[Field.inertia] + ids[h] * 3 + k], x[h, k]
                )
                lo[h, k] = T.min(x[h, k], future)
                hi[h, k] = T.max(x[h, k], future)
        for k in T.unroll(3):
            gap = T.alloc_var("float32", init=0.0)
            if kind == 0:
                gap = T.max(
                    lo[0, k] - T.max(hi[1, k], T.max(hi[2, k], hi[3, k])),
                    T.min(lo[1, k], T.min(lo[2, k], lo[3, k])) - hi[0, k],
                )
            else:
                gap = T.max(
                    T.min(lo[0, k], lo[1, k]) - T.max(hi[2, k], hi[3, k]),
                    T.min(lo[2, k], lo[3, k]) - T.max(hi[0, k], hi[1, k]),
                )
            if gap > radius[0]:
                valid = 0
        if valid != 0:
            weights = T.alloc_local((4,), "float32")
            normal = T.alloc_local((3,), "float32")
            distance = T.alloc_local((1,), "float32")
            pair_geometry(kind, x, weights, normal, distance, F[I[Field.dat_eps]])
            if distance[0] < radius[0] or predict != 0:
                row = T.alloc_var("int32", init=0)
                if aggregate:
                    reserved = T.alloc_local((1,), "int32")
                    warp_increment(count, 0, reserved)
                    row = reserved[0]
                else:
                    row = T.atomic_add(count[0], 1, return_prev=True)
                if row < cap:
                    I[I[Field.dat_candidates] + row * 5] = kind
                    for h in T.unroll(4):
                        I[I[Field.dat_candidates] + row * 5 + h + 1] = ids[h]
                    prepared = T.alloc_local((10,), "float32")
                    if bodies > 0 and ownership[1] == 0:
                        body_reference_geometry(row, I, F, prepared)
                    else:
                        reference_geometry(row, I, F, prepared)
                    for component in T.unroll(10):
                        state.dat_geometry[world, row, component] = prepared[component]
                    owners = T.alloc_local((4,), "int32")
                    c = T.alloc_local((4,), "float32")
                    gaps = T.alloc_local((4,), "float32")
                    normal_ref = T.alloc_local((3,), "float32")
                    n = Proposal.shape[1]
                    for h in T.unroll(4):
                        idx = T.alloc_local((1,), "int32")
                        unknown(ids[h], I, n, bodies, idx)
                        owners[h] = idx[0]
                    for k in T.unroll(3):
                        normal_ref[k] = prepared[k]
                    prepare_pair(
                        kind,
                        ids,
                        owners,
                        normal_ref,
                        c,
                        gaps,
                        I,
                        F,
                        Proposal,
                        Curve,
                        state.dat_geometry,
                        Coefficients,
                        Status,
                        world,
                        row,
                        n,
                        bodies,
                    )
                    changed = T.alloc_local((1,), "bool")
                    accept_pair(
                        kind,
                        c,
                        gaps,
                        F[I[Field.dat_gamma]],
                        owners,
                        Previous,
                        Next,
                        world,
                        changed,
                    )
                    if changed[0]:
                        if cached_projection:
                            cache_projection(
                                ids, normal_ref, I, F, Coefficients, world, row
                            )
                        active_row = T.atomic_add(
                            ActiveCount[world], 1, return_prev=True
                        )
                        Active[world, active_row] = row
                    if fused:
                        body_dat_pair(
                            row, I, F, D, Factors, prepared, Curve, BodyFactors, world
                        )
                else:
                    T.atomic_or(count[2], 1)


@T.macro
def scan_geometry(
    batch,
    queue,
    sizes,
    kind,
    predict,
    tile,
    PhysicalSettings,
    Motion,
    slots=None,
    model=None,
    first=0,
    bodies=0,
    D=None,
    Factors=None,
    Curve=None,
    BodyFactors=None,
    fused=False,
    aggregate=False,
    Coefficients=None,
    Previous=None,
    Next=None,
    Active=None,
    ActiveCount=None,
    Proposal=None,
    Status=None,
    cached_projection=False,
):
    worlds = sizes.shape[0]
    n, ni, nf = (
        batch.positions.shape[0] // worlds,
        batch.integers.shape[0] // worlds,
        batch.scalars.shape[0] // worlds,
    )
    cap, cache_cap = batch.keys.shape[0] // worlds, queue.shape[1]
    # Pair workers share neither memory nor barriers. A warp-sized CTA avoids
    # retaining three finished warps behind a long FP64 geometry worker and
    # reduces register-allocation granularity; total worker budget is unchanged.
    tile = 32
    jobs = T.min(T.ceildiv(cap, tile), T.max(1, 512 // worlds))
    with T.Kernel(jobs, worlds, threads=32) as (bx, world):
        state = GeometryState(
            T.make_tensor(
                batch.integers.access_ptr("rw", offset=world * ni), (ni,), "int32"
            ),
            T.make_tensor(
                batch.scalars.access_ptr("rw", offset=world * nf), (nf,), "float32"
            ),
            T.make_tensor(
                batch.positions.access_ptr("rw", offset=world * n * 3),
                (n, 3),
                "float32",
            ),
            T.make_tensor(
                batch.count.access_ptr("rw", offset=world * 3), (3,), "int32"
            ),
            T.make_tensor(
                batch.keys.access_ptr("rw", offset=world * cap * 2), (cap, 2), "int32"
            ),
            T.make_tensor(
                batch.settings.access_ptr("rw", offset=world * 14), (14,), "float32"
            ),
            batch.dat_geometry,
            batch.pose,
            batch.motion,
        )
        if fused:
            motion = T.make_tensor(
                D.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            factors = T.make_tensor(
                Factors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            body_factors = T.make_tensor(
                BodyFactors.access_ptr("rw", offset=world * bodies),
                (bodies,),
                "float32",
            )
        total = T.alloc_var("int32", init=sizes[world, kind])
        for step in T.serial(T.ceildiv(total, jobs * tile)):
            for j in T.Parallel(tile):
                slot = (step * jobs + bx) * tile + j
                if slot < total:
                    source = slot if kind == 0 else cache_cap - 1 - slot
                    emit_pair(
                        state,
                        kind,
                        queue[world, source, 0],
                        queue[world, source, 1],
                        predict,
                        world,
                        slots,
                        model,
                        first,
                        PhysicalSettings[world * 14 + 1],
                        Motion,
                        bodies,
                        motion if fused else None,
                        factors if fused else None,
                        Curve,
                        body_factors if fused else None,
                        fused,
                        aggregate,
                        Coefficients,
                        Previous,
                        Next,
                        Active,
                        ActiveCount,
                        Proposal,
                        Status,
                        cached_projection,
                    )


def prediction_geometry_program(
    kind,
    tile=128,
    fused=False,
    cached_projection=False,
    aggregate=True,
    analytic=False,
):
    (
        worlds,
        n,
        ni,
        nf,
        cap,
        cache_cap,
        dat_cap,
        curve_worlds,
        curve_n,
        curve_channels,
        body_storage,
        extent,
    ) = (
        T.dynamic(x)
        for x in (
            "worlds",
            "n",
            "ni",
            "nf",
            "cap",
            "cache_cap",
            "dat_cap",
            "curve_worlds",
            "curve_n",
            "curve_channels",
            "body_storage",
            "extent",
        )
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllCount: T.Tensor((worlds, 3), "int32"),
        ArgAllKeys: T.Tensor((worlds, cap, 2), "int32"),
        ArgAllSettings: T.Tensor((worlds, 14), "float32"),
        predict: T.int32,
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        DATGeometry: T.Tensor((worlds, dat_cap, 10), "float32"),
        ArgPhysicalSettings: T.Tensor((worlds, 14), "float32"),
        Motion: T.Tensor((worlds, n), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Curve: T.Tensor((curve_worlds, curve_n, curve_channels), "float32"),
        BodyFactors: T.Tensor((worlds, body_storage), "float32"),
        Coefficients: T.Tensor(
            (worlds, dat_cap, 8), "float64" if cached_projection else "float32"
        ),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Active: T.Tensor((worlds, dat_cap), "int32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        BodyPose: T.Tensor((worlds, body_storage, 7), "float32"),
        BodyMotion: T.Tensor((worlds, body_storage, 6), "float32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllCount = T.make_tensor(ArgAllCount.access_ptr("rw"), (worlds * 3,), "int32")
        AllKeys = T.make_tensor(ArgAllKeys.access_ptr("rw"), (worlds * cap, 2), "int32")
        AllSettings = T.make_tensor(
            ArgAllSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        PhysicalSettings = T.make_tensor(
            ArgPhysicalSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        bodies = extent - n
        batch = GeometryState(
            AllI,
            AllF,
            AllQ,
            AllCount,
            AllKeys,
            AllSettings,
            DATGeometry,
            BodyPose if analytic else None,
            BodyMotion if analytic else None,
        )
        scan_geometry(
            batch,
            Queue,
            Sizes,
            kind,
            predict,
            tile,
            PhysicalSettings,
            Motion,
            bodies=bodies,
            D=D,
            Factors=Factors,
            Curve=Curve,
            BodyFactors=BodyFactors,
            fused=fused,
            aggregate=aggregate,
            Coefficients=Coefficients,
            Previous=Previous,
            Next=Next,
            Active=Active,
            ActiveCount=ActiveCount,
            Proposal=D,
            Status=Status,
            cached_projection=cached_projection,
        )

    return main
