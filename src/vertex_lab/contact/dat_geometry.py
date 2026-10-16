# ruff: noqa: E741
"""Shared candidate geometry, with prediction and stable-slot publication."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments, local_arrays, view
from vertex_lab.common.device import warp_increment
from vertex_lab.common.fields import Field
from vertex_lab.common.types import DatAcceptance, GeometryState
from vertex_lab.contact.arguments import DatPair, GeometryBuffers, geometry_world
from vertex_lab.contact.contact import mesh_ids, pair_geometry
from vertex_lab.contact.dat_accept import (
    accept_pair,
    prepare_pair,
    unknown,
)
from vertex_lab.contact.dat_contact import reference_geometry
from vertex_lab.contact.primitive_geometry import emit_primitive_dat
from vertex_lab.contact.shape_bounds import local_pair_radius, vertex_shape
from vertex_lab.model.body_math import body_reference_geometry, pair_ownership


@T.macro
def emit_pair(
    acceptance,
    state,
    kind,
    left,
    right,
    predict,
    world,
    contact_margin,
    Motion,
    bodies=0,
):
    """Queue filtering already checked rest distance; only current geometry lives here."""
    I, F, Q = (state.integers, state.scalars, state.positions)
    count = state.count
    shape = T.alloc_var("bool", init=False)
    if state.pose is not None and kind == 0:
        sa = vertex_shape(I, left)
        sb = vertex_shape(I, I[I[Field.surface_tri_indices] + 3 * right])
        shape = sa >= 0 or sb >= 0
    if state.pose is not None and shape:
        emit_primitive_dat(acceptance, state, left, right, world)
    else:
        cap = state.dat_geometry.shape[1]
        ids = T.alloc_local((4,), "int32")
        x, lo, hi = local_arrays(3, (4, 3), "float32")
        mesh_ids(I, kind, left, right, ids)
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
                reserved = T.alloc_local((1,), "int32")
                warp_increment(count, 0, reserved)
                row = reserved[0]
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
                    n = acceptance.proposal.shape[1]
                    for h in T.unroll(4):
                        idx = T.alloc_local((1,), "int32")
                        unknown(ids[h], I, n, bodies, idx)
                        owners[h] = idx[0]
                    for k in T.unroll(3):
                        normal_ref[k] = prepared[k]
                    pair = DatPair(kind, c, gaps, owners, ids, normal_ref)
                    prepare_pair(
                        acceptance,
                        pair,
                        I,
                        F,
                        state.dat_geometry,
                        world,
                        row,
                        n,
                        bodies,
                    )
                    changed = T.alloc_local((1,), "bool")
                    accept_pair(
                        pair,
                        F[I[Field.dat_gamma]],
                        acceptance,
                        world,
                        changed,
                        I,
                    )
                    if changed[0]:
                        active_row = T.atomic_add(
                            acceptance.count[world], 1, return_prev=True
                        )
                        acceptance.active[world, active_row] = row
                else:
                    T.atomic_or(count[2], 1)


@T.macro
def scan_geometry(
    acceptance,
    batch,
    queue,
    sizes,
    kind,
    predict,
    tile,
    PhysicalSettings,
    Motion,
    bodies=0,
):
    worlds = sizes.shape[0]
    n, ni, nf = (
        batch.positions.shape[0] // worlds,
        batch.integers.shape[0] // worlds,
        batch.scalars.shape[0] // worlds,
    )
    cap, cache_cap = (batch.keys.shape[0] // worlds, queue.shape[1])
    tile = 32
    jobs = T.min(T.ceildiv(cap, tile), T.max(1, 512 // worlds))
    with T.Kernel(jobs, worlds, threads=32) as (bx, world):
        state = geometry_world(batch, world, (n, ni, nf, cap))
        total = T.alloc_var("int32", init=sizes[world, kind])
        for step in T.serial(T.ceildiv(total, jobs * tile)):
            for j in T.Parallel(tile):
                slot = (step * jobs + bx) * tile + j
                if slot < total:
                    source = slot if kind == 0 else cache_cap - 1 - slot
                    emit_pair(
                        acceptance,
                        state,
                        kind,
                        queue[world, source, 0],
                        queue[world, source, 1],
                        predict,
                        world,
                        PhysicalSettings[world * 14 + 1],
                        Motion,
                        bodies,
                    )


@variants(
    (0, False),
    (1, False),
    (0, True),
    (1, True),
)
def prediction_geometry_program(kind, analytic=False):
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
    ) = T.dynamic(
        "worlds n ni nf cap cache_cap dat_cap curve_worlds curve_n curve_channels body_storage extent"
    )

    dimensions = dict(
        worlds=worlds,
        n=n,
        ni=ni,
        nf=nf,
        cap=cap,
        contact_fields=T.dynamic("contact_fields"),
    )

    @T.prim_func
    def main():
        geometry_buffers = GeometryBuffers.declare(
            dimensions,
            names={
                "integers": "ArgAllI",
                "scalars": "ArgAllF",
                "positions": "ArgAllQ",
                "count": "ArgAllCount",
                "keys": "ArgAllKeys",
                "settings": "ArgAllSettings",
            },
        )
        kernel_inputs = arguments(
            predict=T.int32,
            Queue=T.Tensor((worlds, cache_cap, 2), "int32"),
            Sizes=T.Tensor((worlds, 2), "int32"),
            DATGeometry=T.Tensor((worlds, dat_cap, 10), "float32"),
            ArgPhysicalSettings=T.Tensor((worlds, 14), "float32"),
            Motion=T.Tensor((worlds, n), "float32"),
            D=T.Tensor((worlds, n, 3), "float32"),
            Factors=T.Tensor((worlds, n), "float32"),
            Curve=T.Tensor((curve_worlds, curve_n, curve_channels), "float32"),
            BodyFactors=T.Tensor((worlds, body_storage), "float32"),
            Coefficients=T.Tensor((worlds, dat_cap, 8), "float32"),
            Previous=T.Tensor((worlds, extent), "float32"),
            Next=T.Tensor((worlds, extent), "float32"),
            Active=T.Tensor((worlds, dat_cap), "int32"),
            ActiveCount=T.Tensor((worlds,), "int32"),
            Status=T.Tensor((worlds, 3), "int32"),
            BodyPose=T.Tensor((worlds, body_storage, 7), "float32"),
            BodyMotion=T.Tensor((worlds, body_storage, 6), "float32"),
        )
        AllI = view(geometry_buffers.integers, (worlds * ni,), dtype="int32")
        AllF = view(geometry_buffers.scalars, (worlds * nf,), dtype="float32")
        AllQ = view(geometry_buffers.positions, (worlds * n, 3), dtype="float32")
        AllCount = view(geometry_buffers.count, (worlds * 3,), dtype="int32")
        AllKeys = view(geometry_buffers.keys, (worlds * cap, 2), dtype="int32")
        AllSettings = view(geometry_buffers.settings, (worlds * 14,), dtype="float32")
        PhysicalSettings = view(
            kernel_inputs.ArgPhysicalSettings, (worlds * 14,), dtype="float32"
        )
        bodies = extent - n
        batch = GeometryState(
            AllI,
            AllF,
            AllQ,
            AllCount,
            AllKeys,
            AllSettings,
            kernel_inputs.DATGeometry,
            kernel_inputs.BodyPose if analytic else None,
            kernel_inputs.BodyMotion if analytic else None,
        )
        scan_geometry(
            DatAcceptance(
                proposal=kernel_inputs.D,
                curve=kernel_inputs.Curve,
                coefficients=kernel_inputs.Coefficients,
                previous=kernel_inputs.Previous,
                next=kernel_inputs.Next,
                active=kernel_inputs.Active,
                count=kernel_inputs.ActiveCount,
                status=kernel_inputs.Status,
            ),
            batch,
            kernel_inputs.Queue,
            kernel_inputs.Sizes,
            kind,
            kernel_inputs.predict,
            32,
            PhysicalSettings,
            kernel_inputs.Motion,
            bodies=bodies,
        )

    return main
