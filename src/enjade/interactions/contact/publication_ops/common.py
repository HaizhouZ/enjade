"""Publish live contact packets and release their transient carriers."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, KernelSpec, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.math.common import sym_index
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.features.common import feature_ids
from enjade.core.geometry.features.components import ContactGeometryData
from enjade.core.geometry.response.common import warmstart_force
from enjade.core.layout.body_math.common import pose_matrix
from enjade.interactions.contact.publication_ops.components import (
    FreeCounter,
    PublicationAtomics,
)
from enjade.interactions.contact.response_ops.common import contact_radius


@common_kernel
@cute.jit
def publish_geometry[S: KernelSpec](
    world: int | Integer,
    pair: ContactGeometryData,
    slot: int | Integer,
    born: int | Integer,
    first: int | Integer,
    cloth_fb: Constexpr[bool],
    body_prior: GMemRead[F32] | None,
    history_data: GMemReadWrite[F32],
    history_ids: GMemReadWrite[I32],
    history_keys: GMemReadWrite[I32],
    history_state: GMemReadWrite[F32],
    history_weights: GMemReadWrite[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    atomics: PublicationAtomics[S],
    data_extent: int | Integer,
    pose_extent: int | Integer,
) -> None:
    ids, weights, normal, local_points = (
        pair.ids,
        pair.weights,
        pair.normal,
        pair.points,
    )
    assert ids is not None
    rho = contact_radius(ids, weights, world, settings, integers, scalars, cloth_fb)
    (history_packet,) = local_arrays(1, (8,), cutlass.Float32)
    if born != 0:
        for k in cutlass.range_constexpr(8):
            history_packet[k] = 0.0
        history_packet[7] = 1.0
    else:
        for k in cutlass.range_constexpr(8):
            history_packet[k] = history_state.load((world, slot, k))
    mu = cutlass.Float32(settings.load((world, 2)))
    eta = cutlass.Float32(settings.load((world, 3)))
    history, old, weighted_old = local_arrays(3)
    for k in cutlass.range_constexpr(3):
        old[k] = history_packet[4 + k]
        weighted_old[k] = 0.0
    warmstart_force(
        history_packet,
        old,
        normal,
        born == 0,
        first != 0,
        (
            mu,
            cutlass.Float32(settings.load((world, 4))),
            cutlass.Float32(settings.load((world, 6))),
        ),
        history,
        cutlass.Int32(integers.load((world, Field.preserve_contact_force))) != 0,
    )
    for k in cutlass.range_constexpr(3):
        history_packet[k] = history[k]
    history_packet[3] = 0.0
    for corner in cutlass.range_constexpr(4):
        vertex, weight = ids[corner], weights[corner]
        if born != 0:
            history_ids.store(vertex, (world, corner, slot))
        history_weights.store(weight, (world, corner, slot))
        marker = cutlass.Int32(0)
        if vertex >= 0:
            atomics.increment_degree(world, vertex)
            (position,) = local_arrays(1)
            if cutlass.const_expr(local_points is not None):
                assert body_prior is not None and local_points is not None
                if corner == 0 or (
                    corner == 1
                    and history_keys.load((world, 1, slot))
                    >= integers.load(
                        (world, integers.load((world, Field.contact_features)) + 2)
                    )
                ):
                    body = integers.load(
                        (world, integers.load((world, Field.vertex_body)) + vertex)
                    )
                    marker = body + 1
                    (rotation,) = local_arrays(1, (3, 3))
                    pose_matrix(body_prior, world, body, rotation, pose_extent)
                    for k in cutlass.range_constexpr(3):
                        position[k] = body_prior.load((world, body, k))
                        for j in cutlass.range_constexpr(3):
                            position[k] += rotation[k, j] * local_points[corner, j]
            if marker == 0:
                for k in cutlass.range_constexpr(3):
                    position[k] = scalars.load(
                        (world, integers.load((world, Field.old_q)) + 3 * vertex + k)
                    )
            for k in cutlass.range_constexpr(3):
                weighted_old[k] += weight * position[k]
        if data_extent > 16:
            history_data.store(cutlass.Float32(marker), (world, 16 + corner, slot))
            if cutlass.const_expr(local_points is not None):
                assert local_points is not None
                for k in cutlass.range_constexpr(3):
                    history_data.store(
                        local_points[corner, k], (world, 20 + 3 * corner + k, slot)
                    )
    for k in cutlass.range_constexpr(3):
        history_data.store(weighted_old[k], (world, k, slot))
        history_packet[4 + k] = normal[k]
    if cutlass.Int32(integers.load((world, Field.contact_area_enabled))) != 0:
        for a in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                if b >= a:
                    history_data.store(
                        normal[a] * normal[b], (world, 6 + sym_index(a, b, 3), slot)
                    )
    history_data.store(mu, (world, 12, slot))
    history_data.store(
        eta / cutlass.Float32(scalars.load((world, integers.load((world, Field.dt))))),
        (world, 13, slot),
    )
    history_data.store(0.0, (world, 14, slot))
    history_data.store(rho, (world, 15, slot))
    for k in cutlass.range_constexpr(8):
        history_state.store(history_packet[k], (world, slot, k))


@common_kernel
@cute.jit
def match_slot[S: KernelSpec](
    world: int | Integer,
    row: int | Integer,
    slot: int | Integer,
    a: int | Integer,
    b: int | Integer,
    ids: CuteTensorLike,
    integers: GMemRead[I32],
    rows: GMemReadWrite[I32],
    seen: GMemReadWrite[I32],
    keys: GMemReadWrite[I32],
    data: GMemReadWrite[F32],
    state: GMemReadWrite[F32],
    previous_ids: GMemReadWrite[I32],
    control: GMemReadWrite[I32],
    atomics: PublicationAtomics[S],
) -> None:
    rows.store(slot, (world, row))
    rekey = keys.load((world, 0, slot)) != a or keys.load((world, 1, slot)) != b
    epoch = control.load((world, 0))
    seen.store(-epoch if rekey else epoch, (world, slot))
    if rekey:
        features = integers.load((world, Field.contact_features))
        carrier = data.load((world, 3, slot)).bitcast(cutlass.Int32)
        if carrier < integers.load((world, features + 2)):
            left0, left1 = carrier, cutlass.Int32(-1)
            if carrier >= integers.load((world, features)):
                edge = integers.load((world, Field.surface_edge_indices)) + 4 * (
                    carrier - integers.load((world, features))
                )
                left0, left1 = (
                    integers.load((world, edge + 2)),
                    integers.load((world, edge + 3)),
                )
            old = previous_ids.load((world, 0, slot))
            old_left = old == left0 or old == left1
            new_left = ids[0] == left0 or ids[0] == left1
            if old_left != new_left:
                for k in cutlass.range_constexpr(3):
                    state.store(-state.load((world, slot, k)), (world, slot, k))
                    state.store(-state.load((world, slot, 4 + k)), (world, slot, 4 + k))
        keys.store(a, (world, 0, slot))
        keys.store(b, (world, 1, slot))
        for h in cutlass.range_constexpr(4):
            previous_ids.store(ids[h], (world, h, slot))
        atomics.mark_control(world)


@common_kernel
@cute.jit
def publish_response[S: KernelSpec](
    world: int | Integer,
    row: int | Integer,
    analytic: Constexpr[bool],
    first: int | Integer,
    cloth_fb: Constexpr[bool],
    allocation: tuple[int | Integer, int | Integer] | None,
    body_prior: GMemRead[F32] | None,
    births: GMemWrite[I32] | GMemReadWrite[I32],
    control: GMemReadWrite[I32],
    data: GMemReadWrite[F32],
    ids: GMemReadWrite[I32],
    keys: GMemReadWrite[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    rows: GMemReadWrite[I32],
    seen: GMemReadWrite[I32],
    state: GMemReadWrite[F32],
    weights: GMemReadWrite[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    atomics: PublicationAtomics[S],
    capacity: int | Integer,
    data_extent: int | Integer,
    pose_extent: int | Integer,
) -> None:
    if cutlass.const_expr(allocation is None):
        source = heads.load((world, 3 * capacity + row))
        matched = heads.load((world, 2 * capacity + source))
    else:
        assert allocation is not None
        source, matched = allocation
        data.store(geometry.load((world, source, 9)), (world, 3, matched))
        data.store(geometry.load((world, source, 8)), (world, 4, matched))
    if matched < 0:
        birth = atomics.reserve_birth(world)
        births.store(row, (world, birth))
        rows.store(-2 - source, (world, row))
        atomics.mark_control(world)
    else:
        a, b = heads.load((world, 2 * source)), heads.load((world, 2 * source + 1))
        (local_ids,) = local_arrays(1, (4,), cutlass.Int32)
        (local_weights,) = local_arrays(1, (4,))
        (normal,) = local_arrays(1)
        feature_ids(world, a, b, local_ids, analytic=analytic, source_integers=integers)
        for h in cutlass.range_constexpr(4):
            local_weights[h] = geometry.load((world, source, h))
        for k in cutlass.range_constexpr(3):
            normal[k] = geometry.load((world, source, 4 + k))
        if cutlass.const_expr(allocation is None):
            match_slot(
                world,
                row,
                matched,
                a,
                b,
                local_ids,
                integers,
                rows,
                seen,
                keys,
                data,
                state,
                ids,
                control,
                atomics,
            )
        born = 0 if cutlass.const_expr(allocation is None) else 1
        if (
            a
            >= integers.load(
                (world, integers.load((world, Field.contact_features)) + 2)
            )
            if cutlass.const_expr(analytic)
            else False
        ):
            if cutlass.const_expr(analytic):
                (points,) = local_arrays(1, (4, 3))
                for h in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(3):
                        points[h, k] = geometry.load((world, source, 10 + 3 * h + k))
                pair = ContactGeometryData(local_ids, local_weights, normal, points)
                publish_geometry(
                    world,
                    pair,
                    matched,
                    born,
                    first,
                    cloth_fb,
                    body_prior,
                    data,
                    ids,
                    keys,
                    state,
                    weights,
                    integers,
                    scalars,
                    settings,
                    atomics,
                    data_extent,
                    pose_extent,
                )
        else:
            pair = ContactGeometryData(local_ids, local_weights, normal)
            publish_geometry(
                world,
                pair,
                matched,
                born,
                first,
                cloth_fb,
                body_prior,
                data,
                ids,
                keys,
                state,
                weights,
                integers,
                scalars,
                settings,
                atomics,
                data_extent,
                pose_extent,
            )
        atomics.release(world, source, capacity)


@common_kernel
@cute.jit
def publish_fused_rows[S: KernelSpec](
    analytic: Constexpr[bool],
    cloth_fb: Constexpr[bool],
    body_prior: GMemRead[F32] | None,
    births: GMemReadWrite[I32],
    control: GMemReadWrite[I32],
    data: GMemReadWrite[F32],
    ids: GMemReadWrite[I32],
    keys: GMemReadWrite[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    rows: GMemReadWrite[I32],
    seen: GMemReadWrite[I32],
    state: GMemReadWrite[F32],
    weights: GMemReadWrite[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    status: GMemReadWrite[I32],
    jobs: int | Integer,
    first: int | Integer,
    atomics: PublicationAtomics[S],
    capacity: int | Integer,
    row_capacity: int | Integer,
    data_extent: int | Integer,
    pose_extent: int | Integer,
) -> None:
    block, world, _ = cute.arch.block_idx()
    count = min(heads.load((world, 4 * row_capacity)), row_capacity)
    if block == 0:
        status.store(count, (world, 1))
    for row in cutlass.range(
        block * 128 + cute.arch.thread_idx()[0], count, jobs * 128
    ):
        publish_response(
            world,
            row,
            analytic,
            first,
            cloth_fb,
            None,
            body_prior,
            births,
            control,
            data,
            ids,
            keys,
            geometry,
            heads,
            rows,
            seen,
            state,
            weights,
            integers,
            scalars,
            settings,
            atomics,
            capacity,
            data_extent,
            pose_extent,
        )


@common_kernel
@cute.jit
def response_birth_rows[S: KernelSpec](
    analytic: Constexpr[bool],
    cloth_fb: Constexpr[bool],
    body_prior: GMemRead[F32] | None,
    births: GMemReadWrite[I32],
    control: GMemReadWrite[I32],
    data: GMemReadWrite[F32],
    free: GMemRead[I32],
    free_count: FreeCounter[S],
    ids: GMemReadWrite[I32],
    keys: GMemReadWrite[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    rows: GMemReadWrite[I32],
    seen: GMemReadWrite[I32],
    state: GMemReadWrite[F32],
    weights: GMemReadWrite[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    status: GMemReadWrite[I32],
    jobs: int | Integer,
    first: int | Integer,
    atomics: PublicationAtomics[S],
    capacity: int | Integer,
    data_extent: int | Integer,
    pose_extent: int | Integer,
    key_capacity: int | Integer,
) -> None:
    bx, world, _ = cute.arch.block_idx()
    start = bx * 128 + cute.arch.thread_idx()[0]
    for birth in cutlass.range(start, control.load((world, 2)), jobs * 128):
        row = births.load((world, birth))
        source = -2 - rows.load((world, row))
        available = free_count.take(world)
        if available > 0:
            slot = free.load((world, available - 1))
            rows.store(slot, (world, row))
            seen.store(control.load((world, 0)), (world, slot))
            state.store(1.0, (world, slot, 7))
            for k in cutlass.range_constexpr(2):
                keys.store(heads.load((world, 2 * source + k)), (world, k, slot))
            publish_response(
                world,
                row,
                analytic,
                first,
                cloth_fb,
                (source, slot),
                body_prior,
                births,
                control,
                data,
                ids,
                keys,
                geometry,
                heads,
                rows,
                seen,
                state,
                weights,
                integers,
                scalars,
                settings,
                atomics,
                capacity,
                data_extent,
                pose_extent,
            )
        else:
            atomics.flag_overflow(world)
            atomics.release(world, source, capacity)
    if bx == 0:
        control.store(min(status.load((world, 1)), key_capacity), (world, 1))
        heads.store(0, (world, 4 * key_capacity))
