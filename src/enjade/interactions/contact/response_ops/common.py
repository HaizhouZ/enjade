"""Hashing for deterministic contact carrier placement."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Int32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import (
    primitive_ids,
    primitive_pair,
    vertex_shape,
)
from enjade.core.geometry.features.common import (
    feature_ids,
    geometry_support,
    reduce_key,
)
from enjade.core.geometry.features.components import ContactGeometryData
from enjade.core.geometry.queries.common import prepare_mesh, primitive_distance
from enjade.core.geometry.simplex.common import pair_geometry
from enjade.interactions.contact.response_ops.components import CarrierAtomics
from enjade.interactions.contact.response_ops.spec import (
    ResponseGeometrySpec,
    RoundHistorySpec,
)


@common_kernel
@cute.jit
def key_hash(a: int | Integer, b: int | Integer, size: int | Integer) -> Int32:
    value = cutlass.Uint32(
        cutlass.Uint32(a) * cutlass.Uint32(73856093)
        ^ cutlass.Uint32(b) * cutlass.Uint32(19349663)
    )
    value = value ^ (value >> 16)
    value *= cutlass.Uint32(2246822507)
    value = value ^ (value >> 13)
    return cutlass.Int32(cutlass.Int64(value) % cutlass.Int64(size))


@common_kernel
@cute.jit
def stage_active_response(
    kind: int | Integer,
    left: int | Integer,
    right: int | Integer,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    points: CuteTensorLike | None,
    key: CuteTensorLike,
    distance: float | Float,
    world: int | Integer,
    known_slot: int | Integer | None,
    support_given: CuteTensorLike | None,
    history_data: GMemRead[F32],
    history_keys: GMemRead[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    integers: GMemRead[I32],
    atomics: CarrierAtomics[ResponseGeometrySpec] | CarrierAtomics[RoundHistorySpec],
    capacity: int | Integer,
) -> None:
    """Claim a deterministic carrier and publish its first geometry packet."""
    (support,) = local_arrays(1, (2,), cutlass.Int32)
    if cutlass.const_expr(support_given is None):
        geometry_support(world, kind, left, right, support, source_integers=integers)
    else:
        assert support_given is not None
        support[0], support[1] = support_given[0], support_given[1]
    empty = (cutlass.Int64(-1)).bitcast(cutlass.Uint64)
    token = cutlass.Uint64(cutlass.Uint32(key[0])) | (
        cutlass.Uint64(cutlass.Uint32(key[1])) << 32
    )
    index = key_hash(key[0], key[1], capacity)
    found = cutlass.Boolean(False)
    inserted = cutlass.Boolean(False)
    attempts = cutlass.Int32(0)
    while not found and attempts < capacity:
        prior = atomics.claim_key(world, index, empty, token)
        if prior == empty or prior == token:
            found = True
            inserted = prior == empty
        else:
            index = (index + 1) % capacity
            attempts += 1
    if not found:
        atomics.flag(world, cutlass.Int32(1))
    else:
        if cutlass.const_expr(known_slot is not None):
            assert known_slot is not None
            own = known_slot
            current = cutlass.Int32(
                atomics.claim_slot(
                    world, 2 * capacity + index, cutlass.Int32(-1), cutlass.Int32(own)
                )
            )
            done = cutlass.Boolean(current == -1 or current == own)
            while not done:
                ka, kb = (
                    history_keys.load((world, 0, current)),
                    history_keys.load((world, 1, current)),
                )
                ua, ub = (
                    history_keys.load((world, 0, own)),
                    history_keys.load((world, 1, own)),
                )
                old_same = ka == key[0] and kb == key[1]
                own_same = ua == key[0] and ub == key[1]
                oa = history_data.load((world, 3, current)).bitcast(cutlass.Int32)
                ob = history_data.load((world, 4, current)).bitcast(cutlass.Int32)
                sa, sb = support[0], support[1]
                earlier_key = ua < ka or (ua == ka and ub < kb)
                before = sa < oa or (
                    sa == oa and (sb < ob or (sb == ob and earlier_key))
                )
                if (own_same and not old_same) or (own_same == old_same and before):
                    observed = atomics.claim_slot(
                        world,
                        2 * capacity + index,
                        cutlass.Int32(current),
                        cutlass.Int32(own),
                    )
                    done = observed == current
                    current = observed
                else:
                    done = True
        else:
            support_token = (
                cutlass.Uint64(cutlass.Uint32(support[0])) << 32
            ) | cutlass.Uint64(cutlass.Uint32(support[1]))
            atomics.min_support(world, index, support_token)
        if inserted:
            output = atomics.reserve(world, 4 * capacity)
            heads.store(index, (world, 3 * capacity + output))
            for h in cutlass.range_constexpr(4):
                geometry.store(weights[h], (world, index, h))
            for k in cutlass.range_constexpr(3):
                geometry.store(normal[k], (world, index, 4 + k))
            geometry.store(distance, (world, index, 7))
            if cutlass.const_expr(points is not None):
                assert points is not None
                for h in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(3):
                        geometry.store(points[h, k], (world, index, 10 + 3 * h + k))


@common_kernel
@cute.jit
def contact_radius(
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    world: int | Integer,
    settings: GMemRead[F32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    cloth_fb: Constexpr[bool],
) -> float | Float:
    radius = cutlass.Float32(settings.load((world, 0)))
    if cutlass.const_expr(cloth_fb):
        radius = cutlass.Float32(0.0)
        for h in cutlass.range_constexpr(4):
            if (
                ids[h] >= 0
                and ids[h] < integers.load((world, Field.soft_vertex_count))
                and weights[h] != 0.0
            ):
                radius = cutlass.Float32(0.0005)
    base = integers.load((world, Field.collision_thickness))
    for corner in cutlass.range_constexpr(4):
        vertex = ids[corner]
        if vertex >= 0:
            radius += abs(weights[corner]) * cutlass.Float32(
                scalars.load((world, base + vertex))
            )
    return radius


@common_kernel
@cute.jit
def stage_response(
    kind: int | Integer,
    left: int | Integer,
    right: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    points: CuteTensorLike | None,
    key: CuteTensorLike,
    distance: float | Float,
    world: int | Integer,
    first: int | Integer,
    known_slot: int | Integer | None,
    support_given: CuteTensorLike | None,
    history_data: GMemRead[F32],
    history_keys: GMemRead[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    atomics: CarrierAtomics[ResponseGeometrySpec] | CarrierAtomics[RoundHistorySpec],
    capacity: int | Integer,
) -> None:
    """Admit a physical-radius candidate before claiming its carrier."""
    radius = contact_radius(ids, weights, world, settings, integers, scalars, False)
    # Keep the default response horizon even for a wider candidate search.
    # Within it, compare against the actual interpolated thickness.
    admitted = distance < settings.load((world, 5)) and distance <= radius
    if cutlass.const_expr(known_slot is not None):
        admitted = admitted or first == 0
    mask = integers.load((world, Field.collision_vertex_mask))
    if mask != 0:
        for j in cutlass.range_constexpr(4):
            vertex = ids[j]
            if vertex >= 0 and vertex < integers.load((world, Field.soft_vertex_count)):
                admitted = admitted and integers.load((world, mask + vertex)) > 0
    if admitted and radius > 0:
        stage_active_response(
            kind,
            left,
            right,
            weights,
            normal,
            points,
            key,
            distance,
            world,
            known_slot,
            support_given,
            history_data,
            history_keys,
            geometry,
            heads,
            integers,
            atomics,
            capacity,
        )


@common_kernel
@cute.jit
def point_feature_geometry(
    world: int | Integer,
    key: CuteTensorLike,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    distance: CuteTensorLike,
    integers: GMemRead[I32],
    positions: GMemRead[F32],
) -> None:
    feature_ids(world, key[0], key[1], ids, source_integers=integers)
    a = ids[1]
    b = ids[2] if ids[2] >= 0 else a
    numerator = cutlass.Float32(0)
    denominator = cutlass.Float32(0)
    delta, direction = local_arrays(2)
    for k in cutlass.range_constexpr(3):
        direction[k] = positions.load((world, b, k)) - positions.load((world, a, k))
        delta[k] = positions.load((world, ids[0], k)) - positions.load((world, a, k))
        numerator += delta[k] * direction[k]
        denominator += direction[k] * direction[k]
    t = cutlass.Float32(0)
    if denominator > 0:
        t = min(1.0, max(0.0, numerator / denominator))
    norm2 = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        delta[k] -= t * direction[k]
        norm2 += delta[k] * delta[k]
    distance[0] = cute.math.sqrt(norm2)
    for k in cutlass.range_constexpr(3):
        normal[k] = delta[k] / max(distance[0], 1e-30)
    for h in cutlass.range_constexpr(4):
        weights[h] = 0.0
    weights[0], weights[1] = 1.0, -(1 - t)
    if ids[2] >= 0:
        weights[2] = -t


@common_kernel
@cute.jit
def resolve_mesh_pair(
    world: int | Integer,
    kind: int | Integer,
    x: CuteTensorLike,
    key: CuteTensorLike,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    distance: CuteTensorLike,
    integers: GMemRead[I32],
    positions: GMemRead[F32],
) -> None:
    pair_geometry(kind, x, weights, normal, distance)
    reduce_key(world, key, ids, weights, source_integers=integers)
    meta = integers.load((world, Field.contact_features))
    if key[0] < integers.load((world, meta)) and key[1] < integers.load(
        (world, meta + 1)
    ):
        point_feature_geometry(
            world, key, ids, weights, normal, distance, integers, positions
        )
    else:
        magnitude = cute.math.sqrt(
            normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]
        )
        distance[0] = magnitude
        for k in cutlass.range_constexpr(3):
            normal[k] /= max(magnitude, 1e-30)


@common_kernel
@cute.jit
def emit_pair_geometry(
    kind: int | Integer,
    left: int | Integer,
    right: int | Integer,
    world: int | Integer,
    first: int | Integer,
    primitive: Constexpr[bool],
    mesh_support: Constexpr[bool],
    extended: Constexpr[bool],
    body_anchor: GMemRead[F32],
    history_data: GMemRead[F32],
    history_keys: GMemRead[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    atomics: CarrierAtomics[ResponseGeometrySpec] | CarrierAtomics[RoundHistorySpec],
    capacity: int | Integer,
    body_count: int | Integer,
    pose_extent: int | Integer,
) -> None:
    I = integers.slice((world, None))
    F = scalars.slice((world, None))
    (physical_key,) = local_arrays(1, (2,), cutlass.Int32)
    (ids,) = local_arrays(1, (4,), cutlass.Int32)
    (weights,) = local_arrays(1, (4,))
    (normal,) = local_arrays(1)
    (distance,) = local_arrays(1, (1,))
    (status,) = local_arrays(1, (1,), cutlass.Int32)
    points = (
        cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
        if primitive
        else None
    )
    pair = ContactGeometryData(
        ids, weights, normal, points, distance, status, physical_key
    )
    valid = cutlass.Boolean(True)
    if cutlass.const_expr(primitive):
        primitive_ids(I, left, right, ids)
        primitive_distance(
            world,
            left,
            right,
            pair,
            mesh_support=mesh_support,
            extended=extended,
            source_integers=integers,
            source_scalars=scalars,
            source_positions=positions,
            source_pose=body_anchor,
            body_count=body_count,
            pose_extent=pose_extent,
        )
        valid = status[0] == 1
        if not valid:
            atomics.flag(world, cutlass.Int32(32))
    else:
        (x,) = local_arrays(1, (4, 3))
        valid, _ = prepare_mesh(
            I,
            F,
            positions.slice((world, None, None)),
            kind,
            left,
            right,
            ids,
            x,
            settings.load((world, 1)),
        )
        if valid:
            meta = I.load(Field.contact_features)
            physical_key[0] = ids[0] if kind == 0 else I.load(meta) + left
            physical_key[1] = (
                I.load(meta + 1) + right if kind == 0 else I.load(meta) + right
            )
            resolve_mesh_pair(
                world,
                kind,
                x,
                physical_key,
                ids,
                weights,
                normal,
                distance,
                integers,
                positions,
            )
    if valid:
        distance_active = distance[0] <= settings.load((world, 1)) and distance[
            0
        ] > 1e-12 * F.load(I.load(Field.length_scale))
        if distance_active:
            stage_response(
                kind,
                left,
                right,
                ids,
                weights,
                normal,
                points,
                physical_key,
                distance[0],
                world,
                first,
                None,
                None,
                history_data,
                history_keys,
                geometry,
                heads,
                integers,
                scalars,
                settings,
                atomics,
                capacity,
            )


@common_kernel
@cute.jit
def emit_pair(
    kind: int | Integer,
    left: int | Integer,
    right: int | Integer,
    world: int | Integer,
    analytic: Constexpr[bool],
    mesh_support: Constexpr[bool],
    extended: Constexpr[bool],
    first: int | Integer,
    body_anchor: GMemRead[F32],
    history_data: GMemRead[F32],
    history_keys: GMemRead[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    atomics: CarrierAtomics[ResponseGeometrySpec] | CarrierAtomics[RoundHistorySpec],
    capacity: int | Integer,
    body_count: int | Integer,
    pose_extent: int | Integer,
) -> None:
    I = integers.slice((world, None))
    shape = cutlass.Boolean(False)
    if analytic and kind == 0:
        sa = vertex_shape(I, left)
        sb = vertex_shape(
            I, I.load(cutlass.Int32(I.load(Field.surface_tri_indices)) + 3 * right)
        )
        shape = sa >= 0 or sb >= 0
    if analytic and shape:
        (pair,) = local_arrays(1, (2,), cutlass.Int32)
        primitive_pair(I, left, right, pair, canonical=True)
        reuse = cutlass.Boolean(False)
        if pair[1] >= 0:
            base = I.load(I.load(Field.contact_features) + 2)
            a, b = base + pair[0], base + pair[1]
            at = key_hash(a, b, capacity)
            if heads.load((world, 2 * capacity + at)) >= 0:
                reuse = (
                    heads.load((world, 2 * at)) == a
                    and heads.load((world, 2 * at + 1)) == b
                    and geometry.load((world, at, 7)) > 0
                )
        if not reuse:
            emit_pair_geometry(
                2,
                pair[0],
                pair[1],
                world,
                first,
                True,
                mesh_support,
                extended,
                body_anchor,
                history_data,
                history_keys,
                geometry,
                heads,
                integers,
                positions,
                scalars,
                settings,
                atomics,
                capacity,
                body_count,
                pose_extent,
            )
    elif kind == 0 or left < right:
        emit_pair_geometry(
            kind,
            left,
            right,
            world,
            first,
            False,
            mesh_support,
            extended,
            body_anchor,
            history_data,
            history_keys,
            geometry,
            heads,
            integers,
            positions,
            scalars,
            settings,
            atomics,
            capacity,
            body_count,
            pose_extent,
        )


@common_kernel
@cute.jit
def mesh_geometry(
    world: int | Integer,
    key: CuteTensorLike,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    distance: CuteTensorLike,
    integers: GMemRead[I32],
    positions: GMemRead[F32],
) -> None:
    meta = cutlass.Int32(integers.load((world, Field.contact_features)))
    edge = cutlass.Int32(integers.load((world, meta)))
    face = cutlass.Int32(integers.load((world, meta + 1)))
    feature_ids(world, key[0], key[1], ids, source_integers=integers)
    if key[0] < edge and key[1] < face:
        point_feature_geometry(
            world, key, ids, weights, normal, distance, integers, positions
        )
    else:
        x = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
        for h in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(3):
                x[h, k] = cutlass.Float32(positions.load((world, ids[h], k)))
        resolve_mesh_pair(
            world,
            0 if key[0] < edge else 1,
            x,
            key,
            ids,
            weights,
            normal,
            distance,
            integers,
            positions,
        )


@common_kernel
@cute.jit
def persistent_contact(
    world: int | Integer,
    row: int | Integer,
    first: int | Integer,
    primitive: Constexpr[bool],
    mesh_support: Constexpr[bool],
    extended: Constexpr[bool],
    body_anchor: GMemRead[F32],
    history_data: GMemRead[F32],
    history_ids: GMemRead[I32],
    history_keys: GMemRead[I32],
    previous: GMemRead[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    history_state: GMemRead[F32],
    history_weights: GMemRead[F32],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    atomics: CarrierAtomics[ResponseGeometrySpec] | CarrierAtomics[RoundHistorySpec],
    capacity: int | Integer,
    body_count: int | Integer,
    pose_extent: int | Integer,
) -> None:
    I = integers.slice((world, None))
    slot = cutlass.Int32(previous.load((world, row)))
    key, support = local_arrays(2, (2,), cutlass.Int32)
    support[0], support[1] = (
        cutlass.Float32(history_data.load((world, 3, slot))).bitcast(cutlass.Int32),
        cutlass.Float32(history_data.load((world, 4, slot))).bitcast(cutlass.Int32),
    )
    key[0], key[1] = support[0], support[1]
    left, right = key[0], key[1]
    (ids,) = local_arrays(1, (4,), cutlass.Int32)
    (weights,) = local_arrays(1, (4,))
    (normal,) = local_arrays(1)
    (distance,) = local_arrays(1, (1,))
    (status,) = local_arrays(1, (1,), cutlass.Int32)
    points = (
        cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
        if primitive
        else None
    )
    pair = ContactGeometryData(ids, weights, normal, points, distance, status, key)
    status[0] = 1
    meta = cutlass.Int32(I.load(Field.contact_features))
    shape = cutlass.Int32(I.load(meta + 2))
    if cutlass.const_expr(primitive):
        feature_ids(world, key[0], key[1], ids, analytic=True, source_integers=integers)
        primitive_distance(
            world,
            key[0] - shape,
            key[1] - shape if key[1] >= shape else -1,
            pair,
            feature=ids,
            mesh_support=mesh_support,
            extended=extended,
            source_integers=integers,
            source_scalars=scalars,
            source_positions=positions,
            source_pose=body_anchor,
            body_count=body_count,
            pose_extent=pose_extent,
        )
        if status[0] == 3:
            atomics.flag(world, cutlass.Int32(32))
    else:
        mesh_geometry(world, key, ids, weights, normal, distance, integers, positions)
    active = cutlass.Boolean(True)
    mask = I.load(Field.collision_vertex_mask)
    if mask != 0:
        for h in cutlass.range_constexpr(4):
            vertex = history_ids.load((world, h, slot))
            if vertex >= 0 and vertex < I.load(Field.soft_vertex_count):
                active = active and I.load(mask + vertex) > 0
    if (
        active
        and status[0] != 3
        and (first == 0 or distance[0] <= cutlass.Float32(settings.load((world, 1))))
    ):
        scale = scalars.load((world, integers.load((0, Field.length_scale))))
        if status[0] == 2 if primitive else distance[0] <= 1e-12 * scale:
            key[0], key[1] = (
                cutlass.Int32(history_keys.load((world, 0, slot))),
                cutlass.Int32(history_keys.load((world, 1, slot))),
            )
            for h in cutlass.range_constexpr(4):
                ids[h] = cutlass.Int32(history_ids.load((world, h, slot)))
                weights[h] = cutlass.Float32(history_weights.load((world, h, slot)))
                if cutlass.const_expr(primitive):
                    assert points is not None
                    for k in cutlass.range_constexpr(3):
                        points[h, k] = cutlass.Float32(
                            history_data.load((world, 20 + 3 * h + k, slot))
                        )
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(history_state.load((world, slot, 4 + k)))
        stage_response(
            2 if primitive else 0,
            left,
            right,
            ids,
            weights,
            normal,
            points,
            key,
            distance[0],
            world,
            first,
            slot,
            support,
            history_data,
            history_keys,
            geometry,
            heads,
            integers,
            scalars,
            settings,
            atomics,
            capacity,
        )


@common_kernel
@cute.jit
def persistent_rows(
    analytic: Constexpr[bool],
    mesh_support: Constexpr[bool],
    extended: Constexpr[bool],
    body_anchor: GMemRead[F32],
    history_control: GMemRead[I32] | GMemReadWrite[I32],
    history_data: GMemRead[F32],
    history_ids: GMemRead[I32],
    history_keys: GMemRead[I32],
    previous: GMemRead[I32],
    geometry: GMemReadWrite[F32],
    heads: GMemReadWrite[I32],
    history_state: GMemRead[F32],
    history_weights: GMemRead[F32],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    scalars: GMemRead[F32],
    settings: GMemRead[F32],
    jobs: int | Integer,
    first: int | Integer,
    atomics: CarrierAtomics[ResponseGeometrySpec] | CarrierAtomics[RoundHistorySpec],
    capacity: int | Integer,
    body_count: int | Integer,
    pose_extent: int | Integer,
) -> None:
    block, world, _ = cute.arch.block_idx()
    shape = integers.load((world, integers.load((world, Field.contact_features)) + 2))
    for row in cutlass.range(
        block * 128 + cute.arch.thread_idx()[0],
        history_control.load((world, 1)),
        jobs * 128,
    ):
        if (
            analytic
            and history_keys.load((world, 0, previous.load((world, row)))) >= shape
        ):
            persistent_contact(
                world,
                row,
                first,
                True,
                mesh_support,
                extended,
                body_anchor,
                history_data,
                history_ids,
                history_keys,
                previous,
                geometry,
                heads,
                history_state,
                history_weights,
                integers,
                positions,
                scalars,
                settings,
                atomics,
                capacity,
                body_count,
                pose_extent,
            )
        else:
            persistent_contact(
                world,
                row,
                first,
                False,
                False,
                False,
                body_anchor,
                history_data,
                history_ids,
                history_keys,
                previous,
                geometry,
                heads,
                history_state,
                history_weights,
                integers,
                positions,
                scalars,
                settings,
                atomics,
                capacity,
                body_count,
                pose_extent,
            )
