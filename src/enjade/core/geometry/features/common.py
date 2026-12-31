"""Packed feature IDs and canonical contact carriers."""

from __future__ import annotations

from cutlass.cute import Integer, Pointer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import view
from enjade.core.fields.spec import Field
from enjade.core.fields.spec import ShapeField as S


@common_kernel
@cute.jit
def world_block(data: Addressable, world: int | Integer) -> Addressable:
    """Select one world while preserving the leading batch dimension."""
    n, width = cute.size(data, mode=[1]), cute.size(data, mode=[2])
    return view(data, (1, n, width), offset=world * n * width, dtype=cutlass.Float32)


@common_kernel
@cute.jit
def element_ptr(tensor: Addressable, *coords: int | Integer) -> Pointer:
    """Address a tensor element for a device atomic."""
    offset = sum(i * cute.get(tensor.stride, mode=[k]) for k, i in enumerate(coords))
    return tensor.iterator + offset


@common_kernel
@cute.jit
def copy_packet(destination: Pointer, source: Pointer) -> None:
    destination_view = cute.make_tensor(destination, cute.make_layout(8))
    source_view = cute.make_tensor(source, cute.make_layout(8))
    for k in cutlass.range_constexpr(8):
        destination_view[k] = source_view[k]


@common_kernel
@cute.jit
def _mesh_feature(
    world: int | Integer,
    face: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    start: int | Integer,
    count: int | Integer,
    *,
    source_integers: GMemRead[I32],
) -> Integer:
    meta = source_integers.load((world, Field.contact_features))
    active = cutlass.Int32(0)
    vertex = cutlass.Int32(-1)
    missing = cutlass.Int32(0)
    for h in cutlass.range_constexpr(count):
        if weights[start + h] != 0:
            active += 1
            vertex = ids[start + h]
        else:
            missing = h
    feature = cutlass.Int32(vertex)
    if active == 2:
        if count == 3:
            feature = source_integers.load((world, meta + 3 + 3 * face + missing))
        else:
            feature = source_integers.load((world, meta)) + face
    elif active == 3:
        feature = source_integers.load((world, meta + 1)) + face
    return feature


@common_kernel
@cute.jit
def feature_ids(
    world: int | Integer,
    a: int | Integer,
    b: int | Integer,
    ids: CuteTensorLike,
    analytic: bool = False,
    *,
    source_integers: GMemRead[I32],
) -> None:
    meta = source_integers.load((world, Field.contact_features))
    edge, face, shape = (
        source_integers.load((world, meta)),
        source_integers.load((world, meta + 1)),
        source_integers.load((world, meta + 2)),
    )
    for h in cutlass.range_constexpr(4):
        ids[h] = -1
    if analytic and a >= shape:
        ids[0] = source_integers.load(
            (
                world,
                source_integers.load(
                    (
                        world,
                        source_integers.load((world, Field.shape_geometry)) + S.proxies,
                    )
                )
                + a
                - shape,
            )
        )
        if b >= shape:
            ids[1] = source_integers.load(
                (
                    world,
                    source_integers.load(
                        (
                            world,
                            source_integers.load((world, Field.shape_geometry))
                            + S.proxies,
                        )
                    )
                    + b
                    - shape,
                )
            )
    elif a < edge:
        ids[0] = a
    else:
        u = source_integers.load(
            (
                world,
                source_integers.load((world, Field.surface_edge_indices))
                + 4 * (a - edge)
                + 2,
            )
        )
        v = source_integers.load(
            (
                world,
                source_integers.load((world, Field.surface_edge_indices))
                + 4 * (a - edge)
                + 3,
            )
        )
        ids[0], ids[1] = (min(u, v), max(u, v))
    offset = 2 if a >= edge and a < face else 1
    if b < edge:
        ids[offset] = b
    elif b < face:
        u = source_integers.load(
            (
                world,
                source_integers.load((world, Field.surface_edge_indices))
                + 4 * (b - edge)
                + 2,
            )
        )
        v = source_integers.load(
            (
                world,
                source_integers.load((world, Field.surface_edge_indices))
                + 4 * (b - edge)
                + 3,
            )
        )
        ids[offset], ids[offset + 1] = (min(u, v), max(u, v))
    elif b < shape:
        for h in cutlass.range_constexpr(3):
            ids[1 + h] = source_integers.load(
                (
                    world,
                    source_integers.load((world, Field.surface_tri_indices))
                    + 3 * (b - face)
                    + h,
                )
            )


@common_kernel
@cute.jit
def reduce_key(
    world: int | Integer,
    key: CuteTensorLike,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    *,
    source_integers: GMemRead[I32],
) -> None:
    meta = source_integers.load((world, Field.contact_features))
    edge, face, shape = (
        source_integers.load((world, meta)),
        source_integers.load((world, meta + 1)),
        source_integers.load((world, meta + 2)),
    )
    a, b = (cutlass.Int32(key[0]), cutlass.Int32(key[1]))
    if a >= edge and a < face:
        key[0] = _mesh_feature(
            world, a - edge, ids, weights, 0, 2, source_integers=source_integers
        )
        key[1] = _mesh_feature(
            world, b - edge, ids, weights, 2, 2, source_integers=source_integers
        )
    elif b >= face and b < shape:
        key[1] = _mesh_feature(
            world, b - face, ids, weights, 1, 3, source_integers=source_integers
        )
    elif b >= edge and b < face:
        key[1] = _mesh_feature(
            world, b - edge, ids, weights, 1, 2, source_integers=source_integers
        )
    if (a < shape or b >= shape) and key[0] > key[1]:
        saved = cutlass.Int32(key[0])
        key[0], key[1] = (key[1], saved)


@common_kernel
@cute.jit
def geometry_support(
    world: int | Integer,
    kind: int | Integer,
    left: int | Integer,
    right: int | Integer,
    support: CuteTensorLike,
    *,
    source_integers: GMemRead[I32],
) -> None:
    """Build the original physical carrier key from packed integer fields."""
    meta = source_integers.load((world, Field.contact_features))
    if kind == 0:
        support[0], support[1] = left, source_integers.load((world, meta + 1)) + right
    elif kind == 1:
        support[0], support[1] = (
            source_integers.load((world, meta)) + min(left, right),
            source_integers.load((world, meta)) + max(left, right),
        )
    else:
        support[0] = source_integers.load((world, meta + 2)) + left
        if right >= 0:
            support[0], support[1] = (
                source_integers.load((world, meta + 2)) + min(left, right),
                source_integers.load((world, meta + 2)) + max(left, right),
            )
        elif -1 - right < source_integers.load(
            (world, source_integers.load((world, Field.shape_geometry)) + S.triangles)
        ):
            support[1] = source_integers.load((world, meta + 1)) + (-1 - right)
        else:
            support[1] = (
                -1
                - right
                - source_integers.load(
                    (
                        world,
                        source_integers.load((world, Field.shape_geometry))
                        + S.triangles,
                    )
                )
            )


@common_kernel
@cute.jit
def grid_stride() -> tuple[Integer, Integer]:
    width = cute.arch.block_dim()[0]
    return cute.arch.block_idx()[0] * width + cute.arch.thread_idx()[
        0
    ], width * cute.arch.grid_dim()[0]


@common_kernel
@cute.jit
def column(bases: CuteTensorLike, i: int | Integer, k: int | Integer) -> Integer:
    return bases[2 * i + k // 7] + k % 7
