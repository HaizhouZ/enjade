"""Retain clean rows while preserving ordinals across page recycling."""

from __future__ import annotations

from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32

from enjade.backend.views.common import local_arrays
from enjade.core.geometry.simplex.common import mesh_ids


@common_kernel
@cute.jit
def page_pair(
    primary: int | Integer, secondary: int | Integer, triangles: int | Integer
) -> tuple[Integer, int | Integer, int | Integer]:
    edge = primary >= triangles
    return (
        cutlass.Int32(edge),
        primary - triangles if edge else secondary,
        secondary if edge else primary,
    )


@common_kernel
@cute.jit
def retain_row(
    w: int | Integer,
    e: int | Integer,
    primary: int | Integer,
    *,
    capacity: int | Integer,
    arg_integration_status: GMemWrite[I32],
    arg_pages_Canonical: GMemRead[I32],
    arg_pages_Counts: GMemReadWrite[I32],
    arg_pages_Queue: GMemWrite[I32],
    arg_pages_Raw: GMemWrite[I32],
    arg_pages_control: GMemReadWrite[I32],
) -> None:
    _cap = capacity
    row = arg_pages_control.load(w)
    if row < _cap:
        ordinal = arg_pages_Counts.load((w, primary, cutlass.Int32(1)))
        for k in cutlass.range_constexpr(4):
            arg_pages_Raw.store(
                cutlass.Int32(arg_pages_Canonical.load((w, e, k))), (w, row, k)
            )
        arg_pages_Queue.store(primary, (w, row, 0))
        arg_pages_Queue.store(ordinal, (w, row, 1))
    else:
        arg_integration_status.store(cutlass.Int32(5), (w, 2))


@common_kernel
@cute.jit
def retain_clean_page(
    I: GMemRead[I32],
    w: int | Integer,
    primary: int | Integer,
    page: int | Integer,
    lane: int | Integer,
    triangles: int | Integer,
    *,
    capacity: int | Integer,
    arg_integration_status: GMemWrite[I32],
    arg_pages_Canonical: GMemRead[I32],
    arg_pages_Counts: GMemReadWrite[I32],
    arg_pages_Pages: GMemReadWrite[I32],
    arg_pages_Queue: GMemWrite[I32],
    arg_pages_Raw: GMemWrite[I32],
    arg_pages_control: GMemReadWrite[I32],
    arg_pages_vertex_dirty: GMemRead[I32],
) -> None:
    if lane < arg_pages_Pages.load((w, page, 2)):
        e = page * 16 + lane
        (ids,) = local_arrays(1, (4,), cutlass.Int32)
        kind, left, right = page_pair(
            primary, arg_pages_Canonical.load((w, e, 3)), triangles
        )
        mesh_ids(I, kind, left, right, ids)
        changed = cutlass.Int32(0)
        for k in cutlass.range_constexpr(4):
            changed = max(changed, arg_pages_vertex_dirty.load((w, ids[k])))
        if changed == 0:
            retain_row(
                w,
                e,
                primary,
                arg_integration_status=arg_integration_status,
                arg_pages_Canonical=arg_pages_Canonical,
                arg_pages_Counts=arg_pages_Counts,
                arg_pages_Queue=arg_pages_Queue,
                arg_pages_Raw=arg_pages_Raw,
                arg_pages_control=arg_pages_control,
                capacity=capacity,
            )
