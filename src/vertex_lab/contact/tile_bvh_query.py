"""Exact directed leaf predicates for a shared, unordered EE tree walk."""

# ruff: noqa: E741
import tilelang.language.common as T
from vertex_lab.common.fields import Field


@T.macro
def edge_direction(
    ids,
    direction,
    own_node,
    node,
    I,
    F,
    Q,
    Bounds,
    Dirty,
    NodeDirty,
    world,
    node_offset,
    predict,
    margin,
    slack,
    scale,
    accepted,
    Delta=None,
    curved=False,
    tight=False,
):
    # Each original direction is tested independently: grow-only cached bounds
    # need not be symmetric. Preserve directed rows for AL/history and DAT.
    target_node = node if direction == 0 else own_node
    dirty = T.alloc_var("int32", init=NodeDirty[world, node_offset + target_node])
    for h in T.unroll(2):
        v = ids[2 * direction + h]
        dirty = T.max(dirty, Dirty[world, v])
    accepted[0] = T.int32(dirty != 0)
    for k in T.serial(3):
        lower = T.alloc_var("float32", init=T.infinity("float32"))
        upper = T.alloc_var("float32", init=-T.infinity("float32"))
        for h in T.unroll(2):
            v = ids[2 * direction + h]
            future = T.if_then_else(
                predict != 0,
                F[I[Field.inertia] + v * 3 + k],
                Q[v, k] + (Delta[world, v, k] if Delta is not None else 0.0),
            )
            bend = Delta[world, v, 3] if curved else 0.0
            lower = T.min(lower, T.min(Q[v, k], future) - bend)
            upper = T.max(upper, T.max(Q[v, k], future) + bend)
        if lower > Bounds[target_node, 1, k] + margin + 2 * slack + 1e-6 * T.max(
            scale, T.abs(lower)
        ) or upper < Bounds[target_node, 0, k] - margin - 2 * slack - 1e-6 * T.max(
            scale, T.abs(upper)
        ):
            accepted[0] = 0
        if tight:
            rlo = T.alloc_var("float32", init=T.infinity("float32"))
            rhi = T.alloc_var("float32", init=-T.infinity("float32"))
            for h in T.unroll(2):
                v = ids[2 * (1 - direction) + h]
                future = T.if_then_else(
                    predict != 0, F[I[Field.inertia] + v * 3 + k], Q[v, k]
                )
                rlo = T.min(rlo, T.min(Q[v, k], future))
                rhi = T.max(rhi, T.max(Q[v, k], future))
            padding = (
                margin
                + 3 * slack
                + 1e-6
                * T.max(
                    scale,
                    T.max(
                        T.max(T.abs(lower), T.abs(upper)),
                        T.max(T.abs(rlo), T.abs(rhi)),
                    ),
                )
            )
            if lower > rhi + padding or upper < rlo - padding:
                accepted[0] = 0
