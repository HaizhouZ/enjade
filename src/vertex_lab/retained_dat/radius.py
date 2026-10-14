# ruff: noqa: E741
import tilelang.language.common as T
from vertex_lab.fields import Field
from vertex_lab.tile_shape_bounds import vertex_extent


@T.macro
def local_pair_radius(
    kind, left, right, I, Motion, world, margin, Radius, analytic=False
):
    a = T.alloc_var("float32", init=0.0)
    b = T.alloc_var("float32", init=0.0)
    if kind == 0:
        a = Motion[world, left] + (vertex_extent(I, left) if analytic else 0)
        for h in T.unroll(3):
            v = I[I[Field.surface_tri_indices] + 3 * right + h]
            b = T.max(b, Motion[world, v] + (vertex_extent(I, v) if analytic else 0))
    else:
        for h in T.unroll(2):
            va = I[I[Field.surface_edge_indices] + 4 * left + 2 + h]
            vb = I[I[Field.surface_edge_indices] + 4 * right + 2 + h]
            a = T.max(a, Motion[world, va])
            b = T.max(b, Motion[world, vb])
    Radius[0] = margin + a + b
