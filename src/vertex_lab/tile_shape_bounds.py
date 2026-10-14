# ruff: noqa: E741
"""Shape tags and conservative bounds used by the native geometry queries."""

import tilelang.language.common as T
from .fields import Field
from .shape_fields import ShapeField as S
from .tile_shape import rigid_support
from .tile_shape_motion import shape_direction, round_down


@T.macro
def vertex_shape(I, vertex):
    shape = T.alloc_var("int32", init=-1)
    if I[Field.vertex_shape] != 0:
        shape = I[I[Field.vertex_shape] + 2 * vertex] - 1
    return shape


@T.macro
def vertex_extent(I, vertex):
    radius = T.alloc_var("float32", init=0)
    if I[Field.vertex_shape] != 0:
        radius = T.reinterpret(I[I[Field.vertex_shape] + 2 * vertex + 1], "float32")
    return radius


@T.macro
def shape_pair_eligible(kind, left, right, I):
    valid = T.alloc_var("bool", init=True)
    if kind == 0 and I[Field.vertex_shape] != 0:
        a = vertex_shape(I, left)
        b = vertex_shape(I, I[I[Field.surface_tri_indices] + 3 * right])
        if b >= 0:
            # Shape/triangle is owned by the shape query. Vertex/shape is
            # retained only for isolated points without an incident triangle.
            valid = (a >= 0 and a < b) or a == -1
    return valid


@T.macro
def swept_shape_bounds(I, F, Pose, Motion, world, shape, bounds):
    # Support extrema plus whole-shape directional motion cover every fraction
    # of the existing rigid proposal, including rotation about a fixed origin.
    meta = I[Field.shape_geometry]
    Shapes = T.make_tensor(
        I.access_ptr("rw", offset=I[meta + S.shapes]), (I[meta + S.count], 4), "int32"
    )
    Data = T.make_tensor(
        F.access_ptr("rw", offset=I[meta + S.data]), (I[meta + S.count], 15), "float32"
    )
    Vertices = T.make_tensor(
        F.access_ptr("rw", offset=I[meta + S.points]),
        (I[meta + S.vertices], 3),
        "float32",
    )
    Radii = T.make_tensor(
        F.access_ptr("rw", offset=I[meta + S.radii]), (I[meta + S.count],), "float32"
    )
    origin = T.alloc_local((3,), "float32")
    normal = T.alloc_local((3,), "float32")
    query = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    motion = T.alloc_local((1,), "float32")
    body = Shapes[shape, 1]
    for k in T.unroll(3):
        origin[k] = Pose[world, body, k]
    for axis in T.unroll(3):
        for side in T.unroll(2):
            for k in T.unroll(3):
                normal[k] = T.float32(k == axis) * (1 - 2 * side)
                query[k] = -normal[k]
            rigid_support(
                Shapes, Data, Vertices, Pose, world, shape, query, origin, point
            )
            shape_direction(
                Shapes,
                Data,
                Vertices,
                Pose,
                Motion,
                Radii,
                world,
                shape,
                normal,
                motion,
            )
            pad = 64 * 2**-23 * T.max(1.0, T.abs(origin[axis]) + Radii[shape])
            value = T.float64(1 - 2 * side) * (
                T.float64(origin[axis]) + T.float64(point[axis])
            )
            value += T.min(T.float64(0), T.float64(motion[0])) - T.float64(pad)
            bounds[side, axis] = (1 - 2 * side) * round_down(value)


@T.macro
def search_bound(I, Delta, world, vertex, axis, side, start, end, curved, analytic):
    value = T.alloc_var("float32", init=0)
    if side == 0:
        value = T.min(start, end) - (Delta[world, vertex, 3] if curved else 0)
    else:
        value = T.max(start, end) + (Delta[world, vertex, 3] if curved else 0)
    if analytic and vertex_shape(I, vertex) >= 0:
        value = Delta[world, vertex, 4 + 3 * side + axis]
    return value
