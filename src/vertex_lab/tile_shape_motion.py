"""Whole-primitive support gaps and conservative directional derivatives."""

# ruff: noqa: E741
import tilelang.language.common as T
from .tile_shape import rigid_support, cross3


@T.macro
def round_down(value):
    result = T.alloc_var("float32", init=T.float32(value))
    if T.float64(result) > value:
        result = T.call_extern("float32", "nextafterf", result, -T.infinity("float32"))
    return result


@T.macro
def shape_direction(Shapes, Data, Vertices, Pose, Motion, Radii, w, shape, normal, out):
    body = Shapes[shape, 1]
    origin = T.alloc_local((3,), "float32")
    theta = T.alloc_local((3,), "float32")
    angular_direction = T.alloc_local((3,), "float32")
    query = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    for i in T.unroll(3):
        origin[i] = Pose[w, body, i]
        theta[i] = Motion[w, body, 3 + i]
    cross3(normal, theta, angular_direction)
    for i in T.unroll(3):
        query[i] = -angular_direction[i]
    rigid_support(Shapes, Data, Vertices, Pose, w, shape, query, origin, point)
    value = T.alloc_var("float64", init=0)
    theta2 = T.alloc_var("float64", init=0)
    normal2 = T.alloc_var("float64", init=0)
    for i in T.unroll(3):
        value += T.float64(normal[i]) * T.float64(Motion[w, body, i])
        value += T.float64(angular_direction[i]) * T.float64(point[i])
        theta2 += T.float64(theta[i]) * T.float64(theta[i])
        normal2 += T.float64(normal[i]) * T.float64(normal[i])
    value -= 0.5 * T.sqrt(normal2) * theta2 * T.float64(Radii[shape])
    # Support/rotation inputs are FP32. Reserve rounding margin independently of
    # the physical gap; the principal-motion curvature remains the same bound.
    value -= 64 * 2**-23 * T.sqrt(normal2 * theta2) * T.float64(Radii[shape])
    out[0] = round_down(value)
