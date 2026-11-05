"""Projected AL force shared by mesh/plane assembly and history updates."""

import tilelang.language.common as T

from vertex_lab.common.math import dot


@T.macro
def project_recovered_force(normal, friction, force):
    normal_component = dot(normal, force)
    normal_force = T.max(0.0, normal_component)
    tangent = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        tangent[k] = force[k] - normal_component * normal[k]
    length = T.sqrt(dot(tangent, tangent))
    scale = T.min(1.0, friction * normal_force / T.max(length, 1e-30))
    for k in T.unroll(3):
        force[k] = normal_force * normal[k] + scale * tangent[k]
    return normal_force


@T.macro
def projected_force(
    normal, slip, multiplier, depth, offset, stiffness, friction, force
):
    effective = T.if_then_else(depth < 0, depth, depth - offset)
    old_normal = dot(multiplier, normal)
    normal_force = T.max(0.0, old_normal + stiffness * effective)
    normal_slip = dot(normal, slip)
    tangent = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        tangent[k] = (
            multiplier[k]
            - normal[k] * old_normal
            - stiffness * (slip[k] - normal[k] * normal_slip)
        )
    length = T.sqrt(dot(tangent, tangent))
    limit = friction * normal_force
    if length > limit and length > 0:
        for k in T.unroll(3):
            tangent[k] *= limit / length
    for k in T.unroll(3):
        force[k] = normal[k] * normal_force + tangent[k]
    return normal_force, normal_slip


@T.macro
def warmstart_force(history, previous, normal, live, first, parameters, force):
    """Transport the same AL history for mesh and analytic-plane contacts."""
    friction, alpha, gamma, initial = parameters
    alignment = T.alloc_var("float32", init=0.0)
    ln = T.alloc_var("float32", init=0.0)
    for k in T.unroll(3):
        alignment += previous[k] * normal[k]
        ln += history[k] * previous[k]
    stiff = T.alloc_var("float32", init=initial)
    if live and alignment > 0.5:
        tangent = T.alloc_local((3,), "float32")
        ln = T.max(ln, 0.0)
        for k in T.unroll(3):
            tangent[k] = history[k] - ln * previous[k]
        projection = dot(tangent, normal)
        for k in T.unroll(3):
            tangent[k] -= projection * normal[k]
        scale = T.min(1.0, friction * ln / T.max(T.sqrt(dot(tangent, tangent)), 1e-30))
        for k in T.unroll(3):
            force[k] = T.if_then_else(first != 0, alpha * gamma, 1.0) * (
                ln * normal[k] + tangent[k] * scale
            )
        stiff = T.max(stiff, history[3] * T.if_then_else(first != 0, gamma, 1.0))
    else:
        for k in T.unroll(3):
            force[k] = 0.0
    return stiff
