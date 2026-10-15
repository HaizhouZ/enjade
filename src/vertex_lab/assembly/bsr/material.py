"""Element forces and tangent factors from the shared material laws."""

from types import SimpleNamespace
import tilelang.language as T
from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.common.math import (
    elastic_geometry,
    membrane_tangent_coefficients,
    membrane_prepared,
    bending_prepared,
    cross,
    dot,
)
from vertex_lab.common.types import LocalSystem
from vertex_lab.assembly.bsr.data import AssemblyData, MaterialHistory, dimensions


@T.macro
def membrane_factors(s, history, element, dt):
    positions = T.alloc_local((4, 3), "float32")
    rest = T.alloc_local((4,), "float32")
    coefficients = T.alloc_local((5,), "float32")
    metric = T.alloc_local((3,), "float32")
    geometry = T.alloc_local((8, 3), "float32")
    tangent = T.alloc_local((8,), "float32")
    normal = T.alloc_local((3,), "float32")
    correction = T.alloc_local((5,), "float32")
    packed = T.alloc_local((4,), "float32")
    flags = T.int32(s.elements[element, 6])
    prior = T.int32(s.elements[element, 5])
    for corner in T.unroll(3):
        vertex = T.int32(s.elements[element, corner])
        for k in T.vectorized(4):
            packed[k] = s.aligned[vertex, k]
        for k in T.unroll(3):
            positions[corner, k] = packed[k]
    for k in T.unroll(4):
        rest[k] = T.reinterpret(s.elements[element, 7 + k], "float32")
    for k in T.unroll(5):
        coefficients[k] = T.reinterpret(s.elements[element, 11 + k], "float32")
    for k in T.unroll(3):
        metric[k] = T.float32(0)
        if flags & 2 != 0:
            metric[k] = history.membrane[prior, k] + T.float32(k != 1)
    for i in T.unroll(8):
        for k in T.unroll(3):
            geometry[i, k] = 0
    elastic_geometry(0, positions, rest, geometry)
    membrane_tangent_coefficients(
        geometry,
        coefficients[0],
        coefficients[3] * (geometry[7, 0] - coefficients[4]),
        normal,
        correction,
    )
    for k in T.unroll(3):
        tangent[k] = normal[k]
    for k in T.unroll(5):
        tangent[3 + k] = correction[k]
    measure = T.reinterpret(s.elements[element, 16], "float32")
    material = SimpleNamespace(
        coefficients=coefficients,
        rest_inverse=rest,
        previous_metric=metric,
        measure=measure,
        flags=flags,
    )
    force = T.alloc_local((3,), "float32")
    hessian = T.alloc_local((3, 3), "float32")
    for corner in T.unroll(3):
        for k in T.unroll(3):
            force[k] = 0
            for j in T.unroll(3):
                hessian[k, j] = 0
        state = SimpleNamespace(corner=corner)
        membrane_prepared(
            state, material, dt, LocalSystem(force, hessian), geometry, tangent
        )
        for k in T.unroll(3):
            s.forces[corner * 3 + k, element] = force[k]
    for k in T.unroll(24):
        s.factors[k, element] = geometry[k // 3, k % 3]
    for k in T.unroll(3):
        s.factors[24 + k, element] = normal[k]
    for k in T.unroll(5):
        s.factors[27 + k, element] = correction[k]
    for k in T.unroll(3):
        s.factors[6 + k, element] = rest[k]
    s.factors[15, element] = rest[3]
    s.factors[16, element] = coefficients[3]
    s.factors[17, element] = measure
    s.factors[18, element] = T.if_then_else(
        flags & 2 != 0, 2 * coefficients[2] / dt, 0.0
    )
    s.factors[19, element] = T.float32(flags & 1 != 0)


@T.macro
def bending_factors(s, history, element, dt, length_scale):
    x = T.alloc_local((4, 3), "float32")
    ids = T.alloc_local((4, 1), "int32")
    packet = T.alloc_local((4,), "float32")
    edge = T.alloc_local((3,), "float32")
    eh = T.alloc_local((3,), "float32")
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    n1 = T.alloc_local((3,), "float32")
    n2 = T.alloc_local((3,), "float32")
    cr = T.alloc_local((3,), "float32")
    gradient = T.alloc_local((4, 3), "float32")
    factor_gradient = T.alloc_local((4, 3), "float32")
    theta = T.alloc_local((1,), "float32")
    valid = T.alloc_local((1,), "int32")
    force = T.alloc_local((3,), "float32")
    hessian = T.alloc_local((3, 3), "float32")
    flags = T.int32(s.elements[element, 6])
    prior = T.int32(s.elements[element, 5])
    stiffness = T.reinterpret(s.elements[element, 11], "float32")
    damping = T.reinterpret(s.elements[element, 12], "float32")
    rest_length = T.reinterpret(s.elements[element, 7], "float32")
    rest_angle = T.reinterpret(s.elements[element, 8], "float32")
    previous_valid = T.float32(T.reinterpret(history.bending[prior, 1], "uint32"))
    previous_angle = history.bending[prior, 0] + rest_angle
    theta[0], valid[0] = 0, 0
    for corner in T.unroll(4):
        ids[corner, 0] = T.int32(s.elements[element, corner])
        for k in T.vectorized(4):
            packet[k] = s.aligned[ids[corner, 0], k]
        for k in T.unroll(3):
            x[corner, k] = packet[k]
            gradient[corner, k], factor_gradient[corner, k] = 0, 0
    for k in T.unroll(13):
        s.factors[k, element] = 0
    if flags & 1 != 0 and ids[0, 0] >= 0 and ids[1, 0] >= 0:
        for k in T.unroll(3):
            edge[k] = x[3, k] - x[2, k]
        le = T.sqrt(dot(edge, edge))
        if le >= 1e-6 * length_scale:
            for k in T.unroll(3):
                eh[k] = edge[k] * (1.0 / le)
                a[k], b[k] = x[2, k] - x[0, k], x[3, k] - x[0, k]
                c[k], d[k] = x[3, k] - x[1, k], x[2, k] - x[1, k]
            cross(a, b, n1)
            cross(c, d, n2)
            l1, l2 = T.sqrt(dot(n1, n1)), T.sqrt(dot(n2, n2))
            if (
                l1 >= 1e-6 * length_scale * length_scale
                and l2 >= 1e-6 * length_scale * length_scale
            ):
                da, db, dc, dd = dot(eh, a), dot(eh, b), dot(eh, c), dot(eh, d)
                for k in T.unroll(3):
                    n1[k] *= 1.0 / l1
                    n2[k] *= 1.0 / l2
                    factor_gradient[0, k] = n1[k] * (-le * (1.0 / l1))
                    factor_gradient[1, k] = n2[k] * (-le * (1.0 / l2))
                    factor_gradient[2, k] = n1[k] * (db * (1.0 / l1)) + n2[k] * (
                        dc * (1.0 / l2)
                    )
                    factor_gradient[3, k] = n1[k] * (-da * (1.0 / l1)) + n2[k] * (
                        -dd * (1.0 / l2)
                    )
                cross(n1, n2, cr)
                theta[0], valid[0] = T.atan2(dot(cr, eh), dot(n1, n2)), 1
                for corner in T.unroll(4):
                    u = (
                        db * T.float32(corner == 2)
                        - da * T.float32(corner == 3)
                        - le * T.float32(corner == 0)
                    )
                    v = (
                        dc * T.float32(corner == 2)
                        - dd * T.float32(corner == 3)
                        - le * T.float32(corner == 1)
                    )
                    for k in T.unroll(3):
                        gradient[corner, k] = n1[k] * (u / l1) + n2[k] * (v / l2)
                        s.factors[corner * 3 + k, element] = factor_gradient[corner, k]
                s.factors[12, element] = rest_length * (
                    stiffness
                    + T.if_then_else(
                        flags & 2 != 0 and T.int32(previous_valid) > 0,
                        damping / dt,
                        0.0,
                    )
                )
    material = SimpleNamespace(
        stiffness=stiffness,
        damping=damping,
        rest_length=rest_length,
        rest_angle=rest_angle,
        previous_angle=previous_angle,
        previous_valid=previous_valid,
        flags=flags,
    )
    grad = T.alloc_local((3,), "float32")
    for corner in T.unroll(4):
        for k in T.unroll(3):
            force[k], grad[k] = 0, gradient[corner, k]
            for j in T.unroll(3):
                hessian[k, j] = 0
        state = SimpleNamespace(corner=corner, vertices=ids)
        bending_prepared(
            state, material, dt, LocalSystem(force, hessian), grad, theta, valid
        )
        for k in T.unroll(3):
            s.forces[corner * 3 + k, element] = force[k]


@variants(())
def factors_program():
    d = dimensions()
    d.update(
        membrane_history=T.dynamic("membrane_history"),
        bending_history=T.dynamic("bending_history"),
    )

    @T.prim_func
    def main():
        s = AssemblyData.declare(
            d,
            (
                "integers",
                "scalars",
                "aligned",
                "elements",
                "factors",
                "forces",
            ),
        )
        history = MaterialHistory.declare(d)
        p = arguments(membranes=T.int32)
        with T.Kernel(T.ceildiv(d["elements"], 128), threads=128) as block:
            element = block * 128 + T.get_thread_binding()
            if element < d["elements"]:
                dt = s.scalars[s.integers[Field.dt]]
                if element < p.membranes:
                    membrane_factors(s, history, element, dt)
                else:
                    bending_factors(
                        s,
                        history,
                        element,
                        dt,
                        s.scalars[s.integers[Field.length_scale]],
                    )

    return main.with_attr("global_symbol", "bsr_factors")


@T.macro
def factor_add(s, element, a, b, h, membranes):
    f = s.factors
    if element < membranes:
        if f[19, element] != 0:
            m0 = f[6, element] * (T.float32(a == 1) - T.float32(a == 0)) + f[
                8, element
            ] * (T.float32(a == 2) - T.float32(a == 0))
            m1 = f[7, element] * (T.float32(a == 1) - T.float32(a == 0)) + f[
                15, element
            ] * (T.float32(a == 2) - T.float32(a == 0))
            n0 = f[6, element] * (T.float32(b == 1) - T.float32(b == 0)) + f[
                8, element
            ] * (T.float32(b == 2) - T.float32(b == 0))
            n1 = f[7, element] * (T.float32(b == 1) - T.float32(b == 0)) + f[
                15, element
            ] * (T.float32(b == 2) - T.float32(b == 0))
            dp = m0 * n0 + m1 * n1
            nc = m0 * (f[27, element] * n0 + f[28, element] * n1) + m1 * (
                f[28, element] * n0 + f[29, element] * n1
            )
            cc = f[31, element] * (m1 * n0 - m0 * n1)
            diagonal = f[30, element] * dp
            fa = T.alloc_local((3,), "float32")
            fb = T.alloc_local((3,), "float32")
            ga = T.alloc_local((3,), "float32")
            gb = T.alloc_local((3,), "float32")
            for i in T.unroll(3):
                ga[i] = m0 * f[9 + i, element] + m1 * f[12 + i, element]
                gb[i] = n0 * f[9 + i, element] + n1 * f[12 + i, element]
                fa[i] = m0 * f[i, element] + m1 * f[3 + i, element]
                fb[i] = n0 * f[i, element] + n1 * f[3 + i, element]
            for i in T.unroll(3):
                for j in T.unroll(3):
                    value = T.alloc_var(
                        "float32",
                        init=f[16, element] * ga[i] * gb[j]
                        + diagonal * T.float32(i == j)
                        - f[24 + i, element] * f[24 + j, element] * nc,
                    )
                    value += cc * (
                        T.float32(j == (i + 2) % 3) * f[24 + (i + 1) % 3, element]
                        - T.float32(j == (i + 1) % 3) * f[24 + (i + 2) % 3, element]
                    )
                    value += f[18, element] * (
                        dp
                        * (
                            f[i, element] * f[j, element]
                            + f[3 + i, element] * f[3 + j, element]
                        )
                        + fb[i] * fa[j]
                    )
                    h[i, j] += value * f[17, element]
    else:
        for i in T.unroll(3):
            for j in T.unroll(3):
                h[i, j] += (
                    f[12, element] * f[a * 3 + i, element] * f[b * 3 + j, element]
                )
