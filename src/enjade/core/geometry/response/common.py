"""Shared projected contact response and physical-force history transport."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Integer, Numeric
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.math.common import dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import leading_slice
from enjade.core.fields.spec import Field

# Enabled only in the isolated cloth FB export process.


@common_kernel
@cute.jit
def plane_predictor(
    state: GMemRead[F32],
    p: int | Integer,
    v: int | Integer,
    w: int | Integer,
    state_extent2: int | Integer,
) -> LocalTensor:
    raw = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    raw.fill(0.0)
    if state_extent2 == 12:
        state_active = state.load((p, v, 11, w)) > 0
        if state_active:
            for k in cutlass.range_constexpr(4):
                raw[k] = state.load((p, v, 8 + k, w))
    return raw


@common_kernel
@cute.jit
def plane_boundary(
    table: GMemRead[F32],
    w: int | Integer,
    plane: int | Integer,
    vertex: int | Integer,
    soft_count: int | Integer,
    cloth_fb: Constexpr[bool],
) -> float | Float:
    boundary = cutlass.Float32(table.load((w, plane, 3)))
    if cutlass.const_expr(cloth_fb):
        vertex_active = vertex < soft_count
        if vertex_active:
            boundary += cutlass.Float32(0.0005)
    return boundary


@common_kernel
@cute.jit
def normal_complementarity(
    gap: float | Float,
    multiplier: float | Float,
    compliance: float | Float,
    fb: bool | Boolean,
    result: CuteTensorLike,
) -> None:
    """Physical-force increment: result=(F,K,phi,w,c,d), before projection."""
    a = cutlass.Float32(0.0)
    b = cutlass.Float32(compliance)
    phi = cutlass.Float32(0.0)
    scaled = cutlass.Float32(compliance * multiplier)
    if fb:
        magnitude = cutlass.Float32(max(abs(gap), scaled))
        if magnitude > 0:
            x = cutlass.Float32(gap / magnitude)
            y = cutlass.Float32(scaled / magnitude)
            radius = cutlass.Float32(cute.math.sqrt(x * x + y * y))
            a = 1.0 - x / radius
            if x > 0:
                a = (y / radius) * (y / (radius + x))
            b = compliance * (x / radius) * (x / (radius + y))
            phi = gap * (x / (radius + y) - 1.0)
            if x > 0:
                phi = -2.0 * scaled * (x / (radius + x + y))
    else:
        phi = -min(gap, scaled)
        if gap <= scaled:
            a = 1.0
            b = 0.0
    d = cutlass.Float32(1.01 * b + 0.01 * a * a * compliance)
    result[0] = multiplier + phi / d
    result[1] = a / d
    result[2] = phi
    result[3] = a
    result[4] = b
    result[5] = d


@common_kernel
@cute.jit
def contact_frame(normal: CuteTensorLike, basis: CuteTensorLike) -> None:
    axis = cutlass.Int32(0)
    if abs(normal[1]) < abs(normal[axis]):
        axis = 1
    if abs(normal[2]) < abs(normal[axis]):
        axis = 2
    vector = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        vector[k] = cutlass.Float32(k == axis)
        basis[0, k] = normal[k]
    for k in cutlass.range_constexpr(3):
        basis[1, k] = (
            normal[(k + 1) % 3] * vector[(k + 2) % 3]
            - normal[(k + 2) % 3] * vector[(k + 1) % 3]
        )
    length = cute.math.sqrt(
        basis[1, 0] * basis[1, 0]
        + basis[1, 1] * basis[1, 1]
        + basis[1, 2] * basis[1, 2]
    )
    for k in cutlass.range_constexpr(3):
        basis[1, k] /= length
    for k in cutlass.range_constexpr(3):
        basis[2, k] = (
            normal[(k + 1) % 3] * basis[1, (k + 2) % 3]
            - normal[(k + 2) % 3] * basis[1, (k + 1) % 3]
        )


@common_kernel
@cute.jit
def radial_tangent_response(
    normal: CuteTensorLike,
    slip: CuteTensorLike,
    history: CuteTensorLike,
    compliance: CuteTensorLike,
    friction: float | Float,
    force: CuteTensorLike,
    curvature: CuteTensorLike,
    normal_force: float | Float,
    fb: bool | Boolean,
    predictor: CuteTensorLike | None = None,
) -> None:
    """Freeze the selected radial complementarity law in physical-force coordinates."""
    basis, prior = tangent_history(normal, history)
    tangent_from_frame(
        basis,
        slip,
        prior,
        compliance,
        friction,
        force,
        curvature,
        normal_force,
        fb,
        predictor,
    )


@common_kernel
@cute.jit
def tangent_history(
    normal: CuteTensorLike, history: CuteTensorLike
) -> tuple[LocalTensor, LocalTensor]:
    basis = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    contact_frame(normal, basis)
    prior = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    for j in cutlass.range_constexpr(2):
        prior[j] = 0.0
        for k in cutlass.range_constexpr(3):
            prior[j] += basis[j + 1, k] * history[k]
    return basis, prior


@common_kernel
@cute.jit
def tangent_from_frame(
    basis: CuteTensorLike,
    slip: CuteTensorLike,
    prior: CuteTensorLike,
    compliance: CuteTensorLike,
    friction: float | Float,
    force: CuteTensorLike,
    curvature: CuteTensorLike,
    normal_force: float | Float,
    fb: bool | Boolean,
    predictor: CuteTensorLike | None = None,
) -> None:
    ft = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    gt = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    fn = max(normal_force, 0.0)
    for j in cutlass.range_constexpr(2):
        ft[j], gt[j] = prior[j], 0.0
        for k in cutlass.range_constexpr(3):
            gt[j] += basis[j + 1, k] * slip[k]
    for k in cutlass.range_constexpr(3):
        force[k] = 0.0
        for l in cutlass.range_constexpr(3):
            curvature[k, l] = 0.0
    if fn > 0 and friction > 0:
        a = cute.math.sqrt(gt[0] * gt[0] + gt[1] * gt[1])
        length = cutlass.Float32(cute.math.sqrt(ft[0] * ft[0] + ft[1] * ft[1]))
        radius = friction * fn
        if length > radius:
            # The predicted normal force can shrink the disk after history
            # transport. Radial FB needs an admissible evaluation point;
            # project only this local copy, never the stored physical history.
            scale = radius / length
            for j in cutlass.range_constexpr(2):
                ft[j] *= scale
            length = radius
        s = 0.5 * (compliance[0] + compliance[1])
        b = s * (radius - length)
        if cutlass.const_expr(predictor is not None):
            assert predictor is not None
            predictor_active = predictor[3] > 0 and s > 0
            if predictor_active:
                # Test the unprojected force in the current tangent frame.
                trial = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                for j in cutlass.range_constexpr(2):
                    trial[j] = 0.0
                    for k in cutlass.range_constexpr(3):
                        trial[j] += basis[j + 1, k] * predictor[k]
                    trial[j] -= gt[j] / s
                if trial[0] ** 2 + trial[1] ** 2 > radius * radius:
                    b = cutlass.Float32(0.0)
        h = max(a - b, cutlass.Float32(0))
        den = s * length + min(a, b)
        if fb:
            root = cute.math.sqrt(a * a + b * b)
            h = cutlass.Float32(root - b)
            if b >= 0 and root + b > 0:
                h = a * a / (root + b)
            den = cutlass.Float32(s * length + a - h)
            if a + b + root > 0:
                den = s * length + b * (2.0 * a / (a + b + root))
        numerator = s * h
        for j in cutlass.range_constexpr(2):
            f = cutlass.Float32(0.0)
            kappa = cutlass.Float32(0.0)
            if den >= 0 and numerator > den:
                # Divide numerator and denominator by e before evaluating F,K.
                # Tiny retained forces can make e overflow although F,K are
                # finite. den=0 uses the same continuous 1/e -> 0 limit.
                inverse_e = den / numerator
                scaled_d = 1.01 + 0.01 * compliance[j] * inverse_e
                kappa = inverse_e / scaled_d
                f = ((0.01 + 0.01 * compliance[j] * inverse_e) / scaled_d) * ft[
                    j
                ] - kappa * gt[j]
            else:
                e = cutlass.Float32(0.0)
                if den != 0:
                    e = numerator / den
                d = 1.01 * e + 0.01 * compliance[j]
                if d > 0:
                    kappa = 1.0 / d
                    f = ft[j] - (gt[j] + e * ft[j]) / d
            if kappa >= 0:
                for k in cutlass.range_constexpr(3):
                    force[k] += basis[j + 1, k] * f
                    for l in cutlass.range_constexpr(3):
                        curvature[k, l] += basis[j + 1, k] * basis[j + 1, l] * kappa


@common_kernel
@cute.jit
def project_recovered_force(
    normal: CuteTensorLike,
    friction: float | Float,
    force: CuteTensorLike,
    frozen_load: float | Float = -1.0,
) -> float | Float:
    normal_component = dot(normal, force)
    normal_force = max(0.0, normal_component)
    tangent = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        tangent[k] = force[k] - normal_component * normal[k]
    length = cute.math.sqrt(dot(tangent, tangent))
    load = frozen_load if frozen_load >= 0.0 else normal_force
    scale = min(1.0, friction * load / max(length, 1e-30))
    for k in cutlass.range_constexpr(3):
        force[k] = normal_force * normal[k] + scale * tangent[k]
    return normal_force


@common_kernel
@cute.jit
def mesh_soft_contact_width(
    integers: GMemRead[I32],
    world: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
) -> float | Float:
    offset = integers.load((world, Field.body_soft_contact_width))
    width = cutlass.Int32(integers.load((world, Field.mesh_width))).bitcast(
        cutlass.Float32
    )
    if offset != 0:
        override = cutlass.Float32(0)
        deformable = cutlass.Boolean(False)
        for corner in cutlass.range_constexpr(4):
            vertex = ids[corner]
            if vertex >= 0 and weights[corner] != 0:
                owner = integers.load(
                    (world, integers.load((world, Field.vertex_body)) + vertex)
                )
                if owner < 0:
                    deformable = True
                else:
                    override = max(
                        override,
                        integers.load((world, offset + owner)).bitcast(cutlass.Float32),
                    )
        if deformable and override > 0.0:
            width = override
    return width


@common_kernel
@cute.jit
def plane_width(
    integers: GMemRead[I32],
    w: int | Integer,
    v: int | Integer,
    cloth_fb: Constexpr[bool] = False,
) -> float | Float:
    width = cutlass.Int32(integers.load((w, Field.plane_width))).bitcast(
        cutlass.Float32
    )
    if cutlass.const_expr(cloth_fb):
        integers_active = v >= integers.load((w, Field.soft_vertex_count))
        if integers_active:
            width = 0.0
    return width


@common_kernel
@cute.jit
def normal_response(
    depth: float | Float,
    old: float | Float,
    compliance: float | Float,
    form: int | Numeric,
    soft_width: float | Float,
) -> tuple[float | Float, float | Float]:
    normal_force = cutlass.Float32(0.0)
    normal_stiffness = cutlass.Float32(0.0)
    if compliance > 0:
        row = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
        rho = cutlass.Float32(0.01) * compliance
        shift = min(soft_width, rho * old)
        normal_complementarity(-depth + shift, old, compliance, form == 2, row)
        normal_force, normal_stiffness = row[0], row[1]
        if soft_width > 0.0:
            limit = soft_width / rho
            residual, a, d = row[2], row[3], row[5]
            remaining = residual - d * (limit - old) - a * (soft_width - shift)
            denominator = d
            if remaining < 0.0:
                denominator += a * rho
                residual += a * (shift - rho * old)
            else:
                residual -= a * (soft_width - shift)
            normal_force = old + residual / denominator
            normal_stiffness = a / denominator
    return normal_force, normal_stiffness


@common_kernel
@cute.jit
def projected_force(
    normal: CuteTensorLike,
    slip: CuteTensorLike,
    multiplier: CuteTensorLike,
    depth: float | Float,
    friction: float | Float,
    force: CuteTensorLike,
    form: int | Integer,
    compliance: float | Float,
    tangent_compliance: CuteTensorLike,
    curvature: CuteTensorLike | None = None,
    soft_width: float | Float = 0.0,
    predictor: CuteTensorLike | None = None,
) -> tuple[float | Float, float | Float]:
    incoming = max(dot(multiplier, normal), 0.0)
    fn, normal_stiffness = normal_response(
        depth, incoming, compliance, abs(form), soft_width
    )
    h = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    tf = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    radial_tangent_response(
        normal,
        slip,
        multiplier,
        tangent_compliance,
        friction,
        tf,
        h,
        incoming if form < 0 else fn,
        abs(form) == 2,
        predictor,
    )
    for k in cutlass.range_constexpr(3):
        force[k] = normal[k] * fn + tf[k]
        if cutlass.const_expr(curvature is not None):
            assert curvature is not None
            for j in cutlass.range_constexpr(3):
                curvature[k, j] = h[k, j] + normal_stiffness * normal[k] * normal[j]
    return fn, dot(normal, slip)


@common_kernel
@cute.jit
def warmstart_force(
    history: CuteTensorLike,
    previous: CuteTensorLike,
    normal: CuteTensorLike,
    live: bool | Boolean,
    first: bool | Boolean,
    parameters: tuple[float | Float, float | Float, float | Float],
    force: CuteTensorLike,
    preserve_loaded: bool = False,
) -> None:
    """Transport the previous force into the current friction cone."""
    friction, alpha, gamma = parameters
    alignment = cutlass.Float32(0.0)
    ln = cutlass.Float32(0.0)
    for k in cutlass.range_constexpr(3):
        alignment += previous[k] * normal[k]
        ln += history[k] * previous[k]
    if live and alignment > 0.5:
        tangent = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        ln = max(ln, 0.0)
        for k in cutlass.range_constexpr(3):
            tangent[k] = history[k] - ln * previous[k]
        projection = dot(tangent, normal)
        for k in cutlass.range_constexpr(3):
            tangent[k] -= projection * normal[k]
        scale = min(
            1.0, friction * ln / max(cute.math.sqrt(dot(tangent, tangent)), 1e-30)
        )
        decay = (
            alpha * gamma if first != 0 and not (preserve_loaded and ln > 0) else 1.0
        )
        for k in cutlass.range_constexpr(3):
            force[k] = decay * (ln * normal[k] + tangent[k] * scale)
    else:
        for k in cutlass.range_constexpr(3):
            force[k] = 0.0


@common_kernel
@cute.jit
def affine_point_jacobian(
    basis: GMemRead[F32],
    world: int | Integer,
    body: int | Integer,
    material: CuteTensorLike,
    k: int | Integer,
    j: int | Integer,
) -> float | Float:
    """Derivative of world coordinate k at a material point w.r.t. mode j."""
    value = cutlass.Float32(basis.load((world, body, k, j)))
    for axis in cutlass.range_constexpr(3):
        value += material[axis] * cutlass.Float32(
            basis.load((world, body, 3 + 3 * axis + k, j))
        )
    return value


@common_kernel
@cute.jit
def rigid_jacobian(
    jac: CuteTensorLike,
    row: int | Integer,
    points: CuteTensorLike,
    corner: int | Integer,
    weight: float | Float,
    normal: CuteTensorLike,
    pose: GMemRead[F32],
    world: int | Integer,
    body: int | Integer,
) -> None:
    for j in cutlass.range_constexpr(3):
        a, b = ((j + 1) % 3, (j + 2) % 3)
        jac[row, j] = weight * normal[j]
        jac[row, 3 + j] = weight * (
            (points[corner, a] - cutlass.Float32(pose.load((world, body, a))))
            * normal[b]
            - (points[corner, b] - cutlass.Float32(pose.load((world, body, b))))
            * normal[a]
        )


@common_kernel
@cute.jit
def diagonal_compliance(
    world: int | Integer,
    bulk: GMemRead[F32],
    bases: CuteTensorLike,
    widths: CuteTensorLike,
    jac: CuteTensorLike,
    count: Constexpr[int],
    width: Constexpr[int],
) -> float | Float:
    """Merge equal solve-DOF columns before reducing J diag(B)^-1 J^T."""
    result = cutlass.Float32(0.0)
    for t in cutlass.range_constexpr(count):
        unique = cutlass.Boolean(bases[t] >= 0)
        for prior in cutlass.range_constexpr(t):
            if bases[prior] == bases[t]:
                unique = False
        if unique:
            for j in cutlass.range_constexpr(width):
                if j < widths[t]:
                    value = cutlass.Float32(0.0)
                    for other in cutlass.range_constexpr(count):
                        if bases[other] == bases[t]:
                            value += jac[other, j]
                    diagonal = cutlass.Float32(bulk.load((world, bases[t] + j)))
                    if diagonal > 0:
                        result += value * value / diagonal
    return result


@common_kernel
@cute.jit
def mpm_compliance(
    world: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    points: CuteTensorLike,
    material: CuteTensorLike,
    basis: GMemRead[F32] | None,
    dofs: Constexpr[int],
    mapped: GMemRead[I32],
    embedding_weights: GMemRead[F32],
    layout: GMemRead[I32],
    arg_assembly_data_bulk_diagonal: GMemRead[F32],
    arg_body_trial: GMemRead[F32] | None,
    arg_integration_integers: GMemRead[I32],
    grid_count: int | Integer,
    surface_count: int | Integer,
) -> float | Float:
    width = 12 if cutlass.const_expr(dofs == 12) else 6
    soft = cutlass.Int32(
        arg_integration_integers.load((world, Field.soft_vertex_count))
    )
    bases = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Int32)
    jac = cute.make_rmem_tensor(cute.make_layout((16, width)), cutlass.Float32)
    widths = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Int32)
    for c in cutlass.range_constexpr(4):
        for part in cutlass.range_constexpr(4):
            t = 4 * c + part
            bases[t], widths[t] = (-1, 3)
            for j in cutlass.range_constexpr(width):
                jac[t, j] = 0.0
            vertex = ids[c]
            if vertex >= 0 and vertex < soft:
                node = cutlass.Int32(-1)
                scale = cutlass.Float32(0.0)
                if vertex >= grid_count and vertex < grid_count + surface_count:
                    proxy = vertex - grid_count
                    node = cutlass.Int32(mapped.load((proxy, part)))
                    scale = weights[c] * cutlass.Float32(
                        embedding_weights.load((proxy, part))
                    )
                elif vertex >= grid_count + surface_count and part == 0:
                    node = (
                        cutlass.Int32(layout.load(0))
                        + vertex
                        - grid_count
                        - surface_count
                    )
                    scale = weights[c]
                if node >= 0:
                    bases[t] = 3 * node
                    for j in cutlass.range_constexpr(3):
                        jac[t, j] = scale * normal[j]
            elif cutlass.const_expr(dofs != 0):
                vertex_active = vertex >= soft and part == 0
                if vertex_active:
                    body = cutlass.Int32(
                        arg_integration_integers.load(
                            (
                                world,
                                cutlass.Int32(
                                    arg_integration_integers.load(
                                        (world, Field.vertex_body)
                                    )
                                )
                                + vertex,
                            )
                        )
                    )
                    bases[t] = 3 * cutlass.Int32(layout.load(1)) + width * body
                    widths[t] = width
                    if cutlass.const_expr(dofs == 12):
                        assert basis is not None
                        for j in cutlass.range_constexpr(12):
                            for k in cutlass.range_constexpr(3):
                                jac[t, j] += (
                                    weights[c]
                                    * normal[k]
                                    * affine_point_jacobian(
                                        basis,
                                        world,
                                        body,
                                        leading_slice(material, c),
                                        k,
                                        j,
                                    )
                                )
                    else:
                        assert arg_body_trial is not None
                        rigid_jacobian(
                            jac,
                            t,
                            points,
                            c,
                            weights[c],
                            normal,
                            arg_body_trial,
                            world,
                            body,
                        )
    return diagonal_compliance(
        world, arg_assembly_data_bulk_diagonal, bases, widths, jac, 16, width
    )
