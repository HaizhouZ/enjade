"""Rigid inertia assembly."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.math.common import dot, sym_index
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import plane_positions
from enjade.core.geometry.response.common import plane_width, projected_force
from enjade.core.layout.body_math.common import (
    corner_position,
    inverse6,
    point_jacobian,
    quaternion_matrix,
)
from enjade.core.operators.diagonal.common import contact_diagonal


@common_kernel
@cute.jit
def assemble_inertia(
    body: int | Integer,
    w: int | Integer,
    h: CuteTensorLike,
    f: CuteTensorLike,
    scalars: GMemRead[F32],
    integers: GMemRead[I32],
    trial: GMemRead[F32],
    params: GMemRead[F32],
    mass_matrix: GMemWrite[F32],
    inertia: GMemRead[F32],
) -> None:
    q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    R, S = local_arrays(2, (3, 3))
    for i in cutlass.range_constexpr(4):
        q[i] = cutlass.Float32(trial.load((w, body, 3 + i)))
    quaternion_matrix(q, R)
    dt = cutlass.Float32(scalars.load((w, cutlass.Int32(integers.load((0, Field.dt))))))
    invdt2 = 1 / (dt * dt)
    mass = cutlass.Float32(params.load((w, body, 0)))
    tr = (
        cutlass.Float32(params.load((w, body, 1)))
        + cutlass.Float32(params.load((w, body, 5)))
        + cutlass.Float32(params.load((w, body, 9)))
    )
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            S[i, j] = cutlass.Float32(i == j) * tr * 0.5 - cutlass.Float32(
                params.load((w, body, 1 + 3 * i + j))
            )
    for a in cutlass.range_constexpr(6):
        f[a] = 0.0
        for b in cutlass.range_constexpr(6):
            h[a, b] = cutlass.Float32(a == b and a < 3) * mass * invdt2
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    h[i + 3, j + 3] += (
                        R[i, a]
                        * cutlass.Float32(params.load((w, body, 1 + 3 * a + b)))
                        * R[j, b]
                        * invdt2
                    )
    mass_matrix.store(h[0, 0], (body, 0, w))
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            mass_matrix.store(h[i + 3, j + 3], (body, 1 + 3 * i + j, w))
    for i in cutlass.range_constexpr(3):
        f[i] = (
            mass
            * invdt2
            * (
                cutlass.Float32(inertia.load((w, body, i)))
                - cutlass.Float32(trial.load((w, body, i)))
            )
        )
        j, k = ((i + 1) % 3, (i + 2) % 3)
        for a in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                f[3 + i] += (
                    (R[j, a] - cutlass.Float32(inertia.load((w, body, 3 + 3 * j + a))))
                    * S[a, b]
                    * R[k, b]
                    - (
                        R[k, a]
                        - cutlass.Float32(inertia.load((w, body, 3 + 3 * k + a)))
                    )
                    * S[a, b]
                    * R[j, b]
                ) * invdt2


@common_kernel
@cute.jit
def publish(
    body: int | Integer,
    w: int | Integer,
    h: CuteTensorLike,
    f: CuteTensorLike,
    displacement: GMemWrite[F32],
    mode: GMemRead[I32],
    diagnostic: GMemWrite[I32],
    inverse: GMemWrite[F32],
    residual: GMemWrite[F32],
    displacement_count: int | Integer,
    body_count: int | Integer,
) -> None:
    soft_n = displacement_count - 2 * body_count
    inv = cute.make_rmem_tensor(
        cute.make_ordered_layout((6, 6), order=(1, 0)), cutlass.Float32
    )
    valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
    inverse6(h, inv, valid)
    if cutlass.Int32(mode.load(body)) == 0 and valid[0] == 0:
        diagnostic.store(1, w)
    for a in cutlass.range_constexpr(6):
        row, col = (soft_n + 2 * body + a // 3, a % 3)
        for b in cutlass.range_constexpr(6):
            value = (
                inv[a, b]
                if cutlass.Int32(mode.load(body)) == 0 and valid[0] != 0
                else 0.0
            )
            inverse.store(value, (body, a, b, w))
        residual.store(
            f[a] if cutlass.Int32(mode.load(body)) == 0 else 0.0, (row, col, w)
        )
        displacement.store(0.0, (row, col, w))


@common_kernel
@cute.jit
def project_contact(
    accum: CuteTensorLike,
    jacobian: CuteTensorLike,
    force: CuteTensorLike,
    stiffness: CuteTensorLike,
) -> None:
    """Accumulate Jᵀf and the packed upper triangle of JᵀKJ."""
    for a in cutlass.range_constexpr(6):
        for i in cutlass.range_constexpr(3):
            accum[a] += jacobian[i, a] * force[i]
        for b in cutlass.range_constexpr(a, 6):
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    accum[6 + sym_index(a, b, 6)] += (
                        jacobian[i, a] * stiffness[i, j] * jacobian[j, b]
                    )


@common_kernel
@cute.jit
def chunk_contact(
    body: int | Integer,
    w: int | Integer,
    pos: int | Integer,
    accum: CuteTensorLike,
    analytic: Constexpr[bool],
    body_dofs: Constexpr[int],
    ids: GMemRead[I32],
    weights: GMemRead[F32],
    contact_data: GMemRead[F32],
    inputs: GMemRead[F32],
    sources: GMemRead[I32],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    trial: GMemRead[F32],
    points: GMemRead[F32],
    q_extent0: int | Integer,
    points_extent0: int | Integer,
    contact_data_extent1: int | Integer,
    trial_extent2: int | Integer,
) -> None:
    sources = sources.slice((w, None))
    I = integers.slice((w, None))
    Q = positions.slice((w, None, None))
    layout = integers.slice((0, None))
    BodyPose = trial
    entry = cutlass.Int32(sources.load(pos))
    slot, corner = (entry // 4, entry % 4)
    first = cutlass.Int32(4)
    weight = cutlass.Float32(0)
    lever = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for i in cutlass.range_constexpr(3):
        lever[i] = 0.0
    for h in cutlass.range_constexpr(4):
        v = cutlass.Int32(ids.load((w, h, slot)))
        if v >= 0:
            body_active = (
                cutlass.Int32(I.load(cutlass.Int32(layout.load(Field.vertex_body)) + v))
                == body
            )
            if body_active:
                first = min(first, h)
                weight += cutlass.Float32(weights.load((w, h, slot)))
                if cutlass.const_expr(body_dofs == 12):
                    soft = q_extent0 - points_extent0
                    for i in cutlass.range_constexpr(3):
                        material = cutlass.Float32(points.load((v - soft, i, w)))
                        if cutlass.const_expr(analytic):
                            contact_data_active = (
                                cutlass.Float32(contact_data.load((w, 16 + h, slot)))
                                > 0
                            )
                            if contact_data_active:
                                material = cutlass.Float32(
                                    contact_data.load((w, 20 + 3 * h + i, slot))
                                )
                        lever[i] += (
                            cutlass.Float32(weights.load((w, h, slot))) * material
                        )
                elif cutlass.const_expr(analytic):
                    point = cute.make_rmem_tensor(
                        cute.make_layout((3,)), cutlass.Float32
                    )
                    corner_position(
                        contact_data,
                        BodyPose,
                        Q,
                        w,
                        slot,
                        h,
                        v,
                        point,
                        contact_data_extent1,
                        trial_extent2,
                    )
                    for i in cutlass.range_constexpr(3):
                        lever[i] += cutlass.Float32(weights.load((w, h, slot))) * (
                            point[i] - BodyPose.load((w, body, i))
                        )
                else:
                    for i in cutlass.range_constexpr(3):
                        lever[i] += cutlass.Float32(weights.load((w, h, slot))) * (
                            Q.load((v, i)) - BodyPose.load((w, body, i))
                        )
    if corner == first:
        K = cute.make_rmem_tensor(
            cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
        )
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                K[i, j] = inputs.load((w, slot, 11 + sym_index(i, j, 3)))
        force = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            force[i] = inputs.load((w, slot, 8 + i))
        if cutlass.const_expr(body_dofs == 6):
            J = cute.make_rmem_tensor(
                cute.make_ordered_layout((3, 6), order=(1, 0)), cutlass.Float32
            )
            point_jacobian(lever, J)
            for i in cutlass.range_constexpr(3):
                J[i, i] = weight
            project_contact(accum, J, force, K)
        else:
            contact_diagonal(accum, weight, lever, force, K)


@common_kernel
@cute.jit
def chunk_plane(
    vertex: int | Integer,
    body: int | Integer,
    w: int | Integer,
    accum: CuteTensorLike,
    analytic: Constexpr[bool],
    body_dofs: Constexpr[int],
    integers: GMemRead[I32],
    positions: GMemRead[F32],
    trial: GMemRead[F32],
    points: GMemRead[F32],
    scalars: GMemRead[F32],
    plane_tangent: GMemWrite[F32],
    prior: GMemRead[F32],
    plane_table: GMemRead[F32],
    plane_active: GMemRead[I32],
    plane_state: GMemRead[F32],
    plane_compliance: GMemRead[F32],
    plane_tangent_compliance: GMemRead[F32],
    plane_table_extent1: int | Integer,
    trial_extent2: int | Integer,
    prior_extent2: int | Integer,
) -> None:
    F = scalars.slice((w, None))
    Q = positions.slice((w, None, None))
    I = integers.slice((w, None))
    layout = integers.slice((0, None))
    publish_tangent = plane_tangent.slice((w, None, None))
    BodyPose = trial
    Prior = prior
    soft_n = cutlass.Int32(I.load(Field.soft_vertex_count))
    planes = plane_table_extent1
    outer_count = cutlass.Int32(1)
    if cutlass.const_expr(analytic):
        outer_count = planes
    for index in cutlass.range(outer_count):
        if not analytic or plane_active.load((index, vertex, w)) != 0:
            cf = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            ch = cute.make_rmem_tensor(
                cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
            )
            point, previous, lever = local_arrays(3)
            if cutlass.const_expr(analytic):
                plane_positions(
                    I,
                    F,
                    Q,
                    BodyPose,
                    Prior,
                    plane_state,
                    w,
                    index,
                    vertex,
                    point,
                    previous,
                    trial_extent2,
                    prior_extent2,
                    affine=body_dofs == 12,
                )
            for i in cutlass.range_constexpr(3):
                cf[i] = 0.0
                if cutlass.const_expr(analytic):
                    lever[i] = point[i] - BodyPose.load((w, body, i))
                else:
                    lever[i] = Q.load((vertex, i)) - BodyPose.load((w, body, i))
                for j in cutlass.range_constexpr(3):
                    ch[i, j] = 0.0
            area = cutlass.Float32(1.0)
            if cutlass.Int32(layout.load(Field.contact_area_enabled)) != 0:
                area = F.load(cutlass.Int32(layout.load(Field.contact_area)) + vertex)
            inner_count = cutlass.Int32(1)
            if cutlass.const_expr(not analytic):
                inner_count = planes
            for slot in cutlass.range(inner_count):
                plane = slot
                if cutlass.const_expr(analytic):
                    plane = index
                if plane_active.load((plane, vertex, w)) != 0:
                    normal, x, slip, lam = local_arrays(4)
                    for k in cutlass.range_constexpr(3):
                        normal[k] = cutlass.Float32(plane_table.load((w, plane, k)))
                        if cutlass.const_expr(analytic):
                            x[k] = point[k]
                            slip[k] = x[k] - previous[k]
                        else:
                            x[k] = Q.load((vertex, k))
                            slip[k] = x[k] - F.load(
                                cutlass.Int32(layout.load(Field.old_q)) + 3 * vertex + k
                            )
                        lam[k] = cutlass.Float32(
                            plane_state.load((plane, vertex, k, w))
                        )
                    depth = (
                        cutlass.Float32(plane_table.load((w, plane, 3)))
                        + cutlass.Float32(
                            scalars.load(
                                (
                                    w,
                                    cutlass.Int32(
                                        integers.load((w, Field.collision_thickness))
                                    )
                                    + vertex,
                                )
                            )
                        )
                        - dot(normal, x)
                    )
                    mu = cutlass.Float32(plane_table.load((w, plane, 8)))
                    eta = cutlass.Float32(plane_table.load((w, plane, 9)))
                    fc = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                    hessian = cute.make_rmem_tensor(
                        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
                    )
                    for j in cutlass.range_constexpr(2):
                        st[j] = area * plane_tangent_compliance.load(
                            (plane, vertex, j, w)
                        )
                    _, ns = projected_force(
                        normal,
                        slip,
                        lam,
                        depth,
                        mu,
                        fc,
                        cutlass.Int32(integers.load((w, Field.contact_normal_form))),
                        area * plane_compliance.load((plane, vertex, w)),
                        st,
                        hessian,
                        plane_width(integers, w, vertex),
                    )
                    active = dot(fc, normal) > 0
                    for a in cutlass.range_constexpr(3):
                        if active and ns < 0:
                            fc[a] += -eta * ns * normal[a]
                        cf[a] += area * fc[a]
                        for b in cutlass.range_constexpr(3):
                            damping = cutlass.Float32(0.0)
                            if active and ns < 0:
                                damping = eta * normal[a] * normal[b]
                            ch[a, b] += area * (hessian[a, b] + damping)
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(i, 3):
                    channel = sym_index(i, j, 3)
                    if cutlass.const_expr(analytic):
                        channel += 6 * index
                    publish_tangent.store(ch[i, j], (vertex - soft_n, channel))
            if cutlass.const_expr(body_dofs == 6):
                J = cute.make_rmem_tensor(
                    cute.make_ordered_layout((3, 6), order=(1, 0)), cutlass.Float32
                )
                point_jacobian(lever, J)
                project_contact(accum, J, cf, ch)
            else:
                for i in cutlass.range_constexpr(3):
                    lever[i] = points.load((vertex - soft_n, i, w))
                    if (
                        analytic
                        and cutlass.Float32(plane_state.load((index, vertex, 7, w))) > 0
                    ):
                        lever[i] = cutlass.Float32(
                            plane_state.load((index, vertex, 4 + i, w))
                        )
                contact_diagonal(accum, 1.0, lever, cf, ch)
