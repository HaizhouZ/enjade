"""Contact compliance and response calculations on typed device views."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Integer
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.math.common import dot, sym_index
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import leading_slice, local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.response.common import (
    affine_point_jacobian,
    contact_frame,
    diagonal_compliance,
    mpm_compliance,
    projected_force,
    rigid_jacobian,
)
from enjade.interactions.contact.evaluation_ops.components import DiagnosticFlags


@common_kernel
@cute.jit
def normal_compliance(
    world: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    points: CuteTensorLike,
    material: CuteTensorLike,
    dofs: Constexpr[int],
    arg_assembly_data_bulk_diagonal: GMemRead[F32],
    arg_body_basis: GMemRead[F32] | None,
    arg_body_trial: GMemRead[F32] | None,
    arg_integration_integers: GMemRead[I32],
    arg_integration_trial: GMemRead[F32],
    trial_extent1: int | Integer,
) -> float | Float:
    soft = (
        cutlass.Int32(arg_integration_integers.load((world, Field.soft_vertex_count)))
        if dofs
        else trial_extent1
    )
    (bases,) = local_arrays(1, (4,), cutlass.Int32)
    jac = cute.make_rmem_tensor(cute.make_layout((4, max(3, dofs))), cutlass.Float32)
    (widths,) = local_arrays(1, (4,), cutlass.Int32)
    for c in cutlass.range_constexpr(4):
        bases[c] = -1
        widths[c] = 3
        for j in cutlass.range(max(3, dofs), unroll_full=True):
            jac[c, j] = 0.0
        if ids[c] >= 0:
            if ids[c] < soft:
                bases[c] = 3 * ids[c]
                for j in cutlass.range_constexpr(3):
                    jac[c, j] = weights[c] * normal[j]
            elif cutlass.const_expr(dofs):
                body = cutlass.Int32(
                    arg_integration_integers.load(
                        (
                            world,
                            cutlass.Int32(
                                arg_integration_integers.load(
                                    (world, Field.vertex_body)
                                )
                            )
                            + ids[c],
                        )
                    )
                )
                bases[c] = 3 * soft + dofs * body
                widths[c] = dofs
                if cutlass.const_expr(dofs == 6):
                    assert arg_body_trial is not None
                    rigid_jacobian(
                        jac,
                        c,
                        points,
                        c,
                        weights[c],
                        normal,
                        arg_body_trial,
                        world,
                        body,
                    )
                else:
                    assert arg_body_basis is not None
                    for j in cutlass.range(12, unroll_full=True):
                        coefficient = cutlass.Float32(0.0)
                        for k in cutlass.range_constexpr(3):
                            value = affine_point_jacobian(
                                arg_body_basis,
                                world,
                                body,
                                leading_slice(material, c),
                                k,
                                j,
                            )
                            coefficient += normal[k] * value
                        jac[c, j] = weights[c] * coefficient
    return diagonal_compliance(
        world, arg_assembly_data_bulk_diagonal, bases, widths, jac, 4, max(3, dofs)
    )


@common_kernel
@cute.jit
def mesh_axes(
    world: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    material: CuteTensorLike,
    bulk: GMemRead[F32],
    basis: GMemRead[F32],
    integers: GMemRead[I32],
    soft: int | Integer,
    result: LocalTensor,
) -> None:
    """Use each affine Jacobian for the three axes, merging coincident DOFs first."""
    (frame,) = local_arrays(1, (3, 3))
    contact_frame(normal, frame)
    (bases,) = local_arrays(1, (4,), cutlass.Int32)
    result.fill(0.0)
    for t in cutlass.range_constexpr(4):
        bases[t] = -1
        if ids[t] >= 0:
            bases[t] = 3 * ids[t]
            if ids[t] >= soft:
                body = cutlass.Int32(
                    integers.load(
                        (world, integers.load((world, Field.vertex_body)) + ids[t])
                    )
                )
                bases[t] = 3 * soft + 12 * body
    for t in cutlass.range_constexpr(4):
        unique = cutlass.Boolean(bases[t] >= 0)
        for k in cutlass.range_constexpr(t):
            if bases[t] == bases[k]:
                unique = False
        if unique:
            if ids[t] < soft:
                for j in cutlass.range_constexpr(3):
                    d = bulk.load((world, bases[t] + j))
                    if d > 0:
                        for axis in cutlass.range_constexpr(3):
                            z = cutlass.Float32(0.0)
                            for c in cutlass.range_constexpr(t, 4):
                                if bases[c] == bases[t]:
                                    z += cute.math.mul(
                                        weights[c],
                                        frame[axis, j],
                                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                    )
                            result[axis] += z * z / d
            else:
                body = (bases[t] - 3 * soft) // 12
                for j in cutlass.range(12, unroll=2):
                    d = bulk.load((world, bases[t] + j))
                    if d > 0:
                        (z,) = local_arrays(1, (3,))
                        z.fill(0.0)
                        for c in cutlass.range_constexpr(t, 4):
                            if bases[c] == bases[t]:
                                (coeff,) = local_arrays(1, (3,))
                                coeff.fill(0.0)
                                for k in cutlass.range_constexpr(3):
                                    v = affine_point_jacobian(
                                        basis,
                                        world,
                                        body,
                                        leading_slice(material, c),
                                        k,
                                        j,
                                    )
                                    for axis in cutlass.range_constexpr(3):
                                        coeff[axis] += frame[axis, k] * v
                                for axis in cutlass.range_constexpr(3):
                                    z[axis] += cute.math.mul(
                                        weights[c],
                                        coeff[axis],
                                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                    )
                        for axis in cutlass.range_constexpr(3):
                            result[axis] += z[axis] * z[axis] / d


@common_kernel
@cute.jit
def evaluate_response_values(
    x: CuteTensorLike,
    data: CuteTensorLike,
    state: CuteTensorLike,
    episode: float | Float,
    result: CuteTensorLike,
    form: int | Integer,
    compliance: float | Float,
    tangent_compliance: CuteTensorLike,
    width: float | Float,
    predictor: CuteTensorLike | None,
) -> None:
    slip, normal, lam, fc = local_arrays(4, (3,), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        slip[k] = x[k] - data[k]
        normal[k] = data[3 + k]
        lam[k] = state[k]
    depth = data[15] - dot(normal, x)
    mu = data[12]
    eta = data[13]
    hessian = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    _, ns = projected_force(
        normal,
        slip,
        lam,
        depth,
        mu,
        fc,
        form,
        compliance,
        tangent_compliance,
        hessian,
        width,
        predictor,
    )
    active = dot(fc, normal) > 0
    for k in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(k, 3):
            result[3 + sym_index(k, j, 3)] = episode * (
                hessian[k, j]
                + (eta * normal[k] * normal[j] if active and ns < 0 else 0.0)
            )
    for k in cutlass.range_constexpr(3):
        if active and ns < 0:
            fc[k] += -eta * ns * normal[k]
        result[k] = episode * fc[k]


@common_kernel
@cute.jit
def contact_stencil() -> tuple[LocalTensor, LocalTensor, LocalTensor, LocalTensor]:
    (ids,) = local_arrays(1, (4,), cutlass.Int32)
    (weights,) = local_arrays(1, (4,))
    points, material = local_arrays(2, (4, 3))
    points.fill(0.0)
    material.fill(0.0)
    return (ids, weights, points, material)


@common_kernel
@cute.jit
def axis_compliance(
    world: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    axis: CuteTensorLike,
    points: CuteTensorLike,
    material: CuteTensorLike,
    dofs: Constexpr[int],
    bulk: GMemRead[F32],
    basis: GMemRead[F32] | None,
    body: GMemRead[F32] | None,
    integers: GMemRead[I32],
    trial: GMemRead[F32],
    mapped: GMemRead[I32] | None,
    embedding: GMemRead[F32] | None,
    layout: GMemRead[I32] | None,
    grid_count: int | Integer,
    surface_count: int | Integer,
    trial_extent1: int | Integer,
) -> float | Float:
    if cutlass.const_expr(mapped is not None):
        assert mapped is not None and embedding is not None and layout is not None
        result = mpm_compliance(
            world,
            ids,
            weights,
            axis,
            points,
            material,
            basis,
            dofs,
            mapped,
            embedding,
            layout,
            bulk,
            body,
            integers,
            grid_count,
            surface_count,
        )
    else:
        result = normal_compliance(
            world,
            ids,
            weights,
            axis,
            points,
            material,
            dofs,
            bulk,
            basis,
            body,
            integers,
            trial,
            trial_extent1,
        )
    return result


@common_kernel
@cute.jit
def tangent_compliance(
    world: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    points: CuteTensorLike,
    material: CuteTensorLike,
    dofs: Constexpr[int],
    bulk: GMemRead[F32],
    body_basis: GMemRead[F32] | None,
    body: GMemRead[F32] | None,
    integers: GMemRead[I32],
    trial: GMemRead[F32],
    mapped: GMemRead[I32] | None,
    embedding: GMemRead[F32] | None,
    layout: GMemRead[I32] | None,
    grid_count: int | Integer,
    surface_count: int | Integer,
    trial_extent1: int | Integer,
    area: float | Float,
    diagnostic: DiagnosticFlags,
    out: LocalTensor,
) -> None:
    (basis,) = local_arrays(1, (3, 3))
    contact_frame(normal, basis)
    for j in cutlass.range_constexpr(2):
        axis = leading_slice(basis, j + 1)
        out[j] = area * axis_compliance(
            world,
            ids,
            weights,
            axis,
            points,
            material,
            dofs,
            bulk,
            body_basis,
            body,
            integers,
            trial,
            mapped,
            embedding,
            layout,
            grid_count,
            surface_count,
            trial_extent1,
        )
        if not cute.math.isfinite(out[j]) or out[j] < 0:
            diagnostic.invalid(world)


@common_kernel
@cute.jit
def publish_contact_inputs(
    response: CuteTensorLike,
    world: int | Integer,
    slot: int | Integer,
    soft: int | Integer,
    history_ids: GMemRead[I32],
    corner_masks: GMemWrite[I32],
    history_weights: GMemRead[F32],
    inputs: GMemWrite[F32],
) -> None:
    (packed,) = local_arrays(1, (20,), cutlass.Float32)
    for h in cutlass.range_constexpr(4):
        packed[h] = cutlass.Int32(history_ids.load((world, h, slot))).bitcast(
            cutlass.Float32
        )
        packed[4 + h] = history_weights.load((world, h, slot))
    for j in cutlass.range_constexpr(9):
        packed[8 + j] = response[j]
    for j in cutlass.range_constexpr(17, 20):
        packed[j] = 0.0
    for packet in cutlass.range_constexpr(5):
        for lane in cutlass.range_constexpr(4):
            inputs.store(packed[packet * 4 + lane], (world, slot, packet * 4 + lane))
    nonzero_curvature = cutlass.Boolean(False)
    for j in cutlass.range_constexpr(6):
        nonzero_curvature = nonzero_curvature or packed[11 + j] != 0
    mask = cutlass.Int32(0)
    if response[0] != 0 or response[1] != 0 or response[2] != 0 or nonzero_curvature:
        for corner in cutlass.range_constexpr(4):
            vertex = packed[corner].bitcast(cutlass.Int32)
            if vertex >= 0 and vertex < soft and packed[4 + corner] != 0:
                mask |= cutlass.Int32(1 << corner)
    corner_masks.store(mask, (world, slot))
