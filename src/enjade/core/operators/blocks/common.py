from __future__ import annotations

from typing import Protocol, runtime_checkable

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Int32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cross, dot, sym_index
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.response.common import (
    plane_predictor,
    plane_width,
    projected_force,
)
from enjade.core.operators.blocks.components import RetirementControl
from enjade.core.operators.blocks.spec import CrossSpec
from enjade.core.operators.blocks.workspace import CrossWorkspace


@runtime_checkable
class MetadataRead(Protocol):
    def load(self, coord: tuple[int | Integer, int | Integer], /) -> int | Integer: ...


@common_kernel
@cute.jit
def rest_gradient(
    f: CuteTensorLike, element: int | Integer, corner: int | Integer
) -> tuple[float | Float, float | Float]:
    first = cutlass.Float32(corner == 1) - cutlass.Float32(corner == 0)
    second = cutlass.Float32(corner == 2) - cutlass.Float32(corner == 0)
    return (
        f[element, 6] * first + f[element, 8] * second,
        f[element, 7] * first + f[element, 15] * second,
    )


@common_kernel
@cute.jit
def surface_factors(storage: Addressable) -> Addressable:
    # Surface elements are produced one per lane. Consecutive elements
    # share a contiguous component, viewed with the same [element, field]
    # indexing as the per-element volume layout.
    count = cute.size(storage, mode=[0])
    return cute.make_tensor(
        storage.iterator, cute.make_layout((count, 32), stride=(1, count))
    )


@common_kernel
@cute.jit
def _tet_component(
    f: CuteTensorLike,
    element: int | Integer,
    corner: int | Integer,
    offset: Constexpr[int],
    axis: Constexpr[int],
) -> float | Float:
    return (
        -(
            f[element, offset + axis]
            + f[element, offset + 3 + axis]
            + f[element, offset + 6 + axis]
        )
        if corner == 0
        else f[element, offset + 3 * max(0, corner - 1) + axis]
    )


@common_kernel
@cute.jit
def _tet_metric(
    h: CuteTensorLike,
    f: CuteTensorLike,
    element: int | Integer,
    weight: float | Float,
    product: float | Float,
    fr: CuteTensorLike,
    fl: CuteTensorLike,
) -> None:
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            b_ij = (
                f[element, i] * f[element, j]
                + f[element, 3 + i] * f[element, 3 + j]
                + f[element, 6 + i] * f[element, 6 + j]
            )
            h[i, j] += weight * (product * b_ij + fr[i] * fl[j])


@common_kernel
@cute.jit
def rest_gradient_factors(
    f: GMemRead[F32],
    element: int | Integer,
    corner: int | Integer,
    tetrahedral: Constexpr[bool],
) -> tuple[float | Float, float | Float]:
    first = cutlass.Float32(corner == 1) - cutlass.Float32(corner == 0)
    second = cutlass.Float32(corner == 2) - cutlass.Float32(corner == 0)
    return (
        f.load((element, 6, tetrahedral)) * first
        + f.load((element, 8, tetrahedral)) * second,
        f.load((element, 7, tetrahedral)) * first
        + f.load((element, 15, tetrahedral)) * second,
    )


@common_kernel
@cute.jit
def tet_component_factors(
    f: GMemRead[F32],
    element: int | Integer,
    corner: int | Integer,
    offset: Constexpr[int],
    axis: Constexpr[int],
) -> float | Float:
    return (
        -(
            f.load((element, offset + axis, True))
            + f.load((element, offset + 3 + axis, True))
            + f.load((element, offset + 6 + axis, True))
        )
        if corner == 0
        else f.load((element, offset + 3 * max(0, corner - 1) + axis, True))
    )


@common_kernel
@cute.jit
def tet_metric_factors(
    h: CuteTensorLike,
    f: GMemRead[F32],
    element: int | Integer,
    weight: float | Float,
    product: float | Float,
    fr: CuteTensorLike,
    fl: CuteTensorLike,
) -> None:
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            b_ij = (
                f.load((element, i, True)) * f.load((element, j, True))
                + f.load((element, 3 + i, True)) * f.load((element, 3 + j, True))
                + f.load((element, 6 + i, True)) * f.load((element, 6 + j, True))
            )
            h[i, j] += weight * (product * b_ij + fr[i] * fl[j])


@common_kernel
@cute.jit
def factor_add(
    storage: GMemRead[F32],
    element: int | Integer,
    a: int | Integer,
    b: int | Integer,
    h: CuteTensorLike,
    membranes: int | Integer,
    tetrahedral: Constexpr[bool],
    reinforced: Constexpr[bool],
) -> None:
    f = storage
    if element < membranes:
        if f.load((element, 19, tetrahedral)) != 0:
            m0, m1 = rest_gradient_factors(f, element, a, tetrahedral)
            n0, n1 = rest_gradient_factors(f, element, b, tetrahedral)
            dp = m0 * n0 + m1 * n1
            nc = m0 * (
                f.load((element, 27, tetrahedral)) * n0
                + f.load((element, 28, tetrahedral)) * n1
            ) + m1 * (
                f.load((element, 28, tetrahedral)) * n0
                + f.load((element, 29, tetrahedral)) * n1
            )
            cc = f.load((element, 31, tetrahedral)) * (m1 * n0 - m0 * n1)
            diagonal = f.load((element, 30, tetrahedral)) * dp
            fa, fb, ga, gb = local_arrays(4)
            for i in cutlass.range_constexpr(3):
                ga[i] = m0 * f.load((element, 9 + i, tetrahedral)) + m1 * f.load(
                    (element, 12 + i, tetrahedral)
                )
                gb[i] = n0 * f.load((element, 9 + i, tetrahedral)) + n1 * f.load(
                    (element, 12 + i, tetrahedral)
                )
                fa[i] = m0 * f.load((element, i, tetrahedral)) + m1 * f.load(
                    (element, 3 + i, tetrahedral)
                )
                fb[i] = n0 * f.load((element, i, tetrahedral)) + n1 * f.load(
                    (element, 3 + i, tetrahedral)
                )
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    value = cutlass.Float32(
                        f.load((element, 16, tetrahedral)) * ga[i] * gb[j]
                        + diagonal * cutlass.Float32(i == j)
                        - f.load((element, 24 + i, tetrahedral))
                        * f.load((element, 24 + j, tetrahedral))
                        * nc
                    )
                    value += cc * (
                        cutlass.Float32(j == (i + 2) % 3)
                        * f.load((element, 24 + (i + 1) % 3, tetrahedral))
                        - cutlass.Float32(j == (i + 1) % 3)
                        * f.load((element, 24 + (i + 2) % 3, tetrahedral))
                    )
                    value += f.load((element, 18, tetrahedral)) * (
                        dp
                        * (
                            f.load((element, i, tetrahedral))
                            * f.load((element, j, tetrahedral))
                            + f.load((element, 3 + i, tetrahedral))
                            * f.load((element, 3 + j, tetrahedral))
                        )
                        + fb[i] * fa[j]
                    )
                    if cutlass.const_expr(reinforced):
                        element_active = (
                            f.load((element, 20, tetrahedral)) > 0
                            or f.load((element, 21, tetrahedral)) > 0
                        )
                        if element_active:
                            value += f.load(
                                (element, 20, tetrahedral)
                            ) * m0 * n0 * f.load((element, i, tetrahedral)) * f.load(
                                (element, j, tetrahedral)
                            ) + f.load((element, 21, tetrahedral)) * m1 * n1 * f.load(
                                (element, 3 + i, tetrahedral)
                            ) * f.load((element, 3 + j, tetrahedral))
                    h[i, j] += value * f.load((element, 17, tetrahedral))
    else:
        kind = f.load((element, 31, tetrahedral))
        if kind == 3.0:
            val = (
                f.load((element, a, tetrahedral))
                * f.load((element, b, tetrahedral))
                * f.load((element, 4, tetrahedral))
            )
            for i in cutlass.range_constexpr(3):
                h[i, i] += val
        elif kind == 1.0 if tetrahedral else True:
            k = f.load((element, 12, tetrahedral))
            for i in cutlass.range_constexpr(3):
                fa_i = k * f.load((element, a * 3 + i, tetrahedral))
                for j in cutlass.range_constexpr(3):
                    h[i, j] += fa_i * f.load((element, b * 3 + j, tetrahedral))
        else:
            left = cute.make_rmem_tensor(
                cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
            )
            left_cofactor = cute.make_rmem_tensor(
                cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
            )
            f27 = f.load((element, 27, tetrahedral))
            f28 = f.load((element, 28, tetrahedral))
            f29 = f.load((element, 29, tetrahedral))
            if a == b:
                tet_diagonal = cutlass.Float32(0.0)
                for column in cutlass.range_constexpr(3):
                    left[column] = tet_component_factors(f, element, a, 9, column)
                    tet_diagonal += left[column] * left[column]
                for axis in cutlass.range_constexpr(3):
                    left_cofactor[axis] = tet_component_factors(f, element, a, 18, axis)
                diag_term = f27 * tet_diagonal
                for i in cutlass.range_constexpr(3):
                    lci = f28 * left_cofactor[i]
                    h[i, i] += diag_term + lci * left_cofactor[i]
                    for j in cutlass.range_constexpr(3):
                        if i != j:
                            h[i, j] += lci * left_cofactor[j]
                if f29 > 0:
                    fl = cute.make_rmem_tensor(
                        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
                    )
                    for i in cutlass.range_constexpr(3):
                        fl[i] = (
                            f.load((element, i, tetrahedral)) * left[0]
                            + f.load((element, 3 + i, tetrahedral)) * left[1]
                            + f.load((element, 6 + i, tetrahedral)) * left[2]
                        )
                    tet_metric_factors(h, f, element, f29, tet_diagonal, fl, fl)
            else:
                right = cute.make_rmem_tensor(
                    cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
                )
                right_cofactor = cute.make_rmem_tensor(
                    cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
                )
                tet_diagonal = cutlass.Float32(0.0)
                for column in cutlass.range_constexpr(3):
                    left[column] = tet_component_factors(f, element, a, 9, column)
                    right[column] = tet_component_factors(f, element, b, 9, column)
                    tet_diagonal += left[column] * right[column]
                for axis in cutlass.range_constexpr(3):
                    left_cofactor[axis] = tet_component_factors(f, element, a, 18, axis)
                    right_cofactor[axis] = tet_component_factors(
                        f, element, b, 18, axis
                    )
                diag_term = f27 * tet_diagonal
                for i in cutlass.range_constexpr(3):
                    lci = f28 * left_cofactor[i]
                    for j in cutlass.range_constexpr(3):
                        h[i, j] += (
                            diag_term if i == j else cutlass.Float32(0.0)
                        ) + lci * right_cofactor[j]
                if f29 > 0:
                    fl = cute.make_rmem_tensor(
                        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
                    )
                    fr = cute.make_rmem_tensor(
                        cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32
                    )
                    for i in cutlass.range_constexpr(3):
                        fi0 = f.load((element, i, tetrahedral))
                        fi1 = f.load((element, 3 + i, tetrahedral))
                        fi2 = f.load((element, 6 + i, tetrahedral))
                        fl[i] = fi0 * left[0] + fi1 * left[1] + fi2 * left[2]
                        fr[i] = fi0 * right[0] + fi1 * right[1] + fi2 * right[2]
                    tet_metric_factors(h, f, element, f29, tet_diagonal, fr, fl)


@common_kernel
@cute.jit
def contact_point(
    positions: GMemRead[F32],
    history_data: GMemRead[F32],
    trial: GMemRead[F32],
    slot: int | Integer,
    corner: int | Integer,
    vertex: int | Integer,
    point: CuteTensorLike,
    analytic: bool | Boolean,
) -> None:
    for k in cutlass.range_constexpr(3):
        point[k] = positions.load((0, vertex, k))
    if analytic:
        body = cutlass.Int32(history_data.load((0, 16 + corner, slot))) - 1
        if body >= 0:
            local, vector, first, second = local_arrays(4)
            for k in cutlass.range_constexpr(3):
                local[k] = history_data.load((0, 20 + 3 * corner + k, slot))
                vector[k] = trial.load((0, body, 4 + k))
            cross(vector, local, first)
            cross(vector, first, second)
            for k in cutlass.range_constexpr(3):
                point[k] = trial.load((0, body, k)) + (
                    local[k] + 2 * (trial.load((0, body, 3)) * first[k] + second[k])
                )


@common_kernel
@cute.jit
def jacobian(
    lever: CuteTensorLike, i: int | Integer, a: int | Integer
) -> float | Float:
    return (
        cutlass.Float32(i == a)
        if a < 3
        else (
            lever[(i + 2) % 3]
            if a == 3 + (i + 1) % 3
            else (-lever[(i + 1) % 3] if a == 3 + (i + 2) % 3 else 0.0)
        )
    )


@common_kernel
@cute.jit
def body_coefficient(
    body_mode: GMemRead[I32],
    mass_matrix: GMemRead[F32],
    body_ranges: GMemRead[I32],
    body_partial: GMemRead[F32],
    joint_offsets: GMemRead[I32],
    joint_partial: GMemRead[F32],
    joint_entries: GMemRead[I32],
    joint_ids: GMemRead[I32],
    joint_cross: GMemRead[F32],
    body: int | Integer,
    a: int | Integer,
    peer: int | Integer,
    b: int | Integer,
    result: CuteTensorLike,
) -> None:
    result[0] = cutlass.Float32(0)
    if body_mode.load(body) == 0:
        if body == peer:
            result[0] = (
                cutlass.Float32(a == b) * mass_matrix.load((body, 0, 0))
                if a < 3
                else 0.0
                if b < 3
                else mass_matrix.load((body, 1 + (a - 3) * 3 + b - 3, 0))
            )
            channel = 6 + sym_index(a, b, 6)
            for k in cutlass.range(body_ranges.load(body), body_ranges.load(body + 1)):
                result[0] += body_partial.load((0, k, channel))
            for k in cutlass.range(
                joint_offsets.load(body), joint_offsets.load(body + 1)
            ):
                result[0] += joint_partial.load((0, joint_entries.load(k), channel))
        else:
            for k in cutlass.range(
                joint_offsets.load(body), joint_offsets.load(body + 1)
            ):
                entry = joint_entries.load(k)
                joint, side = (entry // 2, entry % 2)
                if joint_ids.load((joint, 1 - side)) == peer:
                    result[0] += (
                        joint_cross.load((0, joint, a, b))
                        if body < peer
                        else joint_cross.load((0, joint, b, a))
                    )


@common_kernel
@cute.jit
def block_scan(
    value: int | Integer,
    scratch: CuteTensorLike,
    output: CuteTensorLike,
    thread: int | Integer,
    tile: Constexpr[int],
) -> None:
    lane, warp = thread % 32, thread // 32
    inclusive = cutlass.Int32(value)
    for level in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_up(inclusive, 1 << level, mask_and_clamp=0)
        if lane >= 1 << level:
            inclusive += other
    if lane == 31:
        scratch[warp] = inclusive
    cute.arch.sync_threads()
    output[0] = inclusive - value
    output[1] = 0
    for k in cutlass.range_constexpr(tile // 32):
        if k < warp:
            output[0] += scratch[k]
        output[1] += scratch[k]
    cute.arch.sync_threads()


@common_kernel
@cute.jit
def find_column(
    metadata: MetadataRead,
    begin: int | Integer,
    end: int | Integer,
    column: int | Integer,
    field: Constexpr[int] = 0,
) -> int | Integer:
    low = cutlass.Int32(begin)
    high = cutlass.Int32(end)
    while low < high:
        middle = (low + high) // 2
        if metadata.load((middle, field)) < column:
            low = middle + 1
        else:
            high = middle
    return low


@common_kernel
@cute.jit
def plane_axis_response(
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    positions: GMemRead[F32],
    plane_table: GMemRead[F32],
    plane_active: GMemRead[I32],
    plane_state: GMemRead[F32],
    plane_tangent_views: tuple[GMemRead[F32], ...],
    plane_compliance_views: tuple[GMemRead[F32], ...],
    vertex: int | Integer,
    axis: int | Integer,
    diagonal: CuteTensorLike,
    force: CuteTensorLike,
    plane_table_extent1: int | Integer,
    plane_state_extent2: int | Integer,
) -> None:
    normal, x, slip, lam, fc = local_arrays(5)
    force[0] = cutlass.Float32(0)
    area = (
        cutlass.Float32(
            scalars.load(
                (0, cutlass.Int32(integers.load((0, Field.contact_area))) + vertex)
            )
        )
        if cutlass.Int32(integers.load((0, Field.contact_area_enabled))) != 0
        else 1.0
    )
    for plane in cutlass.range(plane_table_extent1):
        if cutlass.Int32(plane_active.load((plane, vertex, 0))) != 0:
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(plane_table.load((0, plane, k)))
                x[k] = cutlass.Float32(positions.load((0, vertex, k)))
                slip[k] = x[k] - scalars.load(
                    (0, cutlass.Int32(integers.load((0, Field.old_q))) + vertex * 3 + k)
                )
                lam[k] = cutlass.Float32(plane_state.load((plane, vertex, k, 0)))
            depth = (
                cutlass.Float32(plane_table.load((0, plane, 3)))
                + cutlass.Float32(plane_table.load((0, plane, 11)))
                + cutlass.Float32(
                    scalars.load(
                        (
                            0,
                            cutlass.Int32(integers.load((0, Field.collision_thickness)))
                            + vertex,
                        )
                    )
                )
                - dot(normal, x)
            )
            st = cute.make_rmem_tensor(
                cute.make_ordered_layout((2,), order=(0,)), cutlass.Float32
            )
            hessian = cute.make_rmem_tensor(
                cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
            )
            for j in cutlass.range_constexpr(2):
                st[j] = (
                    area
                    * cutlass.Float32(
                        plane_tangent_views[0].load((plane, vertex, j, 0))
                    )
                    if cutlass.const_expr(len(plane_tangent_views) > 0)
                    else 0.0
                )
            mu = cutlass.Float32(plane_table.load((0, plane, 8)))
            fn, ns = projected_force(
                normal,
                slip,
                lam,
                depth,
                mu,
                fc,
                cutlass.Int32(integers.load((0, Field.contact_normal_form))),
                area
                * cutlass.Float32(plane_compliance_views[0].load((plane, vertex, 0)))
                if cutlass.const_expr(len(plane_compliance_views) > 0)
                else 0.0,
                st,
                hessian,
                plane_width(integers, 0, vertex),
                plane_predictor(plane_state, plane, vertex, 0, plane_state_extent2),
            )
            active = fn > 0
            force[0] += area * (
                fc[axis]
                + (
                    -cutlass.Float32(plane_table.load((0, plane, 9)))
                    * ns
                    * normal[axis]
                    if active and ns < 0
                    else 0.0
                )
            )
            for k in cutlass.range_constexpr(3):
                increment = area * (
                    hessian[axis, k]
                    + (
                        cutlass.Float32(plane_table.load((0, plane, 9)))
                        * normal[axis]
                        * normal[k]
                        if active and ns < 0
                        else 0.0
                    )
                )
                if cutlass.const_expr(cute.rank(diagonal) == 2):
                    diagonal[axis, k] += increment
                else:
                    diagonal[k] += increment


@common_kernel
@cute.jit
def add_inertia(
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    positions: GMemRead[F32],
    vertex: int | Integer,
    axis: int | Integer,
    diagonal: CuteTensorLike,
    dt: float | Float,
) -> float | Float:
    mass = cutlass.Float32(
        scalars.load(
            (0, cutlass.Int32(integers.load((0, Field.particle_mass))) + vertex)
        )
    ) / (dt * dt)
    if cutlass.const_expr(cute.rank(diagonal) == 2):
        diagonal[axis, axis] += mass
    else:
        diagonal[axis] += mass
    target = cutlass.Int32(integers.load((0, Field.inertia))) + vertex * 3
    return mass * (
        cutlass.Float32(scalars.load((0, target + axis)))
        - cutlass.Float32(positions.load((0, vertex, axis)))
    )


@common_kernel
@cute.jit
def vertex_force(
    material_offsets: GMemRead[I32],
    incidence: GMemRead[I32],
    forces: GMemRead[F32],
    vertex: int | Integer,
    total: CuteTensorLike,
    factors_views: tuple[GMemRead[F32], ...] = (),
    h: CuteTensorLike | None = None,
    tri_count: int | Integer | None = None,
    reinforced: Constexpr[bool] = False,
) -> None:
    for axis in cutlass.range_constexpr(3):
        total[axis] = cutlass.Float32(0)
    for at in cutlass.range(
        cutlass.Int32(material_offsets.load((vertex, 0))),
        cutlass.Int32(material_offsets.load((vertex, 1))),
    ):
        code = cutlass.Int32(incidence.load(at))
        if cutlass.const_expr(len(factors_views) > 0):
            assert len(factors_views) > 0 and h is not None and (tri_count is not None)
            factor_add(
                factors_views[0],
                code // 4,
                code % 4,
                code % 4,
                h,
                tri_count,
                True,
                reinforced,
            )
        for axis in cutlass.range_constexpr(3):
            total[axis] += cutlass.Float32(
                forces.load((code % 4 * 3 + axis, code // 4))
            )


@common_kernel
@cute.jit
def joint_affine_cross(
    rows: GMemRead[I32],
    metadata: MetadataRead,
    coefficients: GMemReadWrite[F32],
    soft: int | Integer,
    body_mode: GMemRead[I32],
    body_basis: GMemRead[F32],
    joint_offsets: GMemRead[I32],
    joint_entries: GMemRead[I32],
    joint_ids: GMemRead[I32],
    joint_cross: GMemRead[F32],
    body: int | Integer,
    thread: int | Integer,
) -> None:
    """Transform each joint cross block once, in shared memory, before contacts."""
    work = cutlass.utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_ordered_layout((12, 12), order=(1, 0)), 4
    )
    for at in cutlass.range(
        cutlass.Int32(joint_offsets.load(body)),
        cutlass.Int32(joint_offsets.load(body + 1)),
    ):
        entry = cutlass.Int32(joint_entries.load(at))
        joint, side = (entry // 2, entry % 2)
        peer = cutlass.Int32(joint_ids.load((joint, 1 - side)))
        peer_dynamic = cutlass.Boolean(False)
        if peer > body:
            peer_dynamic = (
                cutlass.Int32(body_mode.load(body)) == 0
                and cutlass.Int32(body_mode.load(peer)) == 0
            )
        if peer_dynamic:
            with CrossWorkspace(CrossSpec(), work) as ws:
                with ws.produce_stage() as dst:
                    if thread < 144:
                        a, b = (thread // 12, thread % 12)
                        value = cutlass.Float32(0.0)
                        for k in cutlass.range_constexpr(12):
                            value += cutlass.Float32(
                                joint_cross.load((0, joint, a, k))
                            ) * cutlass.Float32(body_basis.load((0, peer, k, b)))
                        dst.store(value, (a, b))
                cute.arch.sync_threads()
                with ws.consume_stage() as src:
                    if thread < 144:
                        a, b = (thread // 12, thread % 12)
                        value = cutlass.Float32(0.0)
                        for k in cutlass.range_constexpr(12):
                            value += cutlass.Float32(
                                body_basis.load((0, body, k, a))
                            ) * src.as_read_view().load((k, b))
                        node, column = (
                            soft + 4 * body + a // 3,
                            soft + 4 * peer + b // 3,
                        )
                        destination = find_column(
                            metadata,
                            cutlass.Int32(rows.load(4 * node)),
                            cutlass.Int32(rows.load(4 * node + 1)),
                            column,
                        )
                        coefficients.store(
                            coefficients.load(
                                (cutlass.Int32(metadata.load((destination, 1))) >> 2)
                                + a % 3 * 3
                                + b % 3
                            )
                            + value,
                            (cutlass.Int32(metadata.load((destination, 1))) >> 2)
                            + a % 3 * 3
                            + b % 3,
                        )
                cute.arch.sync_threads()


@common_kernel
@cute.jit
def material_pair_sum(
    factors: GMemRead[F32],
    contributions: GMemRead[I32],
    sources: GMemRead[I32],
    task: int | Integer,
    h: CuteTensorLike,
    tri_count: int | Integer,
    tetrahedral: Constexpr[bool],
    reinforced: Constexpr[bool],
    lane: int | Integer,
    width: Constexpr[int],
) -> None:
    begin = cutlass.Int32(contributions.load((task, 0)))
    end = cutlass.Int32(contributions.load((task, 1)))
    for at in cutlass.range(begin + lane, end, width):
        code = cutlass.Int32(sources.load(at))
        factor_add(
            factors,
            code // 16,
            code % 16 // 4,
            code % 4,
            h,
            tri_count,
            tetrahedral,
            reinforced,
        )


@common_kernel
@cute.jit
def retire_rows(
    contact_sources: Addressable,
    status: Addressable,
    control: Addressable,
    order_rank: Addressable,
    previous: Addressable,
    seen: Addressable,
    free: Addressable,
    free_count: Addressable,
    ids: Addressable,
) -> None:
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    # Slot 4 survives the contact pass reset. Consume it once, before
    # order and prefix, without restarting the history epoch.
    if block == 0 and thread == 0 and cute.size(control, mode=[1]) > 4:
        control_active = control[0, 4] != 0
        if control_active:
            cute.arch.atomic_or(control.iterator + 3, cutlass.Int32(1))
            control[0, 4] = cutlass.Int32(0)
    for row in cutlass.range(
        block * 128 + thread,
        cutlass.Int32(control[0, 1]),
        cute.arch.grid_dim()[0] * 128,
    ):
        slot = cutlass.Int32(previous[0, row])
        if cutlass.Int32(seen[0, slot]) != cutlass.Int32(control[0, 0]):
            rekey = cutlass.Int32(seen[0, slot]) == -cutlass.Int32(control[0, 0])
            for corner in cutlass.range_constexpr(4):
                at = cutlass.Int32(order_rank[0, 4 * slot + corner])
                if at >= 0:
                    contact_sources[0, at] = -1
                order_rank[0, 4 * slot + corner] = -1
            if rekey:
                seen[0, slot] = cutlass.Int32(control[0, 0])
            else:
                at = cute.arch.atomic_add(free_count.iterator, cutlass.Int32(1))
                if at < cute.size(ids, mode=[2]):
                    free[0, at] = slot
                else:
                    cute.arch.atomic_or(
                        status.iterator
                        + (0) * cutlass.Int32(cute.get(status.stride, mode=[0]))
                        + (2) * 1,
                        cutlass.Int32(1),
                    )
            cute.arch.atomic_or(
                control.iterator
                + (0) * cutlass.Int32(cute.get(control.stride, mode=[0]))
                + (3) * 1,
                cutlass.Int32(1),
            )


@common_kernel
@cute.jit
def retire_rows_typed(
    contact_sources: GMemWrite[I32],
    control: GMemReadWrite[I32],
    order_rank: GMemReadWrite[I32],
    previous: GMemRead[I32],
    seen: GMemReadWrite[I32],
    free: GMemWrite[I32],
    status: GMemWrite[I32],
    free_count: GMemRead[I32],
    control_flag: RetirementControl,
    control_width: Int32,
    id_capacity: Int32,
) -> None:
    block = cute.arch.block_idx()[0]
    thread = cute.arch.thread_idx()[0]
    if block == 0 and thread == 0 and control_width > 4:
        control_active = control.load((0, 4)) != 0
        if control_active:
            control_flag.mark_changed()
            control.store(cutlass.Int32(0), (0, 4))
    for row in cutlass.range(
        block * 128 + thread,
        cutlass.Int32(control.load((0, 1))),
        cute.arch.grid_dim()[0] * 128,
    ):
        slot = cutlass.Int32(previous.load((0, row)))
        if cutlass.Int32(seen.load((0, slot))) != cutlass.Int32(control.load((0, 0))):
            rekey = cutlass.Int32(seen.load((0, slot))) == -cutlass.Int32(
                control.load((0, 0))
            )
            for corner in cutlass.range_constexpr(4):
                at = cutlass.Int32(order_rank.load((0, 4 * slot + corner)))
                if at >= 0:
                    contact_sources.store(-1, (0, at))
                order_rank.store(-1, (0, 4 * slot + corner))
            if rekey:
                seen.store(cutlass.Int32(control.load((0, 0))), (0, slot))
            else:
                at = free_count.load(0)
                if at < id_capacity:
                    free.store(slot, (0, at))
                else:
                    status.store(cutlass.Int32(1), 2)
            control_flag.mark_changed()
