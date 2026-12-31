"""Local joint geometry shared by joint kernels."""

import cutlass
from cutlass import Float, Integer, cute
from cutlass.base_dsl.typing import Constexpr
from kCuteDSL.core import common_kernel
from kCuteDSL.types import CuteTensorLike

from enjade.backend.views.common import leading_slice, local_arrays
from enjade.core.layout.body_math.common import inverse_frame, quaternion_matrix


@common_kernel
@cute.jit
def affine_joint_geometry(
    states: CuteTensorLike,
    frames: CuteTensorLike,
    kind: int | Integer,
    length: float | Float,
    residual: CuteTensorLike,
    jacobian: CuteTensorLike,
    coordinate: CuteTensorLike,
    drive: CuteTensorLike,
    valid: CuteTensorLike,
    derivatives: Constexpr[bool],
) -> None:
    """Affine joint residuals and their exact 24-column derivatives.

    Frame rotations are model inputs. All current axes and points come from A.
    Slider coordinates use the inverse parent frame, not rigid dot products.
    """
    point = cute.make_rmem_tensor(
        cute.make_ordered_layout((2, 3), order=(1, 0)), cutlass.Float32
    )
    axes, local_axes = local_arrays(2, (2, 3, 3))
    inverse = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    d, relative = local_arrays(2)
    for side in cutlass.range_constexpr(2):
        q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        U = cute.make_rmem_tensor(
            cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
        )
        for i in cutlass.range_constexpr(4):
            q[i] = frames[side, 3 + i]
        quaternion_matrix(q, U)
        for i in cutlass.range_constexpr(3):
            point[side, i] = states[side, i]
            for j in cutlass.range_constexpr(3):
                point[side, i] += states[side, 3 + 3 * j + i] * frames[side, j]
                axes[side, i, j] = 0.0
                local_axes[side, i, j] = U[i, j]
                for k in cutlass.range_constexpr(3):
                    axes[side, i, j] += states[side, 3 + 3 * k + i] * U[k, j]
    inverse_frame(leading_slice(axes, 0), inverse, valid)
    for i in cutlass.range_constexpr(3):
        d[i] = point[1, i] - point[0, i]
    for i in cutlass.range_constexpr(3):
        relative[i] = 0.0
        for j in cutlass.range_constexpr(3):
            source = d[j]
            if kind == 1:
                source = axes[1, j, 0]
            relative[i] += inverse[i, j] * source
    for row in cutlass.range_constexpr(12):
        residual[row] = 0.0
    for i in cutlass.range_constexpr(3):
        if kind != 2:
            residual[i] = d[i]
        elif i < 2:
            residual[i] = relative[i]
        for j in cutlass.range_constexpr(3):
            if kind == 0 or kind == 2 or (kind == 1 and j == 2):
                residual[3 + 3 * j + i] = length * (axes[1, i, j] - axes[0, i, j])
    square = relative[0] * relative[0] + relative[1] * relative[1]
    coordinate[0] = 0.0
    if kind == 1:
        coordinate[0] = cute.math.atan2(relative[1], relative[0])
    elif kind == 2:
        coordinate[0] = relative[2]
    if kind == 1 and square < 1e-12:
        valid[0] = 0
    if cutlass.const_expr(derivatives):
        # Each active lane owns one column of the two affine bodies.
        a = cute.arch.thread_idx()[0]
        side, component = (a // 12, a % 12)
        part, axis = (component // 3, component % 3)
        weight = cutlass.Float32(1.0)
        if part != 0:
            weight = frames[side, max(0, part - 1)]
        sign = cutlass.Float32(1.0)
        if side == 0:
            sign = -1.0
        change = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            rhs = cutlass.Float32(0.0)
            if kind == 1:
                if side == 1 and part > 0:
                    rhs = local_axes[side, part - 1, 0]
            else:
                rhs = sign * weight
            if side == 0 and part > 0:
                for j in cutlass.range_constexpr(3):
                    rhs -= local_axes[0, part - 1, j] * relative[j]
            change[i] = inverse[i, axis] * rhs
        for row in cutlass.range_constexpr(12):
            jacobian[row, 0] = 0.0
        for i in cutlass.range_constexpr(3):
            if kind != 2:
                jacobian[i, 0] = sign * weight * cutlass.Float32(i == axis)
            elif i < 2:
                jacobian[i, 0] = change[i]
            for j in cutlass.range_constexpr(3):
                if (kind == 0 or kind == 2 or (kind == 1 and j == 2)) and part > 0:
                    jacobian[3 + 3 * j + i, 0] = (
                        length
                        * sign
                        * cutlass.Float32(i == axis)
                        * local_axes[side, part - 1, j]
                    )
        drive[0] = 0.0
        if kind == 1:
            drive[0] = (relative[0] * change[1] - relative[1] * change[0]) / max(
                square, 1e-12
            )
        elif kind == 2:
            drive[0] = change[2]
