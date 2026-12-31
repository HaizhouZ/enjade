"""Map a solved point increment to physical displacement for recovery."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.math.spec import LocalTensor
from enjade.core.fields.spec import Field
from enjade.core.geometry.response.common import affine_point_jacobian


@common_kernel
@cute.jit
def point_step(
    world: int | Integer,
    vertex: int | Integer,
    point: CuteTensorLike,
    material: CuteTensorLike,
    dofs: Constexpr[int],
    out: LocalTensor,
    integers: GMemRead[I32],
    soft: int | Integer,
    displacement: GMemRead[F32],
    body_mode: GMemRead[I32] | None,
    body_trial: GMemRead[F32] | None,
    body_basis: GMemRead[F32] | None,
) -> None:
    out.fill(0.0)
    if vertex < soft:
        for k in cutlass.range_constexpr(3):
            out[k] = cutlass.Float32(displacement.load((vertex, k, world)))
    elif cutlass.const_expr(dofs != 0):
        assert body_mode is not None and body_trial is not None
        body = cutlass.Int32(
            integers.load(
                (
                    world,
                    cutlass.Int32(integers.load((world, Field.vertex_body))) + vertex,
                )
            )
        )
        if cutlass.Int32(body_mode.load(body)) == 0:
            if cutlass.const_expr(dofs == 12):
                assert body_basis is not None
                for k in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(12):
                        coefficient = affine_point_jacobian(
                            body_basis, world, body, material, k, j
                        )
                        out[k] += coefficient * displacement.load(
                            (soft + 4 * body + j // 3, j % 3, world)
                        )
            else:
                for k in cutlass.range_constexpr(3):
                    a, b = (k + 1) % 3, (k + 2) % 3
                    out[k] = (
                        cutlass.Float32(displacement.load((soft + 2 * body, k, world)))
                        + cutlass.Float32(
                            displacement.load((soft + 2 * body + 1, a, world))
                        )
                        * (point[b] - body_trial.load((world, body, b)))
                        - cutlass.Float32(
                            displacement.load((soft + 2 * body + 1, b, world))
                        )
                        * (point[a] - body_trial.load((world, body, a)))
                    )
