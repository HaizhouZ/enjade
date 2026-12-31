"""Typed vector views for fluid–solid feedback."""

from cutlass.cute import Integer, TensorSSA
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteTensorLike

from enjade.backend.math.common import dot
from enjade.core.operators._stflip_math.common import vec


@common_kernel
@cute.jit
def read3(data: GMemRead[F32] | GMemReadWrite[F32], i: int | Integer) -> TensorSSA:
    return vec(data.load(3 * i), data.load(3 * i + 1), data.load(3 * i + 2))


@common_kernel
@cute.jit
def write3(
    data: GMemWrite[F32] | GMemReadWrite[F32], i: int | Integer, x: TensorSSA
) -> None:
    for k in cutlass.range_constexpr(3):
        data.store(x[k], 3 * i + k)


from cutlass.cute import Float

from enjade.backend.views.common import local_arrays
from enjade.core.operators.mpm_stencil.common import lattice
from enjade.interactions.fluid_solid.coupling_ops.components import AtomicMomentum


@common_kernel
@cute.jit
def spin(
    G: AtomicMomentum,
    x: GMemRead[F32],
    p: int | Integer,
    mass: GMemRead[F32],
    nodes: int | Integer,
    h: float | Float,
    torque: TensorSSA,
) -> None:
    (phase, point) = local_arrays(2)
    for k in cutlass.range_constexpr(3):
        point[k] = x.load(3 * p + k)
    lattice(point, nodes - 1, h, 0.5, phase)
    for k in cutlass.range_constexpr(3):
        u, v = (k + 1) % 3, (k + 2) % 3
        inertia = 0.5 + phase[u] * (1.0 - phase[u]) + phase[v] * (1.0 - phase[v])
        omega = torque[k] / (mass.load(p) * h * h * inertia)
        G.add_scalar(9 * p + 3 * v + u, omega)
        G.add_scalar(9 * p + 3 * u + v, -omega)


from cutlass.cute import Float64
from kCuteDSL.types import F64

from enjade.interactions.fluid_solid.coupling_ops.workspace import CouplingWorkspace


@common_kernel
@cute.jit
def read64(data: GMemRead[F64] | GMemReadWrite[F64], i: int | Integer) -> TensorSSA:
    return vec(
        data.load(3 * i), data.load(3 * i + 1), data.load(3 * i + 2), cutlass.Float64
    )


@common_kernel
@cute.jit
def write64(
    data: GMemWrite[F64] | GMemReadWrite[F64], i: int | Integer, x: TensorSSA
) -> None:
    for k in cutlass.range_constexpr(3):
        data.store(x[k], 3 * i + k)


@common_kernel
@cute.jit
def sum64(v: Float64, workspace: CouplingWorkspace) -> Float64:
    for k in cutlass.range_constexpr(5):
        v += cute.arch.shuffle_sync_down(v, 16 >> k)
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    cute.arch.sync_threads()
    with workspace.produce_stage() as dst:
        if lane == 0:
            dst.store(v, tid // 32)
    cute.arch.sync_threads()
    with workspace.consume_stage() as src:
        v = src.as_read_view().load(lane) if lane < 8 else cutlass.Float64(0)
    for k in cutlass.range_constexpr(3):
        v += cute.arch.shuffle_sync_down(v, 4 >> k)
    return cute.arch.shuffle_sync(v, 0)


@common_kernel
@cute.jit
def sum3(v: TensorSSA, workspace: CouplingWorkspace) -> TensorSSA:
    return vec(
        sum64(v[0], workspace),
        sum64(v[1], workspace),
        sum64(v[2], workspace),
        cutlass.Float64,
    )


@common_kernel
@cute.jit
def inertia_solve(matrix: CuteTensorLike, rhs: TensorSSA) -> TensorSSA:
    axes = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float64)
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            axes[i, j] = cutlass.Float64(i == j)
    for _ in range(8):
        for p in cutlass.range_constexpr(3):
            q, r = ((p + 1) % 3, (p + 2) % 3)
            if abs(matrix[p, q]) > cutlass.Float64(1e-15) * (
                matrix[p, p] + matrix[q, q]
            ):
                tau = 0.5 * (matrix[q, q] - matrix[p, p]) / matrix[p, q]
                t = cute.math.copysign(cutlass.Float64(1), tau) / (
                    abs(tau) + cute.math.sqrt(1.0 + tau * tau)
                )
                c = cute.math.rsqrt(1.0 + t * t)
                s = t * c
                matrix[p, p] -= t * matrix[p, q]
                matrix[q, q] += t * matrix[p, q]
                matrix[p, q] = cutlass.Float64(0)
                matrix[q, p] = cutlass.Float64(0)
                a, b = (matrix[p, r], matrix[q, r])
                matrix[p, r], matrix[r, p] = (c * a - s * b, c * a - s * b)
                matrix[q, r], matrix[r, q] = (s * a + c * b, s * a + c * b)
                for k in cutlass.range_constexpr(3):
                    u, v = (axes[p, k], axes[q, k])
                    axes[p, k], axes[q, k] = (u * c - v * s, u * s + v * c)
    x = vec(0, 0, 0, cutlass.Float64)
    threshold = cutlass.Float64(1e-07) * max(
        matrix[0, 0], max(matrix[1, 1], matrix[2, 2])
    )
    for k in cutlass.range_constexpr(3):
        axis = vec(axes[k, 0], axes[k, 1], axes[k, 2], cutlass.Float64)
        projected = dot(axis, rhs)
        scale = (
            projected / matrix[k, k] if matrix[k, k] > threshold else cutlass.Float64(0)
        )
        x = x + axis * scale
    return x
