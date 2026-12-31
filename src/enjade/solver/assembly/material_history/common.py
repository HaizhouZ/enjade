"""Material history geometry and return-map primitives."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float32, Int32
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteTensorLike

from enjade.backend.math.common import cross, determinant, dot
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field


@common_kernel
@cute.jit
def prior_membrane_metric(
    I: GMemRead[I32], F: GMemReadWrite[F32], e: Int32, w: Int32, metric: CuteTensorLike
) -> None:
    assert I is not None
    assert F is not None
    p0, p1 = local_arrays(2)
    a = cutlass.Int32(
        I.load((w, cutlass.Int32(I.load((w, Field.tri_indices))) + 3 * e))
    )
    b = cutlass.Int32(
        I.load((w, cutlass.Int32(I.load((w, Field.tri_indices))) + 3 * e + 1))
    )
    c = cutlass.Int32(
        I.load((w, cutlass.Int32(I.load((w, Field.tri_indices))) + 3 * e + 2))
    )
    for k in cutlass.range_constexpr(3):
        e0 = cutlass.Float32(
            F.load((w, cutlass.Int32(I.load((w, Field.old_q))) + 3 * b + k))
        ) - cutlass.Float32(
            F.load((w, cutlass.Int32(I.load((w, Field.old_q))) + 3 * a + k))
        )
        e1 = cutlass.Float32(
            F.load((w, cutlass.Int32(I.load((w, Field.old_q))) + 3 * c + k))
        ) - cutlass.Float32(
            F.load((w, cutlass.Int32(I.load((w, Field.old_q))) + 3 * a + k))
        )
        p0[k] = e0 * cutlass.Float32(
            F.load((w, cutlass.Int32(I.load((w, Field.tri_poses))) + 4 * e))
        ) + e1 * cutlass.Float32(
            F.load((w, cutlass.Int32(I.load((w, Field.tri_poses))) + 4 * e + 2))
        )
        p1[k] = e0 * cutlass.Float32(
            F.load((w, cutlass.Int32(I.load((w, Field.tri_poses))) + 4 * e + 1))
        ) + e1 * cutlass.Float32(
            F.load((w, cutlass.Int32(I.load((w, Field.tri_poses))) + 4 * e + 3))
        )
    metric[0] = dot(p0, p0)
    metric[1] = dot(p0, p1)
    metric[2] = dot(p1, p1)


@common_kernel
@cute.jit
def prior_bending_old(
    I: GMemRead[I32],
    F: GMemReadWrite[F32],
    e: Int32,
    w: Int32,
    theta: CuteTensorLike,
    valid: CuteTensorLike,
) -> None:
    "Physical previous-state dihedral angle."
    assert I is not None
    assert F is not None
    x = cute.make_rmem_tensor(
        cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32
    )
    a, b, c, d, edge, n1, n2, eh, cr = local_arrays(9)
    valid[0] = 0
    theta[0] = 0.0
    for i in cutlass.range_constexpr(4):
        for j in cutlass.range_constexpr(3):
            v = cutlass.Int32(
                I.load((w, cutlass.Int32(I.load((w, Field.edge_indices))) + 4 * e + i))
            )
            x[i, j] = cutlass.Float32(
                F.load((w, cutlass.Int32(I.load((w, Field.old_q))) + 3 * v + j))
            )
    for k in cutlass.range_constexpr(3):
        a[k] = x[2, k] - x[0, k]
        b[k] = x[3, k] - x[0, k]
        c[k] = x[3, k] - x[1, k]
        d[k] = x[2, k] - x[1, k]
        edge[k] = x[3, k] - x[2, k]
    cross(a, b, n1)
    cross(c, d, n2)
    l1 = cute.math.sqrt(dot(n1, n1))
    l2 = cute.math.sqrt(dot(n2, n2))
    le = cute.math.sqrt(dot(edge, edge))
    if (
        l1
        >= 1e-06
        * cutlass.Float32(F.load((w, cutlass.Int32(I.load((w, Field.length_scale))))))
        * cutlass.Float32(F.load((w, cutlass.Int32(I.load((w, Field.length_scale))))))
        and l2
        >= 1e-06
        * cutlass.Float32(F.load((w, cutlass.Int32(I.load((w, Field.length_scale))))))
        * cutlass.Float32(F.load((w, cutlass.Int32(I.load((w, Field.length_scale))))))
        and (
            le
            >= 1e-06
            * cutlass.Float32(
                F.load((w, cutlass.Int32(I.load((w, Field.length_scale)))))
            )
        )
    ):
        valid[0] = 1
        for k in cutlass.range_constexpr(3):
            n1[k] *= 1.0 / l1
            n2[k] *= 1.0 / l2
            eh[k] = edge[k] * (1.0 / le)
        cross(n1, n2, cr)
        sn = dot(cr, eh)
        cs = dot(n1, n2)
        theta[0] = cute.math.atan2(sn, cs)


@common_kernel
@cute.jit
def prior_bending_accepted(
    I: GMemRead[I32],
    F: GMemReadWrite[F32],
    e: Int32,
    w: Int32,
    theta: CuteTensorLike,
    valid: CuteTensorLike,
    accepted: GMemRead[F32],
) -> None:
    "Physical previous-state dihedral angle."
    assert I is not None
    assert F is not None
    x = cute.make_rmem_tensor(
        cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32
    )
    a, b, c, d, edge, n1, n2, eh, cr = local_arrays(9)
    valid[0] = 0
    theta[0] = 0.0
    for i in cutlass.range_constexpr(4):
        for j in cutlass.range_constexpr(3):
            v = cutlass.Int32(
                I.load((w, cutlass.Int32(I.load((w, Field.edge_indices))) + 4 * e + i))
            )
            x[i, j] = accepted.load((w, v, j))
    for k in cutlass.range_constexpr(3):
        a[k] = x[2, k] - x[0, k]
        b[k] = x[3, k] - x[0, k]
        c[k] = x[3, k] - x[1, k]
        d[k] = x[2, k] - x[1, k]
        edge[k] = x[3, k] - x[2, k]
    cross(a, b, n1)
    cross(c, d, n2)
    l1 = cute.math.sqrt(dot(n1, n1))
    l2 = cute.math.sqrt(dot(n2, n2))
    le = cute.math.sqrt(dot(edge, edge))
    if (
        l1
        >= 1e-06
        * cutlass.Float32(F.load((w, cutlass.Int32(I.load((w, Field.length_scale))))))
        * cutlass.Float32(F.load((w, cutlass.Int32(I.load((w, Field.length_scale))))))
        and l2
        >= 1e-06
        * cutlass.Float32(F.load((w, cutlass.Int32(I.load((w, Field.length_scale))))))
        * cutlass.Float32(F.load((w, cutlass.Int32(I.load((w, Field.length_scale))))))
        and (
            le
            >= 1e-06
            * cutlass.Float32(
                F.load((w, cutlass.Int32(I.load((w, Field.length_scale)))))
            )
        )
    ):
        valid[0] = 1
        for k in cutlass.range_constexpr(3):
            n1[k] *= 1.0 / l1
            n2[k] *= 1.0 / l2
            eh[k] = edge[k] * (1.0 / le)
        cross(n1, n2, cr)
        sn = dot(cr, eh)
        cs = dot(n1, n2)
        theta[0] = cute.math.atan2(sn, cs)


@common_kernel
@cute.jit
def checked_float(error: GMemWrite[I32], value: Float32) -> Float32:
    encoded = cutlass.Float32(value)
    if not cute.math.isfinite(encoded):
        error.store(cutlass.Int32(1), 0)
    return encoded


@common_kernel
@cute.jit
def eig3(A: CuteTensorLike, U: CuteTensorLike) -> None:
    for i in cutlass.range(3):
        for j in cutlass.range(3):
            U[i, j] = cutlass.Float32(i == j)
    for _sweep in cutlass.range(8):
        for pair in cutlass.range(3):
            p = 0 if pair < 2 else 1
            q = 1 if pair == 0 else 2
            if abs(A[p, q]) > 1e-07 * (1 + abs(A[p, p]) + abs(A[q, q])):
                theta = (A[q, q] - A[p, p]) / (2 * A[p, q])
                t = cute.math.copysign(
                    1.0 / (abs(theta) + cute.math.sqrt(1 + theta * theta)), theta
                )
                c = 1 / cute.math.sqrt(1 + t * t)
                s = t * c
                apq = A[p, q]
                A[p, p] -= t * apq
                A[q, q] += t * apq
                A[p, q] = cutlass.Float32(0)
                A[q, p] = cutlass.Float32(0)
                for k in cutlass.range(3):
                    if k != p and k != q:
                        ap = A[k, p]
                        aq = A[k, q]
                        A[k, p] = c * ap - s * aq
                        A[p, k] = A[k, p]
                        A[k, q] = s * ap + c * aq
                        A[q, k] = A[k, q]
                    up = U[k, p]
                    uq = U[k, q]
                    U[k, p] = c * up - s * uq
                    U[k, q] = s * up + c * uq


@common_kernel
@cute.jit
def j2_return(
    gram: CuteTensorLike,
    correction: CuteTensorLike,
    shear: Float32,
    yield_stress: Float32,
    hardening: Float32,
    alpha: GMemReadWrite[F32],
    original: Int32,
) -> bool | Boolean:
    mean = (gram[0, 0] + gram[1, 1] + gram[2, 2]) / 3
    norm = cutlass.Float32(0)
    for i in cutlass.range_constexpr(3):
        norm += (gram[i, i] - mean) * (gram[i, i] - mean)
    trial = shear * cute.math.sqrt(1.5 * norm)
    limit = yield_stress + hardening * cutlass.Float32(alpha.load(original))
    smallest = min(gram[0, 0], min(gram[1, 1], gram[2, 2]))
    yielded = trial > limit and smallest > 0
    if yielded:
        det = gram[0, 0] * gram[1, 1] * gram[2, 2]
        geometric = cute.math.exp(cute.math.log(det) / 3)
        gaps = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            gaps[i] = gram[i, i] - smallest
        largest = max(gaps[0], max(gaps[1], gaps[2]))
        product = gaps[0] * gaps[1] + gaps[1] * gaps[2] + gaps[2] * gaps[0]
        lo = limit / trial
        hi = cutlass.Float32(1)
        iters = cutlass.Int32(18 if hardening > 0 else 1)
        increment = cutlass.Float32(0)
        for _step in cutlass.range(iters):
            a = (lo + hi) * 0.5 if hardening > 0 else lo
            x = geometric
            if largest > 0:
                x = min(x, cute.math.sqrt(det / (a * largest)))
            if product > 0:
                x = min(x, det / (a * a * product))
            for _iteration in cutlass.range(6):
                u, v, w = (x + a * gaps[0], x + a * gaps[1], x + a * gaps[2])
                x -= (u * v * w - det) / (u * v + v * w + w * u)
            square = cutlass.Float32(0)
            for i in cutlass.range_constexpr(3):
                ratio = (x + a * gaps[i]) / gram[i, i]
                correction[i] = cute.math.sqrt(ratio) - 1.0
                logp = 0.5 * cute.math.log(ratio)
                square += logp * logp
            increment = cute.math.sqrt(2.0 / 3.0 * square)
            if a * trial < limit + hardening * increment:
                lo = a
            else:
                hi = a
        alpha.store(alpha.load(original) + increment, original)
    return yielded


@common_kernel
@cute.jit
def plastic_metric(
    dim: Constexpr[int],
    integers: GMemRead[I32],
    scalars: GMemReadWrite[F32],
    positions: GMemRead[F32],
    elements: GMemReadWrite[U32],
    row: Int32,
    original: Int32,
    threshold: Float32,
    fraction: Float32,
    alpha: GMemReadWrite[F32],
    yield_stress: Float32,
    hardening: Float32,
    along: Float32,
    across: Float32,
) -> None:
    pose = (
        cutlass.Int32(
            integers.load((0, Field.tri_poses if dim == 2 else Field.tet_poses))
        )
        + dim * dim * original
    )
    rest, deformation, gram, basis = local_arrays(4, (3, 3))
    origin = cutlass.Int32(elements.load((row, 0)))
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            rest[i, j] = cutlass.Float32(i == j)
            if cutlass.const_expr(i < dim and j < dim):
                rest[i, j] = scalars.load((0, pose + dim * i + j))
            deformation[i, j] = 0.0
    for k in cutlass.range_constexpr(dim):
        vertex = cutlass.Int32(elements.load((row, k + 1)))
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(dim):
                deformation[i, j] += (
                    positions.load((0, vertex, i)) - positions.load((0, origin, i))
                ) * rest[k, j]
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            gram[i, j] = cutlass.Float32(i == j and i >= dim)
            for k in cutlass.range_constexpr(3):
                gram[i, j] += deformation[k, i] * deformation[k, j]
    valid = cutlass.Float32(determinant(gram)) > 1e-12
    if cutlass.const_expr(dim == 3):
        valid = valid and cutlass.Float32(determinant(deformation)) > 0
    if valid and along >= 0:
        for j in cutlass.range_constexpr(2):
            limit = along if j == 0 else across
            eps = 0.5 * cute.math.log(max(gram[j, j], 1e-12))
            excess = eps - max(-limit, min(limit, eps))
            factor = cute.math.exp(-fraction * excess)
            for i in cutlass.range_constexpr(2):
                value = rest[i, j] * factor
                scalars.store(value, (0, pose + 2 * i + j))
                elements.store(value.bitcast(cutlass.Uint32), (row, 7 + 2 * i + j))
    elif valid:
        eig3(gram, basis)
        correction = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        yielded = cutlass.Boolean(False)
        if yield_stress > 0:
            props = (
                cutlass.Int32(integers.load((0, Field.tet_materials))) + 3 * original
            )
            yielded = j2_return(
                gram,
                correction,
                cutlass.Float32(scalars.load((0, props))),
                yield_stress,
                hardening,
                alpha,
                original,
            )
        else:
            for i in cutlass.range_constexpr(dim):
                strain = 0.5 * cute.math.log(max(gram[i, i], 1e-12))
                delta = strain - max(-threshold, min(threshold, strain))
                yielded = yielded or delta != 0
                correction[i] = cute.math.exp(-fraction * delta) - 1.0
        if yielded:
            for i in cutlass.range_constexpr(dim):
                for j in cutlass.range_constexpr(dim):
                    value = cutlass.Float32(rest[i, j])
                    for k in cutlass.range_constexpr(dim):
                        for a in cutlass.range_constexpr(dim):
                            value += (
                                rest[i, a] * basis[a, k] * correction[k] * basis[j, k]
                            )
                    scalars.store(value, (0, pose + dim * i + j))
                    if cutlass.const_expr(dim == 2):
                        elements.store(
                            value.bitcast(cutlass.Uint32), (row, 7 + dim * i + j)
                        )
