"""Rod topology helpers."""

from typing import Protocol, runtime_checkable

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Integer
from cutlass.cute import Float64 as F
from cutlass.cute import Int32 as I
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F64, I32, CuteTensorLike

from enjade.backend.math.common import cross, dot
from enjade.backend.math.spec import LocalTensor


@common_kernel
@cute.jit
def strand_id(
    limits: GMemRead[F64], i: int | Integer, limits_extent0: int | Integer
) -> int | Integer:
    lo, hi = (cutlass.Int32(0), limits_extent0 // 3)
    while lo < hi:
        mid = (lo + hi) // 2
        if i >= cutlass.Int32(limits.load(3 * mid + 1)):
            lo = mid + 1
        else:
            hi = mid
    return lo


@runtime_checkable
class RodRead(Protocol):
    def load(self, coord: int | Integer) -> float | Float: ...


@runtime_checkable
class RodWrite(Protocol):
    def store(self, value: float | Float, coord: int | Integer) -> None: ...


@cute.extern(name="__nv_hypot", overloaded=False)
def rod_hypot(x: F, y: F) -> F: ...


@common_kernel
@cute.jit
def vec() -> LocalTensor:
    v = cute.make_rmem_tensor(cute.make_layout((3,)), F)
    v.fill(0)
    return v


@common_kernel
@cute.jit
def read(x: RodRead, start: int | Integer) -> LocalTensor:
    v = vec()
    for i in cutlass.range_constexpr(3):
        v[i] = F(x.load(start + i))
    return v


@common_kernel
@cute.jit
def write(x: RodWrite, start: int | Integer, v: CuteTensorLike) -> None:
    for i in cutlass.range_constexpr(3):
        x.store(F(v[i]), start + i)


@common_kernel
@cute.jit
def write32(x: RodWrite, start: int | Integer, v: CuteTensorLike) -> None:
    for i in cutlass.range_constexpr(3):
        x.store(cutlass.Float32(v[i]), start + i)


@common_kernel
@cute.jit
def mat() -> LocalTensor:
    return cute.make_rmem_tensor(cute.make_layout((3, 3)), F)


@common_kernel
@cute.jit
def rotation(x: RodRead, start: int | Integer) -> LocalTensor:
    r = mat()
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            r[i, j] = x.load(start + 3 * i + j)
    return r


@common_kernel
@cute.jit
def write_rotation(x: RodWrite, start: int | Integer, r: CuteTensorLike) -> None:
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            x.store(r[i, j], start + 3 * i + j)


@common_kernel
@cute.jit
def scale_vec(a: CuteTensorLike, s: float | Float) -> LocalTensor:
    v = vec()
    for j in cutlass.range_constexpr(3):
        v[j] = a[j] * s
    return v


@common_kernel
@cute.jit
def add(a: CuteTensorLike, b: CuteTensorLike, sign: Constexpr[int] = 1) -> LocalTensor:
    v = vec()
    for j in cutlass.range_constexpr(3):
        v[j] = a[j] + sign * b[j]
    return v


@common_kernel
@cute.jit
def cross_vec(a: CuteTensorLike, b: CuteTensorLike) -> LocalTensor:
    v = vec()
    cross(a, b, v)
    return v


@common_kernel
@cute.jit
def mag(a: CuteTensorLike) -> float | Float:
    return cute.math.sqrt(dot(a, a))


@common_kernel
@cute.jit
def unit(a: CuteTensorLike) -> LocalTensor:
    return scale_vec(a, F(1) / max(F(1e-30), mag(a)))


@common_kernel
@cute.jit
def transpose(a: CuteTensorLike) -> LocalTensor:
    r = mat()
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            r[i, j] = a[j, i]
    return r


@common_kernel
@cute.jit
def mv(a: CuteTensorLike, b: CuteTensorLike) -> LocalTensor:
    v = vec()
    for i in cutlass.range_constexpr(3):
        v[i] = a[i, 0] * b[0] + a[i, 1] * b[1] + a[i, 2] * b[2]
    return v


@common_kernel
@cute.jit
def mm(a: CuteTensorLike, b: CuteTensorLike) -> LocalTensor:
    r = mat()
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            r[i, j] = a[i, 0] * b[0, j] + a[i, 1] * b[1, j] + a[i, 2] * b[2, j]
    return r


@common_kernel
@cute.jit
def hat(w: CuteTensorLike) -> LocalTensor:
    r = mat()
    for i in cutlass.range_constexpr(3):
        r[i, i] = F(0)
        r[i, (i + 1) % 3] = -w[(i + 2) % 3]
        r[i, (i + 2) % 3] = w[(i + 1) % 3]
    return r


@common_kernel
@cute.jit
def rodrigues(
    w: CuteTensorLike, first: float | Float, second: float | Float
) -> LocalTensor:
    skew = hat(w)
    sq = mm(skew, skew)
    r = mat()
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            r[i, j] = F(int(i == j)) + skew[i, j] * first + sq[i, j] * second
    return r


@common_kernel
@cute.jit
def expmap(w: CuteTensorLike) -> LocalTensor:
    t = mag(w)
    a, b = (F(1), F(0.5))
    if t >= F(1e-07):
        a = cute.math.sin(t) / t
        b = (F(1) - cute.math.cos(t)) / (t * t)
    return rodrigues(w, a, b)


@common_kernel
@cute.jit
def logmap(r: CuteTensorLike, status: GMemWrite[I32]) -> LocalTensor:
    v = vec()
    for i in cutlass.range_constexpr(3):
        j, k = ((i + 1) % 3, (i + 2) % 3)
        v[i] = (r[k, j] - r[j, k]) * 0.5
    s = mag(v)
    t = cute.math.atan2(s, (r[0, 0] + r[1, 1] + r[2, 2] - 1.0) * 0.5)
    if t > F(3.14159) or not cute.math.isfinite(t):
        status.store(I(1), 0)
    return scale_vec(v, F(1) if s < F(1e-12) else t / s)


@common_kernel
@cute.jit
def jinv(w: CuteTensorLike) -> LocalTensor:
    t = mag(w)
    b = F(1.0 / 12.0) + t * t / 720.0
    if t >= F(0.001):
        b = (1.0 - 0.5 * t / cute.math.tan(0.5 * t)) / (t * t)
    return rodrigues(w, F(-0.5), b)


@common_kernel
@cute.jit
def segment(
    trial: RodRead, e: int | Integer, status: GMemWrite[I32]
) -> tuple[LocalTensor, LocalTensor, LocalTensor, LocalTensor]:
    left = rotation(trial, 18 * e + 3)
    right = rotation(trial, 18 * e + 21)
    v = add(read(trial, 18 * e + 18), read(trial, 18 * e), -1)
    u = logmap(mm(transpose(left), right), status)
    mid = transpose(mm(left, expmap(scale_vec(u, 0.5))))
    return (left, v, u, mid)


@common_kernel
@cute.jit
def edge(
    col: CuteTensorLike,
    trial: RodRead,
    props: RodRead,
    rest: RodRead,
    status: GMemWrite[I32],
    i: int | Integer,
    e: int | Integer,
    side: int | Integer,
    lane: int | Integer,
    length: float | Float,
) -> None:
    left, v, u, mid = segment(trial, e, status)
    s = mm(mid, hat(v))
    g = mm(jinv(u), transpose(left))
    t = mag(u)
    scale = F(-0.125) if t < F(1e-07) else -0.5 * cute.math.tan(0.25 * t) / t
    h = hat(mv(left, u))
    other = mat()
    for j in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            eye = F(int(j == k))
            h[j, k] = 0.5 * eye + h[j, k] * scale
            other[j, k] = eye - h[j, k]
    sh, alt = (mm(s, h), mm(s, other))
    shear = add(mv(mid, v), scale_vec(read(rest, 6 * e), length), -1)
    bend = add(u, scale_vec(read(rest, 6 * e + 3), length), -1)
    active = lane < 6 or (
        lane // 6 == side + 1 and props.load(15 * (2 * e + 1 - i) + 5) == 0
    )
    right_end = side == 0 if lane < 6 else side == 1
    sign = F(1) if right_end else F(-1)
    mode = lane % 6
    for k in cutlass.range_constexpr(3):
        js, jb = (F(0), F(0))
        for c in cutlass.range_constexpr(3):
            if mode == c:
                js = sign * mid[k, c]
            if mode == c + 3:
                js = sh[k, c] if right_end else alt[k, c]
                jb = sign * g[k, c]
        ds = -shear[k] if lane == 18 else js if active else F(0)
        db = -bend[k] if lane == 18 else jb if active else F(0)
        ds = ds * props.load(15 * i + 6 + k) / length
        db = db * props.load(15 * i + 9 + k) / length
        for j in cutlass.range_constexpr(6):
            col[j] += cute.arch.shuffle_sync(js, j) * ds
            if cutlass.const_expr(j >= 3):
                col[j] += cute.arch.shuffle_sync(jb, j) * db


@common_kernel
@cute.jit
def frame(
    i: int | Integer,
    k: int | Integer,
    ring: RodRead,
    q: RodRead,
    delta: RodRead,
    offset: int | Integer,
    status: GMemWrite[I32],
    moved: Constexpr[bool],
) -> tuple[LocalTensor, LocalTensor]:
    a, b, center = (vec(), vec(), vec())
    for t in cutlass.range(k):
        j = k * i + t
        v = read(q, 3 * (offset + j))
        if cutlass.const_expr(moved):
            v = add(v, read(delta, 3 * (offset + j)))
        for axis in cutlass.range_constexpr(3):
            center[axis] += v[axis]
            a[axis] += v[axis] * ring.load(3 * j)
            b[axis] += v[axis] * ring.load(3 * j + 1)
    c = unit(cross_vec(a, b))
    u = unit(add(a, cross_vec(b, c)))
    v = cross_vec(c, u)
    if mag(v) < F(0.99):
        status.store(I(32), 2 if cutlass.const_expr(moved) else 0)
    rot = mat()
    for j in cutlass.range_constexpr(3):
        rot[j, 0] = u[j]
        rot[j, 1] = v[j]
        rot[j, 2] = c[j]
    return (scale_vec(center, F(1) / F(k)), rot)
