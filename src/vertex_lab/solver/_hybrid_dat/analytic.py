"""Seven-mode final DAT for floating sphere/capsule trees on a horizontal ground plane."""

import cutlass
from cutlass import cute
import numpy as np
from vertex_lab.common.views import view
from vertex_lab.contact.dat_joint import motion

F = cutlass.Float64


@cute.kernel
def pack(a, t, m, points, body, cols, jv, jh, owners, vals, bounds, nj, nf, n):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < n:
        v = cute.make_rmem_tensor(cute.make_layout((14,)), F)
        for k in cutlass.range_constexpr(14):
            v[k] = F(0)
        h = F(0)
        if i < nj:
            owners[2 * i] = cols[14 * i]
            owners[2 * i + 1] = cols[14 * i + 7]
            h = jh[i]
            for k in cutlass.range_constexpr(14):
                v[k] = jv[14 * i + k]
        else:
            floor = i >= nj + nf
            r = (i - nj) // 6
            axis = (i - nj) // 2 % 3
            if floor:
                r = nf // 6 + i - nj - nf
                axis = 2
            b = body[r]
            owners[2 * i] = 7 * b
            owners[2 * i + 1] = 7 * b
            p = view(points, (4,), offset=4 * r)
            q = view(a, (12,), offset=12 * b)
            u = view(t, (12,), offset=12 * b)
            modes = view(m, (36,), offset=36 * b)
            sign = F(-1 if floor or (i - nj) % 2 == 1 else 1)
            for k in cutlass.range_constexpr(7):
                v[k] = sign * motion(q, u, modes, p, axis, k, True)
                h += v[k]
            h = max(F(0), h)
            if floor:
                # Bound the change in the support radius by the quadratic norm remainder.
                gap = F(q[2])
                norm = F(0)
                total = F(0)
                for j in cutlass.range_constexpr(3):
                    z = F(q[5 + 3 * j])
                    gap += z * p[j]
                    norm += z * z
                norm = cute.math.sqrt(norm)
                h = max(F(0), F(0.9) * (gap - p[3] * norm - F(8e-7)) - F(8e-7))
                for k in cutlass.range_constexpr(4):
                    mag = F(0)
                    for j in cutlass.range_constexpr(3):
                        z = modes[9 * k + 6 + j]
                        mag += z * z
                    total += cute.math.sqrt(mag)
                for k in cutlass.range_constexpr(4):
                    mag, dot = F(0), F(0)
                    for j in cutlass.range_constexpr(3):
                        z = modes[9 * k + 6 + j]
                        mag += z * z
                        dot += z * F(q[5 + 3 * j])
                    v[3 + k] += (
                        p[3] * (dot + F(0.5) * total * cute.math.sqrt(mag)) / norm
                    )
        scale, top = h, F(0)
        for k in cutlass.range_constexpr(14):
            scale = max(scale, abs(v[k]))
            top += max(F(0), v[k])
        bounds[i] = h / scale if top > h else F(0)
        for k in cutlass.range_constexpr(14):
            vals[k * n + i] = v[k] / scale if top > h else F(0)


def bind_spatial(solver, model, cache, record_stats):
    from vertex_lab.solver._hybrid_dat import joint_tables, model_metadata
    from vertex_lab.contact import dat_joint as dk
    from vertex_lab.contact.dat_rows import bind_admission
    from vertex_lab.common import runtime as gpu
    from functools import partial
    from copy import copy

    j = solver.joint_acceptance
    desc, frames, cols = joint_tables(model_metadata(model))
    ps = []
    bs = []
    for i, b in enumerate(model.bodies):
        for x in b.points:
            ps.append([*x, 0.0])
            bs.append(i)
    nf = len(ps) * 6
    for i, b in enumerate(model.bodies):
        for shape in b.primitives:
            c = shape.translation
            sz = shape.size
            for s in [-1, 1] if len(sz) == 2 else [0]:
                ps.append([*(c + s * sz[-1] * shape.rotation[:, 2]), sz[0]])
                bs.append(i)
    nj = len(cols)
    n = nj + nf + len(ps) - nf // 6
    nb = len(model.bodies)

    def arr(x, d="d"):
        return gpu.tensor(np.asarray(x, d))

    def dp(k):
        return gpu.empty(k, dtype="float64")

    bind = partial(dk.bind_program, cache=cache)
    I = cutlass.Int32
    a, t = j.rigid.anchor, j.rigid.trial
    st = j.integration.status
    m, jv, jh = dp(nb * 36), dp(nj * 14), dp(nj)
    owners, vals, rhs = gpu.empty(2 * n, dtype="int32"), dp(14 * n), dp(n)
    count = arr([n], "i")
    source = gpu.zeros(14 * nb + 9)
    source[: 7 * nb].fill_(1.0)
    source[7 * nb + 9 :].fill_(1.0)
    x = gpu.zeros(7 * nb)
    caps = arr(np.ones(7 * nb))
    device, solve = bind_admission(owners, vals, rhs, count, source, x, st, 8e-7, bind)
    steps = [
        bind(dk.decompose_velocity, a, t, I(nb), m, st, blocks=(nb + 3) // 4),
        bind(
            dk.joint_rows,
            a,
            t,
            m,
            arr(desc, "i"),
            arr(frames),
            st,
            jv,
            jh,
            blocks=len(desc),
        ),
        bind(
            pack,
            a,
            t,
            m,
            arr(ps),
            arr(bs, "i"),
            arr(cols, "i"),
            jv,
            jh,
            owners,
            vals,
            rhs,
            I(nj),
            I(nf),
            I(n),
            blocks=(n + 127) // 128,
        ),
        solve,
        bind(
            dk.accept_spatial_motion,
            x,
            caps,
            a,
            t,
            m,
            j.integration.displacement,
            I(0),
            I(nb),
            st,
            j.integration.displacement,
            j.integration.factors,
            a,
            blocks=(nb * 12 + 127) // 128,
        ),
    ]
    final = copy(solver)
    jj = copy(j)
    final.joint_acceptance = jj

    def coupled():
        for step in steps:
            step()

    jj.solve = coupled
    jj.call_publish = lambda: None
    solver.final_accept = final.accept
    def report():
        result = dict(final_columns=nb * 7, intermediate_block_jacobi_sweeps=j.rounds,
                      lp_coordinates="unit")
        if record_stats:
            result.update(final_rows=n, final_dual=device.stats.numpy().tolist())
        return result
    return report
