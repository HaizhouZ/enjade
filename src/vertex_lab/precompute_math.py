"""Compact real-algebra identities; isolated experiment, full FP32 accumulation."""

import tilelang.language.common as T
from .tile_math import outer, dot, streamed_compact_bend_geometry


def sym_index(i, j, d):
    a, b = T.min(i, j), T.max(i, j)
    return a * d - a * (a - 1) // 2 + b - a


@T.macro
def compact_fem(dim, x, order, R, base, flags, force, h):
    ns = dim * (dim + 1) // 2
    E = T.alloc_local((3, dim), "float32")
    W = T.alloc_local((dim, dim), "float32")
    B = T.alloc_local((dim, dim), "float32")
    s = T.alloc_local((dim,), "float32")
    u = T.alloc_local((dim,), "float32")
    bs = T.alloc_local((dim,), "float32")
    r = T.alloc_local((3,), "float32")
    ew = T.alloc_local((3, dim), "float32")
    etr = T.alloc_local((dim,), "float32")
    if flags & 1:
        for a in T.unroll(dim):
            s[a] = T.float32(order == a + 1) - T.float32(order == 0)
            for k in T.unroll(3):
                E[k, a] = x[a + 1, k] - x[0, k]
            for b in T.unroll(dim):
                W[a, b] = 0.0
                if flags & 2:
                    W[a, b] = R[base + sym_index(a, b, dim)]
                B[a, b] = R[base + ns + sym_index(a, b, dim)]
        for a in T.unroll(dim):
            bs[a] = 0.0
            u[a] = 0.0
            for b in T.unroll(dim):
                bs[a] += B[a, b] * s[b]
                u[a] += W[a, b] * s[b]
        for k in T.unroll(3):
            for a in T.unroll(dim):
                force[k] -= E[k, a] * bs[a]
        if flags & 2:
            sws = T.alloc_var("float32", init=0.0)
            for a in T.unroll(dim):
                sws += s[a] * u[a]
            for k in T.unroll(3):
                r[k] = 0.0
                for a in T.unroll(dim):
                    r[k] += E[k, a] * u[a]
                    ew[k, a] = 0.0
                    for b in T.unroll(dim):
                        ew[k, a] += E[k, b] * W[b, a]
            for a in T.unroll(dim):
                etr[a] = 0.0
                for k in T.unroll(3):
                    etr[a] += E[k, a] * r[k]
            for k in T.unroll(3):
                for a in T.unroll(dim):
                    force[k] -= ew[k, a] * etr[a]
                for j in T.unroll(3):
                    val = T.alloc_var("float32", init=0.0)
                    for a in T.unroll(dim):
                        val += ew[k, a] * E[j, a]
                    h[k, j] += sws * val + r[k] * r[j]
        if dim == 3:
            cof = T.alloc_local((3, 3), "float32")
            c = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                for a in T.unroll(3):
                    cof[k, a] = (
                        E[(k + 1) % 3, (a + 1) % 3] * E[(k + 2) % 3, (a + 2) % 3]
                        - E[(k + 1) % 3, (a + 2) % 3] * E[(k + 2) % 3, (a + 1) % 3]
                    )
                c[k] = cof[k, 0] * s[0] + cof[k, 1] * s[1] + cof[k, 2] * s[2]
            det = T.alloc_var(
                "float32",
                init=E[0, 0] * cof[0, 0] + E[0, 1] * cof[0, 1] + E[0, 2] * cof[0, 2],
            )
            a = T.alloc_var("float32", init=R[base + 12])
            q = T.alloc_var("float32", init=a * det - R[base + 13])
            for k in T.unroll(3):
                force[k] -= q * c[k]
            outer(h, c, c, a)
        else:
            aa = T.alloc_var("float32", init=0.0)
            ab = T.alloc_var("float32", init=0.0)
            bb = T.alloc_var("float32", init=0.0)
            for k in T.unroll(3):
                aa += E[k, 0] * E[k, 0]
                ab += E[k, 0] * E[k, 1]
                bb += E[k, 1] * E[k, 1]
            z = T.alloc_var("float32", init=R[base + 6])
            a = T.alloc_var("float32", init=R[base + 7])
            J = T.alloc_var(
                "float32", init=T.sqrt(T.max(z * (aa * bb - ab * ab), 1e-20))
            )
            q = T.alloc_var("float32", init=a * J - R[base + 8])
            rr = T.alloc_var("float32", init=T.max(0.0, q) / J)
            dj = T.alloc_local((3,), "float32")
            w = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                dj[k] = (z / J) * (
                    E[k, 0] * (bb * s[0] - ab * s[1])
                    + E[k, 1] * (aa * s[1] - ab * s[0])
                )
                w[k] = E[k, 1] * s[0] - E[k, 0] * s[1]
                force[k] -= q * dj[k]
            diag = T.alloc_var("float32", init=rr * z * dot(w, w))
            for k in T.unroll(3):
                h[k, k] += diag
            outer(h, dj, dj, a - rr)
            outer(h, w, w, -rr * z)


@T.macro
def compact_bending(x, order, R, base, flags, force, h):
    if flags & 1:
        grad = T.alloc_local((3,), "float32")
        theta = T.alloc_local((1,), "float32")
        valid = T.alloc_local((1,), "int32")
        streamed_compact_bend_geometry(x, order, grad, theta, valid)
        if valid[0] != 0:
            stiffness = T.alloc_var("float32", init=R[base])
            q = T.alloc_var("float32", init=stiffness * (theta[0] - R[base + 2]))
            for k in T.unroll(3):
                force[k] -= q * grad[k]
            outer(h, grad, grad, stiffness)
            if flags & 2:
                delta = T.alloc_var("float32", init=theta[0] - R[base + 3])
                if delta > 3.141592653589793:
                    delta -= 6.283185307179586
                elif delta < -3.141592653589793:
                    delta += 6.283185307179586
                damping = T.alloc_var("float32", init=R[base + 1])
                for k in T.unroll(3):
                    force[k] -= damping * delta * grad[k]
                outer(h, grad, grad, damping)
