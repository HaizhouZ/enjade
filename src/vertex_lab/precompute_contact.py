# ruff: noqa: E741
"""Original contact force with compact prior and native block factorization."""

import tilelang.language.common as T
from .tile_math import position, packed_offset, dot, outer
from .fields import Field


@T.macro
def compact_contact(
    e,
    slot,
    I,
    F,
    Q,
    L,
    K,
    dt,
    force,
    h,
    branches,
    cache=None,
    base=0,
    extent=0,
    lookup=None,
    static_layout=None,
    symmetric=False,
    prior=None,
):
    x = T.alloc_local((3,), "float32")
    slip = T.alloc_local((3,), "float32")
    normal = T.alloc_local((3,), "float32")
    lam = T.alloc_local((3,), "float32")
    tangent = T.alloc_local((3,), "float32")
    fc = T.alloc_local((3,), "float32")
    hc = T.alloc_local((3, 3), "float32")
    for k in T.unroll(3):
        x[k] = 0.0
    for i in T.unroll(3):
        for j in T.unroll(3):
            hc[i, j] = 0.0
    for j in T.unroll(4):
        v = I[packed_offset(I, Field.contact_ids, static_layout) + 4 * e + j]
        if v >= 0:
            weight = F[
                packed_offset(I, Field.contact_weights, static_layout) + 4 * e + j
            ]
            for k in T.unroll(3):
                x[k] += position(Q, v, k, cache, base, extent, lookup) * weight
    for k in T.unroll(3):
        slip[k] = x[k] - prior[3 * e + k]
        normal[k] = F[
            packed_offset(I, Field.contact_normals, static_layout) + 3 * e + k
        ]
        lam[k] = L[e, k]
    depth = F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 5] - dot(
        normal, x
    )
    kn = K[e]
    mu = F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 1]
    kd = F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 2]
    weight = F[packed_offset(I, Field.contact_weights, static_layout) + 4 * e + slot]
    eff = T.if_then_else(
        depth < 0,
        depth,
        depth
        - F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 4]
        * F[packed_offset(I, Field.contact_params, static_layout) + 7 * e + 3],
    )
    oldn = dot(lam, normal)
    fn = T.max(0.0, oldn + kn * eff)
    ns = dot(normal, slip)
    for k in T.unroll(3):
        tangent[k] = lam[k] - normal[k] * oldn - kn * (slip[k] - normal[k] * ns)
    length = T.sqrt(dot(tangent, tangent))
    limit = mu * fn
    if length > limit and length > 0:
        for k in T.unroll(3):
            tangent[k] *= limit / length
    for k in T.unroll(3):
        fc[k] = normal[k] * fn + tangent[k]
    branches[0] = T.int32(depth < 0)
    branches[1] = T.int32(length > limit and length > 0)
    branches[2] = T.int32(dot(fc, normal) > 0)
    branches[3] = T.int32(ns < 0)
    if dot(fc, normal) > 0:
        if mu > 0:
            for k in T.unroll(3):
                hc[k, k] = kn
        else:
            outer(hc, normal, normal, kn, symmetric=symmetric)
        if ns < 0:
            for k in T.unroll(3):
                fc[k] += (-(kd / dt) * ns) * normal[k]
            outer(hc, normal, normal, kd / dt, symmetric=symmetric)
    for k in T.unroll(3):
        force[k] += weight * fc[k]
    for i in T.unroll(3):
        for j in T.unroll(3):
            if not symmetric or j >= i:
                h[i, j] += weight * weight * hc[i, j]
