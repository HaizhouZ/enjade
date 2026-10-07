"""Exact F-space spectral CLAMP using the isotropic membrane's invariant blocks.

Experimental implementation of MotoSim's full6x6 PSD rule. The existing tangent
already has the correct projected normal and off-diagonal shear modes. Only the
2x2 principal-stretch block differs; correct that block before vertex mapping.
"""

import tilelang.language.common as T


@T.macro
def stretch_correction(geometry, mu, ln, s, axes, rotation, delta):
    aa, bb, ab = geometry[6, 0], geometry[6, 1], geometry[6, 2]
    mid = T.alloc_var("float32", init=0.5 * (aa + bb))
    half = T.alloc_var("float32", init=0.5 * (aa - bb))
    radius = T.alloc_var("float32", init=T.sqrt(half * half + ab * ab))
    ratio = T.alloc_var(
        "float32", init=T.min(1.0, T.max(-1.0, half / T.max(radius, 1e-30)))
    )
    c = T.alloc_var("float32", init=T.sqrt(0.5 * (1 + ratio)))
    sn = T.alloc_var("float32", init=T.copysign(T.sqrt(0.5 * (1 - ratio)), ab))
    sigma0 = T.alloc_var("float32", init=T.sqrt(T.max(mid + radius, 1e-20)))
    sigma1 = T.alloc_var("float32", init=geometry[7, 0] / sigma0)
    rotation[0, 0], rotation[1, 0] = c, sn
    rotation[0, 1], rotation[1, 1] = -sn, c
    for k in T.unroll(3):
        axes[0, k] = (c * geometry[0, k] + sn * geometry[1, k]) / sigma0
    for k in T.unroll(3):
        axes[1, k] = (
            geometry[2, (k + 1) % 3] * axes[0, (k + 2) % 3]
            - geometry[2, (k + 2) % 3] * axes[0, (k + 1) % 3]
        )
    a = T.alloc_var("float32", init=mu + ln * sigma1 * sigma1)
    b = T.alloc_var("float32", init=s + ln * geometry[7, 0])
    d = T.alloc_var("float32", init=mu + ln * sigma0 * sigma0)
    mid2 = T.alloc_var("float32", init=0.5 * (a + d))
    half2 = T.alloc_var("float32", init=0.5 * (a - d))
    radius2 = T.alloc_var("float32", init=T.sqrt(half2 * half2 + b * b))
    lo = T.alloc_var("float32", init=T.max(0.0, mid2 - radius2))
    hi = T.alloc_var("float32", init=T.max(0.0, mid2 + radius2))
    slope = T.alloc_var("float32", init=0.5 * (hi - lo) / T.max(radius2, 1e-30))
    base = T.alloc_var("float32", init=0.5 * (T.max(0.0, mu + s) + T.max(0.0, mu - s)))
    cross = T.alloc_var("float32", init=0.5 * (T.max(0.0, mu + s) - T.max(0.0, mu - s)))
    delta[0] = 0.5 * (lo + hi) + slope * half2 - base - ln * sigma1 * sigma1
    delta[1] = slope * b - cross - ln * geometry[7, 0]
    delta[2] = 0.5 * (lo + hi) - slope * half2 - base - ln * sigma0 * sigma0
