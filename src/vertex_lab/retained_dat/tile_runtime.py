import tilelang.language.common as T
from .tile_contact import norm, edge_st
from vertex_lab.tile_geometry import triangle_contact_geometry


@T.macro
def pair_geometry(kind, x, weights, normal, distance, epsilon):
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    bary = T.alloc_local((3,), "float32")
    st = T.alloc_local((2,), "float32")
    for k in T.unroll(3):
        a[k] = x[0, k]
        b[k] = x[1, k]
        c[k] = x[2, k]
        d[k] = x[3, k]
    if kind == 0:
        triangle_contact_geometry(b, c, d, a, point, bary)
        weights[0] = 1.0
        for j in T.unroll(3):
            weights[j + 1] = -bary[j]
    else:
        edge_st(a, b, c, d, st, epsilon)
        weights[0] = 1.0 - st[0]
        weights[1] = st[0]
        weights[2] = -(1.0 - st[1])
        weights[3] = -st[1]
    for k in T.unroll(3):
        if kind == 0:
            normal[k] = a[k] - point[k]
        else:
            normal[k] = 0.0
            for j in T.unroll(4):
                normal[k] += weights[j] * x[j, k]
    magnitude = T.alloc_var("float32", init=norm(normal))
    if kind == 0:
        distance[0] = magnitude
    else:
        for k in T.unroll(3):
            point[k] = c[k] + st[1] * (d[k] - c[k]) - (a[k] + st[0] * (b[k] - a[k]))
        distance[0] = norm(point)
    for k in T.unroll(3):
        normal[k] /= T.max(magnitude, 1e-30)
