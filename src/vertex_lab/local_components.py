# ruff: noqa: E741
"""One fused multiworld local with four-lane component-cooperative incidences."""

import numpy as np
import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .component_math import membrane, bending, tet, contact
from .tile_math import determinant


@T.macro
def accumulate(kind, vertex, part, lane, I, F, Q, L, K, layout, out, prefetch):
    offset = (
        Field.tri_offsets,
        Field.edge_offsets,
        Field.tet_offsets,
        Field.contact_offsets,
    )[kind]
    indices = (
        Field.tri_indices,
        Field.edge_indices,
        Field.tet_indices,
        Field.contact_ids,
    )[kind]
    degree = 3 if kind == 0 else 4
    begin = T.alloc_var("int32", init=I[layout[offset] + vertex])
    end = T.alloc_var("int32", init=I[layout[offset] + vertex + 1])
    pending = T.alloc_var("int32", init=0)
    pending_corner = T.alloc_var("int32", init=0)
    if prefetch:
        if begin + part < end:
            pending = I[layout[offset + 1] + begin + part]
            pending_corner = I[
                layout[indices] + degree * (pending // degree) + lane % degree
            ]
    for step in T.serial(T.ceildiv(end - begin, 8)):
        pos = begin + step * 8 + part
        mask = T.alloc_var("uint32", init=T.ballot_sync(pos < end))
        if pos < end:
            entry = T.alloc_var("int32", init=0)
            corners = T.alloc_var("int32", init=0)
            if prefetch:
                entry = pending
                corners = pending_corner
                if pos + 8 < end:
                    pending = I[layout[offset + 1] + pos + 8]
                    pending_corner = I[
                        layout[indices] + degree * (pending // degree) + lane % degree
                    ]
            else:
                entry = I[layout[offset + 1] + pos]
                corners = I[
                    layout[indices] + degree * (entry // degree) + lane % degree
                ]
            if kind == 0:
                membrane(
                    entry // 3, entry % 3, lane, mask, I, F, Q, layout, out, corners
                )
            elif kind == 1:
                bending(
                    entry // 4, entry % 4, lane, mask, I, F, Q, layout, out, corners
                )
            elif kind == 2:
                tet(entry // 4, entry % 4, lane, mask, I, F, Q, layout, out, corners)
            else:
                contact(
                    entry // 4,
                    entry % 4,
                    lane,
                    mask,
                    I,
                    F,
                    Q,
                    L,
                    K,
                    layout,
                    out,
                    corners,
                )


@jit
def make_components(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    blocks: int,
    layout: tuple,
    prefetch: bool,
):
    vertices = 4

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Lam: T.Tensor((worlds, cap, 3), "float32"),
        Ks: T.Tensor((worlds, cap), "float32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, worlds, threads=128) as (bx, world):
            i = T.make_tensor(I.access_ptr("rw", offset=world * ni), (ni,), "int32")
            f = T.make_tensor(F.access_ptr("rw", offset=world * nf), (nf,), "float32")
            q = T.make_tensor(
                Q.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            lam = T.make_tensor(
                Lam.access_ptr("rw", offset=world * cap * 3), (cap, 3), "float32"
            )
            ks = T.make_tensor(
                Ks.access_ptr("rw", offset=world * cap), (cap,), "float32"
            )
            p = T.alloc_fragment((vertices, 8, 12), "float32")
            total = T.alloc_fragment((vertices, 12), "float32")
            contacts = T.alloc_fragment((vertices, 12), "float32")
            assembled = T.alloc_shared((vertices, 24), "float32")
            T.annotate_layout(
                {
                    p: T.Fragment(
                        (vertices, 8, 12),
                        forward_fn=lambda v, a, k: ((v * 8 + a) * 4 + k % 4, k // 4),
                    )
                }
            )
            T.clear(p)
            for t in T.Parallel(128):
                v = bx * 128 + t
                if v < n:
                    Factors[world, v] = 1.0
            for v, part, lane in T.Parallel(vertices, 8, 4):
                ordinal = i[layout[Field.color_offsets] + color] + bx * vertices + v
                if ordinal < i[layout[Field.color_offsets] + color + 1]:
                    vertex = T.alloc_var(
                        "int32", init=i[layout[Field.color_ids] + ordinal]
                    )
                    if (i[layout[Field.particle_flags] + vertex] & 1) != 0 and f[
                        layout[Field.particle_mass] + vertex
                    ] != 0:
                        out = T.alloc_local((3,), "float32")
                        for component in T.unroll(3):
                            out[component] = 0.0
                        accumulate(
                            0,
                            vertex,
                            part,
                            lane,
                            i,
                            f,
                            q,
                            lam,
                            ks,
                            layout,
                            out,
                            prefetch,
                        )
                        accumulate(
                            1,
                            vertex,
                            part,
                            lane,
                            i,
                            f,
                            q,
                            lam,
                            ks,
                            layout,
                            out,
                            prefetch,
                        )
                        accumulate(
                            2,
                            vertex,
                            part,
                            lane,
                            i,
                            f,
                            q,
                            lam,
                            ks,
                            layout,
                            out,
                            prefetch,
                        )
                        for k in T.unroll(3):
                            p[v, part, lane + 4 * k] = out[k]
            T.reduce_sum(p, total, dim=1)
            T.copy(total, assembled[0:vertices, 0:12])
            T.sync_threads()
            T.clear(p)
            for v, part, lane in T.Parallel(vertices, 8, 4):
                ordinal = i[layout[Field.color_offsets] + color] + bx * vertices + v
                if ordinal < i[layout[Field.color_offsets] + color + 1]:
                    vertex = T.alloc_var(
                        "int32", init=i[layout[Field.color_ids] + ordinal]
                    )
                    if (i[layout[Field.particle_flags] + vertex] & 1) != 0 and f[
                        layout[Field.particle_mass] + vertex
                    ] != 0:
                        out = T.alloc_local((3,), "float32")
                        for component in T.unroll(3):
                            out[component] = 0.0
                        accumulate(
                            3,
                            vertex,
                            part,
                            lane,
                            i,
                            f,
                            q,
                            lam,
                            ks,
                            layout,
                            out,
                            prefetch,
                        )
                        for k in T.unroll(3):
                            p[v, part, lane + 4 * k] = out[k]
            T.reduce_sum(p, contacts, dim=1)
            T.copy(contacts, assembled[0:vertices, 12:24])
            T.sync_threads()
            for v in T.Parallel(vertices):
                ordinal = i[layout[Field.color_offsets] + color] + bx * vertices + v
                if ordinal < i[layout[Field.color_offsets] + color + 1]:
                    vertex = T.alloc_var(
                        "int32", init=i[layout[Field.color_ids] + ordinal]
                    )
                    if (i[layout[Field.particle_flags] + vertex] & 1) != 0 and f[
                        layout[Field.particle_mass] + vertex
                    ] != 0:
                        h = T.alloc_local((3, 3), "float32")
                        force = T.alloc_local((3,), "float32")
                        mass = f[layout[Field.particle_mass] + vertex]
                        invdt2 = 1.0 / (f[layout[Field.dt]] * f[layout[Field.dt]])
                        for a in T.unroll(3):
                            for b in T.unroll(3):
                                h[a, b] = assembled[v, 3 + 3 * a + b]
                            h[a, a] += mass * invdt2
                        for a in T.unroll(3):
                            for b in T.unroll(3):
                                h[a, b] += assembled[v, 15 + 3 * a + b]
                            force[a] = assembled[v, a] + (
                                (
                                    f[layout[Field.inertia] + 3 * vertex + a]
                                    - q[vertex, a]
                                )
                                * (mass * invdt2)
                                + assembled[v, 12 + a]
                            )
                        det = determinant(h)
                        if T.abs(det) > 1e-8:
                            for k in T.unroll(3):
                                a, b = (k + 1) % 3, (k + 2) % 3
                                cof0 = h[1, a] * h[2, b] - h[2, a] * h[1, b]
                                cof1 = h[2, a] * h[0, b] - h[0, a] * h[2, b]
                                cof2 = h[0, a] * h[1, b] - h[1, a] * h[0, b]
                                D[world, vertex, k] += (
                                    cof0 * force[0] + cof1 * force[1] + cof2 * force[2]
                                ) * (1.0 / det)

    return main


class ComponentsLocal:
    def __init__(self, worlds, prefetch=False):
        w = worlds[0]
        capacity = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in worlds
        )
        self.kernel = make_components(
            len(worlds),
            w.n,
            len(w.args[0]),
            len(w.args[1]),
            w.cap,
            max((capacity + 3) // 4, (w.n + 127) // 128),
            tuple(int(x) for x in w.header),
            prefetch,
        )

    def __call__(self, *args):
        self.kernel(*args)

    def get_kernel_source(self):
        return self.kernel.get_kernel_source()
