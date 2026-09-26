# ruff: noqa: E741
"""Parallel local proposals/in-place ordinary writes, then endpoint DAT/apply."""

import numpy as np
import tilelang.language.common as T

from .fields import Field
from .tile_backend import jit
from .tile_dat_geometry import reference_geometry, apply_geometry
from .tile_sweep import update_color


@jit
def make_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    jobs: int,
    layout: tuple,
    ordered: bool,
):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, cap, 3), "float32"),
        AllKs: T.Tensor((worlds, cap), "float32"),
        color: T.int32,
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * cap * 3), (cap, 3), "float32"
            )
            Ks = T.make_tensor(
                AllKs.access_ptr("rw", offset=world * cap), (cap,), "float32"
            )
            for step in T.serial(T.ceildiv(I[Field.dat_vertex_count], jobs * 128)):
                for j in T.Parallel(128):
                    idx = (step * jobs + bx) * 128 + j
                    if idx < I[Field.dat_vertex_count]:
                        AllFactors[world, I[layout[Field.dat_vertices] + idx]] = 1.0
            partial = T.alloc_fragment((16, 8, 12), "float32")
            total = T.alloc_fragment((16, 12), "float32")
            contacts = T.alloc_fragment((16, 12), "float32")
            if ordered:
                color_begin = T.alloc_var(
                    "int32", init=I[layout[Field.color_offsets] + color]
                )
                color_end = T.alloc_var(
                    "int32", init=I[layout[Field.color_offsets] + color + 1]
                )
            update_color(
                I,
                F,
                Q,
                D,
                Lam,
                Ks,
                color,
                bx,
                jobs,
                16,
                8,
                partial,
                total,
                contacts,
                cached=(F, I, Q, color_begin, color_end, layout, True)
                if ordered
                else (F, I, Q, color, layout),
                prepared=True,
                contracted_bending=True,
                contiguous=True,
                reuse_indices=True,
                static_layout=layout,
                publish=True,
                publish_endpoints=False,
                direct_color_ids=ordered,
            )

    return main


@jit
def make_endpoints(worlds: int, n: int, ni: int, nf: int, cap: int, layout: tuple):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        color: T.int32,
    ):
        with T.Kernel(worlds) as world:
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            for step in T.serial(T.ceildiv(I[Field.candidate_count], 128)):
                for j in T.Parallel(128):
                    e = step * 128 + j
                    if e < I[Field.candidate_count]:
                        geo = T.alloc_local((10,), "float32")
                        if color == 0:
                            reference_geometry(e, I, F, geo)
                            for k in T.unroll(10):
                                Geometry[world, e, k] = geo[k]
                        else:
                            for k in T.unroll(10):
                                geo[k] = Geometry[world, e, k]
                        apply_geometry(e, I, F, D, Factors, geo)
            T.sync_threads()
            for step in T.serial(T.ceildiv(I[Field.dat_vertex_count], 128)):
                for j in T.Parallel(128):
                    idx = step * 128 + j
                    if idx < I[Field.dat_vertex_count]:
                        v = T.alloc_var(
                            "int32", init=I[layout[Field.dat_vertices] + idx]
                        )
                        for k in T.unroll(3):
                            delta = D[v, k] * Factors[v]
                            D[v, k] = delta
                            Q[v, k] = F[layout[Field.reference] + 3 * v + k] + delta

    return main


class InplaceSplitSweep:
    def __init__(self, group, geometry):
        w = group[0]
        extent = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
        )
        jobs = (extent + 15) // 16
        layout = tuple(int(x) for x in w.header)
        self.kernel = make_local(
            len(group),
            w.n,
            w.ni,
            w.nf,
            w.cap,
            jobs,
            layout,
            w.vertex_order == "color_spatial",
        )
        self.endpoints = make_endpoints(len(group), w.n, w.ni, w.nf, w.cap, layout)
        self.geometry = geometry
        self.bytes = 0

    def color(self, *args, color):
        self.kernel(*args, color)
        self.endpoints(*args[:5], self.geometry, color)

    def __call__(self, *args):
        *core, colors = args
        for color in range(colors):
            self.color(*core, color=color)
