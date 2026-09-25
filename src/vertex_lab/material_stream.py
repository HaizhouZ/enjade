# ruff: noqa: E741
"""Element-ordered material streams with color-sized scratch storage."""

import time
import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_math import membrane, bending, tet
from .tile_sweep import update_color
from .fields import Field
from .packing import incidence


@jit
def make_stream(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    nc: int,
    sizes: tuple,
    map_sizes: tuple,
    jobs: int,
    layout: tuple,
    solve: bool,
):
    capacity = sum(sizes)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, cap, 3), "float32"),
        AllKs: T.Tensor((worlds, cap), "float32"),
        Work: T.Tensor((worlds, nc, capacity), "int32"),
        Values: T.Tensor((worlds, 12, capacity), "float32"),
        TriMap: T.Tensor((worlds, map_sizes[0]), "int32"),
        EdgeMap: T.Tensor((worlds, map_sizes[1]), "int32"),
        TetMap: T.Tensor((worlds, map_sizes[2]), "int32"),
        color: T.int32,
    ):
        with T.Kernel(jobs if solve else capacity // 128, worlds) as (bx, world):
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
            V = T.make_tensor(
                Values.access_ptr("rw", offset=world * capacity * 12),
                (12, capacity),
                "float32",
            )
            if solve:
                tri = T.make_tensor(
                    TriMap.access_ptr("rw", offset=world * map_sizes[0]),
                    (map_sizes[0],),
                    "int32",
                )
                edge = T.make_tensor(
                    EdgeMap.access_ptr("rw", offset=world * map_sizes[1]),
                    (map_sizes[1],),
                    "int32",
                )
                te = T.make_tensor(
                    TetMap.access_ptr("rw", offset=world * map_sizes[2]),
                    (map_sizes[2],),
                    "int32",
                )
                partial = T.alloc_fragment((16, 8, 12), "float32")
                total = T.alloc_fragment((16, 12), "float32")
                contacts = T.alloc_fragment((16, 12), "float32")
                for j in T.Parallel(128):
                    v = bx * 128 + j
                    if v < n:
                        AllFactors[world, v] = 1.0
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
                    prepared=True,
                    contracted_bending=True,
                    contiguous=True,
                    reuse_indices=True,
                    static_layout=layout,
                    material_values=V,
                    material_maps=(tri, edge, te),
                )
            else:
                for j in T.Parallel(128):
                    row = bx * 128 + j
                    e = T.alloc_var("int32", init=Work[world, color, row])
                    if e >= 0:
                        force = T.alloc_local((3,), "float32")
                        h = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(3):
                            force[k] = 0.0
                            for l in T.unroll(3):
                                h[k, l] = 0.0
                        dt = F[layout[Field.dt]]
                        if bx < sizes[0] // 128:
                            membrane(
                                e // 3,
                                e % 3,
                                I,
                                F,
                                Q,
                                dt,
                                force,
                                h,
                                prepared=True,
                                static_layout=layout,
                            )
                        elif bx < (sizes[0] + sizes[1]) // 128:
                            bending(
                                e // 4,
                                e % 4,
                                I,
                                F,
                                Q,
                                dt,
                                force,
                                h,
                                prepared=True,
                                contracted=True,
                                reuse_indices=True,
                                static_layout=layout,
                            )
                        else:
                            tet(
                                e // 4,
                                e % 4,
                                I,
                                F,
                                Q,
                                dt,
                                force,
                                h,
                                static_layout=layout,
                            )
                        for k in T.unroll(3):
                            V[k, row] = force[k]
                            for l in T.unroll(3):
                                V[3 + 3 * k + l, row] = h[k, l]

    return main


class StreamLocal:
    def __init__(self, group):
        start = time.perf_counter()
        w = group[0]
        worlds = len(group)
        plans = []
        for world in group:
            colors = world.model.data["particle_colors"]
            kinds = []
            maps = []
            for key in ("tri_indices", "edge_indices", "tet_indices"):
                ids = world.model.data[key].ravel()
                encoded = np.flatnonzero(ids >= 0)
                kinds.append([encoded[colors[ids[encoded]] == c] for c in range(w.nc)])
                _, inc = incidence(world.model.data[key], w.n)
                maps.append((inc, np.full(len(inc), -1, np.int32)))
            plans.append((kinds, maps))
        sizes = tuple(
            max(
                1,
                (max(len(p[0][k][c]) for p in plans for c in range(w.nc)) + 127) // 128,
            )
            * 128
            for k in range(3)
        )
        map_sizes = tuple(max(1, max(len(p[1][k][0]) for p in plans)) for k in range(3))
        work = np.full((worlds, w.nc, sum(sizes)), -1, np.int32)
        mappings = [np.zeros((worlds, size), np.int32) for size in map_sizes]
        for wi, (kinds, maps) in enumerate(plans):
            start_row = 0
            for k, (lists, (inc, _)) in enumerate(zip(kinds, maps)):
                inverse = np.zeros(int(inc.max(initial=-1)) + 1, np.int32)
                for c, encoded in enumerate(lists):
                    work[wi, c, start_row : start_row + len(encoded)] = encoded
                    inverse[encoded] = start_row + np.arange(len(encoded))
                mappings[k][wi, : len(inc)] = inverse[inc]
                start_row += sizes[k]
        self.work = torch.as_tensor(work, device=w.args[2].device)
        self.maps = [torch.as_tensor(x, device=w.args[2].device) for x in mappings]
        self.values = torch.empty((worlds, 12, sum(sizes)), device=w.args[2].device)
        self.plan_seconds = time.perf_counter() - start
        jobs = max(
            (
                max(
                    int(np.bincount(x.model.data["particle_colors"]).max())
                    for x in group
                )
                + 15
            )
            // 16,
            (w.n + 127) // 128,
        )
        self.kernels = [
            make_stream(
                worlds,
                w.n,
                w.ni,
                w.nf,
                w.cap,
                w.nc,
                sizes,
                map_sizes,
                jobs,
                tuple(int(x) for x in w.header),
                solve,
            )
            for solve in (False, True)
        ]

    def __call__(self, *args):
        *buffers, color = args
        for kernel in self.kernels:
            kernel(*buffers, self.work, self.values, *self.maps, color)

    @property
    def bytes(self):
        return sum(
            x.numel() * x.element_size() for x in [self.work, self.values, *self.maps]
        )
