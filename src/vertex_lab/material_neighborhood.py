# ruff: noqa: E741
"""Material-only neighborhood staging; contact topology stays device-dynamic."""

import time
import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_sweep import update_color
from .tile_math import position
from .packing import incidence

from .fields import Field


@jit
def make_neighborhood_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    blocks: int,
    first: bool,
    deferred: bool,
    nc: int,
    capacity: int,
    corner_sizes: tuple,
):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        InputD: T.Tensor((worlds, n, 3), "float32"),
        InputFactors: T.Tensor((worlds, n), "float32"),
        OutputD: T.Tensor((worlds, n, 3), "float32"),
        OutputFactors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, cap, 3), "float32"),
        AllKs: T.Tensor((worlds, cap), "float32"),
        Gather: T.Tensor((worlds, nc, blocks, capacity), "int32"),
        Counts: T.Tensor((worlds, nc, blocks), "int32"),
        TriCorners: T.Tensor((worlds, corner_sizes[0]), "int16"),
        EdgeCorners: T.Tensor((worlds, corner_sizes[1]), "int16"),
        TetCorners: T.Tensor((worlds, corner_sizes[2]), "int16"),
        color: T.int32,
    ):
        with T.Kernel(blocks, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Di = T.make_tensor(
                InputD.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Fi = T.make_tensor(
                InputFactors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            Do = T.make_tensor(
                OutputD.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * cap * 3), (cap, 3), "float32"
            )
            Ks = T.make_tensor(
                AllKs.access_ptr("rw", offset=world * cap), (cap,), "float32"
            )
            tri = T.make_tensor(
                TriCorners.access_ptr("rw", offset=world * corner_sizes[0]),
                (corner_sizes[0],),
                "int16",
            )
            edge = T.make_tensor(
                EdgeCorners.access_ptr("rw", offset=world * corner_sizes[1]),
                (corner_sizes[1],),
                "int16",
            )
            tet = T.make_tensor(
                TetCorners.access_ptr("rw", offset=world * corner_sizes[2]),
                (corner_sizes[2],),
                "int16",
            )
            positions = T.alloc_shared((capacity, 3), "float32")
            for j, k in T.Parallel(capacity, 3):
                if j < Counts[world, color, bx]:
                    v = Gather[world, color, bx, j]
                    positions[j, k] = position(
                        Q, v, k, None if first else (F, I, Di, Fi)
                    )
            T.sync_threads()
            for j in T.Parallel(128):
                v = bx * 128 + j
                if v < n:
                    OutputFactors[world, v] = 1.0
                    if deferred:
                        if I[I[Field.particle_colors] + v] != color:
                            for k in T.unroll(3):
                                Do[v, k] = Di[v, k] * Fi[v]
            partial = T.alloc_fragment((16, 8, 12), "float32")
            total = T.alloc_fragment((16, 12), "float32")
            contacts = T.alloc_fragment((16, 12), "float32")
            update_color(
                I,
                F,
                Q,
                Do,
                Lam,
                Ks,
                color,
                bx,
                blocks,
                16,
                8,
                partial,
                total,
                contacts,
                cached=None if first else (F, I, Di, Fi),
                prepared=True,
                contracted_bending=True,
                contiguous=True,
                reuse_indices=True,
                displacement_input=Di if deferred else None,
                factors_input=Fi,
                material_positions=positions,
                corner_maps=(tri, edge, tet),
            )

    return main


def make_plan(model, blocks, vertices=16):
    colors = model.data["particle_colors"]
    nc = int(colors.max()) + 1
    tables = []
    maps = []
    for key in ("tri_indices", "edge_indices", "tet_indices"):
        rows = model.data[key]
        offsets, inc = incidence(rows, len(colors))
        tables.append((rows, offsets, inc))
        maps.append(np.zeros((len(inc), rows.shape[1]), dtype=np.int16))
    lists = []
    counts = np.zeros((nc, blocks), np.int32)
    for color in range(nc):
        ids = np.flatnonzero(colors == color)
        for bx in range(blocks):
            jobs = ids[bx * vertices : (bx + 1) * vertices]
            selected = []
            reads = [jobs]
            for rows, offsets, inc in tables:
                p = (
                    np.concatenate(
                        [np.arange(offsets[v], offsets[v + 1]) for v in jobs]
                    )
                    if len(jobs)
                    else np.array([], dtype=np.int64)
                )
                selected.append(p)
                reads.append(rows[inc[p] // rows.shape[1]].ravel())
            gather = np.unique(np.concatenate(reads))
            gather = gather[gather >= 0].astype(np.int32)
            if len(gather) >= 32768:
                raise ValueError("Material neighborhood exceeds int16 corner map")
            for mapping, (rows, _, inc), p in zip(maps, tables, selected):
                corners = rows[inc[p] // rows.shape[1]]
                mapping[p] = np.where(corners >= 0, np.searchsorted(gather, corners), 0)
            counts[color, bx] = len(gather)
            lists.append(gather)
    return lists, counts, [x.ravel() for x in maps]


class NeighborhoodLocal:
    def __init__(self, group, deferred=False):
        start = time.perf_counter()
        w = group[0]
        self.deferred = deferred
        extent = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
        )
        blocks = max((extent + 15) // 16, (w.n + 127) // 128)
        plans = [make_plan(x.model, blocks) for x in group]
        capacity = max(1, max(int(count.max()) for _, count, _ in plans))
        gather = np.zeros((len(group), w.nc, blocks, capacity), np.int32)
        counts = np.stack([p[1] for p in plans])
        sizes = tuple(max(1, max(len(p[2][i]) for p in plans)) for i in range(3))
        corners = [np.zeros((len(group), size), np.int16) for size in sizes]
        for wi, (lists, _, maps) in enumerate(plans):
            for index, ids in enumerate(lists):
                gather[wi, index // blocks, index % blocks, : len(ids)] = ids
            for i, mapping in enumerate(maps):
                corners[i][wi, : len(mapping)] = mapping
        self.metadata = [
            torch.as_tensor(x, device=w.args[2].device)
            for x in (gather, counts, *corners)
        ]
        self.plan_seconds = time.perf_counter() - start
        self.capacity = capacity
        self.kernel = [
            make_neighborhood_local(
                len(group),
                w.n,
                w.ni,
                w.nf,
                w.cap,
                blocks,
                first,
                deferred,
                w.nc,
                capacity,
                sizes,
            )
            for first in ((True, False) if deferred else (True,))
        ]

    def local(self, first, i, f, q, di, fi, do, fo, lam, ks, color):
        self.kernel[int(not first)](
            i, f, q, di, fi, do, fo, lam, ks, *self.metadata, color
        )

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        self.local(True, i, f, q, d, factors, d, factors, lam, ks, color)

    @property
    def bytes(self):
        return sum(x.numel() * x.element_size() for x in self.metadata)
