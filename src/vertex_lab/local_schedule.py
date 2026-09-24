# ruff: noqa: E741
"""Topology-derived assembly classes with inferred TileLang layouts."""

import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_sweep import update_color


@jit
def make_material_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    nk: int,
    nc: int,
    capacity: int,
    material_mask: int,
    reset: bool,
    vertices: int = 16,
):
    blocks = capacity // vertices

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, nk, 3), "float32"),
        AllKs: T.Tensor((worlds, nk), "float32"),
        Work: T.Tensor((worlds, nc, capacity), "int32"),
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
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * nk * 3), (nk, 3), "float32"
            )
            Ks = T.make_tensor(
                AllKs.access_ptr("rw", offset=world * nk), (nk,), "float32"
            )
            ids = T.make_tensor(
                Work.access_ptr("rw", offset=world * nc * capacity),
                (nc, capacity),
                "int32",
            )
            partial = T.alloc_fragment((vertices, 8, 12), "float32")
            total = T.alloc_fragment((vertices, 12), "float32")
            contacts = T.alloc_fragment((vertices, 12), "float32")
            if reset:
                for step in T.serial(T.ceildiv(n, blocks * 128)):
                    for j in T.Parallel(128):
                        v = (step * blocks + bx) * 128 + j
                        if v < n:
                            Factors[v] = 1.0
            update_color(
                I,
                F,
                Q,
                D,
                Lam,
                Ks,
                color,
                bx,
                blocks,
                vertices,
                8,
                partial,
                total,
                contacts,
                prepared=True,
                material_mask=material_mask,
                work_ids=ids,
            )

    return main


class MaterialLocal:
    def __init__(self, worlds, vertices=16):
        masks = []
        for w in worlds:
            mask = np.zeros(w.n, np.int32)
            for bit, key in [
                (1, "tri_indices"),
                (2, "edge_indices"),
                (4, "tet_indices"),
            ]:
                ids = w.model.data[key]
                mask[np.unique(ids[ids >= 0])] |= bit
            masks.append(mask)
        self.stages = []
        nc = worlds[0].nc
        for mask in np.unique(np.concatenate(masks)):
            lists = [
                [
                    np.flatnonzero((m == mask) & (w.model.data["particle_colors"] == c))
                    for c in range(nc)
                ]
                for w, m in zip(worlds, masks)
            ]
            count = max(len(ids) for colors in lists for ids in colors)
            capacity = max(1, (count + vertices - 1) // vertices) * vertices
            work = np.full((len(worlds), nc, capacity), -1, np.int32)
            for wi, colors in enumerate(lists):
                for c, ids in enumerate(colors):
                    work[wi, c, : len(ids)] = ids
            w = worlds[0]
            fn = make_material_local(
                len(worlds),
                w.n,
                len(w.args[0]),
                len(w.args[1]),
                w.cap,
                nc,
                capacity,
                int(mask),
                not self.stages,
                vertices,
            )
            self.stages.append((fn, torch.as_tensor(work, device="cuda")))

    def __call__(self, *args):
        *buffers, color = args
        for fn, work in self.stages:
            fn(*buffers, work, color)

    @property
    def bytes(self):
        return sum(work.numel() * work.element_size() for _, work in self.stages)
