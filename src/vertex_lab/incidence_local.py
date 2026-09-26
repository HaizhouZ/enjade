# ruff: noqa: E741
"""Exact membrane/bending incidence copies; original local arithmetic and order."""

import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_sweep import update_color
from .fields import Field


@jit
def make_incidence_pack(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    nt: int,
    ne: int,
    mt: int,
    me: int,
    expanded: bool,
    element_corners: bool,
):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        TI: T.Tensor((worlds, 3, nt), "int32"),
        TF: T.Tensor((worlds, 11, mt), "float32"),
        EI: T.Tensor((worlds, 4, ne), "int32"),
        EF: T.Tensor((worlds, 6, me), "float32"),
    ):
        with T.Kernel(T.ceildiv(max(nt, ne), 128), worlds) as (bx, world):
            for j in T.Parallel(128):
                p = bx * 128 + j
                if p < (
                    mt if element_corners else I[world, I[world, Field.tri_offsets] + n]
                ):
                    e = (
                        p
                        if element_corners
                        else I[world, I[world, Field.tri_inc] + p] // 3
                    )
                    for k in T.unroll(3):
                        TI[world, k, p] = I[
                            world, I[world, Field.tri_indices] + 3 * e + k
                        ]
                if p < (
                    me
                    if element_corners
                    else I[world, I[world, Field.edge_offsets] + n]
                ):
                    e = (
                        p
                        if element_corners
                        else I[world, I[world, Field.edge_inc] + p] // 4
                    )
                    for k in T.unroll(4):
                        EI[world, k, p] = I[
                            world, I[world, Field.edge_indices] + 4 * e + k
                        ]
                if p < (I[world, I[world, Field.tri_offsets] + n] if expanded else mt):
                    e = I[world, I[world, Field.tri_inc] + p] // 3 if expanded else p
                    for k in T.unroll(3):
                        TF[world, k, p] = F[
                            world, I[world, Field.tri_materials] + 5 * e + k
                        ]
                        TF[world, 8 + k, p] = F[
                            world, I[world, Field.prior_tri_metric] + 3 * e + k
                        ]
                    for k in T.unroll(4):
                        TF[world, 3 + k, p] = F[
                            world, I[world, Field.tri_poses] + 4 * e + k
                        ]
                    TF[world, 7, p] = F[world, I[world, Field.tri_areas] + e]
                if p < (I[world, I[world, Field.edge_offsets] + n] if expanded else me):
                    e = I[world, I[world, Field.edge_inc] + p] // 4 if expanded else p
                    for k in T.unroll(2):
                        EF[world, k, p] = F[
                            world, I[world, Field.edge_bending_properties] + 2 * e + k
                        ]
                        EF[world, 4 + k, p] = F[
                            world, I[world, Field.prior_edge_angle] + 2 * e + k
                        ]
                    EF[world, 2, p] = F[world, I[world, Field.edge_rest_length] + e]
                    EF[world, 3, p] = F[world, I[world, Field.edge_rest_angle] + e]

    return main


@jit
def make_incidence_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    nt: int,
    ne: int,
    blocks: int,
    mt: int,
    me: int,
    expanded: bool,
    element_corners: bool,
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
        TI: T.Tensor((worlds, 3, nt), "int32"),
        TF: T.Tensor((worlds, 11, mt), "float32"),
        EI: T.Tensor((worlds, 4, ne), "int32"),
        EF: T.Tensor((worlds, 6, me), "float32"),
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
            Lam = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * cap * 3), (cap, 3), "float32"
            )
            Ks = T.make_tensor(
                AllKs.access_ptr("rw", offset=world * cap), (cap,), "float32"
            )
            ti = T.make_tensor(
                TI.access_ptr("rw", offset=world * 3 * nt), (3, nt), "int32"
            )
            tf = T.make_tensor(
                TF.access_ptr("rw", offset=world * 11 * mt), (11, mt), "float32"
            )
            ei = T.make_tensor(
                EI.access_ptr("rw", offset=world * 4 * ne), (4, ne), "int32"
            )
            ef = T.make_tensor(
                EF.access_ptr("rw", offset=world * 6 * me), (6, me), "float32"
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
                blocks,
                16,
                8,
                partial,
                total,
                contacts,
                prepared=True,
                contracted_bending=True,
                reuse_indices=True,
                contiguous=True,
                material_records=(ti, tf, ei, ef),
                expanded_records=expanded,
                element_corners=element_corners,
            )

    return main


class IncidenceLocal:
    def __init__(self, group, expanded=False, element_corners=False):
        w = group[0]
        nt = max(
            1, max(np.count_nonzero(x.model.data["tri_indices"] >= 0) for x in group)
        )
        ne = max(
            1, max(np.count_nonzero(x.model.data["edge_indices"] >= 0) for x in group)
        )
        # Groups share storage layout/counts, never element identities or values.
        mt = nt if expanded else len(w.model.data["tri_indices"])
        me = ne if expanded else len(w.model.data["edge_indices"])
        if element_corners:
            nt, ne = max(1, mt), max(1, me)
        extent = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
        )
        blocks = max((extent + 15) // 16, (w.n + 127) // 128)
        self.records = [
            torch.empty(
                (len(group), fields, count), dtype=dtype, device=w.args[2].device
            )
            for fields, count, dtype in [
                (3, nt, torch.int32),
                (11, mt, torch.float32),
                (4, ne, torch.int32),
                (6, me, torch.float32),
            ]
        ]
        self.pack = make_incidence_pack(
            len(group), w.n, w.ni, w.nf, nt, ne, mt, me, expanded, element_corners
        )
        self.kernel = make_incidence_local(
            len(group),
            w.n,
            w.ni,
            w.nf,
            w.cap,
            nt,
            ne,
            blocks,
            mt,
            me,
            expanded,
            element_corners,
        )

    def prepare(self, i, f, *unused):
        self.pack(i, f, *self.records)

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        self.kernel(i, f, q, d, factors, lam, ks, *self.records, color)

    @property
    def bytes(self):
        return sum(x.numel() * x.element_size() for x in self.records)

    def get_kernel_source(self):
        return self.kernel.get_kernel_source()
