# ruff: noqa: E741
"""Reference-matrix layout ablation; preparation is charged once per substep."""

import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_sweep import update_color
from .fields import Field


@jit
def make_rest_layout(worlds: int, ni: int, nf: int, nt: int, nk: int, tile: int = 128):
    size = 4 * nt + 9 * nk

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        Rest: T.Tensor((worlds, size), "float32"),
    ):
        with T.Kernel(T.ceildiv(max(nt, nk, 1), tile), worlds) as (bx, world):
            for j in T.Parallel(tile):
                e = bx * tile + j
                if e < nt:
                    for k in T.unroll(4):
                        Rest[world, k * nt + e] = AllF[
                            world, AllI[world, Field.tri_poses] + 4 * e + k
                        ]
                if e < nk:
                    for k in T.unroll(9):
                        Rest[world, 4 * nt + k * nk + e] = AllF[
                            world, AllI[world, Field.tet_poses] + 9 * e + k
                        ]

    return main


@jit
def make_access_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    nt: int,
    nk: int,
    blocks: int,
    position_soa: bool = False,
):
    size = 4 * nt + 9 * nk

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, cap, 3), "float32"),
        AllKs: T.Tensor((worlds, cap), "float32"),
        AllRest: T.Tensor((worlds, size), "float32"),
        AllPositions: T.Tensor((worlds, 3 * n if position_soa else 1), "float32"),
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
            Rest = T.make_tensor(
                AllRest.access_ptr("rw", offset=world * size), (size,), "float32"
            )
            Positions = T.make_tensor(
                AllPositions.access_ptr(
                    "rw", offset=world * (3 * n if position_soa else 1)
                ),
                (3 * n if position_soa else 1,),
                "float32",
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
                cached=Positions if position_soa else None,
                prepared=True,
                contracted_bending=True,
                reuse_indices=True,
                rest_soa=Rest,
                rest_counts=(nt, nk),
            )

    return main


@jit
def make_position_apply(worlds: int, n: int, ni: int, nf: int, tile: int = 256):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Positions: T.Tensor((worlds, 3 * n), "float32"),
    ):
        with T.Kernel(T.ceildiv(n * 3, tile), worlds) as (bx, world):
            for j in T.Parallel(tile):
                index = bx * tile + j
                if index < n * 3:
                    v = index // 3
                    k = index % 3
                    delta = D[world, v, k] * Factors[world, v]
                    value = F[world, I[world, Field.reference] + 3 * v + k] + delta
                    D[world, v, k] = delta
                    Q[world, v, k] = value
                    Positions[world, k * n + v] = value

    return main


class RestLocal:
    def __init__(self, group, positions=False):
        w = group[0]
        nt = len(w.model.data["tri_indices"])
        nk = len(w.model.data["tet_indices"])
        if any(
            len(x.model.data["tri_indices"]) != nt
            or len(x.model.data["tet_indices"]) != nk
            for x in group
        ):
            raise ValueError("Reference-layout batch requires matching element counts")
        extent = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
        )
        blocks = max((extent + 15) // 16, (w.n + 127) // 128)
        self.rest = torch.empty((len(group), 4 * nt + 9 * nk), device="cuda")
        self.positions = torch.empty(
            (len(group), 3 * w.n if positions else 1), device="cuda"
        )
        self.position_soa = positions
        self.apply_kernel = (
            make_position_apply(len(group), w.n, w.ni, w.nf) if positions else None
        )
        self.pack = make_rest_layout(len(group), w.ni, w.nf, nt, nk)
        self.kernel = make_access_local(
            len(group), w.n, w.ni, w.nf, w.cap, nt, nk, blocks, positions
        )

    def prepare(self, i, f, *unused):
        self.pack(i, f, self.rest)

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        self.kernel(i, f, q, d, factors, lam, ks, self.rest, self.positions, color)

    def prepare_positions(self, q):
        if self.position_soa:
            self.positions.copy_(q.transpose(1, 2).reshape(len(q), -1))

    def apply(self, i, f, q, d, factors, lam, ks, color):
        self.apply_kernel(i, f, q, d, factors, self.positions)

    def get_kernel_source(self):
        return self.kernel.get_kernel_source()
