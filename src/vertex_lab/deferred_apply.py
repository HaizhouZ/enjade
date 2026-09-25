# ruff: noqa: E741
"""Two-bank color pipeline; dispatch dependencies publish immutable inputs."""

import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_sweep import update_color
from .fields import Field


@jit
def make_deferred_local(
    worlds: int, n: int, ni: int, nf: int, cap: int, blocks: int, first: bool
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
            # Current-color displacements are written only by their solve owner.
            # All other displacements are copied here; banks never alias.
            for j in T.Parallel(128):
                v = bx * 128 + j
                if v < n:
                    OutputFactors[world, v] = 1.0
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
                displacement_input=Di,
                factors_input=Fi,
            )

    return main


@jit
def make_publish(worlds: int, n: int, ni: int, nf: int):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        InputD: T.Tensor((worlds, n, 3), "float32"),
        InputFactors: T.Tensor((worlds, n), "float32"),
        OutputD: T.Tensor((worlds, n, 3), "float32"),
        OutputFactors: T.Tensor((worlds, n), "float32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), worlds) as (bx, world):
            for j in T.Parallel(128):
                v = bx * 128 + j
                if v < n:
                    factor = InputFactors[world, v]
                    for k in T.unroll(3):
                        delta = InputD[world, v, k] * factor
                        OutputD[world, v, k] = delta
                        Q[world, v, k] = (
                            F[world, I[world, Field.reference] + 3 * v + k] + delta
                        )
                    OutputFactors[world, v] = factor

    return main


class DeferredSweep:
    def __init__(self, group, dat, apply, neighborhood=False):
        w = group[0]
        extent = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
        )
        blocks = max((extent + 15) // 16, (w.n + 127) // 128)
        self.neighborhood = None
        if neighborhood:
            from .material_neighborhood import NeighborhoodLocal

            self.neighborhood = NeighborhoodLocal(group, deferred=True)
        else:
            self.local = [
                make_deferred_local(len(group), w.n, w.ni, w.nf, w.cap, blocks, first)
                for first in (True, False)
            ]
        self.d = torch.empty((len(group), w.n, 3), device=w.args[2].device)
        self.factors = torch.empty((len(group), w.n), device=w.args[2].device)
        self.dat = dat
        self.apply = apply
        self.publish = make_publish(len(group), w.n, w.ni, w.nf)

    def __call__(self, i, f, q, d, factors, lam, ks, nc):
        previous_d, previous_factors = d, factors
        for color in range(nc):
            next_d, next_factors = (
                (self.d, self.factors) if color % 2 == 0 else (d, factors)
            )
            if self.neighborhood is not None:
                self.neighborhood.local(
                    color == 0,
                    i,
                    f,
                    q,
                    previous_d,
                    previous_factors,
                    next_d,
                    next_factors,
                    lam,
                    ks,
                    color,
                )
            else:
                self.local[int(color != 0)](
                    i,
                    f,
                    q,
                    previous_d,
                    previous_factors,
                    next_d,
                    next_factors,
                    lam,
                    ks,
                    color,
                )
            self.dat(i, f, q, next_d, next_factors, lam, ks, color)
            previous_d, previous_factors = next_d, next_factors
        if nc % 2 == 0:
            self.apply(i, f, q, d, factors, lam, ks, nc - 1)
        else:
            self.publish(i, f, q, previous_d, previous_factors, d, factors)

    @property
    def bytes(self):
        return (self.d.numel() + self.factors.numel()) * self.d.element_size() + (
            self.neighborhood.bytes if self.neighborhood is not None else 0
        )
