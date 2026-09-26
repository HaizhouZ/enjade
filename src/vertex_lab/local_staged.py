# ruff: noqa: E741
"""Original material reduction followed by dense vertex contact/solve tiles."""

import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_sweep import update_color


@jit
def make_local_stage(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    blocks: int,
    material_stage: bool,
    extent: int,
):
    vertices = 16 if material_stage else 128
    adj = 8 if material_stage else 1

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, cap, 3), "float32"),
        AllKs: T.Tensor((worlds, cap), "float32"),
        Material: T.Tensor((worlds, 12, extent), "float32"),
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
            assembled = T.make_tensor(
                Material.access_ptr("rw", offset=world * extent * 12),
                (12, extent),
                "float32",
            )
            partial = T.alloc_fragment((vertices, adj, 12), "float32")
            total = T.alloc_fragment((vertices, 12), "float32")
            contacts = T.alloc_fragment((vertices, 12), "float32")
            if material_stage:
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
                vertices,
                adj,
                partial,
                total,
                contacts,
                prepared=True,
                contracted_bending=True,
                reuse_indices=True,
                contiguous=True,
                diagnostic=4 if material_stage else -1,
                Output=assembled if material_stage else None,
                assembled_material=None if material_stage else assembled,
                skip_contact=material_stage,
                compact_color_output=True,
                serial_contacts=not material_stage,
            )

    return main


class StagedLocal:
    def __init__(self, group):
        w = group[0]
        extent = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
        )
        self.material = torch.empty((len(group), 12, extent), device=w.args[2].device)
        self.kernels = [
            make_local_stage(
                len(group),
                w.n,
                w.ni,
                w.nf,
                w.cap,
                max((extent + 15) // 16, (w.n + 127) // 128)
                if material
                else (extent + 127) // 128,
                material,
                extent,
            )
            for material in (True, False)
        ]
        self.kernel = self.kernels[0]

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        for kernel in self.kernels:
            kernel(i, f, q, d, factors, lam, ks, self.material, color)

    @property
    def bytes(self):
        return self.material.numel() * self.material.element_size()

    def get_kernel_source(self):
        return self.kernel.get_kernel_source()
