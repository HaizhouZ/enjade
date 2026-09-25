# ruff: noqa: E741
"""Complete color interval on the supported cooperative backend."""

import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit, grid_barrier, kernel_resources
from .tile_sweep import update_color
from .tile_dat_geometry import reference_geometry, apply_geometry
from .fields import Field


@jit
def make_cooperative(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    nk: int,
    nc: int,
    blocks: int,
    jobs: int,
    static_layout: tuple,
    trace: bool = False,
):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, nk, 3), "float32"),
        AllKs: T.Tensor((worlds, nk), "float32"),
        Geometries: T.Tensor((worlds, nk, 10), "float32"),
        Trace: T.Tensor(
            (worlds, nc if trace else 1, n if trace else 1, 7 if trace else 1),
            "float32",
        ),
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
            partial = T.alloc_fragment((16, 8, 12), "float32")
            total = T.alloc_fragment((16, 12), "float32")
            contacts = T.alloc_fragment((16, 12), "float32")
            for color in T.serial(nc):
                for wave in T.serial(T.ceildiv(n, blocks * 128)):
                    for j in T.Parallel(128):
                        v = (wave * blocks + bx) * 128 + j
                        if v < n:
                            Factors[v] = 1.0
                for wave in T.serial(T.ceildiv(jobs, blocks)):
                    update_color(
                        I,
                        F,
                        Q,
                        D,
                        Lam,
                        Ks,
                        color,
                        wave * blocks + bx,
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
                        static_layout=static_layout,
                    )
                grid_barrier()
                for wave in T.serial(T.ceildiv(I[Field.candidate_count], blocks * 128)):
                    for j in T.Parallel(128):
                        e = (wave * blocks + bx) * 128 + j
                        if e < I[Field.candidate_count]:
                            geometry = T.alloc_local((10,), "float32")
                            if color == 0:
                                reference_geometry(e, I, F, geometry)
                                for k in T.unroll(10):
                                    Geometries[world, e, k] = geometry[k]
                            else:
                                for k in T.unroll(10):
                                    geometry[k] = Geometries[world, e, k]
                            apply_geometry(e, I, F, D, Factors, geometry)
                grid_barrier()
                for wave in T.serial(T.ceildiv(n * 3, blocks * 128)):
                    for j in T.Parallel(128):
                        index = (wave * blocks + bx) * 128 + j
                        v = index // 3
                        k = index % 3
                        if v < n:
                            delta = D[v, k] * Factors[v]
                            D[v, k] = delta
                            Q[v, k] = (
                                F[static_layout[Field.reference] + 3 * v + k] + delta
                            )
                            if trace:
                                Trace[world, color, v, k] = Q[v, k]
                                Trace[world, color, v, k + 3] = delta
                                if k == 0:
                                    Trace[world, color, v, 6] = Factors[v]
                grid_barrier()

    return main


class CooperativeSweep:
    def __init__(self, group, trace=False):
        w = group[0]
        worlds = len(group)
        extent = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
        )
        jobs = (extent + 15) // 16
        multiprocessors = torch.cuda.get_device_properties(
            w.args[2].device
        ).multi_processor_count
        layout = tuple(int(x) for x in w.header)
        # Compile a small safe grid solely to query resource-driven capacity.
        probe = make_cooperative(
            worlds, w.n, w.ni, w.nf, w.cap, w.nc, 1, jobs, layout, trace
        )
        info = kernel_resources(probe)
        blocks = min(
            jobs, info["max_resident_blocks_per_SM"] * multiprocessors // worlds
        )
        if blocks < 1:
            raise RuntimeError("No supported resident cooperative grid")
        while True:
            kernel = make_cooperative(
                worlds, w.n, w.ni, w.nf, w.cap, w.nc, blocks, jobs, layout, trace
            )
            info = kernel_resources(kernel)
            limit = info["max_resident_blocks_per_SM"] * multiprocessors // worlds
            if blocks <= limit:
                break
            if limit < 1:
                raise RuntimeError("No supported resident cooperative grid")
            blocks = limit
        self.resources = dict(
            info,
            blocks_per_world=blocks,
            worlds=worlds,
            multiprocessors=multiprocessors,
        )
        self.trace = torch.empty(
            (worlds, w.nc if trace else 1, w.n if trace else 1, 7 if trace else 1),
            device=w.args[2].device,
        )
        self.kernel = kernel
        self.geometry = torch.empty((worlds, w.cap, 10), device=w.args[2].device)

    def __call__(self, *args):
        *buffers, _nc = args
        self.kernel(*buffers, self.geometry, self.trace)
