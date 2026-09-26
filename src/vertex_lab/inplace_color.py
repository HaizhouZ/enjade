# ruff: noqa: E741
"""GPU-owned DAT components and one-dispatch native color updates."""

import numpy as np
import torch
import tilelang.language.common as T

from .fields import Field
from .tile_backend import jit
from .tile_dat_geometry import reference_geometry, apply_geometry
from .tile_sweep import update_color


@jit
def make_plan(worlds: int, n: int, ni: int, cap: int):
    scan = 1 << (n + 1).bit_length()

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        State: T.Tensor((worlds, n, 5), "int32"),
        Offsets: T.Tensor((worlds, n + 1, 2), "int32"),
        Roots: T.Tensor((worlds, n + 1), "int32"),
        Vertices: T.Tensor((worlds, n), "int32"),
        Candidates: T.Tensor((worlds, cap), "int32"),
        Previous: T.Tensor((worlds, n, 3), "float32"),
    ):
        with T.Kernel(worlds) as world:
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            for v in T.Parallel(n):
                State[world, v, 0] = v
                for k in T.unroll(1, 5):
                    State[world, v, k] = 0
            for j in T.Parallel(1):
                Roots[world, j] = 0
            T.sync_threads()
            for step in T.serial(T.ceildiv(I[Field.candidate_count], 128)):
                for j in T.Parallel(128):
                    e = step * 128 + j
                    if e < I[Field.candidate_count]:
                        for k in T.unroll(1, 4):
                            left = T.alloc_var(
                                "int32", init=I[I[Field.dat_candidates] + 5 * e + 1]
                            )
                            right = T.alloc_var(
                                "int32", init=I[I[Field.dat_candidates] + 5 * e + k + 1]
                            )
                            while left != right:
                                parent = T.alloc_var(
                                    "int32",
                                    init=T.atomic_add(
                                        State[world, left, 0], 0, return_prev=True
                                    ),
                                )
                                while parent != left:
                                    left = parent
                                    parent = T.atomic_add(
                                        State[world, left, 0], 0, return_prev=True
                                    )
                                parent = T.atomic_add(
                                    State[world, right, 0], 0, return_prev=True
                                )
                                while parent != right:
                                    right = parent
                                    parent = T.atomic_add(
                                        State[world, right, 0], 0, return_prev=True
                                    )
                                if left != right:
                                    low = T.alloc_var("int32", init=T.min(left, right))
                                    high = T.alloc_var("int32", init=T.max(left, right))
                                    left = T.atomic_min(
                                        State[world, high, 0], low, return_prev=True
                                    )
                                    right = low
            T.sync_threads()
            for v in T.Parallel(n):
                if I[I[Field.dat_mask] + v] != 0:
                    root = T.alloc_var("int32", init=v)
                    parent = T.alloc_var("int32", init=State[world, root, 0])
                    while root != parent:
                        root = parent
                        parent = State[world, root, 0]
                    State[world, v, 2] = root
                    T.atomic_add(State[world, root, 1], 1)
                    for k in T.unroll(3):
                        Previous[world, v, k] = AllQ[world, v, k]
            T.sync_threads()
            for step in T.serial(T.ceildiv(I[Field.candidate_count], 128)):
                for j in T.Parallel(128):
                    e = step * 128 + j
                    if e < I[Field.candidate_count]:
                        v = I[I[Field.dat_candidates] + 5 * e + 1]
                        T.atomic_add(State[world, State[world, v, 2], 3], 1)
            T.sync_threads()
            a = T.alloc_fragment((scan,), "int32")
            b = T.alloc_fragment((scan,), "int32")
            for kind in T.unroll(2):
                for j in T.Parallel(scan):
                    a[j] = T.if_then_else(
                        j > 0 and j <= n,
                        State[world, T.min(T.max(j - 1, 0), n - 1), 1 + 2 * kind],
                        0,
                    )
                T.cumsum(a, b)
                for j in T.Parallel(n + 1):
                    Offsets[world, j, kind] = b[j]
            T.sync_threads()
            for v in T.Parallel(n):
                if State[world, v, 1] != 0:
                    slot = T.alloc_var(
                        "int32", init=T.atomic_add(Roots[world, 0], 1, return_prev=True)
                    )
                    Roots[world, slot + 1] = v
                State[world, v, 1] = 0
                State[world, v, 3] = 0
            T.sync_threads()
            for v in T.Parallel(n):
                if I[I[Field.dat_mask] + v] != 0:
                    vertex_root = T.alloc_var("int32", init=State[world, v, 2])
                    slot = T.alloc_var(
                        "int32",
                        init=T.atomic_add(
                            State[world, vertex_root, 1], 1, return_prev=True
                        ),
                    )
                    Vertices[world, Offsets[world, vertex_root, 0] + slot] = v
            for step in T.serial(T.ceildiv(I[Field.candidate_count], 128)):
                for j in T.Parallel(128):
                    e = step * 128 + j
                    if e < I[Field.candidate_count]:
                        candidate_root = T.alloc_var(
                            "int32",
                            init=State[
                                world, I[I[Field.dat_candidates] + 5 * e + 1], 2
                            ],
                        )
                        slot = T.alloc_var(
                            "int32",
                            init=T.atomic_add(
                                State[world, candidate_root, 3], 1, return_prev=True
                            ),
                        )
                        Candidates[world, Offsets[world, candidate_root, 1] + slot] = e

    return main


@jit
def make_color(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    normal_jobs: int,
    component_jobs: int,
    layout: tuple,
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
        Offsets: T.Tensor((worlds, n + 1, 2), "int32"),
        Roots: T.Tensor((worlds, n + 1), "int32"),
        AllVertices: T.Tensor((worlds, n), "int32"),
        Candidates: T.Tensor((worlds, cap), "int32"),
        Previous: T.Tensor((worlds, n, 3), "float32"),
        Next: T.Tensor((worlds, n, 3), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        color: T.int32,
    ):
        with T.Kernel(normal_jobs + component_jobs, worlds) as (bx, world):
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
                AllLam.access_ptr("rw", offset=world * cap * 3), (cap, 3), "float32"
            )
            Ks = T.make_tensor(
                AllKs.access_ptr("rw", offset=world * cap), (cap,), "float32"
            )
            OldQ = T.make_tensor(
                Previous.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            VertexList = T.make_tensor(
                AllVertices.access_ptr("rw", offset=world * n), (n,), "int32"
            )
            partial = T.alloc_fragment((16, 8, 12), "float32")
            total = T.alloc_fragment((16, 12), "float32")
            contacts = T.alloc_fragment((16, 12), "float32")
            if bx >= component_jobs:
                update_color(
                    I,
                    F,
                    Q,
                    D,
                    Lam,
                    Ks,
                    color,
                    bx - component_jobs,
                    normal_jobs,
                    16,
                    8,
                    partial,
                    total,
                    contacts,
                    cached=(F, I, OldQ, color, layout),
                    prepared=True,
                    contracted_bending=True,
                    contiguous=True,
                    reuse_indices=True,
                    static_layout=layout,
                    skip_endpoints=True,
                    publish=True,
                )
            else:
                for group_step in T.serial(T.ceildiv(Roots[world, 0], component_jobs)):
                    component = group_step * component_jobs + bx
                    if component < Roots[world, 0]:
                        root = T.alloc_var("int32", init=Roots[world, component + 1])
                        vstart = T.alloc_var("int32", init=Offsets[world, root, 0])
                        nv = T.alloc_var(
                            "int32", init=Offsets[world, root + 1, 0] - vstart
                        )
                        estart = T.alloc_var("int32", init=Offsets[world, root, 1])
                        ne = T.alloc_var(
                            "int32", init=Offsets[world, root + 1, 1] - estart
                        )
                        for step in T.serial(T.ceildiv(nv, 128)):
                            for j in T.Parallel(128):
                                index = step * 128 + j
                                if index < nv:
                                    Factors[VertexList[vstart + index]] = 1.0
                        for step in T.serial(T.ceildiv(nv, 16)):
                            update_color(
                                I,
                                F,
                                Q,
                                D,
                                Lam,
                                Ks,
                                color,
                                step,
                                1,
                                16,
                                8,
                                partial,
                                total,
                                contacts,
                                cached=(F, I, OldQ, color, layout),
                                prepared=True,
                                contracted_bending=True,
                                contiguous=True,
                                reuse_indices=True,
                                static_layout=layout,
                                endpoint_list=VertexList,
                                endpoint_start=vstart,
                                endpoint_count=nv,
                            )
                        T.sync_threads()
                        for step in T.serial(T.ceildiv(ne, 128)):
                            for j in T.Parallel(128):
                                index = step * 128 + j
                                if index < ne:
                                    e = T.alloc_var(
                                        "int32", init=Candidates[world, estart + index]
                                    )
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
                        for step in T.serial(T.ceildiv(nv, 128)):
                            for j in T.Parallel(128):
                                index = step * 128 + j
                                if index < nv:
                                    v = T.alloc_var(
                                        "int32", init=VertexList[vstart + index]
                                    )
                                    for k in T.unroll(3):
                                        delta = D[v, k] * Factors[v]
                                        D[v, k] = delta
                                        Q[v, k] = (
                                            F[layout[Field.reference] + 3 * v + k]
                                            + delta
                                        )
                                        Next[world, v, k] = Q[v, k]
                        T.sync_threads()

    return main


class InplaceSweep:
    def __init__(self, group, geometry):
        w = group[0]
        worlds, n, cap = len(group), w.n, w.cap
        extent = max(
            int(np.bincount(x.model.data["particle_colors"]).max()) for x in group
        )
        normal_jobs = (extent + 15) // 16
        component_jobs = max(1, (n + 255) // 256)
        self.state = torch.empty((worlds, n, 5), dtype=torch.int32, device="cuda")
        self.offsets = torch.empty((worlds, n + 1, 2), dtype=torch.int32, device="cuda")
        self.roots = torch.empty((worlds, n + 1), dtype=torch.int32, device="cuda")
        self.vertices = torch.empty((worlds, n), dtype=torch.int32, device="cuda")
        self.candidates = torch.empty((worlds, cap), dtype=torch.int32, device="cuda")
        self.banks = [torch.empty((worlds, n, 3), device="cuda") for _ in range(2)]
        self.geometry = geometry
        self.plan_kernel = make_plan(worlds, n, w.ni, cap)
        self.kernel = make_color(
            worlds,
            n,
            w.ni,
            w.nf,
            cap,
            normal_jobs,
            component_jobs,
            tuple(int(x) for x in w.header),
        )
        self.bytes = sum(
            x.numel() * x.element_size()
            for x in [
                self.state,
                self.offsets,
                self.roots,
                self.vertices,
                self.candidates,
                *self.banks,
            ]
        )

    def prepare(self, i, f, q, d, factors, lam, ks):
        self.plan_kernel(
            i,
            q,
            self.state,
            self.offsets,
            self.roots,
            self.vertices,
            self.candidates,
            self.banks[0],
        )

    def color(self, *args, color):
        self.kernel(
            *args,
            self.offsets,
            self.roots,
            self.vertices,
            self.candidates,
            self.banks[color % 2],
            self.banks[1 - color % 2],
            self.geometry,
            color,
        )

    def __call__(self, *args):
        *core, colors = args
        for color in range(colors):
            self.color(*core, color=color)
