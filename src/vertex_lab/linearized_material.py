# ruff: noqa: E741
"""Once-per-sweep element model and deterministic block-sparse assembly."""

import time
from collections import defaultdict
import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_linearized import make_prepare
from .tile_sweep import update_color


@T.macro
def contribution(E, world, e, ci, cj, dim, degree, matrix, force, diagonal):
    if diagonal:
        for a in T.unroll(dim):
            for k in T.unroll(3):
                force[k] += (
                    E[world, dim * ci + a, e] * E[world, degree * dim + a * 3 + k, e]
                )
    for k in T.unroll(9):
        for a in T.unroll(dim):
            for b in T.unroll(dim):
                matrix[k] += (
                    E[world, dim * ci + a, e]
                    * E[world, dim * cj + b, e]
                    * E[
                        world,
                        degree * dim
                        + dim * 3
                        + (a * 3 + k // 3) * dim * 3
                        + b * 3
                        + k % 3,
                        e,
                    ]
                )


@T.macro
def diagonal_contribution(E, world, e, ci, dim, degree, matrix, force):
    ns = dim * degree
    m = T.alloc_local((dim,), "float32")
    f = T.alloc_local((dim, 3), "float32")
    g = T.alloc_local((3,), "float32")
    w = T.alloc_local((3,), "float32")
    mu = T.alloc_var("float32", init=E[world, ns + dim * 9, e])
    ln = T.alloc_var("float32", init=E[world, ns + dim * 9 + 1, e])
    r = T.alloc_var("float32", init=E[world, ns + dim * 9 + 2, e])
    damp = T.alloc_var("float32", init=E[world, ns + dim * 9 + 3, e])
    diag = T.alloc_var("float32", init=0.0)
    for a in T.unroll(dim):
        m[a] = E[world, dim * ci + a, e]
        diag += mu * m[a] * m[a]
        for k in T.unroll(3):
            f[a, k] = E[world, ns + dim * 3 + 3 * a + k, e]
            force[k] += m[a] * E[world, ns + 3 * a + k, e]
    for k in T.unroll(3):
        g[k] = 0.0
        w[k] = 0.0
        for a in T.unroll(dim):
            g[k] += m[a] * E[world, ns + dim * 6 + 3 * a + k, e]
        if dim == 2:
            w[k] = f[1, k] * m[0] - f[0, k] * m[1]
            diag += r * w[k] * w[k]
    for k in T.unroll(9):
        matrix[k] += (
            T.float32(k // 3 == k % 3) * diag
            + (ln - r) * g[k // 3] * g[k % 3]
            - r * w[k // 3] * w[k % 3]
        )
    if damp > 0:
        for a in T.unroll(dim):
            for b in T.unroll(dim):
                if b >= a:
                    grad = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        grad[k] = f[b, k] * m[a] + f[a, k] * m[b]
                    for k in T.unroll(9):
                        matrix[k] += (
                            damp * (1.0 if a == b else 2.0) * grad[k // 3] * grad[k % 3]
                        )


@jit
def make_assemble(
    worlds: int,
    n: int,
    nnz: int,
    ns: int,
    nt: int,
    nb: int,
    nz: int,
    compact: bool = False,
):
    st, sz = (28, 43) if compact else (48, 102)

    @T.prim_func
    def main(
        Q: T.Tensor((worlds, n, 3), "float32"),
        Ref: T.Tensor((worlds, n, 3), "float32"),
        Tri: T.Tensor((worlds, st, max(1, nt)), "float32"),
        Bend: T.Tensor((worlds, 14, max(1, nb)), "float32"),
        Tet: T.Tensor((worlds, sz, max(1, nz)), "float32"),
        Rows: T.Tensor((worlds, nnz), "int32"),
        Cols: T.Tensor((worlds, nnz), "int32"),
        Off: T.Tensor((worlds, nnz + 1), "int32"),
        Sources: T.Tensor((worlds, ns, 4), "int32"),
        A: T.Tensor((worlds, 9, nnz), "float32"),
        V: T.Tensor((worlds, 12, n), "float32"),
    ):
        with T.Kernel(T.ceildiv(nnz, 128), worlds) as (bx, world):
            for i in T.Parallel(128):
                pair = bx * 128 + i
                if pair < nnz and Rows[world, pair] >= 0:
                    row = T.alloc_var("int32", init=Rows[world, pair])
                    col = T.alloc_var("int32", init=Cols[world, pair])
                    value = T.alloc_local((9,), "float32")
                    force = T.alloc_local((3,), "float32")
                    for k in T.unroll(9):
                        value[k] = 0.0
                    for k in T.unroll(3):
                        force[k] = 0.0
                    begin = T.alloc_var("int32", init=Off[world, pair])
                    count = T.alloc_var("int32", init=Off[world, pair + 1] - begin)
                    for step in T.serial(count):
                        s = begin + step
                        kind = T.alloc_var("int32", init=Sources[world, s, 0])
                        e = T.alloc_var("int32", init=Sources[world, s, 1])
                        ci = T.alloc_var("int32", init=Sources[world, s, 2])
                        cj = T.alloc_var("int32", init=Sources[world, s, 3])
                        if kind == 0:
                            if compact:
                                diagonal_contribution(
                                    Tri, world, e, ci, 2, 3, value, force
                                )
                            else:
                                contribution(
                                    Tri,
                                    world,
                                    e,
                                    ci,
                                    cj,
                                    2,
                                    3,
                                    value,
                                    force,
                                    row == col,
                                )
                        elif kind == 1:
                            for k in T.unroll(9):
                                value[k] += (
                                    Bend[world, 13, e]
                                    * Bend[world, 3 * ci + k // 3, e]
                                    * Bend[world, 3 * cj + k % 3, e]
                                )
                            if row == col:
                                for k in T.unroll(3):
                                    force[k] += (
                                        Bend[world, 12, e] * Bend[world, 3 * ci + k, e]
                                    )
                        else:
                            if compact:
                                diagonal_contribution(
                                    Tet, world, e, ci, 3, 4, value, force
                                )
                            else:
                                contribution(
                                    Tet,
                                    world,
                                    e,
                                    ci,
                                    cj,
                                    3,
                                    4,
                                    value,
                                    force,
                                    row == col,
                                )
                    for k in T.unroll(9):
                        A[world, k, pair] = value[k]
                        if row == col:
                            V[world, 3 + k, row] = value[k]
                    if row == col:
                        for k in T.unroll(3):
                            V[world, k, row] = force[k]
                            Ref[world, row, k] = Q[world, row, k]

    return main


@jit
def make_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    nnz: int,
    jobs: int,
    layout: tuple,
    diagnostic: bool = False,
    compact: bool = False,
    counts: tuple = (0, 0, 0),
    canonical: bool = False,
    nentries: int = 0,
    element_strides: tuple = (0, 0, 0),
):
    st, sz = (28, 43) if compact else (48, 102)
    sb = 14
    if element_strides[0]:
        st, sb, sz = element_strides
    entries = nentries if canonical else nnz

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        AllLam: T.Tensor((worlds, cap, 3), "float32"),
        AllKs: T.Tensor((worlds, cap), "float32"),
        Ref: T.Tensor((worlds, n, 3), "float32"),
        Offsets: T.Tensor((worlds, n + 1), "int32"),
        Columns: T.Tensor((worlds, entries), "int32"),
        Matrix: T.Tensor(
            (worlds, nnz, 9) if canonical else (worlds, 9, nnz), "float32"
        ),
        Values: T.Tensor((worlds, 12, n), "float32"),
        Tri: T.Tensor((worlds, st, max(1, counts[0])), "float32"),
        Bend: T.Tensor((worlds, sb, max(1, counts[1])), "float32"),
        Tet: T.Tensor((worlds, sz, max(1, counts[2])), "float32"),
        BlockRefs: T.Tensor((worlds, entries if canonical else 1), "int32"),
        Out: T.Tensor((worlds, n, 12), "float32"),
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
            L = T.make_tensor(
                AllLam.access_ptr("rw", offset=world * cap * 3), (cap, 3), "float32"
            )
            K = T.make_tensor(
                AllKs.access_ptr("rw", offset=world * cap), (cap,), "float32"
            )
            R = T.make_tensor(
                Ref.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            O = T.make_tensor(
                Offsets.access_ptr("rw", offset=world * (n + 1)), (n + 1,), "int32"
            )
            C = T.make_tensor(
                Columns.access_ptr("rw", offset=world * entries), (entries,), "int32"
            )
            A = T.make_tensor(
                Matrix.access_ptr("rw", offset=world * 9 * nnz),
                (nnz, 9) if canonical else (9, nnz),
                "float32",
            )
            V = T.make_tensor(
                Values.access_ptr("rw", offset=world * 12 * n), (12, n), "float32"
            )
            output = T.make_tensor(
                Out.access_ptr("rw", offset=world * n * 12), (n, 12), "float32"
            )
            tri = T.make_tensor(
                Tri.access_ptr("rw", offset=world * st * max(1, counts[0])),
                (st, max(1, counts[0])),
                "float32",
            )
            bend = T.make_tensor(
                Bend.access_ptr("rw", offset=world * sb * max(1, counts[1])),
                (sb, max(1, counts[1])),
                "float32",
            )
            tet = T.make_tensor(
                Tet.access_ptr("rw", offset=world * sz * max(1, counts[2])),
                (sz, max(1, counts[2])),
                "float32",
            )
            B = T.make_tensor(
                BlockRefs.access_ptr(
                    "rw", offset=world * (entries if canonical else 1)
                ),
                (entries if canonical else 1,),
                "int32",
            )
            partial = T.alloc_fragment((16, 8, 12), "float32")
            total = T.alloc_fragment((16, 12), "float32")
            contacts = T.alloc_fragment((16, 12), "float32")
            for j in T.Parallel(128):
                v = bx * 128 + j
                if v < n and not diagnostic:
                    Factors[world, v] = 1.0
            update_color(
                I,
                F,
                Q,
                D,
                L,
                K,
                color,
                bx,
                jobs,
                16,
                8,
                partial,
                total,
                contacts,
                prepared=True,
                contiguous=True,
                static_layout=layout,
                material_mask=7 if compact else 0,
                frozen_elements=(R, tri, bend, tet) if compact else None,
                linearized=(R, O, C, A, V),
                canonical_refs=B if canonical else None,
                diagnostic=0 if diagnostic else -1,
                Output=output,
            )

    return main


class LinearizedLocal:
    def __init__(self, group, compact=False):
        self.compact = compact
        start = time.perf_counter()
        w = group[0]
        self.counts = tuple(
            len(w.model.data[k]) for k in ("tri_indices", "edge_indices", "tet_indices")
        )
        plans = []
        for world in group:
            pairs = defaultdict(list)
            for v in range(w.n):
                pairs[v, v] = []
            for kind, key in enumerate(("tri_indices", "edge_indices", "tet_indices")):
                for e, ids in enumerate(world.model.data[key]):
                    if np.any(ids < 0):
                        continue
                    for ci, v in enumerate(ids):
                        for cj, u in enumerate(ids):
                            if not compact or v == u:
                                pairs[int(v), int(u)].append((kind, e, ci, cj))
            ordered = sorted(pairs)
            off = np.cumsum([0] + [len(pairs[p]) for p in ordered], dtype=np.int32)
            sources = np.array(
                [s for p in ordered for s in pairs[p]], np.int32
            ).reshape(-1, 4)
            rowoff = np.cumsum(
                [0] + list(np.bincount([p[0] for p in ordered], minlength=w.n)),
                dtype=np.int32,
            )
            plans.append((np.array(ordered, np.int32), off, sources, rowoff))
        nw = len(group)
        self.nnz = nnz = max(len(p[0]) for p in plans)
        ns = max(1, max(len(p[2]) for p in plans))
        rows = np.full((nw, nnz), -1, np.int32)
        cols = np.zeros((nw, nnz), np.int32)
        off = np.zeros((nw, nnz + 1), np.int32)
        sources = np.zeros((nw, ns, 4), np.int32)
        for i, (pair, offs, src, _) in enumerate(plans):
            rows[i, : len(pair)], cols[i, : len(pair)] = pair.T
            off[i, : len(offs)] = offs
            off[i, len(offs) :] = offs[-1]
            sources[i, : len(src)] = src
        dev = w.args[2].device
        self.rows, self.cols, self.off, self.sources, self.rowoff = [
            torch.as_tensor(x, device=dev)
            for x in (rows, cols, off, sources, np.stack([p[3] for p in plans]))
        ]
        self.elements = [
            torch.empty((nw, s, max(1, ne)), device=dev)
            for s, ne in zip((28, 14, 43) if compact else (48, 14, 102), self.counts)
        ]
        self.ref = torch.empty((nw, w.n, 3), device=dev)
        self.matrix = torch.empty((nw, 9, nnz), device=dev)
        self.values = torch.empty((nw, 12, w.n), device=dev)
        self.block_refs = torch.zeros((nw, 1), dtype=torch.int32, device=dev)
        self.out = torch.empty((nw, w.n, 12), device=dev)
        self.plan_seconds = time.perf_counter() - start
        header = tuple(int(x) for x in w.header)
        self.prepare_kernels = [
            make_prepare(nw, w.n, w.ni, w.nf, ne, kind, header, compact=compact)
            if ne
            else None
            for kind, ne in enumerate(self.counts)
        ]
        self.assemble = make_assemble(nw, w.n, nnz, ns, *self.counts, compact=compact)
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
        self.local = make_local(
            nw,
            w.n,
            w.ni,
            w.nf,
            w.cap,
            nnz,
            jobs,
            header,
            compact=compact,
            counts=self.counts,
        )
        self.diagnostic = make_local(
            nw,
            w.n,
            w.ni,
            w.nf,
            w.cap,
            nnz,
            jobs,
            header,
            True,
            compact=compact,
            counts=self.counts,
        )
        self.setup_seconds = time.perf_counter() - start

    def prepare(self, *args):
        I, F, Q = args[:3]
        for kernel, storage in zip(self.prepare_kernels, self.elements):
            if kernel is not None:
                kernel(I, F, Q, storage)
        self.assemble(
            Q,
            self.ref,
            *self.elements,
            self.rows,
            self.cols,
            self.off,
            self.sources,
            self.matrix,
            self.values,
        )

    def __call__(self, *args):
        *buffers, color = args
        self.local(
            *buffers,
            self.ref,
            self.rowoff,
            self.cols,
            self.matrix,
            self.values,
            *self.elements,
            self.block_refs,
            self.out,
            color,
        )

    def probe(self, *args):
        *buffers, color = args
        self.diagnostic(
            *buffers,
            self.ref,
            self.rowoff,
            self.cols,
            self.matrix,
            self.values,
            *self.elements,
            self.block_refs,
            self.out,
            color,
        )

    @property
    def bytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in [
                self.rows,
                self.cols,
                self.off,
                self.sources,
                self.rowoff,
                self.ref,
                self.matrix,
                self.values,
                self.out,
                self.block_refs,
                *self.elements,
            ]
        )
