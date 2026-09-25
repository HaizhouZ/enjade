# ruff: noqa: E741
"""Moto-style element slots, fixed scalar groups and canonical block storage."""

import time
import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .tile_linearized import make_prepare
from .linearized_material import make_local


def plan(data, n):
    counts = tuple(len(data[k]) for k in ("tri_indices", "edge_indices", "tet_indices"))
    sizes = np.array(counts, dtype=np.int64) * [54, 90, 90]
    base = np.r_[0, np.cumsum(sizes)]
    if base[-1] >= 2**31 - 1:
        raise ValueError("Contribution indices exceed int32")
    keys, source, force_v, force_source = [], [], [], []
    for kind, key in enumerate(("tri_indices", "edge_indices", "tet_indices")):
        ids = data[key].astype(np.int64)
        e = np.flatnonzero(np.all(ids >= 0, axis=1))
        ids = ids[e]
        ne = counts[kind]
        for i in range(ids.shape[1]):
            v = ids[:, i]
            force_v.append(v)
            force_source.append(
                base[kind] + ((45 if kind == 0 else 78) + 3 * i) * ne + e
            )
            for j in range(i + 1):
                u = ids[:, j]
                keys.append(np.maximum(v, u) * n + np.minimum(v, u))
                slot = base[kind] + ((i * (i + 1) // 2 + j) * 9 - 3 * i) * ne + e
                source.append(np.where(v >= u, slot, -slot - 1))
    keys = np.concatenate(keys) if keys else np.empty(0, np.int64)
    source = np.concatenate(source) if source else np.empty(0, np.int64)
    canonical = np.unique(np.r_[np.arange(n, dtype=np.int64) * (n + 1), keys])
    pairs = np.stack((canonical // n, canonical % n), axis=1).astype(np.int32)
    nb = len(pairs)
    groups = np.r_[
        np.searchsorted(canonical, keys), nb + np.concatenate(force_v)
    ].astype(np.int32)
    src = np.r_[source, np.concatenate(force_source)].astype(np.int32)
    order = np.lexsort((np.where(src >= 0, src, -src - 1), groups))
    src = src[order]
    off = np.r_[0, np.cumsum(np.bincount(groups, minlength=nb + n))].astype(np.int32)
    v, u = pairs.T
    b = np.arange(nb, dtype=np.int32)
    mask = v != u
    row = np.r_[v, u[mask]]
    adj = np.stack((np.r_[u, v[mask]], np.r_[b, -b[mask] - 1]), axis=1)
    adj = adj[np.lexsort((adj[:, 0], row))]
    rowoff = np.r_[0, np.cumsum(np.bincount(row, minlength=n))].astype(np.int32)
    return dict(
        pairs=pairs, off=off, source=src, rowoff=rowoff, adjacency=adj, sizes=sizes
    )


@jit
def make_reduce(worlds: int, n: int, nb: int, ns: int, sizes: tuple):
    @T.prim_func
    def main(
        Q: T.Tensor((worlds, n, 3), "float32"),
        Ref: T.Tensor((worlds, n, 3), "float32"),
        Tri: T.Tensor((worlds, max(54, sizes[0])), "float32"),
        Bend: T.Tensor((worlds, max(90, sizes[1])), "float32"),
        Tet: T.Tensor((worlds, max(90, sizes[2])), "float32"),
        Pairs: T.Tensor((worlds, nb, 2), "int32"),
        Off: T.Tensor((worlds, nb + n + 1), "int32"),
        Src: T.Tensor((worlds, max(1, ns)), "int32"),
        A: T.Tensor((worlds, nb, 9), "float32"),
        V: T.Tensor((worlds, 12, n), "float32"),
    ):
        with T.Kernel(T.ceildiv(9 * nb + 3 * n, 128), worlds) as (bx, world):
            for lane in T.Parallel(128):
                index = bx * 128 + lane
                if index < n:
                    for axis in T.unroll(3):
                        Ref[world, index, axis] = Q[world, index, axis]
                if index < 9 * nb + 3 * n:
                    bid = T.alloc_var("int32", init=index // 9)
                    k = T.alloc_var("int32", init=index % 9)
                    v = T.alloc_var("int32", init=-1)
                    diagonal = T.alloc_var("int32", init=0)
                    valid = T.alloc_var("int32", init=1)
                    group = T.alloc_var("int32", init=bid)
                    if index < 9 * nb:
                        v = Pairs[world, bid, 0]
                        diagonal = T.int32(v == Pairs[world, bid, 1])
                        valid = T.int32(v >= 0 and (diagonal == 0 or k // 3 >= k % 3))
                    else:
                        v = (index - 9 * nb) // 3
                        k = (index - 9 * nb) % 3
                        group = nb + v
                    if valid != 0:
                        begin = T.alloc_var("int32", init=Off[world, group])
                        count = T.alloc_var("int32", init=Off[world, group + 1] - begin)
                        total = T.alloc_var("float32", init=0.0)
                        correction = T.alloc_var("float32", init=0.0)
                        for p in T.serial(count):
                            encoded = T.alloc_var("int32", init=Src[world, begin + p])
                            source = T.alloc_var(
                                "int32",
                                init=T.if_then_else(encoded < 0, -encoded - 1, encoded),
                            )
                            component = T.alloc_var("int32", init=k)
                            if index < 9 * nb:
                                if diagonal != 0:
                                    component = (k // 3) * (k // 3 + 1) // 2 + k % 3
                                elif encoded < 0:
                                    component = 3 * (k % 3) + k // 3
                            value = T.alloc_var("float32")
                            if source < sizes[0]:
                                value = Tri[
                                    world, source + component * (sizes[0] // 54)
                                ]
                            elif source < sizes[0] + sizes[1]:
                                value = Bend[
                                    world,
                                    source - sizes[0] + component * (sizes[1] // 90),
                                ]
                            else:
                                value = Tet[
                                    world,
                                    source
                                    - sizes[0]
                                    - sizes[1]
                                    + component * (sizes[2] // 90),
                                ]
                            adjusted = T.alloc_var("float32", init=value - correction)
                            updated = T.alloc_var("float32", init=total + adjusted)
                            correction = (updated - total) - adjusted
                            total = updated
                        if index >= 9 * nb:
                            V[world, k, v] = total
                        else:
                            A[world, bid, k] = total
                            if diagonal != 0:
                                V[world, 3 + k, v] = total
                                if k // 3 != k % 3:
                                    A[world, bid, 3 * (k % 3) + k // 3] = total
                                    V[world, 3 + 3 * (k % 3) + k // 3, v] = total

    return main


class FullElementAssembly:
    def __init__(self, group):
        start = time.perf_counter()
        w = group[0]
        self.counts = tuple(
            len(w.model.data[k]) for k in ("tri_indices", "edge_indices", "tet_indices")
        )
        plans = [plan(x.model.data, w.n) for x in group]
        nw = len(group)
        self.nnz = nb = max(len(p["pairs"]) for p in plans)
        ns = max(1, max(len(p["source"]) for p in plans))
        nen = max(len(p["adjacency"]) for p in plans)
        meta = np.full((nw, nb, 2), -1, np.int32)
        off = np.zeros((nw, nb + w.n + 1), np.int32)
        src = np.zeros((nw, ns), np.int32)
        cols = np.zeros((nw, nen), np.int32)
        refs = np.zeros_like(cols)
        for i, p in enumerate(plans):
            count = len(p["pairs"])
            meta[i, :count] = p["pairs"]
            off[i] = np.r_[
                p["off"][: count + 1],
                np.full(nb - count, p["off"][count]),
                p["off"][count + 1 :],
            ]
            src[i, : len(p["source"])] = p["source"]
            cols[i, : len(p["adjacency"])] = p["adjacency"][:, 0]
            refs[i, : len(p["adjacency"])] = p["adjacency"][:, 1]
        dev = w.args[2].device
        self.meta, self.off, self.sources, self.cols, self.block_refs, self.rowoff = [
            torch.as_tensor(x, device=dev)
            for x in (
                meta,
                off,
                src,
                cols,
                refs,
                np.stack([p["rowoff"] for p in plans]),
            )
        ]
        self.pairs = [p["pairs"] for p in plans]
        self.elements = [
            torch.empty((nw, s, max(1, ne)), device=dev)
            for s, ne in zip((54, 90, 90), self.counts)
        ]
        self.ref = torch.empty((nw, w.n, 3), device=dev)
        self.matrix = torch.empty((nw, nb, 9), device=dev)
        self.values = torch.empty((nw, 12, w.n), device=dev)
        self.out = torch.empty((nw, w.n, 12), device=dev)
        self.dummy = [torch.empty((nw, s, 1), device=dev) for s in (48, 14, 102)]
        self.plan_seconds = time.perf_counter() - start
        header = tuple(int(x) for x in w.header)
        self.prepare_kernels = [
            make_prepare(
                nw, w.n, w.ni, w.nf, ne, kind, header, compact=True, contributions=True
            )
            if ne
            else None
            for kind, ne in enumerate(self.counts)
        ]
        self.assemble = make_reduce(
            nw, w.n, nb, ns, tuple(int(x) for x in plans[0]["sizes"])
        )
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
            nw, w.n, w.ni, w.nf, w.cap, nb, jobs, header, canonical=True, nentries=nen
        )
        self.diagnostic = make_local(
            nw,
            w.n,
            w.ni,
            w.nf,
            w.cap,
            nb,
            jobs,
            header,
            True,
            canonical=True,
            nentries=nen,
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
            *(x.flatten(1) for x in self.elements),
            self.meta,
            self.off,
            self.sources,
            self.matrix,
            self.values,
        )

    def _call(self, kernel, args):
        *buffers, color = args
        kernel(
            *buffers,
            self.ref,
            self.rowoff,
            self.cols,
            self.matrix,
            self.values,
            *self.dummy,
            self.block_refs,
            self.out,
            color,
        )

    def __call__(self, *args):
        self._call(self.local, args)

    def probe(self, *args):
        self._call(self.diagnostic, args)

    @property
    def bytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.meta,
                self.off,
                self.sources,
                self.cols,
                self.block_refs,
                self.rowoff,
                self.ref,
                self.matrix,
                self.values,
                self.out,
                *self.elements,
                *self.dummy,
            )
        )


def corner_plan(data, n):
    rows, sources = [], []
    base = 0
    for key in ("tri_indices", "edge_indices", "tet_indices"):
        ids = data[key]
        degree = ids.shape[1]
        valid = np.flatnonzero(np.all(ids >= 0, axis=1))
        rows.append(ids[valid].ravel())
        sources.append((base + valid[:, None] * degree + np.arange(degree)).ravel())
        base += ids.size
    rows = np.concatenate(rows)
    sources = np.concatenate(sources).astype(np.int32)
    order = np.lexsort((sources, rows))
    return (
        np.r_[0, np.cumsum(np.bincount(rows, minlength=n))].astype(np.int32),
        sources[order],
    )


@jit
def make_diagonal_reduce(worlds: int, n: int, ns: int, counts: tuple):
    nt, ne, nz = counts

    @T.prim_func
    def main(
        Q: T.Tensor((worlds, n, 3), "float32"),
        Ref: T.Tensor((worlds, n, 3), "float32"),
        Tri: T.Tensor((worlds, 55, max(1, nt)), "float32"),
        Bend: T.Tensor((worlds, 50, max(1, ne)), "float32"),
        Tet: T.Tensor((worlds, 79, max(1, nz)), "float32"),
        Off: T.Tensor((worlds, n + 1), "int32"),
        Src: T.Tensor((worlds, max(1, ns)), "int32"),
        V: T.Tensor((worlds, 12, n), "float32"),
    ):
        with T.Kernel(T.ceildiv(9 * n, 128), worlds) as (bx, world):
            for lane in T.Parallel(128):
                index = bx * 128 + lane
                if index < 9 * n:
                    v = index % n
                    component = index // n
                    if component == 0:
                        for k in T.unroll(3):
                            Ref[world, v, k] = Q[world, v, k]
                    begin = T.alloc_var("int32", init=Off[world, v])
                    count = T.alloc_var("int32", init=Off[world, v + 1] - begin)
                    total = T.alloc_var("float32", init=0.0)
                    correction = T.alloc_var("float32", init=0.0)
                    for p in T.serial(count):
                        source = T.alloc_var("int32", init=Src[world, begin + p])
                        value = T.alloc_var("float32")
                        slot = T.alloc_var("int32")
                        if source < 3 * nt:
                            e = T.alloc_var("int32", init=source // 3)
                            ci = T.alloc_var("int32", init=source % 3)
                            slot = T.if_then_else(
                                component < 3,
                                28 + 3 * ci + component,
                                28 + 9 + 6 * ci + component - 3,
                            )
                            value = Tri[world, slot, e]
                        elif source < 3 * nt + 4 * ne:
                            e = T.alloc_var("int32", init=(source - 3 * nt) // 4)
                            ci = T.alloc_var("int32", init=(source - 3 * nt) % 4)
                            slot = T.if_then_else(
                                component < 3,
                                14 + 3 * ci + component,
                                14 + 12 + 6 * ci + component - 3,
                            )
                            value = Bend[world, slot, e]
                        else:
                            e = T.alloc_var(
                                "int32", init=(source - 3 * nt - 4 * ne) // 4
                            )
                            ci = T.alloc_var(
                                "int32", init=(source - 3 * nt - 4 * ne) % 4
                            )
                            slot = T.if_then_else(
                                component < 3,
                                43 + 3 * ci + component,
                                43 + 12 + 6 * ci + component - 3,
                            )
                            value = Tet[world, slot, e]
                        adjusted = T.alloc_var("float32", init=value - correction)
                        updated = T.alloc_var("float32", init=total + adjusted)
                        correction = (updated - total) - adjusted
                        total = updated
                    if component < 3:
                        V[world, component, v] = total
                    else:
                        h = component - 3
                        row = T.if_then_else(h < 1, 0, T.if_then_else(h < 3, 1, 2))
                        col = h - row * (row + 1) // 2
                        V[world, 3 + 3 * row + col, v] = total
                        if row != col:
                            V[world, 3 + 3 * col + row, v] = total

    return main


class ElementAssembly:
    """Emit only consumed local blocks; retain the full factored neighbor action."""

    def __init__(self, group):
        start = time.perf_counter()
        w = group[0]
        nw = len(group)
        self.counts = tuple(
            len(w.model.data[k]) for k in ("tri_indices", "edge_indices", "tet_indices")
        )
        plans = [corner_plan(x.model.data, w.n) for x in group]
        ns = max(1, max(len(p[1]) for p in plans))
        source = np.zeros((nw, ns), np.int32)
        for i, p in enumerate(plans):
            source[i, : len(p[1])] = p[1]
        dev = w.args[2].device
        self.off = torch.as_tensor(np.stack([p[0] for p in plans]), device=dev)
        self.sources = torch.as_tensor(source, device=dev)
        self.elements = [
            torch.empty((nw, s, max(1, ne)), device=dev)
            for s, ne in zip((55, 50, 79), self.counts)
        ]
        self.ref = torch.empty((nw, w.n, 3), device=dev)
        self.values = torch.empty((nw, 12, w.n), device=dev)
        self.out = torch.empty((nw, w.n, 12), device=dev)
        # Unused sparse arguments are tiny placeholders for the shared local kernel.
        self.nnz = 1
        self.matrix = torch.zeros((nw, 9, 1), device=dev)
        self.cols = torch.zeros((nw, 1), device=dev, dtype=torch.int32)
        self.block_refs = torch.zeros_like(self.cols)
        self.rowoff = torch.zeros((nw, w.n + 1), device=dev, dtype=torch.int32)
        self.plan_seconds = time.perf_counter() - start
        header = tuple(int(x) for x in w.header)
        self.prepare_kernels = [
            make_prepare(
                nw,
                w.n,
                w.ni,
                w.nf,
                ne,
                kind,
                header,
                compact=True,
                diagonal_contributions=True,
            )
            if ne
            else None
            for kind, ne in enumerate(self.counts)
        ]
        self.assemble = make_diagonal_reduce(nw, w.n, ns, self.counts)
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
            1,
            jobs,
            header,
            compact=True,
            counts=self.counts,
            element_strides=(55, 50, 79),
        )
        self.diagnostic = make_local(
            nw,
            w.n,
            w.ni,
            w.nf,
            w.cap,
            1,
            jobs,
            header,
            True,
            compact=True,
            counts=self.counts,
            element_strides=(55, 50, 79),
        )
        self.setup_seconds = time.perf_counter() - start

    def prepare(self, *args):
        I, F, Q = args[:3]
        for kernel, storage in zip(self.prepare_kernels, self.elements):
            if kernel is not None:
                kernel(I, F, Q, storage)
        self.assemble(Q, self.ref, *self.elements, self.off, self.sources, self.values)

    def _call(self, kernel, args):
        *buffers, color = args
        kernel(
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

    def __call__(self, *args):
        self._call(self.local, args)

    def probe(self, *args):
        self._call(self.diagnostic, args)

    @property
    def bytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.off,
                self.sources,
                self.ref,
                self.values,
                self.out,
                self.matrix,
                self.cols,
                self.block_refs,
                self.rowoff,
                *self.elements,
            )
        )
