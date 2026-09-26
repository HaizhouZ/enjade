# ruff: noqa: E741
"""Experimental native world-contiguous storage and pipelined local updates.

No kernel transposes at color boundaries. Host plans contain only topology.
Numerical work uses the existing TileLang material/contact/DAT expressions.
"""

import numpy as np
import torch
import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import (
    membrane,
    bending,
    tet,
    contact,
    determinant,
    prior_membrane_metric,
    bend_geometry,
)
from .tile_contact import candidate, dual


from .world_pack_plan import PACK, VERTICES, topology_plan


def pack_worlds(values):
    """One setup copy: (world, ...) -> (pack, flattened component, world lane)."""
    worlds = len(values)
    shape = tuple(values[0].shape)
    result = torch.zeros(
        ((worlds + PACK - 1) // PACK, int(np.prod(shape)), PACK),
        device=values[0].device,
        dtype=values[0].dtype,
    )
    for w, value in enumerate(values):
        result[w // PACK, :, w % PACK].copy_(value.reshape(-1))
    return result


def unpack_world(value, world, shape):
    return value[world // PACK, :, world % PACK].reshape(shape)


@T.macro
def load_numeric(kind, step, limit, wp, worlds, width, Entries, AllF, numeric, layout):
    for f, v, w in T.Parallel(width, VERTICES, PACK):
        numeric[f, v, w] = 0.0
        if step < limit and wp * PACK + w < worlds and Entries[step, v] >= 0:
            e = Entries[step, v] // (3 if kind == 0 else 4)
            if kind == 0:
                if f < 3:
                    numeric[f, v, w] = AllF[
                        wp, layout[Field.tri_materials] + e * 5 + f, w
                    ]
                elif f < 7:
                    numeric[f, v, w] = AllF[
                        wp, layout[Field.tri_poses] + e * 4 + f - 3, w
                    ]
                elif f == 7:
                    numeric[f, v, w] = AllF[wp, layout[Field.tri_areas] + e, w]
                elif f < 11:
                    numeric[f, v, w] = AllF[
                        wp, layout[Field.prior_tri_metric] + e * 3 + f - 8, w
                    ]
            elif kind == 1:
                if f < 2:
                    numeric[f, v, w] = AllF[
                        wp, layout[Field.edge_bending_properties] + e * 2 + f, w
                    ]
                elif f == 2:
                    numeric[f, v, w] = AllF[wp, layout[Field.edge_rest_length] + e, w]
                elif f == 3:
                    numeric[f, v, w] = AllF[wp, layout[Field.edge_rest_angle] + e, w]
                elif f < 6:
                    numeric[f, v, w] = AllF[
                        wp, layout[Field.prior_edge_angle] + e * 2 + f - 4, w
                    ]
            else:
                if f < 3:
                    numeric[f, v, w] = AllF[
                        wp, layout[Field.tet_materials] + e * 3 + f, w
                    ]
                else:
                    numeric[f, v, w] = AllF[
                        wp, layout[Field.tet_poses] + e * 9 + f - 3, w
                    ]


@T.macro
def prepare_tet(e, I, F):
    p = T.alloc_local((3, 3), "float32")
    ep = T.alloc_local((3, 3), "float32")
    fp = T.alloc_local((3, 3), "float32")
    for i in T.unroll(3):
        for k in T.unroll(3):
            p[i, k] = F[I[Field.tet_poses] + 9 * e + 3 * i + k]
            ep[i, k] = (
                F[I[Field.old_q] + 3 * I[I[Field.tet_indices] + 4 * e + i + 1] + k]
                - F[I[Field.old_q] + 3 * I[I[Field.tet_indices] + 4 * e] + k]
            )
    F[I[Field.prior_tet_state] + 19 * e] = 1.0 / (determinant(p) * 6.0)
    for order in T.unroll(4):
        for k in T.unroll(3):
            F[I[Field.prior_tet_state] + 19 * e + 1 + 3 * order + k] = (
                -(p[0, k] + p[1, k] + p[2, k]) if order == 0 else p[order - 1, k]
            )
    for i in T.unroll(3):
        for k in T.unroll(3):
            fp[i, k] = ep[0, k] * p[0, i] + ep[1, k] * p[1, i] + ep[2, k] * p[2, i]
    for i in T.unroll(3):
        for j in T.unroll(3):
            if j >= i:
                metric_index = i * 3 - i * (i - 1) // 2 + j - i
                F[I[Field.prior_tet_state] + 19 * e + 13 + metric_index] = (
                    fp[i, 0] * fp[j, 0] + fp[i, 1] * fp[j, 1] + fp[i, 2] * fp[j, 2]
                )


@jit
def make_packed_local(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    nc: int,
    blocks: int,
    packets: int,
    layout: tuple,
    stream_geometry: bool = False,
):
    packs = (worlds + PACK - 1) // PACK

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, PACK), "int32"),
        AllF: T.Tensor((packs, nf, PACK), "float32"),
        AllQ: T.Tensor((packs, n * 3, PACK), "float32"),
        AllD: T.Tensor((packs, n * 3, PACK), "float32"),
        Factors: T.Tensor((packs, n, PACK), "float32"),
        AllLam: T.Tensor((packs, cap * 3, PACK), "float32"),
        AllKs: T.Tensor((packs, cap, PACK), "float32"),
        Jobs: T.Tensor((nc, blocks, VERTICES), "int32"),
        Ranges: T.Tensor((nc, blocks, 3, 2), "int32"),
        Entries: T.Tensor((packets, VERTICES), "int32"),
        Neighbors: T.Tensor((packets, 3, VERTICES), "int32"),
        color: T.int32,
    ):
        with T.Kernel(blocks, packs) as (bx, wp):
            acc_f = T.alloc_fragment((3, VERTICES, PACK), "float32")
            acc_h = T.alloc_fragment((3, 3, VERTICES, PACK), "float32")
            next_f = T.alloc_fragment((3, VERTICES, PACK), "float32")
            next_h = T.alloc_fragment((3, 3, VERTICES, PACK), "float32")
            center = T.alloc_fragment((3, VERTICES, PACK), "float32")
            enabled = T.alloc_fragment((VERTICES, PACK), "int32")
            coords = T.alloc_shared((3, 3, VERTICES, PACK), "float32")
            T.clear(acc_f)
            T.clear(acc_h)
            T.clear(center)
            T.clear(enabled)
            for v, w in T.Parallel(VERTICES, PACK):
                vertex = Jobs[color, bx, v]
                if wp * PACK + w < worlds and vertex >= 0:
                    enabled[v, w] = T.int32(
                        (AllI[wp, layout[Field.particle_flags] + vertex, w] & 1) != 0
                        and AllF[wp, layout[Field.particle_mass] + vertex, w] != 0
                    )
                    for k in T.unroll(3):
                        center[k, v, w] = AllQ[wp, 3 * vertex + k, w]
            # Reset every factor exactly once before the separate DAT dispatch.
            for t, w in T.Parallel(T.ceildiv(n, blocks), PACK):
                vertex = bx * T.ceildiv(n, blocks) + t
                if vertex < n and wp * PACK + w < worlds:
                    Factors[wp, vertex, w] = 1.0
            for kind in T.unroll(3, explicit=True):
                width = 12
                numeric = T.alloc_fragment((width, VERTICES, PACK), "float32")
                current_numeric = T.alloc_fragment((width, VERTICES, PACK), "float32")
                load_numeric(
                    kind,
                    Ranges[color, bx, kind, 0],
                    Ranges[color, bx, kind, 1],
                    wp,
                    worlds,
                    width,
                    Entries,
                    AllF,
                    numeric,
                    layout,
                )
                for iteration in T.Pipelined(
                    Ranges[color, bx, kind, 1] - Ranges[color, bx, kind, 0],
                    stage=[0, 1, 1, 1, 1, 1],
                    order=[0, 1, 2, 3, 4, 5],
                ):
                    step = Ranges[color, bx, kind, 0] + iteration
                    # World lanes read adjacent floats for each shared corner.
                    for j, k, v, w in T.Parallel(
                        3, 3, VERTICES, PACK, prefer_async=True
                    ):
                        coords[j, k, v, w] = AllQ[wp, Neighbors[step, j, v] * 3 + k, w]
                    T.copy(numeric, current_numeric)
                    load_numeric(
                        kind,
                        step + 1,
                        Ranges[color, bx, kind, 1],
                        wp,
                        worlds,
                        width,
                        Entries,
                        AllF,
                        numeric,
                        layout,
                    )
                    for v, w in T.Parallel(VERTICES, PACK):
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(3):
                            ff[k] = acc_f[k, v, w]
                            for j in T.unroll(3):
                                hh[k, j] = acc_h[k, j, v, w]
                        if enabled[v, w] != 0 and Entries[step, v] >= 0:
                            I = T.make_tensor(
                                AllI.access_ptr("rw", offset=wp * ni * PACK + w),
                                (ni,),
                                "int32",
                                strides=(PACK,),
                            )
                            F = T.make_tensor(
                                AllF.access_ptr("rw", offset=wp * nf * PACK + w),
                                (nf,),
                                "float32",
                                strides=(PACK,),
                            )
                            Q = T.make_tensor(
                                AllQ.access_ptr("rw", offset=wp * n * 3 * PACK + w),
                                (n, 3),
                                "float32",
                                strides=(3 * PACK, PACK),
                            )
                            entry = T.alloc_var("int32", init=Entries[step, v])
                            degree = 3 if kind == 0 else 4
                            order = T.alloc_var("int32", init=entry % degree)
                            x = T.alloc_local((4, 3), "float32")
                            numbers = T.alloc_local((width, 1), "float32")
                            corners = T.alloc_local((4, 1), "int32")
                            for j in T.unroll(degree):
                                corners[j, 0] = T.if_then_else(
                                    j == order,
                                    Jobs[color, bx, v],
                                    Neighbors[
                                        step, T.min(j - T.int32(j > order), 2), v
                                    ],
                                )
                                for k in T.unroll(3):
                                    x[j, k] = T.if_then_else(
                                        j == order,
                                        center[k, v, w],
                                        coords[
                                            T.min(j - T.int32(j > order), 2), k, v, w
                                        ],
                                    )
                            for f in T.unroll(width):
                                numbers[f, 0] = current_numeric[f, v, w]
                            if kind == 0:
                                membrane(
                                    entry // 3,
                                    order,
                                    I,
                                    F,
                                    Q,
                                    F[layout[Field.dt]],
                                    ff,
                                    hh,
                                    prepared=True,
                                    static_layout=layout,
                                    bind_scalars=True,
                                    element_positions=(x,),
                                    record=(corners, numbers, 0, 0),
                                )
                            elif kind == 1:
                                bending(
                                    entry // 4,
                                    order,
                                    I,
                                    F,
                                    Q,
                                    F[layout[Field.dt]],
                                    ff,
                                    hh,
                                    prepared=True,
                                    contracted=True,
                                    compact=True,
                                    reuse_indices=True,
                                    static_layout=layout,
                                    bind_scalars=True,
                                    element_positions=(x,),
                                    record=(corners, numbers, 0, 0),
                                    stream_geometry=stream_geometry,
                                )
                            else:
                                tet(
                                    entry // 4,
                                    order,
                                    I,
                                    F,
                                    Q,
                                    F[layout[Field.dt]],
                                    ff,
                                    hh,
                                    compact=True,
                                    static_layout=layout,
                                    bind_scalars=True,
                                    element_positions=(x,),
                                    record=(corners, numbers, 0, 0),
                                )
                        for k in T.unroll(3):
                            next_f[k, v, w] = ff[k]
                            for j in T.unroll(3):
                                next_h[k, j, v, w] = hh[k, j]
                    T.copy(next_f, acc_f)
                    T.copy(next_h, acc_h)
            for v, w in T.Parallel(VERTICES, PACK):
                vertex = Jobs[color, bx, v]
                if wp * PACK + w < worlds and vertex >= 0:
                    if enabled[v, w] != 0:
                        I = T.make_tensor(
                            AllI.access_ptr("rw", offset=wp * ni * PACK + w),
                            (ni,),
                            "int32",
                            strides=(PACK,),
                        )
                        F = T.make_tensor(
                            AllF.access_ptr("rw", offset=wp * nf * PACK + w),
                            (nf,),
                            "float32",
                            strides=(PACK,),
                        )
                        Q = T.make_tensor(
                            AllQ.access_ptr("rw", offset=wp * n * 3 * PACK + w),
                            (n, 3),
                            "float32",
                            strides=(3 * PACK, PACK),
                        )
                        L = T.make_tensor(
                            AllLam.access_ptr("rw", offset=wp * cap * 3 * PACK + w),
                            (cap, 3),
                            "float32",
                            strides=(3 * PACK, PACK),
                        )
                        K = T.make_tensor(
                            AllKs.access_ptr("rw", offset=wp * cap * PACK + w),
                            (cap,),
                            "float32",
                            strides=(PACK,),
                        )
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        branches = T.alloc_local((4,), "int32")
                        for a in T.unroll(3):
                            ff[a] = 0.0
                            for b in T.unroll(3):
                                hh[a, b] = 0.0
                        for p in T.serial(
                            I[layout[Field.contact_offsets] + vertex],
                            I[layout[Field.contact_offsets] + vertex + 1],
                        ):
                            entry = T.alloc_var(
                                "int32", init=I[layout[Field.contact_inc] + p]
                            )
                            contact(
                                entry // 4,
                                entry % 4,
                                I,
                                F,
                                Q,
                                L,
                                K,
                                F[layout[Field.dt]],
                                ff,
                                hh,
                                branches,
                                static_layout=layout,
                            )
                        mass = T.alloc_var(
                            "float32", init=F[layout[Field.particle_mass] + vertex]
                        )
                        invdt2 = T.alloc_var(
                            "float32",
                            init=1.0 / (F[layout[Field.dt]] * F[layout[Field.dt]]),
                        )
                        for a in T.unroll(3):
                            ff[a] = acc_f[a, v, w] + (
                                (
                                    F[layout[Field.inertia] + 3 * vertex + a]
                                    - center[a, v, w]
                                )
                                * (mass * invdt2)
                                + ff[a]
                            )
                            for b in T.unroll(3):
                                hh[a, b] = (
                                    acc_h[a, b, v, w]
                                    + T.if_then_else(a == b, mass * invdt2, 0.0)
                                ) + hh[a, b]
                        det = T.alloc_var("float32", init=determinant(hh))
                        if T.abs(det) > 1e-8:
                            inv = T.alloc_var("float32", init=1.0 / det)
                            for k in T.unroll(3):
                                a, b = (k + 1) % 3, (k + 2) % 3
                                cof0 = hh[1, a] * hh[2, b] - hh[2, a] * hh[1, b]
                                cof1 = hh[2, a] * hh[0, b] - hh[0, a] * hh[2, b]
                                cof2 = hh[0, a] * hh[1, b] - hh[1, a] * hh[0, b]
                                AllD[wp, 3 * vertex + k, w] += (
                                    cof0 * ff[0] + cof1 * ff[1] + cof2 * ff[2]
                                ) * inv
                    else:
                        for k in T.unroll(3):
                            AllD[wp, 3 * vertex + k, w] = 0.0

    return main


class PackedColors:
    """Prepared-color harness; does not claim an evolving collision runtime."""

    def __init__(self, args, topology, header, *, compact=False):
        self.worlds = args[0].shape[0]
        self.n, self.cap = args[2].shape[1], args[5].shape[1]
        self.ni, self.nf = args[0].shape[1], args[1].shape[1]
        if self.worlds < 1:
            raise ValueError("A packed group must contain at least one world")
        # A shared work plan is conditional on actual topology equality, not
        # just equal array sizes. Mutable flags/material/contact values may vary.
        from .packing import INT, FLOAT

        fields = [0, 1, *INT.values(), *FLOAT.values()]
        expected_header = torch.as_tensor(
            np.asarray(header)[fields], device=args[0].device, dtype=args[0].dtype
        )
        valid = torch.all(args[0][:, fields] == expected_header)
        for name in ("particle_colors", "tri_indices", "edge_indices", "tet_indices"):
            expected = torch.as_tensor(
                np.asarray(topology[name]).reshape(-1),
                device=args[0].device,
                dtype=args[0].dtype,
            )
            begin = int(header[INT[name]])
            valid = valid & torch.all(
                args[0][:, begin : begin + expected.numel()] == expected
            )
        if not bool(valid):
            raise ValueError(
                "Shared world-pack plans require equal topology and field offsets"
            )
        # Explicit setup conversion only; every color keeps this native storage.
        self.args = [pack_worlds(a) for a in args]
        if compact:
            from .compact_plan import compact_plan
            from .world_pack_compact import make_compact_local

            plan, self.plan_stats = compact_plan(topology)
            factory = make_compact_local
            extra = {"windows": len(plan[4])}
        else:
            plan = topology_plan(topology)
            self.plan_stats = None
            factory, extra = make_packed_local, {}
        self.plan = [torch.as_tensor(a, device="cuda") for a in plan]
        self.nc, self.blocks = plan[0].shape[:2]
        # The packed header is host metadata, not a CPU solver result.
        self.local = factory(
            self.worlds,
            self.n,
            self.ni,
            self.nf,
            self.cap,
            self.nc,
            self.blocks,
            len(plan[2]),
            tuple(int(v) for v in header[:64]),
            **extra,
        )
        self.stages = {
            stage: make_packed_stage(
                self.worlds,
                self.n,
                self.ni,
                self.nf,
                self.cap,
                len(topology["dat_candidates"]),
                len(topology["tri_indices"]),
                len(topology["edge_indices"]),
                len(topology["tet_indices"]),
                stage,
            )
            for stage in ("dat", "apply", "dual", "prepare")
        }

    def prepare(self):
        self.stages["prepare"](*self.args)

    def color(self, color):
        self.local(*self.args, *self.plan, color)
        self.stages["dat"](*self.args)
        self.stages["apply"](*self.args)

    def world_value(self, index, world):
        shape = (
            (self.ni,),
            (self.nf,),
            (self.n, 3),
            (self.n, 3),
            (self.n,),
            (self.cap, 3),
            (self.cap,),
        )[index]
        return unpack_world(self.args[index], world, shape)


@jit
def make_packed_stage(
    worlds: int,
    n: int,
    ni: int,
    nf: int,
    cap: int,
    candidates: int,
    nt: int,
    ne: int,
    nz: int,
    stage: str,
    storage_pack: int = PACK,
):
    if storage_pack <= 0:
        raise ValueError("Storage pack must be positive")
    assert stage in ("dat", "apply", "dual", "prepare")
    packs = (worlds + storage_pack - 1) // storage_pack
    work = (
        n
        if stage == "apply"
        else candidates
        if stage == "dat"
        else cap
        if stage == "dual"
        else max(nt, ne, nz)
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((packs, ni, storage_pack), "int32"),
        AllF: T.Tensor((packs, nf, storage_pack), "float32"),
        AllQ: T.Tensor((packs, n * 3, storage_pack), "float32"),
        AllD: T.Tensor((packs, n * 3, storage_pack), "float32"),
        AllFactors: T.Tensor((packs, n, storage_pack), "float32"),
        AllLam: T.Tensor((packs, cap * 3, storage_pack), "float32"),
        AllKs: T.Tensor((packs, cap, storage_pack), "float32"),
    ):
        with T.Kernel(T.ceildiv(max(work, 1), VERTICES), packs) as (bx, wp):
            for v, w in T.Parallel(VERTICES, storage_pack):
                e = bx * VERTICES + v
                if e < work and wp * storage_pack + w < worlds:
                    I = T.make_tensor(
                        AllI.access_ptr("rw", offset=wp * ni * storage_pack + w),
                        (ni,),
                        "int32",
                        strides=(storage_pack,),
                    )
                    F = T.make_tensor(
                        AllF.access_ptr("rw", offset=wp * nf * storage_pack + w),
                        (nf,),
                        "float32",
                        strides=(storage_pack,),
                    )
                    Q = T.make_tensor(
                        AllQ.access_ptr("rw", offset=wp * n * 3 * storage_pack + w),
                        (n, 3),
                        "float32",
                        strides=(3 * storage_pack, storage_pack),
                    )
                    D = T.make_tensor(
                        AllD.access_ptr("rw", offset=wp * n * 3 * storage_pack + w),
                        (n, 3),
                        "float32",
                        strides=(3 * storage_pack, storage_pack),
                    )
                    Factors = T.make_tensor(
                        AllFactors.access_ptr("rw", offset=wp * n * storage_pack + w),
                        (n,),
                        "float32",
                        strides=(storage_pack,),
                    )
                    Lam = T.make_tensor(
                        AllLam.access_ptr("rw", offset=wp * cap * 3 * storage_pack + w),
                        (cap, 3),
                        "float32",
                        strides=(3 * storage_pack, storage_pack),
                    )
                    Ks = T.make_tensor(
                        AllKs.access_ptr("rw", offset=wp * cap * storage_pack + w),
                        (cap,),
                        "float32",
                        strides=(storage_pack,),
                    )
                    if stage == "dat":
                        if e < I[Field.candidate_count]:
                            candidate(e, I, F, D, Factors)
                    elif stage == "apply":
                        for k in T.unroll(3):
                            delta = D[e, k] * Factors[e]
                            D[e, k] = delta
                            Q[e, k] = F[I[Field.reference] + 3 * e + k] + delta
                    elif stage == "dual":
                        if e < I[Field.contact_count]:
                            dual(e, I, F, Q, Lam, Ks)
                    else:
                        if e < nt:
                            metric = T.alloc_local((3,), "float32")
                            prior_membrane_metric(e, I, F, metric)
                            for k in T.unroll(3):
                                F[I[Field.prior_tri_metric] + 3 * e + k] = metric[k]
                        if e < nz:
                            prepare_tet(e, I, F)
                        if e < ne:
                            theta = T.alloc_local((1,), "float32")
                            valid = T.alloc_local((1,), "int32")
                            unused = T.alloc_local((3,), "float32")
                            theta[0] = 0.0
                            valid[0] = 0
                            if (
                                I[I[Field.edge_indices] + 4 * e] >= 0
                                and I[I[Field.edge_indices] + 4 * e + 1] >= 0
                            ):
                                bend_geometry(
                                    e, 0, I, F, Q, True, False, unused, theta, valid
                                )
                            F[I[Field.prior_edge_angle] + 2 * e] = theta[0]
                            F[I[Field.prior_edge_angle] + 2 * e + 1] = T.float32(
                                valid[0]
                            )

    return main
